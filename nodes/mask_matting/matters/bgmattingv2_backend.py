"""BackgroundMattingV2 matter backend.

Reference: https://github.com/PeterL1n/BackgroundMattingV2
Licence: MIT (code and weights, GitHub API 2026-12-21).

Weights (L9.621): the upstream repo has NO ``hubconf.py``, so ``torch.hub.load``
can never work (it was the only load path here and always raised). The format
upstream publishes for use without its source tree is TorchScript: download
``torchscript_resnet50_fp32.pth`` (or ``_fp16`` / ``mobilenetv2`` / ``resnet101``)
from https://github.com/PeterL1n/BackgroundMattingV2/releases/tag/v1.0.0 into
``models/bgmattingv2/``; it is loaded with ``torch.jit.load``. The plain
``pytorch_*.pth`` files are state dicts that need upstream's ``model/`` code,
which this pack does not carry; they are refused with a plain message.
Nothing is ever downloaded here, and automatic matter selection never picks
this backend (``OPT_IN``): it needs a clean plate to be meaningful.

BGMv2 is STRICTLY static-camera: it needs a clean *background plate* (the
same scene without the subject) and a current frame, and computes a high-
quality alpha by differencing. Without a plate the result is meaningless.

Plate resolution (L9.625 round 2):

  1. ``background`` given -> the user's plate. A plate of another size is resized to the frame (bilinear, as
     the MaskOps node's ``_plate_like``); one plate serves every frame; any other plate count is refused.
  2. Otherwise ``coarse_mask`` -> a plate is synthesised by inpainting the (slightly grown) mask from the
     background pixels around it (push-pull fill). The mask's eroded core is kept as subject and the model
     mattes the edge band, like a trimap matter. (Before, the plate was ``blur(image)`` under the mask: it still
     held the subject, so the alpha was all zero at every size.)
  3. Neither -> a clear, actionable error.

Frames whose shorter side is under 80 px get a warning in ``info``: the real weights often return an empty
alpha there (measured).

The backend still respects ``BaseMatter.matte()`` and returns
``{alpha: (B,H,W), info: {...}}`` so it slots into the unified pipeline.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..utils import (
    backend_first_root,
    free_vram,
    interruptible_range,
    list_backend_files,
    max_pool2d_exact,
    resolve_backend_weight,
    to_bhwc,
)
from . import BaseMatter, register

logger = logging.getLogger("MEC.MaskMatting.BGMv2")


def _have_torch_hub() -> bool:
    # Kept so STATUS (and the dropdown label) stays as it was; loading uses torch.jit, not torch.hub (L9.621).
    try:
        import torch.hub  # noqa: F401
        return True
    except Exception:
        return False


_RELEASE_URL = "https://github.com/PeterL1n/BackgroundMattingV2/releases/tag/v1.0.0"
_RECOMMENDED_FILE = "torchscript_resnet50_fp32.pth"


# L9.625: the scripted MattingRefine asserts H and W are divisible by 4, and with its default
# refine_mode="sampling" it asks topk for refine_sample_pixels // 16 patches of the (H/4) x (W/4) refine
# grid, which fails ("selected index k out of range") on frames below ~80k pixels.
_SIZE_MULTIPLE = 4


def _pad_to_multiple(t: torch.Tensor, mult: int = _SIZE_MULTIPLE) -> torch.Tensor:
    """Replicate-pad a (B,C,H,W) tensor on the bottom/right to the next multiple of ``mult``."""
    H, W = int(t.shape[-2]), int(t.shape[-1])
    ph, pw = (-H) % mult, (-W) % mult
    if ph == 0 and pw == 0:
        return t
    return F.pad(t, (0, pw, 0, ph), mode="replicate")


def _refine_overrides(model, H: int, W: int) -> dict:
    """Attribute values that keep sampling refinement inside the refine grid and keep the backbone
    input in its effective ~256-512 px short-side band on sub-HD frames (L9.625 r3).

    Empty when the model has no such attributes or the defaults already fit, so HD/4K frames run untouched.
    """
    overrides = {}
    try:
        mode = getattr(model, "refine_mode")
        pixels = int(getattr(model, "refine_sample_pixels"))
        if mode == "sampling":
            grid = (H // 4) * (W // 4)
            if pixels // 16 > grid:
                overrides["refine_sample_pixels"] = 16 * grid
    except Exception:
        pass
    try:
        orig_scale = float(getattr(model, "backbone_scale"))
        short = min(H, W)
        if short <= 512:
            want_scale = 1.0
        elif short <= 1024:
            want_scale = 0.5
        else:
            want_scale = orig_scale
        if want_scale > orig_scale + 1e-6:
            overrides["backbone_scale"] = want_scale
    except Exception:
        pass
    return overrides


def _call_with_overrides(model, overrides: dict, *args):
    """Run ``model(*args)`` with ``overrides`` set as attributes, restoring the old values afterwards."""
    saved = {}
    try:
        for k, v in overrides.items():
            saved[k] = getattr(model, k)
            setattr(model, k, v)
        return model(*args)
    finally:
        for k, v in saved.items():
            try:
                setattr(model, k, v)
            except Exception:  # pragma: no cover - restoring a value we just read
                logger.warning("[bgmattingv2] could not restore %s", k)


def _any_known(known_b1hw: torch.Tensor) -> bool:
    """True when the coarsest level of _inpaint_push_pull's weight pyramid holds a known pixel."""
    w = known_b1hw
    while min(w.shape[-2:]) > 1:
        w = F.avg_pool2d(w, 2, ceil_mode=True)
    return float(w.max()) > 0


def _inpaint_push_pull(img_bchw: torch.Tensor, known_b1hw: torch.Tensor, clip_known=None) -> torch.Tensor:
    """Fill the unknown pixels from the known ones only (push-pull: 2x box pyramid of colour*weight and weight,
    then coarse-to-fine ``fine + (1 - weight) * upsampled coarse``). Known pixels (weight 1) keep their value.
    ``clip_known`` (L9.655, frames run one at a time): a callable telling whether any frame of the clip has a known
    pixel; the grey plate is for a clip without any, as when the whole batch was filled at once."""
    cs, ws = [img_bchw * known_b1hw], [known_b1hw]
    while min(cs[-1].shape[-2:]) > 1:
        cs.append(F.avg_pool2d(cs[-1], 2, ceil_mode=True))
        ws.append(F.avg_pool2d(ws[-1], 2, ceil_mode=True))
    fill = cs[-1] / ws[-1].clamp_min(1e-6)
    if float(ws[-1].max()) <= 0 and not (clip_known is not None and clip_known()):
        # nothing known anywhere: a flat mid-grey plate
        fill = torch.full_like(fill, 0.5)
    for c, w in zip(reversed(cs[:-1]), reversed(ws[:-1])):
        up = F.interpolate(fill, size=c.shape[-2:], mode="bilinear", align_corners=False)
        fill = c + (1.0 - w) * up             # c = w * (mean known colour): exact where fully known
    return fill.clamp(0, 1)


def _band_radius(a_b1hw: torch.Tensor) -> int:
    """Half-width of the edge band around a coarse mask: 1 % of the shorter side, at least 2 px."""
    return max(2, int(round(0.01 * min(int(a_b1hw.shape[-2]), int(a_b1hw.shape[-1])))))


def _mask_core(a_b1hw: torch.Tensor) -> torch.Tensor:
    """(B,1,H,W) 0/1: the coarse mask (> 0.5) eroded by the band radius - the part that is surely subject."""
    r = _band_radius(a_b1hw)
    hard = (a_b1hw > 0.5).to(a_b1hw.dtype)
    return 1.0 - max_pool2d_exact(1.0 - hard, 2 * r + 1, r)  # L9.647 separable, bit-identical


def _known_background(alpha_b1hw: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """(B,1,H,W) 1 outside the coarse mask grown by the band radius (max_pool2d_exact: L9.647, bit-identical)."""
    a = alpha_b1hw.clamp(0, 1)
    r = _band_radius(a)                               # cover a coarse mask that stops short of the real edge
    return (1.0 - max_pool2d_exact(a, 2 * r + 1, r)).to(dtype)


def _synth_bgr_plate(img_bchw: torch.Tensor, alpha_b1hw: torch.Tensor, clip_known=None) -> torch.Tensor:
    """Approximate clean plate: the subject (the coarse mask, grown a little) inpainted from background pixels.

    L9.625: this used to be ``blur(image) * a + image * (1 - a)``. The blur kept the SUBJECT's own colours, so
    inside the subject the plate matched the frame and BGMv2 (which mattes the frame-vs-plate difference) gave an
    all-zero alpha at every size. Now only pixels outside the mask feed the fill.
    """
    known = _known_background(alpha_b1hw, img_bchw.dtype)
    return _inpaint_push_pull(img_bchw, known, clip_known).to(img_bchw.dtype)


def _short_cause(exc: BaseException) -> str:
    """Last non-empty line of an error (TorchScript errors carry the model's source and two tracebacks)."""
    lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
    cause = lines[-1] if lines else type(exc).__name__
    return cause if len(cause) <= 200 else cause[:197] + "..."


def _resize_bchw(t: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Bilinear resize, as the MaskOps node's ``_plate_like`` does for a plate of another size."""
    return F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)


#: Smallest side the real weights matte reliably (measured L9.625 round 2, mobilenetv2 fp32, synthetic scenes:
#: min side 80..128 IoU >= 0.98 in every aspect; below 80 IoU drops to 0.0-0.77 and is often an all-zero alpha).
_MIN_RELIABLE_SIDE = 80
_warned_small = False


def _small_frame_warning(H: int, W: int) -> Optional[str]:
    global _warned_small
    if min(H, W) >= _MIN_RELIABLE_SIDE:
        return None
    msg = (f"{W}x{H} is below what BackgroundMattingV2 mattes reliably (shorter side under "
           f"{_MIN_RELIABLE_SIDE} px): the alpha may be empty. Upscale the frame and its plate, or pick another "
           f"matter.")
    if not _warned_small:
        _warned_small = True
        logger.warning("[bgmattingv2] %s", msg)
    return msg


@register
class BGMattingV2Matter(BaseMatter):
    KEY = "bgmattingv2"
    #: Widgets this matter reads; the node shows only these.
    PARAMS = (
        "matte_resolution",
    )
    #: Carries state between frames, so it does not flicker on video.
    TEMPORAL = False
    DISPLAY = "BackgroundMattingV2"
    MODELS_KEY = "bgmattingv2"
    NEEDS_TRIMAP = False         # plate is preferred but optional via synthesis
    STATUS = "ready" if _have_torch_hub() else "missing-deps"
    _DEFAULT_VARIANT = "resnet50"   # alt: "mobilenetv2"

    #: Never chosen by automatic matter selection (list_keys(installed_only=True)); pick it by name (L9.621).
    OPT_IN = True

    def _weight_path(self) -> Optional[str]:
        """The chosen file, else the first TorchScript file in models/bgmattingv2/ (resnet50 fp32 first)."""
        name = str(self.model_name or "")
        if name and name != "(auto)":
            for cand in (name, name.split("/", 1)[-1], os.path.basename(name)):
                p = resolve_backend_weight(self.MODELS_KEY, cand)
                if p:
                    return p
        files = [f for f in list_backend_files(self.MODELS_KEY) if "torchscript" in os.path.basename(f).lower()]
        files.sort(key=lambda f: (_RECOMMENDED_FILE not in f.lower(), "fp16" in f.lower(), f.lower()))
        for f in files:
            p = resolve_backend_weight(self.MODELS_KEY, f)
            if p:
                return p
        return None

    def load(self) -> None:
        if self._model is not None:
            return
        folder = backend_first_root(self.MODELS_KEY)
        ckpt = self._weight_path()
        if ckpt is None:
            raise RuntimeError(
                f"BackgroundMattingV2 has no model file. Download {_RECOMMENDED_FILE} (or another "
                f"torchscript_*.pth) from {_RELEASE_URL} and put it in {folder}, then run again. "
                f"This backend is never downloaded automatically.")
        logger.info("[%s] loading TorchScript %s", self.KEY, ckpt)
        try:
            model = torch.jit.load(ckpt, map_location="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"BackgroundMattingV2 could not read {os.path.basename(ckpt)} as a TorchScript model ({exc}). "
                f"Only the torchscript_*.pth files work here (the pytorch_*.pth files are bare weights that need "
                f"the upstream source code). Download {_RECOMMENDED_FILE} from {_RELEASE_URL} into {folder}.")
        self._weights_name = os.path.basename(ckpt)
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                 "fp32": torch.float32}.get(self.precision, torch.float16)
        try:
            model = model.to(self.device, dtype=dtype)
        except Exception:
            model = model.to(self.device)
            dtype = torch.float32
        model.eval()
        self._model = model
        self._dtype = dtype

    @torch.no_grad()
    def matte(self, image_bhwc, coarse_mask, *, trimap=None,
              edge_radius: int = 4, memory_size: int = 8,
              background=None, background_gain=None, background_coverage=None,
              background_frame_ok=None, background_grade=None):
        """``background`` (B,H,W,C) or (1,H,W,C) is the clean plate when available.

        L9.577 (D2, D1): with a plate, the input frame and the plate frame are moved to the device ONE frame at a time
        inside the loop (plate frame i = background[min(i, nb - 1)], so a 1-frame plate is never expanded to B
        frames). Values are unchanged for a user plate (same cast, same frame). Optional, the auto clean plate:
        ``background_gain`` [B,3] (plate * g_i, clamped to [0, 1]); ``background_grade`` a pointwise grade applied
        after the gain (float32 on the plate's own device, like the clip's grade, then moved and cast);
        ``background_coverage`` bool [1,H,W] and
        ``background_frame_ok`` bool [B]: where the plate was never seen, or on a frame the plate does not fit,
        the frame's own synthesis is used (torch.where only; no arithmetic blend). The no-plate synthesis path runs
        one frame at a time too (L9.655), with the values of the former whole-batch run."""
        try:
            self.load()
            raw_img = torch.as_tensor(image_bhwc) if not isinstance(image_bhwc, torch.Tensor) else image_bhwc
            if raw_img.ndim not in (3, 4):
                raise ValueError(
                    f"BackgroundMattingV2: image must be 3D (H,W,C) or 4D (B,H,W,C), got shape {tuple(raw_img.shape)}.")
            ch_img = int(raw_img.shape[-1])
            if ch_img not in (3, 4):
                raise ValueError(
                    f"BackgroundMattingV2: image has {ch_img} channel(s) (shape {tuple(raw_img.shape)}); "
                    f"expected 3 (RGB) or 4 (RGBA).")
            if not torch.isfinite(raw_img.float()).all():
                raise ValueError(
                    "BackgroundMattingV2: image contains NaN or Inf values. Clean or clamp the input before matting.")
            img = to_bhwc(raw_img)[..., :3]
            B, H, W, _ = img.shape
            coarse_all = None
            bg_all = None
            cov = None
            nb = 0
            plate_resize = False

            # ---- Background plate resolution ----
            extra_info = {}
            if background is not None:
                raw_bg = torch.as_tensor(background) if not isinstance(background, torch.Tensor) else background
                if raw_bg.ndim not in (3, 4):
                    raise ValueError(
                        f"BackgroundMattingV2: background plate must be 3D (H,W,C) or 4D (B,H,W,C), "
                        f"got shape {tuple(raw_bg.shape)}.")
                ch_bg = int(raw_bg.shape[-1])
                if ch_bg not in (3, 4):
                    raise ValueError(
                        f"BackgroundMattingV2: background plate has {ch_bg} channel(s) (shape {tuple(raw_bg.shape)}); "
                        f"expected 3 (RGB) or 4 (RGBA).")
                if not torch.isfinite(raw_bg.float()).all():
                    raise ValueError(
                        "BackgroundMattingV2: background plate contains NaN or Inf values. "
                        "Clean or clamp the plate before matting.")
                bg_all = to_bhwc(raw_bg)[..., :3]
                nb = int(bg_all.shape[0])
                # L9.577 round 5 (owner 2026-12-23): a plate of any other length stops with this error (the branch's
                # D1 "first frame + warn" for that case is dropped); a 1-frame plate stays one frame (D2)
                if nb not in (1, B):
                    raise ValueError(
                        f"BackgroundMattingV2: the background plate has {nb} frames but the image has "
                        f"{B}. Connect one plate (used for every frame) or one plate per frame.")
                if tuple(bg_all.shape[1:3]) != (H, W):
                    extra_info["plate_resized"] = f"{int(bg_all.shape[2])}x{int(bg_all.shape[1])} -> {W}x{H}"
                    logger.info("[bgmattingv2] plate resized %s", extra_info["plate_resized"])
                    plate_resize = True
                if background_coverage is not None:
                    cov = torch.as_tensor(background_coverage).to(self.device).bool().reshape(1, 1, H, W)
                plate_source = "user_plate"
            elif coarse_mask is not None:
                # Synthesise a plate: the masked subject inpainted from the background around it.
                raw_m = torch.as_tensor(coarse_mask) if not isinstance(coarse_mask, torch.Tensor) else coarse_mask
                if not torch.isfinite(raw_m.float()).all():
                    raise ValueError(
                        "BackgroundMattingV2: coarse_mask contains NaN or Inf values. "
                        "Clean or clamp the mask before matting.")
                # A MASK is (H,W), (B,H,W), (B,1,H,W) or (B,H,W,1); anything else is named here, not as a torch
                # broadcast error further down (L9.625 r3 verify).
                if raw_m.ndim == 4 and raw_m.shape[-1] == 1 and raw_m.shape[1] != 1:
                    raw_m = raw_m[..., 0]
                if raw_m.ndim not in (2, 3, 4) or (raw_m.ndim == 4 and raw_m.shape[1] != 1):
                    raise ValueError(
                        f"BackgroundMattingV2: coarse_mask must have one channel - (H,W), (B,H,W), (B,1,H,W) or "
                        f"(B,H,W,1) - got shape {tuple(raw_m.shape)}.")
                a = raw_m
                if a.ndim == 2:
                    a = a.unsqueeze(0)
                if a.ndim == 3:
                    a = a.unsqueeze(1)            # (B,1,H,W)
                if a.shape[0] not in (1, B):
                    raise ValueError(
                        f"BackgroundMattingV2: the coarse mask has {int(a.shape[0])} frames but the image has {B}. "
                        f"Connect one mask or one mask per frame.")
                coarse_all = a                    # L9.655: frames, masks and plates go to the device one at a time
                # BGMv2 mattes the frame-vs-plate difference; without a real static clean plate, the synthesised
                # plate keeps the eroded coarse mask core as subject and only refines the narrow edge band
                # (adding little over the eroded core). Connect a real background plate for full BGMv2 quality.
                extra_info["coarse_mask_core"] = (
                    "no real plate connected: eroded coarse mask core kept as subject, model only refines the narrow "
                    "edge band (adds little over the coarse mask; connect a real static background_plate for full quality)"
                )
                plate_source = "synthesised_from_mask"
            else:
                raise RuntimeError(
                    "BackgroundMattingV2 requires either a `background` plate "
                    "image OR a `coarse_mask`. Provide one of them."
                )
            warn = _small_frame_warning(H, W)
            if warn:
                extra_info["warning"] = warn

            def _plate_frame(i, src):
                """L9.577: plate frame i on the device, in the model dtype (gain, grade and per-pixel synthesis)."""
                b = bg_all[min(i, nb - 1)].unsqueeze(0)                       # [1,H,W,C], never expanded
                if background_gain is not None or background_grade is not None:
                    # L9.577 round 3 (D5): gain and grade on the plate's OWN device, where the node graded the clip
                    # (pre_grade runs on the image's device), then moved and cast. Grading on the model device gave
                    # a plate one float32 step off the graded clip on CUDA (MEASURED 1.19e-7, T33).
                    b = b[..., :3].float()
                    if background_gain is not None:
                        g = torch.as_tensor(background_gain)[i].to(b.device).float().view(1, 1, 1, -1)
                        b = (b * g).clamp(0, 1)
                    if background_grade is not None:
                        b = background_grade(b).float()
                    bg_i = b.permute(0, 3, 1, 2).to(self.device, dtype=self._dtype)
                else:
                    bg_i = b.permute(0, 3, 1, 2).to(self.device, dtype=self._dtype)
                if plate_resize:                 # main's resize (model dtype, on the device), one frame at a time
                    bg_i = _resize_bchw(bg_i, H, W)
                frame_ok = True if background_frame_ok is None else bool(background_frame_ok[i])
                if cov is not None or not frame_ok:
                    if coarse_mask is None:
                        return bg_i
                    nm = int(coarse_mask.shape[0]) if coarse_mask.ndim == 3 else 1
                    a_i = (coarse_mask[min(i, nm - 1)] if coarse_mask.ndim == 3 else coarse_mask)
                    a_i = a_i.to(self.device, dtype=self._dtype).reshape(1, 1, H, W)
                    synth_i = _synth_bgr_plate(src, a_i)
                    keep = cov if cov is not None else torch.ones(1, 1, H, W, dtype=torch.bool, device=bg_i.device)
                    if not frame_ok:
                        keep = torch.zeros_like(keep)
                    bg_i = torch.where(keep, bg_i, synth_i)
                return bg_i

            def _coarse_frame(i):
                """The coarse mask of frame i on the device, [1,1,H,W] in the model dtype (one mask serves every frame)."""
                m = coarse_all[min(i, int(coarse_all.shape[0]) - 1)].unsqueeze(0).to(self.device, dtype=self._dtype)
                return m if tuple(m.shape[-2:]) == (H, W) else _resize_bchw(m, H, W)

            known_memo = []

            def _clip_known():
                """Any background pixel known in any frame (asked only by a frame that has none itself)."""
                if not known_memo:
                    known_memo.append(any(_any_known(_known_background(_coarse_frame(j), self._dtype))
                                          for j in range(int(coarse_all.shape[0]))))
                return known_memo[0]

            outs = []
            with torch.no_grad():
                for i in interruptible_range(B, label="bgmv2"):
                    core_i = None
                    if bg_all is not None:      # L9.577 D2: one input frame + one plate frame on the device
                        src_i = img[i:i + 1].permute(0, 3, 1, 2).to(self.device, dtype=self._dtype)
                        bg_i = _plate_frame(i, src_i)
                    else:
                        src_i = img[i:i + 1].permute(0, 3, 1, 2).to(self.device, dtype=self._dtype)
                        m_i = _coarse_frame(i)
                        bg_i = _synth_bgr_plate(src_i, m_i, _clip_known)
                        core_i = _mask_core(m_i)[0, 0].float().cpu()
                    src = _pad_to_multiple(src_i)
                    bg = _pad_to_multiple(bg_i)
                    Hp, Wp = int(src.shape[-2]), int(src.shape[-1])
                    overrides = _refine_overrides(self._model, Hp, Wp)
                    if "backbone_scale" in overrides:
                        extra_info["backbone_scale"] = overrides["backbone_scale"]
                    try:
                        res = _call_with_overrides(self._model, overrides, src, bg)
                    except Exception as exc:
                        logger.debug("[bgmattingv2] model error", exc_info=True)
                        raise RuntimeError(
                            f"BackgroundMattingV2 failed on frame {i + 1} of {B} ({W}x{H}, run as {Wp}x{Hp}): "
                            f"{_short_cause(exc)}. Pick another matter, or check the image and plate.") from None
                    # Repo returns (pha, fgr, err, ref) at coarse, plus a
                    # refined pha. Pick whichever pha is present.
                    if isinstance(res, (list, tuple)):
                        # Find the (B,1,H,W) tensor that looks like alpha.
                        pha = None
                        for t in res:
                            if isinstance(t, torch.Tensor) and t.ndim == 4 and t.shape[1] == 1:
                                pha = t
                                break
                        if pha is None:
                            pha = res[0]
                    else:
                        pha = res
                    a_i = pha[0, 0, :H, :W].float().cpu()
                    if core_i is not None:
                        a_i = torch.maximum(a_i, core_i)
                    outs.append(a_i)
            alpha = torch.stack(outs, 0).clamp(0, 1)
            return {"alpha": alpha,
                    "info": {"backend": "bgmattingv2",
                             "plate_source": plate_source,
                             "weights": getattr(self, "_weights_name", None),
                             "frames": int(B), **extra_info}}
        finally:
            free_vram(unload_models=False)
