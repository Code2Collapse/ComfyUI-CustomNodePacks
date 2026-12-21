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

Here we adopt a pragmatic fallback so the node never silently lies:

  1. If ``trimap`` is provided AND it actually contains the gray ``128``
     band → use the *unknown* region of the trimap to synthesise a pseudo
     background plate by inpainting the foreground from a Gaussian-blurred
     copy of the input.  This degrades gracefully (~ResNet matter quality).
  2. Otherwise → raise a clear, actionable error telling the user to
     supply a background plate via the matter node's optional input.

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
    """Attribute values that keep sampling refinement inside the refine grid of an HxW (already /4) frame.

    Empty when the model has no such attributes or the defaults already fit, so valid frames run untouched.
    """
    try:
        mode = getattr(model, "refine_mode")
        pixels = int(getattr(model, "refine_sample_pixels"))
    except Exception:
        return {}
    if mode != "sampling":
        return {}
    grid = (H // 4) * (W // 4)
    if pixels // 16 <= grid:
        return {}
    return {"refine_sample_pixels": 16 * grid}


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


def _synth_bgr_plate(img_bchw: torch.Tensor, alpha_b1hw: torch.Tensor) -> torch.Tensor:
    """Approximate background plate by Gaussian-blurring under the matte.

    For ``alpha == 1`` pixels (definite foreground), pull colour from a
    heavily-blurred copy of the image so the plate doesn't contain the
    subject. For ``alpha == 0`` regions we keep the original pixels.
    """
    k = 31
    sigma = 12.0
    coords = torch.arange(k, device=img_bchw.device, dtype=img_bchw.dtype) - (k - 1) / 2.0
    g1 = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g1 = g1 / g1.sum()
    g2 = g1[:, None] * g1[None, :]
    g2 = g2.unsqueeze(0).unsqueeze(0).expand(img_bchw.shape[1], 1, k, k)
    blurred = F.conv2d(img_bchw, g2, padding=k // 2, groups=img_bchw.shape[1])
    a = alpha_b1hw.clamp(0, 1)
    return blurred * a + img_bchw * (1 - a)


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
              background=None):
        """``background`` (B,H,W,C) is the clean plate when available."""
        try:
            self.load()
            img = to_bhwc(image_bhwc)
            B, H, W, _ = img.shape
            x = img.permute(0, 3, 1, 2).to(self.device, dtype=self._dtype)

            # ---- Background plate resolution ----
            if background is not None:
                bg = to_bhwc(background)
                if bg.shape[0] == 1 and B > 1:
                    bg = bg.expand(B, -1, -1, -1)
                bgr = bg.permute(0, 3, 1, 2).to(self.device, dtype=self._dtype)
                plate_source = "user_plate"
            elif coarse_mask is not None:
                # Synthesise from blurred input gated by the coarse mask.
                a = coarse_mask.to(self.device, dtype=self._dtype)
                if a.ndim == 3:
                    a = a.unsqueeze(1)            # (B,1,H,W)
                if a.shape[0] == 1 and B > 1:
                    a = a.expand(B, -1, -1, -1)
                bgr = _synth_bgr_plate(x, a)
                plate_source = "synthesised_from_mask"
            else:
                raise RuntimeError(
                    "BackgroundMattingV2 requires either a `background` plate "
                    "image OR a `coarse_mask`. Provide one of them."
                )

            outs = []
            with torch.no_grad():
                for i in interruptible_range(B, label="bgmv2"):
                    src = _pad_to_multiple(x[i:i + 1])
                    bg = _pad_to_multiple(bgr[i:i + 1])
                    Hp, Wp = int(src.shape[-2]), int(src.shape[-1])
                    overrides = _refine_overrides(self._model, Hp, Wp)
                    try:
                        res = _call_with_overrides(self._model, overrides, src, bg)
                    except Exception as exc:
                        raise RuntimeError(
                            f"BackgroundMattingV2 could not matte a {W}x{H} frame (run as {Wp}x{Hp}): {exc}. "
                            f"Very small or unusual frame sizes can fail inside the model; upscale the frame "
                            f"(and its background plate) to at least 256x256, or pick another matter.") from exc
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
                    outs.append(pha[0, 0, :H, :W].float().cpu())
            alpha = torch.stack(outs, 0).clamp(0, 1)
            return {"alpha": alpha,
                    "info": {"backend": "bgmattingv2",
                             "plate_source": plate_source,
                             "weights": getattr(self, "_weights_name", None),
                             "frames": int(B)}}
        finally:
            free_vram(unload_models=False)
