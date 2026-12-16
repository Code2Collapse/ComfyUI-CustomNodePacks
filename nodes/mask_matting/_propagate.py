"""L9.536 (Neon 18:20 section 2, phase 1): paint-once propagate + hairline / interface-edge band for MaskOpsMEC.

Paint-once propagate: a mask given on ONE frame k (external_mask[k] non-empty, every other frame empty, or a 1-frame
mask placed at frame_annotation) is carried to all N frames, forward k -> N-1 and backward k -> 0:

* "flow": weight-free DIS optical flow (propainter_flow_refine.compute_flow, backend "opencv_dis"; never loads RAFT,
  never downloads). Direction (memory flow-warp-direction): to bring frame s's mask onto frame t's grid we need the
  flow t -> s (compute_flow(frame_a=t, frame_b=s) gives a(x) ~ b(x + flow(x))), then sample mask_s at x + flow.
  The soft value is chained (no re-threshold per step), so thin strokes (hairlines) are not eroded by rounding.
* "sam": ComfyUI's own SAM 3 / 3.1 video tracker seeded with the mask (segmenters._core_sam3.track_clip, which is
  the CoreVideoTracker add_mask path). If it is not available (no core SAM 3, no weights, kill switch) the flow
  result is used and the info says so.
* "sam_plus_flow": SAM's track plus the flow-warped strokes that lie within a few pixels of it (thin structures SAM
  drops), i.e. max(sam, min(flow, dilate(sam))).

"off" never enters (bit-identical outputs). Image quality NOT VERIFIED (no GPU A/B).

Interface band: band = dilate(target) n dilate(protect) (soft: min of the two max-pooled masks), optional gaussian
feather; only computed when interface_band_px > 0 and pass 2 (Protect / Subtract) ran.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
try:                                                      # L9.547 perf: exact separable / GPU max pool
    from .utils import max_pool2d_exact
except Exception:                                         # standalone import (tests): same values
    def max_pool2d_exact(x, kernel_size, padding=0):
        return F.max_pool2d(x, kernel_size, 1, padding)

try:  # L9.547: Stop-button check (no-op without ComfyUI)
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

logger = logging.getLogger("MEC.MaskOps")

PROPAGATE_MODES = ("off", "sam", "flow", "sam_plus_flow")
NAMES = ("propagate_mode", "interface_band_px", "interface_feather_px")
FLOW_CHUNK = 8               # L9.547: flow pairs held at once by flow_propagate (bounded RAM)
_SAM_FLOW_REACH = 6          # px: flow strokes kept within this distance of SAM's mask (sam_plus_flow)


def appended_inputs() -> Dict[str, Any]:
    return {
        "propagate_mode": (list(PROPAGATE_MODES), {
            "default": "off",
            "tooltip": "Paint-once propagate (experimental): when external_mask has content on ONE frame only (or is "
                       "a 1-frame mask, placed at frame_annotation), carry it to every frame, forward and backward. "
                       "flow = DIS optical-flow warp (no model, keeps thin strokes); sam = core SAM 3 video tracker "
                       "seeded with the mask (falls back to flow if not available); sam_plus_flow = SAM plus the "
                       "flow strokes next to it (hairlines). off = as before.",
        }),
        "interface_band_px": ("INT", {
            "default": 0, "min": 0, "max": 128, "step": 1,
            "tooltip": "Hairline / interface-edge band: when > 0 and the Protect pass is active, the interface_band "
                       "output = dilate(target) n dilate(protect) by this many pixels (e.g. target hair, protect "
                       "face = the hairline). 0 = empty interface_band.",
        }),
        "interface_feather_px": ("FLOAT", {
            "default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5,
            "tooltip": "Gaussian feather (sigma, px) on the interface_band output. 0 = hard-edged band.",
        }),
    }


# ----------------------------------------------------------------------------------------------- paint-once seed
def find_seed(mask: Optional[torch.Tensor], frames: int, frame_annotation: int) -> Tuple[Optional[int], str]:
    """(k, why): the one painted frame, or (None, reason) when the mask is not a paint-once mask."""
    if not isinstance(mask, torch.Tensor):
        return None, "no external_mask"
    m = mask if mask.ndim == 3 else mask.reshape(-1, *mask.shape[-2:])
    if frames <= 1:
        return None, "single-frame clip: nothing to propagate"
    if int(m.shape[0]) == 1:
        if float(m[0].abs().sum()) <= 0:
            return None, "external_mask is empty"
        return max(0, min(frames - 1, int(frame_annotation or 0))), "1-frame mask placed at frame_annotation"
    if int(m.shape[0]) != frames:
        return None, f"external_mask has {int(m.shape[0])} frames, the clip {frames}"
    filled = [i for i in range(frames) if float(m[i].abs().sum()) > 0]
    if len(filled) != 1:
        return None, f"external_mask has content on {len(filled)} frames (paint-once needs exactly 1)"
    return filled[0], "the only non-empty frame"


def _fit(seed_hw: torch.Tensor, H: int, W: int) -> torch.Tensor:
    s = seed_hw.detach().float().cpu()
    if tuple(s.shape) != (H, W):
        s = F.interpolate(s[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return s.clamp(0, 1)


def flow_propagate(image: torch.Tensor, seed_hw: torch.Tensor, k: int) -> torch.Tensor:
    """[B, H, W] soft mask: seed at k, chained DIS-flow warps forward and backward."""
    from .. import propainter_flow_refine as _pfr

    img = image[..., :3].detach().float().cpu()
    B, H, W = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
    out = torch.zeros(B, H, W)
    out[k] = _fit(seed_hw, H, W)

    def chain(targets, sources):
        # L9.547: a rolling window of FLOW_CHUNK pairs (was: every pair's flow for the whole clip at once). DIS runs
        # per pair anyway, so the result is bit-identical; peak RAM is one window instead of the clip.
        for c0 in range(0, len(targets), FLOW_CHUNK):
            tc, sc = targets[c0:c0 + FLOW_CHUNK], sources[c0:c0 + FLOW_CHUNK]
            # flow target -> source: target(x) ~ source(x + flow(x)); sampling source's mask at x + flow puts it on
            # the target grid (flow-warp-direction: never the source -> target flow here)
            flow = _pfr.compute_flow(img[tc], img[sc], backend="opencv_dis")[0]
            flow = flow.detach().float().cpu().permute(0, 3, 1, 2)      # (n, 2, H, W), n <= FLOW_CHUNK
            for j, (t, s) in enumerate(zip(tc, sc)):
                _pfr._ic_check()  # L9.547: Stop within one frame
                grid = _pfr._grid_from_flow(flow[j:j + 1])
                out[t] = F.grid_sample(out[s][None, None], grid.to(out.dtype), mode="bilinear",
                                       padding_mode="zeros", align_corners=True)[0, 0].clamp(0, 1)
            del flow

    chain(list(range(k + 1, B)), list(range(k, B - 1)))
    chain(list(range(k - 1, -1, -1)), list(range(k, 0, -1)))
    return out


def _core_tracker(segmenter: str, model: str, precision: str, attention: str, offload: str, auto_download: bool):
    """The core SAM 3 handle (CoreSAM3) or raise: never downloads unless auto_download is on (the node's switch)."""
    from ._onyx_pipeline import ensure_sam31_video_model
    from .segmenters import _core_sam3
    try:
        import comfy.model_management as mm
        device = str(mm.get_torch_device())
    except Exception:  # noqa: BLE001
        device = "cuda" if torch.cuda.is_available() else "cpu"
    name = model if "sam3" in str(segmenter).lower().replace(" ", "").replace(".", "") else "(auto)"
    _seg, tracker = ensure_sam31_video_model(model_name=name or "(auto)", device=device, precision=precision,
                                             attention=attention, offload=offload, auto_download=bool(auto_download))
    if not isinstance(tracker, _core_sam3.CoreVideoTracker):
        raise RuntimeError("the SAM 3.1 tracker in use is not core SAM 3 (mask-prompt path not wired for it)")
    return tracker.core


def _dilate(m: torch.Tensor, px: int) -> torch.Tensor:
    if px <= 0:
        return m
    return max_pool2d_exact(m[:, None], 2 * px + 1, px)[:, 0]


def propagate(image: torch.Tensor, external_mask: torch.Tensor, mode: str, frame_annotation: int,
              sam_args: Dict[str, Any], tracker_fn=None) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
    """(mask [B,H,W] or None when not applicable, info). ``tracker_fn(frames, seed, k)`` overrides the SAM call
    (tests)."""
    from . import _anchors
    B, H, W = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
    info: Dict[str, Any] = {"mode": mode}
    k, why = find_seed(external_mask, B, frame_annotation)
    info["seed"] = why
    if k is None:
        info["applied"] = False
        return None, info
    m = external_mask if external_mask.ndim == 3 else external_mask.reshape(-1, *external_mask.shape[-2:])
    seed = _fit(m[0] if int(m.shape[0]) == 1 else m[k], H, W)
    info.update(applied=True, seed_frame=int(k), frames=B)
    sam = flow = None
    if mode in ("sam", "sam_plus_flow"):
        try:
            if tracker_fn is None:
                from .segmenters._core_sam3 import track_clip
                core = _core_tracker(**sam_args)
                tracker_fn = lambda fr, sd, kk: track_clip(core, fr, sd, kk)  # noqa: E731
            sam = tracker_fn(image[..., :3].detach().float().cpu(), seed, int(k)).float().cpu().clamp(0, 1)
            info["tracker"] = "core SAM 3 (mask prompt)"
        except Exception as exc:  # noqa: BLE001 - a missing tracker falls back to flow, said in info
            logger.warning("[MaskOps] propagate: SAM tracker unavailable (%s), using optical flow", exc)
            info["tracker"] = "optical flow (SAM unavailable)"
            info["fallback"] = str(exc)[:300]
    if mode in ("flow", "sam_plus_flow") or sam is None:
        flow = flow_propagate(image, seed, int(k))
        info.setdefault("tracker", "optical flow (DIS)")
    if sam is not None and flow is not None:
        res = torch.maximum(sam, torch.minimum(flow, _dilate(sam, _SAM_FLOW_REACH)))
        info["tracker"] = "core SAM 3 + DIS flow (thin strokes)"
    else:
        res = sam if sam is not None else flow
    res[k] = torch.maximum(res[k], seed)
    info["track_health"] = _anchors.track_health(res)
    return res, info


# ------------------------------------------------------------------------------------------------ interface band
def interface_band(target: Optional[torch.Tensor], protect: Optional[torch.Tensor], band_px: int,
                   feather: float) -> Optional[torch.Tensor]:
    """dilate(target) n dilate(protect) [B,H,W], feathered; None when inputs are missing."""
    if not isinstance(target, torch.Tensor) or not isinstance(protect, torch.Tensor):
        return None
    t = target.detach().float().cpu().clamp(0, 1)
    p = protect.detach().float().cpu().clamp(0, 1)
    if t.ndim == 2:
        t = t[None]
    if p.ndim == 2:
        p = p[None]
    if tuple(p.shape[-2:]) != tuple(t.shape[-2:]):
        p = F.interpolate(p[:, None], size=t.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    if p.shape[0] != t.shape[0]:
        if p.shape[0] == 1:
            p = p[:1].expand(t.shape[0], -1, -1)
        elif p.shape[0] > t.shape[0]:
            p = p[: t.shape[0]]
        else:                                 # L9.547: a shorter protect holds its last frame
            p = torch.cat([p, p[-1:].expand(t.shape[0] - p.shape[0], -1, -1)], 0)
    band = torch.minimum(_dilate(t, int(band_px)), _dilate(p, int(band_px)))
    if float(feather) > 0:
        sigma = float(feather)
        r = max(1, int(sigma * 3 + 0.5))
        x = torch.arange(-r, r + 1, dtype=torch.float32)
        g = torch.exp(-(x ** 2) / (2 * sigma * sigma))
        g = g / g.sum()
        b = band[:, None]
        b = F.conv2d(F.pad(b, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
        b = F.conv2d(F.pad(b, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1))
        band = b[:, 0].clamp(0, 1)
    return band.contiguous()
