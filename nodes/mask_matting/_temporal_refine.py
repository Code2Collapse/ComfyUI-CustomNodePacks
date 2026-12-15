"""L9.530 step a (2026-12-14): temporal-guided refine for MaskOpsMEC.

The temporal core mask (output 0, ``mask``: the SAM 3.1 / SAM 2.1 tracker's mask on a video, the segmenter's mask
otherwise) is turned into one trimap per frame - solid inside (eroded by ``trimap_band_px``), solid outside (dilated
by ``trimap_band_px``), unknown in the band between - and a matter refines ALL frames inside that band only:

* ``trimap_vitmatte``: ViTMatte (Apache-2.0) reads the trimap (it is a trimap matter);
* ``trimap_birefnet_hr``: BiRefNet HR-matting (MIT) gives a soft alpha per frame; the trimap clamps it, so it can
  change pixels only inside the band (it cannot add another object or punch a hole in the subject).

The identity comes from the tracker (no flicker of WHAT is matted); only the edge comes from the per-frame matter.
"off" (default) = this module never runs: every output exactly as before. Experimental: no A/B evidence yet.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, Optional, Sequence

import torch

from .utils import mask_to_trimap

try:  # L9.547: Stop-button check (no-op without ComfyUI)
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

REFINE_MODES = ("off", "trimap_vitmatte", "trimap_birefnet_hr")
MATTER_FOR_MODE = {"trimap_vitmatte": "vitmatte", "trimap_birefnet_hr": "birefnet_hr"}


def build_trimaps(core_bhw: torch.Tensor, band_px: int) -> torch.Tensor:
    """Per-frame trimap (0 bg / 0.5 unknown / 1 fg) from the temporal core mask, binarised at 0.5 first (a soft
    core mask would otherwise make its whole soft area unknown). Band = ``band_px`` inward and outward."""
    core = core_bhw.float()
    if core.ndim == 2:
        core = core.unsqueeze(0)
    band = max(1, int(band_px))
    return mask_to_trimap((core > 0.5).float(), dilate=band, erode=band)


def clamp_to_trimap(alpha_bhw: torch.Tensor, trimap_bhw: torch.Tensor) -> torch.Tensor:
    """Solid fg = 1, solid bg = 0; the matter's value only inside the unknown band."""
    a = alpha_bhw.float().clamp(0, 1)
    t = trimap_bhw.to(a.device, a.dtype)
    a = torch.where(t >= 0.99, torch.ones_like(a), a)
    a = torch.where(t <= 0.01, torch.zeros_like(a), a)
    return a


def refine_alpha(image_bhwc: torch.Tensor, core_bhw: torch.Tensor, mode: str, band_px: int,
                 matter: Any, matte_kwargs: Optional[Dict[str, Any]] = None):
    """Run ``matter`` on every frame with the band trimap; returns (alpha (B,H,W), trimap (B,H,W))."""
    if mode not in MATTER_FOR_MODE:
        raise ValueError(f"refine_mode {mode!r} is not one of {', '.join(REFINE_MODES)}.")
    tri = build_trimaps(core_bhw, band_px)
    B = int(tri.shape[0])
    img = image_bhwc[..., :3].float()
    if img.shape[0] != B:
        raise ValueError(f"refine_mode: the image has {img.shape[0]} frames but the core mask {B}.")
    coarse = (core_bhw.float() > 0.5).float()
    kw = dict(matte_kwargs or {})
    _ic_check()  # L9.547: Stop before the matter batch (the matter checks per frame itself)
    out = matter.matte(img, coarse, trimap=tri, **kw)
    alpha = out["alpha"].float().cpu()
    if alpha.ndim == 4:
        alpha = alpha[:, 0] if alpha.shape[1] == 1 else alpha[..., 0]
    if tuple(alpha.shape) != tuple(tri.shape):
        alpha = torch.nn.functional.interpolate(alpha.unsqueeze(1), size=tuple(tri.shape[-2:]),
                                                mode="bilinear", align_corners=False)[:, 0]
    return clamp_to_trimap(alpha, tri.cpu()), tri.cpu()


def apply_to_outputs(out: Sequence[Any], image_bhwc: torch.Tensor, mode: str, band_px: int,
                     matter_factory: Callable[[str], Any], *, premultiply: bool = True,
                     split_masks: bool = True, edge_band_radius: int = 4,
                     matte_kwargs: Optional[Dict[str, Any]] = None):
    """The run's 19 outputs with alpha (1), trimap (3), preview (2) when premultiplied, foreground (18) and the
    edge / inside / outside masks (10-12) re-made from the refined alpha; info (7) gets "temporal_refine".
    ``mode`` "off" returns ``out`` itself (same object, bit-identical)."""
    mode = str(mode or "off")
    if mode == "off":
        return out
    if mode not in REFINE_MODES:
        raise ValueError(f"refine_mode {mode!r} is not one of {', '.join(REFINE_MODES)}.")
    out = list(out)
    core = out[0]
    note: Dict[str, Any] = {"mode": mode, "matter": MATTER_FOR_MODE[mode], "band_px": int(band_px),
                            "experimental": True}
    if not isinstance(core, torch.Tensor) or core.ndim != 3 or not bool((core > 0.5).any()):
        note["skipped"] = "the core mask is empty - nothing to refine"
        return tuple(_with_note(out, note))
    matter = matter_factory(MATTER_FOR_MODE[mode])
    alpha, tri = refine_alpha(image_bhwc, core, mode, band_px, matter, matte_kwargs)
    note["frames"] = int(alpha.shape[0])
    out[1] = alpha
    out[3] = tri
    img = image_bhwc[..., :3].float().cpu()
    if len(out) > 8 and isinstance(out[8], torch.Tensor) and tuple(out[8].shape) == tuple(img.shape):
        img = out[8].float().cpu()                     # despilled image (= the image when despill is off)
    if tuple(img.shape[:3]) == tuple(alpha.shape):
        fg = (img * alpha.unsqueeze(-1)).clamp(0, 1)
        if premultiply and isinstance(out[2], torch.Tensor):
            out[2] = fg
        if len(out) > 18 and isinstance(out[18], torch.Tensor):
            out[18] = fg if premultiply else fg.clone()
    if split_masks and len(out) > 12:
        from . import _vfx
        e, i, o = _vfx.edge_inside_outside(alpha, edge_radius=int(edge_band_radius))
        out[10], out[11], out[12] = e.cpu(), i.cpu(), o.cpu()
    return tuple(_with_note(out, note))


def _with_note(out, note):
    if len(out) > 7 and isinstance(out[7], str):
        try:
            info = json.loads(out[7])
        except Exception:  # noqa: BLE001 - not JSON: leave it
            return out
        if isinstance(info, dict):
            info["temporal_refine"] = note
            out[7] = json.dumps(info, default=str)
    return out
