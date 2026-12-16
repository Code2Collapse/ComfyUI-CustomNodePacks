"""Foot-anchored mask scale + occluder subtract for Mask Refiner (L9.429 masking wave 3, owner 2026-12-04).

The Varanasi shot (docs/research/agy_neon_round6_masking_2026-12-03.md, idea D5): a character regenerated about 15 %
taller needs a regeneration region that covers BOTH the old silhouette and the bigger one, grows out from the planted
feet (so the feet do not slide), and leaves out the person standing in front:

    out = grow(M  union  scale(M, s, about the anchor), g)  minus  occluder

Per frame the anchor is the bottom centre of that frame's mask (the feet), the mask's centre, or a fixed point of the
frame. The scale is an exact affine resample of the mask about that point (bilinear, nothing outside the frame comes
in). "scaled only" drops the union (a shrink then really shrinks). The occluder is subtracted last, softly
(out x (1 - occluder)). Pose-coupled scaling (keypoints) is not here: owner decision 2026-12-04, CNP stays
pose-agnostic. Written for this pack (Apache-2.0).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
try:                                                      # L9.547 perf: exact separable / GPU max pool
    from .utils import max_pool2d_exact
except Exception:                                         # standalone import (tests): same values
    def max_pool2d_exact(x, kernel_size, padding=0):
        return F.max_pool2d(x, kernel_size, 1, padding)

ANCHOR_POINTS = ("bottom centre of the mask (feet)", "centre of the mask", "custom (anchor_x / anchor_y)")
ANCHOR_MODES = ("union (original + scaled)", "scaled only")
#: A mask pixel counts towards the anchor's bounding box from this share of the frame's peak on (a refined matte
#: can peak below 0.5; an absolute 0.5 would call such a frame empty).
ON = 0.5


def is_active(scale: float, grow_px: int, occluder: Optional[torch.Tensor]) -> bool:
    """False at the defaults (scale 1, no grow, no occluder): the refiner's outputs stay byte-identical."""
    return abs(float(scale) - 1.0) > 1e-9 or int(grow_px) > 0 or isinstance(occluder, torch.Tensor)


def anchor_of(m_hw: torch.Tensor, point: str, ax: float, ay: float) -> Optional[Tuple[float, float]]:
    """The anchor in pixels (x, y) for one frame's mask; None for an empty frame with a mask-based anchor."""
    H, W = int(m_hw.shape[0]), int(m_hw.shape[1])
    if point == ANCHOR_POINTS[2]:
        return float(ax) * (W - 1), float(ay) * (H - 1)
    peak = float(m_hw.max()) if m_hw.numel() else 0.0
    if peak <= 1e-6:
        return None
    ys, xs = torch.nonzero(m_hw >= ON * peak, as_tuple=True)
    if ys.numel() == 0:
        return None
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    if point == ANCHOR_POINTS[1]:
        return (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return (x0 + x1) / 2.0, y1


def scale_about(m_hw: torch.Tensor, scale: float, cx: float, cy: float) -> torch.Tensor:
    """The mask scaled by ``scale`` about pixel (cx, cy): out(x, y) = m(c + (p - c) / scale), bilinear, zeros
    outside the frame. The anchor pixel itself stays where it is."""
    H, W = int(m_hw.shape[0]), int(m_hw.shape[1])
    s = max(1e-6, float(scale))
    ys = torch.arange(H, dtype=torch.float32, device=m_hw.device)
    xs = torch.arange(W, dtype=torch.float32, device=m_hw.device)
    sy = cy + (ys - cy) / s
    sx = cx + (xs - cx) / s
    gy, gx = torch.meshgrid(sy, sx, indexing="ij")
    # align_corners=True: -1 / +1 are the centres of the first / last pixel
    grid = torch.stack([gx / max(1, W - 1) * 2 - 1, gy / max(1, H - 1) * 2 - 1], -1)[None]
    out = F.grid_sample(m_hw.float()[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return out[0, 0].clamp(0.0, 1.0)


def _grow(m_bhw: torch.Tensor, r: int) -> torch.Tensor:
    if r <= 0:
        return m_bhw
    return max_pool2d_exact(m_bhw.unsqueeze(1), 2 * r + 1, r).squeeze(1)


def _occluder_bhw(occ: torch.Tensor, B: int, H: int, W: int) -> torch.Tensor:
    o = occ.float()
    if o.ndim == 2:
        o = o[None]
    if o.ndim == 4:                                     # (B, H, W, 1) from an IMAGE-ish source
        o = o[..., 0]
    if tuple(o.shape[-2:]) != (H, W):
        o = F.interpolate(o[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    if o.shape[0] == B:
        return o.clamp(0, 1)
    if o.shape[0] == 1:
        return o.expand(B, H, W).clamp(0, 1)
    raise ValueError(f"occluder_mask has {o.shape[0]} frames but the mask has {B}. Give one occluder frame, or one "
                     "per frame.")


def apply(m_bhw: torch.Tensor, *, scale: float = 1.0, point: str = ANCHOR_POINTS[0], ax: float = 0.5,
          ay: float = 1.0, mode: str = ANCHOR_MODES[0], grow_px: int = 0,
          occluder: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """(the mask after scale / union / grow / occluder subtract, a report for info). ``m_bhw`` (B, H, W) 0..1."""
    if point not in ANCHOR_POINTS:
        raise ValueError(f"anchor_point {point!r} is not one of: {', '.join(ANCHOR_POINTS)}.")
    if mode not in ANCHOR_MODES:
        raise ValueError(f"anchor_mode {mode!r} is not one of: {', '.join(ANCHOR_MODES)}.")
    m = m_bhw.float()
    B, H, W = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])
    out = m.clone()
    anchors = []
    empty = 0
    if abs(float(scale) - 1.0) > 1e-9:
        for b in range(B):
            a = anchor_of(m[b], point, ax, ay)
            if a is None:
                empty += 1
                anchors.append(None)
                continue
            anchors.append([round(a[0], 1), round(a[1], 1)])
            sc = scale_about(m[b], float(scale), a[0], a[1]).to(m.device)
            out[b] = torch.maximum(m[b], sc) if mode == ANCHOR_MODES[0] else sc
    out = _grow(out, int(grow_px))
    occ_frac = 0.0
    if isinstance(occluder, torch.Tensor):
        o = _occluder_bhw(occluder.to(out.device), B, H, W)
        before = float(out.sum())
        out = out * (1.0 - o)
        occ_frac = (before - float(out.sum())) / before if before > 0 else 0.0
    rep: Dict[str, Any] = {"scale": float(scale), "anchor_point": point, "mode": mode, "grow_px": int(grow_px),
                           "occluder": isinstance(occluder, torch.Tensor),
                           "occluder_removed_fraction": round(occ_frac, 5)}
    if abs(float(scale) - 1.0) > 1e-9:
        rep["anchors_first_frames"] = anchors[:8]
        if empty:
            rep["empty_frames_unscaled"] = empty
    return out.clamp(0.0, 1.0).to(m_bhw.dtype), rep
