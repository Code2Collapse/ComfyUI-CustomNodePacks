"""L9.547 S2: anti-speck stack for MaskOps (connected components, OpenCV).

``clean_binary(m_bhw, min_blob_px, keep_largest_n, max_hole_px)`` works on a [B,H,W] bool/0-1 mask, one frame at a
time (8-connectivity):
  * ``min_blob_px`` > 0: foreground components smaller than this many pixels are removed;
  * ``keep_largest_n`` > 0: only the N largest foreground components are kept;
  * ``max_hole_px`` > 0: holes (background components that do not touch the frame border) of at most this many
    pixels are filled; larger cut-outs are kept.
All three 0 = off: the input object is returned unchanged (no copy).

Connectivity note: islands AND holes use 8-connectivity. So a background region that touches the border only
through a diagonal gap of the mask is one component with the outside and is NOT filled; and a hole whose
background pixels connect diagonally to another hole is counted as one (larger) hole against ``max_hole_px``.

``apply_to_outputs(out, ...)`` applies it to MaskOpsMEC's raw outputs before the binary_mask / comp_mask are made
from them: mask (0) and alpha (1) are each thresholded and cleaned per frame; only the removed components and their
connected soft fringe go to 0 and filled holes to 1 - kept components keep their soft edge exactly (L9.547 XCA #2).
foreground (18) is zeroed where the alpha was. MaskOpsMEC then rebuilds the other alpha-derived outputs.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

try:
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

NAMES = ("min_blob_px", "keep_largest_n", "max_hole_px")


def appended_inputs():
    return {
        "min_blob_px": ("INT", {
            "default": 0, "min": 0, "max": 100000, "step": 1,
            "tooltip": "Anti-speck: remove mask islands smaller than this many pixels (per frame, 8-connected). "
                       "0 = off (as before).",
        }),
        "keep_largest_n": ("INT", {
            "default": 0, "min": 0, "max": 16, "step": 1,
            "tooltip": "Anti-speck: keep only the N largest mask islands per frame. 0 = off (as before).",
        }),
        "max_hole_px": ("INT", {
            "default": 0, "min": 0, "max": 100000, "step": 1,
            "tooltip": "Anti-speck: fill holes inside the mask of at most this many pixels (holes touching the frame "
                       "border and larger cut-outs are kept). 0 = off (as before).",
        }),
    }


def is_off(min_blob_px=0, keep_largest_n=0, max_hole_px=0) -> bool:
    return int(min_blob_px or 0) <= 0 and int(keep_largest_n or 0) <= 0 and int(max_hole_px or 0) <= 0


def _clean_frame(fr: np.ndarray, min_blob: int, keep_n: int, max_hole: int) -> np.ndarray:
    import cv2
    m = fr.astype(np.uint8)
    if min_blob > 0 or keep_n > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = np.ones(n - 1, bool)
            if min_blob > 0:
                keep &= areas >= min_blob
            if keep_n > 0:
                order = np.argsort(-areas, kind="stable")
                top = np.zeros(n - 1, bool)
                top[order[:keep_n]] = True
                keep &= top
            lut = np.concatenate([[0], keep.astype(np.uint8)])
            m = lut[lab]
    if max_hole > 0:
        inv = (m == 0).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        if n > 1:
            H, W = m.shape
            x, y = stats[1:, cv2.CC_STAT_LEFT], stats[1:, cv2.CC_STAT_TOP]
            w, h = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]
            border = (x == 0) | (y == 0) | (x + w >= W) | (y + h >= H)
            fill = (~border) & (stats[1:, cv2.CC_STAT_AREA] <= max_hole)
            if fill.any():
                lut = np.concatenate([[0], fill.astype(np.uint8)])
                m = np.maximum(m, lut[lab])
    return m.astype(bool)


def clean_binary(m_bhw: Any, min_blob_px=0, keep_largest_n=0, max_hole_px=0):
    """Cleaned bool mask, same shape ([B,H,W] or [H,W]); all 0 = ``m_bhw`` itself."""
    mb, kn, mh = int(min_blob_px or 0), int(keep_largest_n or 0), int(max_hole_px or 0)
    if is_off(mb, kn, mh):
        return m_bhw
    t = m_bhw if isinstance(m_bhw, torch.Tensor) else torch.as_tensor(np.asarray(m_bhw))
    arr = t.detach().cpu().numpy().astype(bool)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None]
    res = np.empty_like(arr)
    for i in range(arr.shape[0]):
        _ic_check()                      # L9.547: Stop at the next frame boundary
        res[i] = _clean_frame(arr[i], mb, kn, mh)
    res = res[0] if squeeze else res
    return torch.from_numpy(res).to(t.device)


def _soft_zero_frame(a: np.ndarray, binary: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
    """L9.547 XCA #2: the pixels of one soft frame ``a`` [H,W] to set to 0 - only the removed components, grown over
    their connected soft region (a > 0). A soft region that does not touch a kept component (or its 1 px ring, built
    in uint8 with cv2.dilate) is cleared whole; one that does is split by distance: a pixel goes with the nearer of
    the removed and the kept pixels. Kept components and their own fringe are never zeroed."""
    import cv2
    removed = binary & ~cleaned
    if not removed.any():
        return removed
    k3 = np.ones((3, 3), np.uint8)
    kept_ring = cv2.dilate(cleaned.astype(np.uint8), k3).astype(bool)
    soft = ((a > 0) | removed) & ~cleaned
    _, lab = cv2.connectedComponents(soft.astype(np.uint8), connectivity=8)
    hit = np.unique(lab[removed])
    hit = hit[hit > 0]
    shared = np.intersect1d(hit, np.unique(lab[kept_ring & soft]))
    zero = np.isin(lab, np.setdiff1d(hit, shared)) | removed
    if shared.size:
        d_rem = cv2.distanceTransform((~removed).astype(np.uint8), cv2.DIST_L2, 3)
        d_kep = cv2.distanceTransform((~cleaned).astype(np.uint8), cv2.DIST_L2, 3)
        zero |= np.isin(lab, shared) & (d_rem < d_kep) & ~kept_ring
    return zero


def _clean_soft(t: torch.Tensor, thr: float, mb: int, kn: int, mh: int):
    """(cleaned soft mask, keep gate [B,H,W] bool) for a [B,H,W] soft mask. Per frame (L9.547 XCA #6: no whole-clip
    float copies): the removed components and their soft fringe become 0 (``_soft_zero_frame``), filled holes 1;
    every other pixel keeps its value. The gate is False exactly where pixels were zeroed."""
    res = t.clone()
    gate = torch.ones(tuple(t.shape), dtype=torch.bool, device=t.device)
    for i in range(int(t.shape[0])):
        _ic_check()                      # Stop at the next frame boundary
        a = t[i].detach().float().cpu().numpy()
        binary = a >= float(thr)
        cleaned = _clean_frame(binary, mb, kn, mh)
        zero = _soft_zero_frame(a, binary, cleaned)
        filled = cleaned & ~binary
        if zero.any():
            z = torch.from_numpy(zero).to(t.device)
            res[i] = res[i].masked_fill(z, 0)
            gate[i] = ~z
        if filled.any():
            res[i] = res[i].masked_fill(torch.from_numpy(filled).to(t.device), 1)
    return res, gate


def apply_to_outputs(out: Sequence[Any], min_blob_px=0, keep_largest_n=0, max_hole_px=0, threshold: float = 0.5):
    """Clean mask (0) and alpha (1) of MaskOpsMEC's raw outputs; gate foreground (18). Off = ``out`` itself."""
    mb, kn, mh = int(min_blob_px or 0), int(keep_largest_n or 0), int(max_hole_px or 0)
    if is_off(mb, kn, mh):
        return out
    out = list(out)
    gate_a = None
    for i in (0, 1):
        t = out[i] if i < len(out) else None
        if isinstance(t, torch.Tensor) and t.ndim == 3:
            res, gate = _clean_soft(t, threshold, mb, kn, mh)
            out[i] = res
            if i == 1:
                gate_a = gate
    fg = out[18] if len(out) > 18 else None
    from ._engines import is_placeholder as _is_ph                      # L9.646: unwired foreground stays 0 B
    if gate_a is not None and isinstance(fg, torch.Tensor) and not _is_ph(fg) and fg.ndim == 4 and tuple(fg.shape[:3]) == tuple(gate_a.shape):
        out[18] = fg * gate_a[..., None].to(device=fg.device, dtype=fg.dtype)
    return tuple(out)
