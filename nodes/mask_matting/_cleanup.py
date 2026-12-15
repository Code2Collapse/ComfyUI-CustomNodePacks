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
from them: mask (0) and alpha (1) are each thresholded, cleaned, gated by the 1 px dilation of the cleaned binary
(removed specks -> 0) and set to 1 in filled holes. foreground (18) is gated the same way (removed specks -> 0).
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


def _dilate1(b_bhw: torch.Tensor) -> torch.Tensor:
    f = b_bhw.float()[:, None]
    return (torch.nn.functional.max_pool2d(f, 3, stride=1, padding=1)[:, 0] > 0)


def _clean_soft(t: torch.Tensor, thr: float, mb: int, kn: int, mh: int):
    """(cleaned soft mask, keep gate [B,H,W] bool) for a [B,H,W] soft mask."""
    binary = t.float() >= float(thr)
    cleaned = clean_binary(binary, mb, kn, mh).to(t.device)
    gate = _dilate1(cleaned)
    filled = cleaned & ~binary
    res = t * gate.to(t.dtype)
    res = torch.where(filled, torch.ones_like(res), res)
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
    if gate_a is not None and isinstance(fg, torch.Tensor) and fg.ndim == 4 and tuple(fg.shape[:3]) == tuple(gate_a.shape):
        out[18] = fg * gate_a[..., None].to(device=fg.device, dtype=fg.dtype)
    return tuple(out)
