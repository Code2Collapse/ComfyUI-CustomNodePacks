"""Identity-swap check for several tracked objects (L9.398 batch M, 2026-12-01).

Two actors that cross or overlap can trade identities in a tracker: from frame t, object A's mask covers the person
that was B and the other way round. Every later stage (per-object matte, per-object grade, sectional masks) then
works on the wrong person. This module finds those frames from the masks alone - no model - and can undo them.

A swap of A and B at frame t: A's mask at t overlaps B's mask at t-1 clearly more than A's own mask at t-1, and B's
mask at t overlaps A's at t-1 clearly more than its own. Overlap = intersection / the smaller mask's area, so a
shrinking or growing object still matches itself.

License: Apache-2.0.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

MARGIN = 0.2      # how much better the crossed match must be than the straight one
MIN_PIXELS = 16   # masks smaller than this (gone / off screen) are never matched


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = int(a.sum()), int(b.sum())
    if na < MIN_PIXELS or nb < MIN_PIXELS:
        return 0.0
    return float(np.logical_and(a, b).sum()) / float(min(na, nb))


def identity_swaps(coarse, threshold: float = 0.5) -> List[Dict]:
    """``coarse``: (objects, frames, H, W) masks (tensor or array, values 0..1). Returns one record per swap:
    {"frame": t, "objects": [i, j], "straight": [o_ii, o_jj], "crossed": [o_ij, o_ji]} (indices into objects).
    Each frame is compared with the frame before it as tracked, so a swap is reported once, where it happens."""
    m = coarse.detach().float().cpu().numpy() if hasattr(coarse, "detach") else np.asarray(coarse, np.float32)
    if m.ndim != 4 or m.shape[0] < 2 or m.shape[1] < 2:
        return []
    b = m > threshold
    O, T = b.shape[0], b.shape[1]
    out: List[Dict] = []
    for t in range(1, T):
        for i in range(O):
            for j in range(i + 1, O):
                ii, jj = _overlap(b[i, t], b[i, t - 1]), _overlap(b[j, t], b[j, t - 1])
                ij, ji = _overlap(b[i, t], b[j, t - 1]), _overlap(b[j, t], b[i, t - 1])
                if ij > ii + MARGIN and ji > jj + MARGIN:
                    out.append({"frame": t, "objects": [i, j], "straight": [round(ii, 3), round(jj, 3)],
                                "crossed": [round(ij, 3), round(ji, 3)]})
    return out


def undo_swaps(coarse, swaps: List[Dict]):
    """Swap the two objects' masks back from each reported frame to the end (a later swap toggles again). Returns
    a copy; the input is untouched."""
    out = coarse.clone() if hasattr(coarse, "clone") else np.array(coarse, copy=True)
    for s in sorted(swaps, key=lambda r: r["frame"]):
        i, j, t = s["objects"][0], s["objects"][1], s["frame"]
        tmp = out[i, t:].clone() if hasattr(out, "clone") else out[i, t:].copy()
        out[i, t:] = out[j, t:]
        out[j, t:] = tmp
    return out
