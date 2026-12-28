# SPDX-License-Identifier: Apache-2.0
"""L9.552 (owner 2026-12-15 "there has to be a measuring method"): per-frame segmentation quality WITHOUT ground truth.

The run's own ``score_quality`` (_vfx.py; info.quality.frames) already gives each frame an edge alignment and a
WHOLE-FRAME colour coherence; the Track Health record reuses those. What nothing else measures is the colour change
ACROSS the outline, locally:

- ``colour_sep``: distance between the mean colour in a thin ring just inside the outline and a ring just outside it,
  divided by the two rings' pooled spread. High = the subject differs from what touches it; low = the outline runs
  between similar colours (the hero's skin against another actor's skin), where colour cannot confirm the cut.

Measured at a reduced size (long side <= 384: a 154-frame 1920x1920 clip costs well under a second). Diagnostic only:
it goes into the Track Health record (GET /c2c/maskops/track_health) and never changes an output. An empty or full
frame has no outline: 0.0 there.
"""
from __future__ import annotations

from typing import Any, List

import torch
import torch.nn.functional as F
try:
    from .._interrupt_check import check as _ic_check  # L9.525 Stop button
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None
try:                                                      # L9.547 perf: exact separable / GPU max pool
    from .utils import max_pool2d_exact
except Exception:                                         # standalone import (tests): same values
    def max_pool2d_exact(x, kernel_size, padding=0):
        return F.max_pool2d(x, kernel_size, 1, padding)

MAX_SIDE = 384
RING = 2          # ring width in reduced pixels
_CHUNK = 32


def colour_separation(alpha: Any, image: Any, thresh: float = 0.5) -> List[float]:
    """Per-frame local colour separation across the outline; [] when the inputs do not fit."""
    if not isinstance(alpha, torch.Tensor) or not isinstance(image, torch.Tensor) or image.ndim != 4:
        return []
    a = alpha if alpha.ndim == 3 else alpha.reshape(-1, *alpha.shape[-2:])
    B = min(int(a.shape[0]), int(image.shape[0]))
    if B == 0:
        return []
    H, W = int(image.shape[1]), int(image.shape[2])
    s = min(1.0, MAX_SIDE / max(H, W))
    h, w = max(8, int(round(H * s))), max(8, int(round(W * s)))
    k = 2 * RING + 1
    out: List[float] = []
    for c0 in range(0, B, _CHUNK):
        _ic_check()
        c1 = min(B, c0 + _CHUNK)
        img = F.interpolate(image[c0:c1, ..., :3].detach().float().cpu().movedim(-1, 1), size=(h, w), mode="area")
        m = F.interpolate(a[c0:c1].detach().float().cpu()[:, None], size=(h, w), mode="area") > thresh
        mf = m.float()
        dil = max_pool2d_exact(mf, k, RING) > 0.5
        ero = (1.0 - max_pool2d_exact(1.0 - mf, k, RING)) > 0.5
        inner = m & ~ero
        outer = dil & ~m
        for i in range(c1 - c0):
            if not bool(inner[i].any()) or not bool(outer[i].any()):
                out.append(0.0)
                continue
            pi = img[i][:, inner[i, 0]]                                                          # [3, n_in]
            po = img[i][:, outer[i, 0]]
            d = float(torch.linalg.vector_norm(pi.mean(1) - po.mean(1)))
            spread = float(torch.sqrt(0.5 * (pi.var(1, unbiased=False).sum() + po.var(1, unbiased=False).sum())))
            out.append(round(d / (spread + 1e-3), 4))
    return out
