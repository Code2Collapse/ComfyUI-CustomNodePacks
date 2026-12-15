# SPDX-License-Identifier: Apache-2.0
"""L9.552 (owner 2026-12-15 "there has to be a measuring method"): per-frame segmentation quality WITHOUT ground truth.

Two numbers per frame, measured on the final alpha against the plate at a reduced size (long side <= 384, so a
154-frame 1920x1920 clip costs well under a second):

- ``edge_align``: mean image-gradient strength on the mask's outline divided by the frame's mean gradient. A matte
  whose edge sits on a real image edge scores well above 1; an edge drawn through flat texture (a blocky seed, a cut
  through skin) scores near 1 or below.
- ``colour_sep``: distance between the mean colour just inside the outline and just outside it, divided by the two
  rings' pooled spread. High = the subject differs from what surrounds it; low = the outline runs between similar
  colours (the hero's skin against another actor's skin), where colour cannot confirm the cut.

Both are diagnostics only: they go into the Track Health record (GET /c2c/maskops/track_health) and never change an
output. An empty frame or a full frame has no outline: both are 0.0 there.
"""
from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn.functional as F

MAX_SIDE = 384
RING = 2          # ring width in reduced pixels
_CHUNK = 32


def _resize(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.interpolate(x, size=(h, w), mode="area")


def frame_quality(alpha: Any, image: Any, thresh: float = 0.5) -> Dict[str, List[float]]:
    """{"edge_align": [...], "colour_sep": [...]} per frame; empty lists when shapes do not fit."""
    if not isinstance(alpha, torch.Tensor) or not isinstance(image, torch.Tensor) or image.ndim != 4:
        return {"edge_align": [], "colour_sep": []}
    a = alpha if alpha.ndim == 3 else alpha.reshape(-1, *alpha.shape[-2:])
    B = min(int(a.shape[0]), int(image.shape[0]))
    if B == 0:
        return {"edge_align": [], "colour_sep": []}
    H, W = int(image.shape[1]), int(image.shape[2])
    s = min(1.0, MAX_SIDE / max(H, W))
    h, w = max(8, int(round(H * s))), max(8, int(round(W * s)))
    sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 8.0
    sy = sx.transpose(2, 3)
    k = 2 * RING + 1
    edge_out: List[float] = []
    sep_out: List[float] = []
    for c0 in range(0, B, _CHUNK):
        c1 = min(B, c0 + _CHUNK)
        img = _resize(image[c0:c1, ..., :3].detach().float().cpu().movedim(-1, 1), h, w)          # [b,3,h,w]
        m = _resize(a[c0:c1].detach().float().cpu()[:, None], h, w) > thresh                      # [b,1,h,w]
        mf = m.float()
        dil = F.max_pool2d(mf, k, 1, RING) > 0.5
        ero = (1.0 - F.max_pool2d(1.0 - mf, k, 1, RING)) > 0.5
        outline = dil & ~ero
        luma = (0.2126 * img[:, 0:1] + 0.7152 * img[:, 1:2] + 0.0722 * img[:, 2:3])
        lp = F.pad(luma, (1, 1, 1, 1), mode="replicate")
        grad = torch.sqrt(F.conv2d(lp, sx) ** 2 + F.conv2d(lp, sy) ** 2)
        inner = m & ~ero
        outer = dil & ~m
        for i in range(c1 - c0):
            o = outline[i, 0]
            if not bool(o.any()) or not bool(inner[i].any()) or not bool(outer[i].any()):
                edge_out.append(0.0)
                sep_out.append(0.0)
                continue
            g = grad[i, 0]
            edge_out.append(round(float(g[o].mean() / (g.mean() + 1e-6)), 4))
            pi = img[i][:, inner[i, 0]]                                                          # [3, n_in]
            po = img[i][:, outer[i, 0]]
            d = float(torch.linalg.vector_norm(pi.mean(1) - po.mean(1)))
            spread = float(torch.sqrt(0.5 * (pi.var(1, unbiased=False).sum() + po.var(1, unbiased=False).sum())))
            sep_out.append(round(d / (spread + 1e-3), 4))
    return {"edge_align": edge_out, "colour_sep": sep_out}
