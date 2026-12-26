"""L9.655: the value range an RGB output may hold, from the plate it is made of.

Nodes that blend or grade a plate need a clamp against filter overshoot, but a fixed 0..1 clamp cuts the highlights of
an HDR plate and leaves a hard seam where the untouched plate continues. ``value_range`` gives the clamp's bounds:
exactly (0.0, 1.0) for an SDR plate (same results as the fixed clamp), the plate's own extremes for an HDR one.

License: Apache-2.0 (this file).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch

SDR_RANGE = (0.0, 1.0)


def value_range(image) -> Tuple[float, float]:
    """(lo, hi) of ``image`` (torch.Tensor or numpy array, channels last, any batch): lo = min(0, finite minimum),
    hi = max(1, finite maximum). NaN / inf are ignored and the alpha of an RGBA image is not read. A batch is read
    frame by frame, so no clip-sized temporary is made."""
    t = torch.from_numpy(image) if isinstance(image, np.ndarray) else image
    lo, hi = SDR_RANGE
    if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.numel() == 0:
        return lo, hi
    for fr in (t if t.ndim > 3 else (t,)):
        fr = fr[..., :3]
        a, b = (float(v) for v in torch.aminmax(fr))
        if not (math.isfinite(a) and math.isfinite(b)):
            ok = fr[torch.isfinite(fr)]
            if ok.numel() == 0:
                continue
            a, b = (float(v) for v in torch.aminmax(ok))
        lo, hi = min(lo, a), max(hi, b)
    return lo, hi


def union_range(base: Tuple[float, float], *images) -> Tuple[float, float]:
    """The bounds for a blend of ``images`` onto a plate whose clip-wide range is ``base``. An SDR plate stays exactly
    0..1 (a resampled or generated patch may overshoot it: that is what the clamp is for); on an HDR plate the bounds
    also hold what the images themselves reach."""
    lo, hi = float(base[0]), float(base[1])
    if (lo, hi) == SDR_RANGE:
        return SDR_RANGE
    for im in images:
        a, b = value_range(im)
        lo, hi = min(lo, a), max(hi, b)
    return lo, hi


def clamp_rgb(img: torch.Tensor, rng: Tuple[float, float]) -> torch.Tensor:
    """Clamp a channels-last image to ``rng`` (exactly 0..1 for an SDR plate). The alpha of an RGBA image stays 0..1."""
    lo, hi = float(rng[0]), float(rng[1])
    if (lo, hi) == SDR_RANGE or img.shape[-1] != 4:
        return img.clamp(lo, hi)
    return torch.cat([img[..., :3].clamp(lo, hi), img[..., 3:].clamp(0.0, 1.0)], dim=-1)
