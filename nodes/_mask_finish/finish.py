"""L9.632 Universal Mask Finish - the math (docs/evidence/neon_spec_mask_finish_2026-12-22.md, 17:34 IST section 3).

Every step runs in float32 on the tensor's own device and is out-of-place: the caller's tensor is never written to
(the H3 input finish relies on that, an upstream node's cached output stays untouched).

Order: float32 + clamp [0,1] -> expand (dilate, ``max_pool2d``) / erode (``-max_pool2d(-x)``), square structuring
element of side ``2r+1`` -> mode -> invert -> clamp [0,1] -> cast back to the original float dtype.

* ``hard_binary``: ``x >= threshold`` -> exactly 0.0 / 1.0.
* ``soft``: if ``threshold != 0.5`` a monotone piecewise-linear remap moves ``threshold`` to 0.5 (0 and 1 stay
  fixed, the "gentle threshold centering" of the spec); then, if ``feather_px > 0``, a separable Gaussian blur with
  ``sigma = max(0.5, feather_px / 2)``.
* ``core_hard_edge_soft``: ``x >= threshold`` first, then the same Gaussian blur (``feather_px > 0``).
* ``pass_through`` ("Original" in the UI): the tensor is returned untouched; leftover expand / invert / feather values
  are ignored (L9.657), as the front end does.

The Gaussian has radius ``ceil(3 sigma)``, uses replicate padding (a mask touching the frame edge stays solid
there) and snaps results within 1e-6 of 0 / 1 to exactly 0 / 1 (float summation error, so a solid core is 1.0). Shapes ``[H,W]`` and ``[B,H,W]`` are kept; any other rank, a non-float dtype or an empty tensor is returned
unchanged (``None`` from ``supported``).
"""
from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn.functional as F

MODES = ("pass_through", "hard_binary", "soft", "core_hard_edge_soft")
APPLY_TO = ("output", "input", "both")
EXPAND_MAX = 64
FEATHER_MAX = 64.0
SNAP = 1e-6


def supported(t: Any) -> bool:
    """A MASK tensor this module finishes: torch float tensor of rank 2 or 3 with at least one element."""
    return (isinstance(t, torch.Tensor) and t.dim() in (2, 3) and t.is_floating_point() and t.numel() > 0)


def _gauss_kernel(sigma: float, device) -> torch.Tensor:
    r = max(1, int(math.ceil(3.0 * sigma)))
    xs = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-(xs * xs) / (2.0 * sigma * sigma))
    return k / k.sum()


def gaussian_blur(x4: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian on ``[N,1,H,W]`` float32 (replicate padding)."""
    k = _gauss_kernel(sigma, x4.device)
    r = (k.numel() - 1) // 2
    y = F.conv2d(F.pad(x4, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    # float summation leaves a solid region at 1 - 6e-8: snap within SNAP of 0 / 1 so a solid core stays exactly 1.0
    y = torch.where(y > 1.0 - SNAP, torch.ones_like(y), y)
    return torch.where(y < SNAP, torch.zeros_like(y), y)


def morph(x4: torch.Tensor, r: int) -> torch.Tensor:
    """Dilate (r > 0) / erode (r < 0) by |r| px with a square structuring element. L9.657: a row pass then a column
    pass; a square window's max is the max of its rows' maxima, so the values are bit-identical to the k x k pool."""
    if r == 0:
        return x4
    a = abs(int(r))
    k = 2 * a + 1
    y = x4 if r > 0 else -x4
    y = F.max_pool2d(y, kernel_size=(1, k), stride=1, padding=(0, a))
    y = F.max_pool2d(y, kernel_size=(k, 1), stride=1, padding=(a, 0))
    return y if r > 0 else -y


def center_threshold(x: torch.Tensor, t: float) -> torch.Tensor:
    """Monotone remap with 0 -> 0, t -> 0.5, 1 -> 1 (identity for t == 0.5)."""
    t = min(max(float(t), 1e-6), 1.0 - 1e-6)
    lo = x * (0.5 / t)
    hi = 0.5 + (x - t) * (0.5 / (1.0 - t))
    return torch.where(x <= t, lo, hi)


def apply(t: torch.Tensor, cfg: Dict[str, Any]) -> torch.Tensor:
    """Finished copy of MASK tensor ``t`` under the normalised ``cfg`` (see ``hooks.normalise``)."""
    if not supported(t) or cfg.get("mode", "pass_through") == "pass_through":
        return t
    dtype = t.dtype
    squeeze = t.dim() == 2
    x = t.to(torch.float32)
    x = x.unsqueeze(0) if squeeze else x
    x = x.unsqueeze(1).clamp(0.0, 1.0)                 # [B,1,H,W], new tensor (clamp is out-of-place)
    x = morph(x, int(cfg.get("expand_px", 0)))
    mode = cfg.get("mode", "pass_through")
    thr = float(cfg.get("threshold", 0.5))
    feather = float(cfg.get("feather_px", 0.0))
    if mode == "hard_binary":
        x = (x >= thr).to(torch.float32)
    elif mode == "soft":
        if thr != 0.5:
            x = center_threshold(x, thr)
        if feather > 0:
            x = gaussian_blur(x, max(0.5, feather / 2.0))
    elif mode == "core_hard_edge_soft":
        x = (x >= thr).to(torch.float32)
        if feather > 0:
            x = gaussian_blur(x, max(0.5, feather / 2.0))
    if cfg.get("invert"):
        x = 1.0 - x
    x = x.clamp(0.0, 1.0).squeeze(1)
    if squeeze:
        x = x.squeeze(0)
    return x.to(dtype)
