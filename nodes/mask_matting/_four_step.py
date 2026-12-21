"""MaskOpsMEC 4-step VFX pipeline, backend half (Neon spec 2026-12-14 15:52 IST, owner request).

Pass 2 "Protect / Subtract": a second mask (wired ``exclude_mask`` or a second run of the same segmenter on
``exclude_text``) combined with the target matte (subtract / add / intersect / difference).
Pass 4 "Finish & Comp": ``finish_mode`` (auto = unchanged), directional extend, and the ``comp_mask`` output.

Every function here returns its input object untouched when its controls are at their defaults, so a saved
workflow gives bit-identical outputs (the node test checks this with torch.equal).
"""
from __future__ import annotations

from typing import Iterable, List, Optional

import torch
import torch.nn.functional as F
try:                                                      # L9.547 perf: exact separable / GPU max pool
    from .utils import max_pool2d_exact
except Exception:                                         # standalone import (tests): same values
    def max_pool2d_exact(x, kernel_size, padding=0):
        return F.max_pool2d(x, kernel_size, 1, padding)

EXCLUDE_MODES = ("subtract", "add", "intersect", "difference")
FINISH_MODES = ("auto", "hard_binary", "soft_alpha", "feathered_blend")

# Appended LAST to MaskOpsMEC's optional inputs (old saves keep their widget order).
PROTECT_SECTION = "Protect / Subtract"
FINISH_SECTION = "Finish & Comp"


def appended_inputs() -> dict:
    # c2c_section is applied by node._with_sections from node._SECTIONS (one place); exclude_mask is a socket
    p = f = {}
    return {
        "exclude_text": ("STRING", {**p, "default": "", "multiline": False,
            "tooltip": "Pass 2 - Protect: things to take OUT of the target, e.g. 'ornaments, jewelry' or 'face, "
                       "hands, feet'. Segmented by the same segmenter as the target (no second model load). Empty "
                       "and no exclude_mask = pass 2 is skipped."}),
        "exclude_mode": (list(EXCLUDE_MODES), {**p, "default": "subtract",
            "tooltip": "How the protect mask meets the target: subtract = target minus it (those parts stay "
                       "untouched), add = union, intersect = only the overlap, difference = either but not both."}),
        "exclude_indices": ("STRING", {**p, "default": "",
            "tooltip": "Protect: comma-separated object indices to keep from the protect segmentation, e.g. "
                       "'0,1,2'. Empty = all objects found."}),
        "exclude_threshold": ("FLOAT", {**p, "default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05,
            "tooltip": "Protect: the protect mask is made 0/1 at this level before it is combined. It only changes "
                       "anything for a soft (non 0/1) mask, e.g. a wired soft exclude_mask; it does not set the "
                       "SAM 3 detection score (info.exclude.threshold_effective says whether it acted)."}),
        "exclude_expand": ("INT", {**p, "default": 0, "min": -128, "max": 128, "step": 1,
            "tooltip": "Protect: grow (+) or shrink (-) the protect mask in pixels before it is combined."}),
        "exclude_fill_holes": ("BOOLEAN", {**p, "default": True,
            "tooltip": "Protect: fill enclosed holes in the protect mask."}),
        "exclude_mask": ("MASK", {
            "tooltip": "Protect: a wired mask used AS the protect mask (no protect segmentation runs)."}),
        "finish_mode": (list(FINISH_MODES), {**f, "default": "auto",
            "tooltip": "auto = as before. hard_binary = mask and alpha become strict 0/1 at edge_threshold, no "
                       "feather (MiniMax H3 / inpaint). soft_alpha = the full matted alpha. feathered_blend = "
                       "alpha with a Gaussian feather (edge_feather px, at least 2)."}),
        "extend_left": ("INT", {**f, "default": 0, "min": -128, "max": 256, "step": 1,
            "tooltip": "Finish: push the mask's edge this many pixels to the left (negative = pull it in)."}),
        "extend_right": ("INT", {**f, "default": 0, "min": -128, "max": 256, "step": 1,
            "tooltip": "Finish: push the mask's edge this many pixels to the right (negative = pull it in)."}),
        "extend_up": ("INT", {**f, "default": 0, "min": -128, "max": 256, "step": 1,
            "tooltip": "Finish: push the mask's edge this many pixels up (negative = pull it in)."}),
        "extend_down": ("INT", {**f, "default": 0, "min": -128, "max": 256, "step": 1,
            "tooltip": "Finish: push the mask's edge this many pixels down (negative = pull it in)."}),
        "comp_mask_expand": ("INT", {**f, "default": 0, "min": -128, "max": 128, "step": 1,
            "tooltip": "comp_mask output: grow (+) or shrink (-) the finished mask in pixels."}),
        "comp_mask_feather": ("FLOAT", {**f, "default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5,
            "tooltip": "comp_mask output: Gaussian feather in pixels (sigma = feather / 2)."}),
    }


# ── morphology ────────────────────────────────────────────────────────────────────────────────────────────────

def _bhw(m: torch.Tensor) -> torch.Tensor:
    m = m.float()
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.ndim == 4:                       # B,H,W,1 or B,1,H,W
        m = m[..., 0] if m.shape[-1] == 1 else m[:, 0]
    return m


def expand(m: torch.Tensor, px: int) -> torch.Tensor:
    """Grow (+) / shrink (-) by `px` pixels (square kernel)."""
    px = int(px)
    if px == 0:
        return m
    r = abs(px)
    x = m.unsqueeze(1)
    if px > 0:
        x = max_pool2d_exact(x, 2 * r + 1, r)
    else:
        x = -max_pool2d_exact(-x, 2 * r + 1, r)
    return x.squeeze(1)


def _shift_pool(m: torch.Tensor, n: int, axis: int, sign: int) -> torch.Tensor:
    """One-sided dilation (n>0) / erosion (n<0) along an axis. axis 2 = W, 1 = H. sign -1 = toward index 0."""
    if n == 0:
        return m
    k, grow = abs(int(n)), n > 0
    if not grow:                          # pull THIS side's edge in = erode from the opposite window
        sign = -sign
    x = m if grow else -m
    fill = float(x.min()) if x.numel() else 0.0
    x = x.unsqueeze(1)
    # pad on the side the edge moves AWAY from, so out[i] = max(x[i .. i+k]) (left / up) or max(x[i-k .. i])
    if axis == 2:
        pad = (0, k, 0, 0) if sign < 0 else (k, 0, 0, 0)
        kern = (1, k + 1)
    else:
        pad = (0, 0, 0, k) if sign < 0 else (0, 0, k, 0)
        kern = (k + 1, 1)
    x = F.pad(x, pad, value=fill)
    x = F.max_pool2d(x, kern, 1).squeeze(1)
    return x if grow else -x


def extend_directional(m: torch.Tensor, left=0, right=0, up=0, down=0) -> torch.Tensor:
    if not (left or right or up or down):
        return m
    x = _bhw(m)
    x = _shift_pool(x, int(left), 2, -1)
    x = _shift_pool(x, int(right), 2, +1)
    x = _shift_pool(x, int(up), 1, -1)
    x = _shift_pool(x, int(down), 1, +1)
    return x.clamp(0.0, 1.0).to(m.dtype)


def gaussian_feather(m: torch.Tensor, px: float) -> torch.Tensor:
    px = float(px)
    if px <= 0:
        return m
    sigma = max(px / 2.0, 0.5)
    r = max(1, int(round(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=m.device)
    g = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())
    x = _bhw(m).unsqueeze(1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1))
    return x.squeeze(1).clamp(0.0, 1.0).to(m.dtype)


def _filled(a):
    from .._interrupt_check import check as _ic
    _ic()  # L9.547: Stop within one frame (pass 2 Protect)
    from scipy.ndimage import binary_fill_holes
    return torch.from_numpy(binary_fill_holes(a))


def fill_holes(m: torch.Tensor) -> torch.Tensor:
    """Binary hole fill per frame (scipy when present; otherwise unchanged)."""
    try:
        from scipy.ndimage import binary_fill_holes
    except Exception:                       # pragma: no cover - scipy ships with ComfyUI's deps
        return m
    arr = (m.detach().cpu().numpy() >= 0.5)
    out = torch.stack([_filled(a) for a in arr]).to(m.device, m.dtype)
    return out


# ── pass 2 ────────────────────────────────────────────────────────────────────────────────────────────────────

def parse_indices(s) -> List[int]:
    out = []
    for tok in str(s or "").replace(";", ",").split(","):
        tok = tok.strip()
        if tok.lstrip("-").isdigit():
            out.append(int(tok))
    return out


def select_objects(object_alphas: Optional[torch.Tensor], coarse: torch.Tensor, B: int,
                   indices: Iterable[int]) -> torch.Tensor:
    """Union of the chosen objects from an object-major (O*B,H,W) stack; the coarse mask when there is none."""
    idx = list(indices)
    if not idx or not isinstance(object_alphas, torch.Tensor) or object_alphas.ndim != 3 or B <= 0 \
            or object_alphas.shape[0] % B:
        return coarse
    O = object_alphas.shape[0] // B
    objs = object_alphas.view(O, B, *object_alphas.shape[1:])
    keep = [i for i in idx if -O <= i < O]
    if not keep:
        return torch.zeros_like(coarse)
    return objs[keep].float().amax(0).to(coarse.dtype)


def prepare_exclusion(m: torch.Tensor, hw, B: int, threshold=0.5, grow=0, holes=True) -> torch.Tensor:
    x = _bhw(m)
    if tuple(x.shape[-2:]) != tuple(hw):
        x = F.interpolate(x.unsqueeze(1), size=tuple(hw), mode="bilinear", align_corners=False).squeeze(1)
    if x.shape[0] != B:
        if x.shape[0] != 1:  # L9.547 S1 / L9.585: a clip of another length never lines up frame by frame (was x[:B])
            raise ValueError(f"MaskOpsMEC Protect: the protect mask has {x.shape[0]} frames but the run has {B}; "
                             "wire a one-frame mask or one with a frame per rendered frame.")
        x = x.expand(B, -1, -1)
    x = (x >= float(threshold)).float()
    if holes:
        x = fill_holes(x)
    return expand(x, int(grow)).clamp(0.0, 1.0)


def combine(target: torch.Tensor, excl: torch.Tensor, mode: str) -> torch.Tensor:
    t = target.float()
    e = excl.to(t.device, t.dtype)
    mode = str(mode or "subtract")
    if mode == "subtract":
        r = t * (1.0 - e)
    elif mode == "add":
        r = torch.maximum(t, e)
    elif mode == "intersect":
        r = torch.minimum(t, e)
    elif mode == "difference":
        r = (t - e).abs()
    else:
        raise ValueError(f"exclude_mode {mode!r} is not one of {', '.join(EXCLUDE_MODES)}.")
    return r.clamp(0.0, 1.0).to(target.dtype)


# ── pass 4 ────────────────────────────────────────────────────────────────────────────────────────────────────

def finish(m: torch.Tensor, mode: str, edge_threshold=0.5, edge_feather=0.0) -> torch.Tensor:
    mode = str(mode or "auto")
    if mode not in FINISH_MODES:
        raise ValueError(f"finish_mode {mode!r} is not one of {', '.join(FINISH_MODES)}.")
    if mode in ("auto", "soft_alpha"):
        return m
    if mode == "hard_binary":
        t = float(edge_threshold)                      # L9.547 owner triage #13: 0.0 kept 100 % with ">="
        return ((m.float() > t) if t <= 0.0 else (m.float() >= t)).to(m.dtype)
    return gaussian_feather(m, max(float(edge_feather or 0.0), 2.0))


def comp_mask(mask: torch.Tensor, grow=0, feather=0.0) -> torch.Tensor:
    """The compositing mask: the same tensor object as `mask` when both values are 0 (no work)."""
    if not isinstance(mask, torch.Tensor) or (int(grow) == 0 and float(feather) <= 0.0):
        return mask
    x = expand(_bhw(mask), int(grow)).clamp(0.0, 1.0)
    return gaussian_feather(x, float(feather)).to(mask.dtype)
