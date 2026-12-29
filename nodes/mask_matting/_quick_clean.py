# PORTED FROM: https://github.com/ausboss/ComfyUI-AusBoss nodes/_mask_helpers.py @ d16aec5 (MIT, (c) 2026 ausboss):
# _within_support, close_gaps, blur_mask, _blur_full, smooth_mask, grow_in_time, smooth_in_time, remap_mask.
# Presets, clean_keep and the order of work are C2C's own (L9.589 U1, docs/design/L9.589/up.md).
"""Quick mask clean-up for Mask Refiner: specks, holes, gaps, size, jaggies, time, levels. Pure torch at import."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

CHUNK = 8
# order = the order of the node's inputs; value = the default (= off)
DEFAULTS: Dict[str, Any] = {
    "speck_size_pct": 0.0, "keep_largest": 0, "fill_holes_pct": 0.0, "close_gaps_px": 0, "expand_px": 0,
    "smooth_px": 0, "grow_frames": 0, "smooth_frames": 0, "black_point": 0.0, "white_point": 1.0,
}
KEEPABLE = tuple(DEFAULTS) + ("feather_sigma",)
CLEAN_PRESETS: Dict[str, Dict[str, Any]] = {
    "off": {},
    "anti-speck": {"speck_size_pct": 0.1},
    "fill holes": {"fill_holes_pct": 2.0},
    "smooth contours": {"smooth_px": 3},
    "tight edge": {"speck_size_pct": 0.05, "smooth_px": 2, "expand_px": -1, "black_point": 0.15, "white_point": 0.85},
    "soft edge": {"smooth_px": 2, "feather_sigma": 1.5},
    "clean all": {"close_gaps_px": 2, "speck_size_pct": 0.1, "fill_holes_pct": 2.0, "smooth_px": 3},
    "video steady": {"grow_frames": 1, "smooth_frames": 2},
}


def parse_keep(text: Any) -> List[str]:
    names = [p.strip() for p in str(text or "").split(",") if p.strip()]
    bad = [n for n in names if n not in KEEPABLE]
    if bad:
        raise ValueError(f"Mask Refiner: clean_keep has unknown names: {', '.join(bad)}. Use: {', '.join(KEEPABLE)}.")
    return names


def resolve(preset: str, keep: Any, knobs: Dict[str, Any], feather_sigma: float):
    """(knobs, feather_sigma, from_preset, kept, notes): the preset fills only knobs still at their default."""
    if preset not in CLEAN_PRESETS:
        raise ValueError(f"Mask Refiner: clean_preset must be one of {', '.join(CLEAN_PRESETS)}, not {preset!r}.")
    out, notes, filled, kept = {}, [], [], []
    for k, d in DEFAULTS.items():
        v = float(knobs.get(k, d))
        if not math.isfinite(v) or (v < 0 and k != "expand_px"):
            notes.append(f"{k} = {v} is not usable: treated as {d}")
            v = float(d)
        out[k] = v if isinstance(d, float) else int(v)
    names = parse_keep(keep) if CLEAN_PRESETS[preset] else []
    for k, v in CLEAN_PRESETS[preset].items():
        if k in names:
            kept.append(k)
        elif k == "feather_sigma":
            if float(feather_sigma) == 0.0:
                feather_sigma = v
                filled.append(k)
        elif out[k] == DEFAULTS[k]:
            out[k] = v
            filled.append(k)
    return out, feather_sigma, filled, kept, notes


def _within_support(mask: torch.Tensor, reach: int, run) -> torch.Tensor:
    """Run a neighbourhood filter only round the nonzero pixels; the result is the same as on the whole frame."""
    if mask.numel() == 0:
        return run(mask)
    h, w = int(mask.shape[1]), int(mask.shape[2])
    nz = (mask != 0).any(dim=0)
    rows = torch.nonzero(nz.any(dim=1)).flatten()
    if rows.numel() == 0:
        return torch.zeros_like(mask)
    cols = torch.nonzero(nz.any(dim=0)).flatten()
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    y0, y1 = max(0, top - 2 * reach), min(h, bottom + 2 * reach)
    x0, x1 = max(0, left - 2 * reach), min(w, right + 2 * reach)
    if (y1 - y0) * (x1 - x0) * 2 > h * w:
        return run(mask)
    win = run(mask[:, y0:y1, x0:x1].contiguous())
    oy0, oy1, ox0, ox1 = max(0, top - reach), min(h, bottom + reach), max(0, left - reach), min(w, right + reach)
    res = torch.zeros_like(mask)
    res[:, oy0:oy1, ox0:ox1] = win[:, oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0]
    return res


def _blur_full(mask: torch.Tensor, sigma: float, radius: int) -> torch.Tensor:
    if mask.shape[0] > CHUNK:
        return torch.cat([_blur_full(p, sigma, radius) for p in mask.split(CHUNK)])
    c = torch.arange(-radius, radius + 1, dtype=torch.float32, device=mask.device)
    k = torch.exp(-(c ** 2) / (2.0 * float(sigma) ** 2))
    k = k / k.sum()
    x = F.conv2d(F.pad(mask.unsqueeze(1), (radius, radius, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k.view(1, 1, -1, 1)).squeeze(1)


def blur_mask(mask: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return mask
    radius = max(1, int(math.ceil(float(sigma) * 3.0)))
    return _within_support(mask, radius, lambda part: _blur_full(part, sigma, radius))


def smooth_mask(mask: torch.Tensor, pixels: int) -> torch.Tensor:
    """Melt staircase jaggies, keep the edge hard; a soft edge keeps its softness (only the change is applied)."""
    if int(pixels) <= 0:
        return mask
    solid = (mask >= 0.5).to(mask.dtype)
    melted = (blur_mask(solid, float(int(pixels))) >= 0.5).to(mask.dtype)
    return (mask + (melted - solid)).clamp(0.0, 1.0)


def close_gaps(mask: torch.Tensor, pixels: int) -> torch.Tensor:
    """Join parts that nearly touch: grow, then shrink back. Padded, so a part near the frame edge is not glued to it."""
    from ._uncertainty import grow_shrink_mask
    n = max(0, int(pixels))
    if n == 0:
        return mask
    x = grow_shrink_mask(grow_shrink_mask(F.pad(mask, (n, n, n, n)), n), -n)
    return x[:, n:-n, n:-n].contiguous()


def grow_in_time(mask: torch.Tensor, frames: int, check=lambda: None) -> torch.Tensor:
    """Each frame also takes the mask of ``frames`` frames before and after it (the most at each pixel)."""
    n = min(max(0, int(frames)), mask.shape[0] - 1)
    if n <= 0:
        return mask
    out = torch.empty_like(mask)
    for i in range(mask.shape[0]):
        check()
        out[i] = mask[max(0, i - n):i + n + 1].amax(0)
    return out


def smooth_in_time(mask: torch.Tensor, frames: int, check=lambda: None) -> torch.Tensor:
    """Each frame becomes the average of itself and ``frames`` frames before and after it."""
    n, count = max(0, int(frames)), mask.shape[0]
    if n == 0 or count < 2:
        return mask
    out = torch.empty_like(mask)
    win = torch.zeros(mask.shape[1:], dtype=torch.float64, device=mask.device)   # f64: a long clip does not drift
    first, last = 0, -1
    for i in range(count):
        check()
        while last < min(count - 1, i + n):
            last += 1
            win += mask[last].double()
        while first < i - n:
            win -= mask[first].double()
            first += 1
        out[i] = (win / (last - first + 1)).clamp(0.0, 1.0).to(mask.dtype)
    return out


def remap_mask(mask: torch.Tensor, black: float, white: float) -> torch.Tensor:
    """Levels: <= black becomes 0, >= white becomes 1. black >= white cuts hard just above black."""
    if black <= 0.0 and white >= 1.0:
        return mask
    return ((mask - black) / max(white - black, 1e-6)).clamp(0.0, 1.0)


def pre_clean(m: torch.Tensor, k: Dict[str, Any], report: Dict[str, Any], check=lambda: None) -> torch.Tensor:
    """gaps -> specks / largest -> grow / shrink -> holes -> jaggies on a [B,H,W] mask."""
    from ._cleanup import _clean_soft
    from ._uncertainty import grow_shrink_mask
    notes, size = report["notes"], m.shape[1] * m.shape[2]

    def islands(x):
        import cv2
        return [int(cv2.connectedComponents((f >= 0.5).cpu().numpy().astype("uint8"), connectivity=8)[0]) - 1 for f in x]

    m = m.float().clamp(0.0, 1.0)
    if k["close_gaps_px"]:
        check()
        m = close_gaps(m, k["close_gaps_px"])
    speck = min(k["speck_size_pct"], 100.0) / 100.0 * size
    if 0 < speck < 1:
        notes.append(f"speck limit {speck:.2f} px is under 1 px: nothing removed")
    if speck >= 1 or k["keep_largest"]:
        before = islands(m)
        m = _clean_soft(m, 0.5, math.floor(speck) + 1 if speck >= 1 else 0, k["keep_largest"], 0)[0]
        report["specks_removed"] = [a - b for a, b in zip(before, islands(m))]
    if k["expand_px"]:
        check()
        m = grow_shrink_mask(m, k["expand_px"])
    hole = size if k["fill_holes_pct"] >= 100 else math.floor(k["fill_holes_pct"] / 100.0 * size)
    if k["fill_holes_pct"] > 0:
        if hole:
            before = m
            m = _clean_soft(m, 0.5, 0, 0, hole)[0]
            report["hole_pixels_filled"] = [int(n) for n in ((m >= 0.5) & (before < 0.5)).sum((1, 2))]
        else:
            notes.append(f"hole limit {k['fill_holes_pct'] / 100.0 * size:.2f} px is under 1 px: nothing filled")
    if k["smooth_px"]:
        check()
        m = smooth_mask(m, k["smooth_px"])
    return m


def specs() -> List[Tuple[str, tuple]]:
    """The node's appended inputs, in order."""
    f = lambda k, hi, step, tip: (k, ("FLOAT", {"default": DEFAULTS[k], "min": 0.0, "max": hi, "step": step, "tooltip": tip}))   # noqa: E731
    n = lambda k, lo, hi, tip: (k, ("INT", {"default": DEFAULTS[k], "min": lo, "max": hi, "step": 1, "tooltip": tip}))   # noqa: E731
    return [
        ("clean_preset", (list(CLEAN_PRESETS), {
            "default": "off", "c2c_presets": CLEAN_PRESETS,
            "tooltip": "One-click clean-up of the incoming mask. Fills the clean-up settings below that are still at "
                       "their default; a value you set yourself wins. info lists what was filled."})),
        f("speck_size_pct", 100.0, 0.01, "Remove loose mask islands up to this share of the frame, in percent, with their soft edge. 0 = off."),
        n("keep_largest", 0, 16, "Keep only this many of the largest mask islands. 0 = off."),
        f("fill_holes_pct", 100.0, 0.1, "Fill closed holes up to this share of the frame, in percent. Openings that touch the frame edge stay. 100 = every hole, 0 = off."),
        n("close_gaps_px", 0, 256, "Join parts that nearly touch and close cracks up to about twice this many pixels wide. 0 = off."),
        n("expand_px", -1024, 1024, "Grow (above 0) or shrink (below 0) the mask by this many pixels before the refine stages. 0 = off."),
        n("smooth_px", 0, 256, "Round off staircase edges over about this many pixels. A hard edge stays hard. 0 = off."),
        n("grow_frames", 0, 64, "Video: each frame also covers the mask of this many frames before and after it. 0 = off."),
        n("smooth_frames", 0, 64, "Video: average each frame's edge with this many frames before and after it. Steadier, but fast motion gets softer. 0 = off."),
        f("black_point", 1.0, 0.01, "Mask values at or below this become fully empty. Clears grey haze. 0 = off."),
        f("white_point", 1.0, 0.01, "Mask values at or above this become fully solid. 1 = off. At or below black_point the mask is cut hard at black_point."),
        ("clean_keep", ("STRING", {
            "default": "", "c2c_show_if": {"clean_preset": [p for p in CLEAN_PRESETS if p != "off"]},
            "tooltip": "Names of settings the preset must leave alone, separated by commas, e.g. smooth_px. Use it to "
                       "keep one of them at its default."})),
    ]
