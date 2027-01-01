"""
Olm VFX Color, Curves, 3D LUT & Scopes Suite (C2C Pro) — 32-bit float GPU, HDR-safe, video-batch ready.

Inspired by o-l-l-i's ComfyUI-Olm-ImageAdjust / CurveEditor / OlmLUT / Histogram and upgraded for
production VFX pipelines:
  - 100% 32-bit float GPU math (zero 8-bit truncation, scene-linear HDR > 1.0 safe)
  - Full [B, H, W, 3] video-batch support (chunked GPU execution, never OOMs on long 2K/4K shots)
  - Optional `mask` & `protect_mask` selective grading on every color node
  - Four nodes:
      1. OlmImageAdjustC2C   ("Image Adjust Pro (Olm/C2C)")
      2. OlmCurveEditorC2C   ("Curve Editor Pro (Olm/C2C)")
      3. OlmLUTProC2C        ("3D LUT Pro (Olm/C2C)")
      4. OlmHistogramScopeC2C("Scopes & Histogram Pro (Olm/C2C)")
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import folder_paths as _fp
except Exception:
    _fp = None

try:
    from comfy import model_management as _mm
except Exception:
    _mm = None


# ── Shared 32-bit float helpers ────────────────────────────────────────────────────────────────

def _device() -> torch.device:
    if _mm is not None:
        try:
            return _mm.get_torch_device()
        except Exception:
            pass
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _align_mask_bhw1(mask: Optional[torch.Tensor], b: int, h: int, w: int, dev: torch.device) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    m = mask.detach().to(device=dev, dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 4:
        m = m[..., 0] if m.shape[-1] in (1, 3, 4) else m[:, 0]
    if int(m.shape[0]) == 1 and b > 1:
        m = m.expand(b, -1, -1)
    elif int(m.shape[0]) < b:
        m = torch.cat([m, m[-1:].expand(b - int(m.shape[0]), -1, -1)], dim=0)
    elif int(m.shape[0]) > b:
        m = m[:b]
    if int(m.shape[1]) != h or int(m.shape[2]) != w:
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
    return m.clamp(0.0, 1.0).unsqueeze(-1)


def _blend_masked(
    src: torch.Tensor,
    graded: torch.Tensor,
    strength: float,
    mask: Optional[torch.Tensor],
    protect_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    b, h, w = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    wt = torch.full((b, h, w, 1), float(max(0.0, min(1.0, strength))), device=src.device, dtype=torch.float32)
    m_in = _align_mask_bhw1(mask, b, h, w, src.device)
    if m_in is not None:
        wt = wt * m_in
    m_pr = _align_mask_bhw1(protect_mask, b, h, w, src.device)
    if m_pr is not None:
        wt = wt * (1.0 - m_pr)
    return src * (1.0 - wt) + graded * wt


def _luma(rgb: torch.Tensor) -> torch.Tensor:
    # Rec.709 luminance [B, H, W, 1]
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).unsqueeze(-1)


def _gaussian_blur_rgb(x_bhwc: torch.Tensor, radius: float) -> torch.Tensor:
    r = float(radius)
    if r <= 0.05:
        return x_bhwc
    sigma = max(0.35, r / 2.0)
    ks = max(3, int(math.ceil(sigma * 3.0)) * 2 + 1)
    half = ks // 2
    coords = torch.arange(-half, half + 1, device=x_bhwc.device, dtype=torch.float32)
    kern = torch.exp(-0.5 * (coords / sigma) ** 2)
    kern = kern / kern.sum()
    c = int(x_bhwc.shape[-1])
    t = x_bhwc.movedim(-1, 1)  # [B, C, H, W]
    t = F.pad(t, (half, half, half, half), mode="replicate")
    kh = kern.view(1, 1, 1, ks).expand(c, 1, 1, ks)
    kv = kern.view(1, 1, ks, 1).expand(c, 1, ks, 1)
    t = F.conv2d(t, kh, groups=c)
    t = F.conv2d(t, kv, groups=c)
    return t.movedim(1, -1)


# ── Oklab grade (L9.422 Q3) ────────────────────────────────────────────────────────────────────

COLOUR_MODES = ["classic", "oklab"]
_OK_PIVOT = 0.5981807   # Oklab lightness of display grey 0.5, the pivot the classic contrast uses
_OK_KNEE = 0.8          # a boost is free up to 80 % of the way to the gamut edge, then it eases in


def _oklab_edge(L: torch.Tensor, ua: torch.Tensor, ub: torch.Tensor, C: torch.Tensor, top: Optional[float],
                to_lin) -> torch.Tensor:
    """Largest chroma at this lightness and hue whose linear RGB stays >= 0 (and <= top when given); bisection.
    Near pure blue the gamut edge bends inwards, so the search may stop early: a pixel whose own chroma ``C`` is
    already in range never gets an edge below it."""
    def inside(c):
        rgb = to_lin(torch.stack([L, ua * c, ub * c], dim=-1))
        ok = rgb.amin(dim=-1) >= -1e-5
        return ok if top is None else ok & (rgb.amax(dim=-1) <= top + 1e-5)

    lo = torch.zeros_like(L)
    hi = 0.8 * L.clamp_min(0.0)                                   # the widest sRGB chroma is 0.69 * L (pure blue)
    for _ in range(14):
        mid = (lo + hi) * 0.5
        ok = inside(mid)
        lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
    return torch.where(inside(C), torch.maximum(lo, C), lo)


def _oklab_grade(x: torch.Tensor, contrast: float, vibrance: float, saturation: float, keep_hdr: bool) -> torch.Tensor:
    """Contrast, vibrance and saturation of display sRGB in Oklab: the hue angle never changes, and a boost stops
    softly at the gamut edge instead of clipping one channel.

    Contrast above 0 is an S-curve on lightness with fixed black, pivot and white (values above white are left as they
    are); below 0 it moves lightness straight towards the pivot. Chroma follows lightness, so saturation holds."""
    from .image_suite.wave2_precision_vfx import (_lin_to_oklab, _linear_to_srgb_ext, _oklab_to_lin,
                                                  _srgb_to_linear_ext)
    L, a, b = _lin_to_oklab(_srgb_to_linear_ext(x)).unbind(-1)
    if abs(contrast) > 1e-6:
        c, p = max(0.0, 1.0 + float(contrast)), _OK_PIVOT
        if c > 1.0:
            toe = p * (L.clamp(0.0, p) / p) ** c
            shoulder = 1.0 - (1.0 - p) * ((1.0 - L.clamp(p, 1.0)) / (1.0 - p)) ** c
            new = torch.where((L <= 0.0) | (L >= 1.0), L, torch.where(L < p, toe, shoulder))
        else:
            new = p + (L - p) * c
        k = (new / L.clamp_min(1e-4)).clamp(0.0, 4.0)             # 4: a lifted near-black must not turn vivid
        L, a, b = new, a * k, b * k
    if not keep_hdr:
        L = L.clamp(0.0, 1.0)
    C = torch.sqrt(a * a + b * b)
    safe = C.clamp_min(1e-7)
    ua, ub = a / safe, b / safe
    edge = _oklab_edge(L, ua, ub, C, None if keep_hdr else 1.0, _oklab_to_lin)
    rel = C / edge.clamp_min(1e-6)                                # 0 = grey, 1 = at the gamut edge
    rel_in = rel.clamp(max=1.0)
    gain = ((1.0 + float(vibrance) * (1.0 - rel_in)) * max(0.0, 1.0 + float(saturation))).clamp_min(0.0)
    want = rel * gain
    soft = _OK_KNEE + (1.0 - _OK_KNEE) * (1.0 - torch.exp(-(want - _OK_KNEE).clamp_min(0.0) / (1.0 - _OK_KNEE)))
    boosted = torch.maximum(torch.where(want > _OK_KNEE, soft, want), rel_in)     # a boost never removes colour
    C = torch.where(gain > 1.0, boosted, want.clamp(max=1.0)) * edge
    return _linear_to_srgb_ext(_oklab_to_lin(torch.stack([L, ua * C, ub * C], dim=-1)))


# ── 1. OlmImageAdjustC2C (32-bit float GPU 14-param VFX Grade) ─────────────────────────────────

class OlmImageAdjustC2C:
    CATEGORY = "C2C/Color"
    DESCRIPTION = (
        "Grades a picture or video in float precision: exposure, tone and colour. Values above 1 are "
        "kept."
    )
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "exposure_ev": ("FLOAT", {"default": 0.0, "min": -6.0, "max": 6.0, "step": 0.05,
                                          "tooltip": "Exposure shift in photographic stops (EV, 2^EV multiplier)."}),
                "contrast": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 2.0, "step": 0.02,
                                       "tooltip": "Contrast around 0.5 pivot (or 0.18 in linear HDR)."}),
                "highlights": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02,
                                         "tooltip": "Soft highlight recovery (-) or boost (+)."}),
                "shadows": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02,
                                      "tooltip": "Soft shadow lift (+) or deepen (-)."}),
                "whites": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Raises or lowers the brightest tones. Dark tones hardly move."}),
                "blacks": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Raises or lowers the darkest tones. Bright tones hardly move."}),
                "temperature": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02,
                                          "tooltip": "Warm (+) / Cool (-) white balance shift."}),
                "tint": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02,
                                   "tooltip": "Magenta (+) / Green (-) tint shift."}),
                "vibrance": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.5, "step": 0.02,
                                       "tooltip": "Smart saturation that protects already-saturated skin/oranges."}),
                "saturation": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 2.0, "step": 0.02,
                    "tooltip": "Colour strength. 0 = unchanged, -1 = grey."}),
                "lift": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.01,
                                   "tooltip": "Nuke-style Lift (black offset)."}),
                "gamma": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 4.0, "step": 0.02,
                                    "tooltip": "Nuke-style midtone Gamma."}),
                "gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.02,
                                   "tooltip": "Nuke-style Gain multiplier."}),
                "sharpness": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 2.0, "step": 0.05,
                                        "tooltip": "32-bit float unsharp mask (+) or soft blur (-)."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How much of the result is mixed over the input. 0 = the input unchanged, 1 = the "
                               "full effect."}),
                "preserve_hdr": ("BOOLEAN", {"default": True,
                                             "tooltip": "Allow output values above 1.0 (unclamped scene-linear HDR)."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional mask: grade only inside mask."}),
                "protect_mask": ("MASK", {"tooltip": "Optional VFX protect mask: kept 100% ungraded."}),
                # L9.422 Q3: appended last, so saved workflows keep their values
                "colour_mode": (COLOUR_MODES, {"default": "classic",
                    "tooltip": "How contrast, vibrance and saturation work. classic: in RGB, as before. oklab: the "
                               "hue stays the same, contrast is a soft S-curve, and strong colours ease up to the "
                               "limit instead of clipping. Needs a display (sRGB) picture. No effect while those "
                               "three are 0."}),
            },
        }

    def execute(
        self,
        image: torch.Tensor,
        exposure_ev: float = 0.0,
        contrast: float = 0.0,
        highlights: float = 0.0,
        shadows: float = 0.0,
        whites: float = 0.0,
        blacks: float = 0.0,
        temperature: float = 0.0,
        tint: float = 0.0,
        vibrance: float = 0.0,
        saturation: float = 0.0,
        lift: float = 0.0,
        gamma: float = 1.0,
        gain: float = 1.0,
        sharpness: float = 0.0,
        strength: float = 1.0,
        preserve_hdr: bool = True,
        mask: Optional[torch.Tensor] = None,
        protect_mask: Optional[torch.Tensor] = None,
        colour_mode: str = "classic",
    ):
        if colour_mode not in COLOUR_MODES:
            raise ValueError(f"colour_mode must be one of {', '.join(COLOUR_MODES)}, got {colour_mode!r}")
        oklab = colour_mode == "oklab" and any(abs(v) > 1e-6 for v in (contrast, vibrance, saturation))
        dev = _device()
        b_total = int(image.shape[0])
        chunk = 16
        out_chunks: List[torch.Tensor] = []

        for s in range(0, b_total, chunk):
            _ic_check()  # L9.525: Stop button
            e = min(b_total, s + chunk)
            src = image[s:e, ..., :3].detach().to(device=dev, dtype=torch.float32)
            x = src

            # 1. Exposure + Nuke Lift / Gain
            if abs(exposure_ev) > 1e-6:
                x = x * (2.0 ** float(exposure_ev))
            if abs(gain - 1.0) > 1e-6 or abs(lift) > 1e-6:
                x = x * float(gain) + float(lift) * (1.0 - x.clamp(0.0, 1.0))

            # 2. Temperature & Tint (smooth perceptual RGB channel gains)
            if abs(temperature) > 1e-6 or abs(tint) > 1e-6:
                t_val = float(temperature) * 0.25
                g_val = float(tint) * 0.20
                gains = torch.tensor(
                    [1.0 + t_val + g_val * 0.5, 1.0 - g_val, 1.0 - t_val + g_val * 0.5],
                    device=dev, dtype=torch.float32,
                ).view(1, 1, 1, 3)
                x = x * gains

            # 3. Gamma (HDR-safe sign-preserving power)
            if abs(gamma - 1.0) > 1e-6:
                inv_g = 1.0 / max(0.05, float(gamma))
                x = torch.sign(x) * torch.pow(x.abs().clamp(min=1e-7), inv_g)

            # 4. Highlights / Shadows / Whites / Blacks (smooth luma-weighted masks)
            if any(abs(v) > 1e-6 for v in (highlights, shadows, whites, blacks)):
                lum = _luma(x).clamp(0.0, 1.0)
                if abs(shadows) > 1e-6:
                    sh_w = (1.0 - lum) ** 2
                    x = x + float(shadows) * 0.35 * sh_w
                if abs(highlights) > 1e-6:
                    hi_w = lum ** 2
                    x = x + float(highlights) * 0.35 * hi_w
                if abs(blacks) > 1e-6:
                    bk_w = (1.0 - lum) ** 4
                    x = x + float(blacks) * 0.25 * bk_w
                if abs(whites) > 1e-6:
                    wh_w = lum ** 4
                    x = x + float(whites) * 0.25 * wh_w

            # 5. Contrast around pivot 0.5
            if oklab:
                # per pixel, so it runs in 1 M pixel pieces: the edge search needs about 10x its input's memory
                x = torch.cat([_oklab_grade(px, contrast, vibrance, saturation, preserve_hdr)
                               for px in x.reshape(-1, 3).split(1 << 20)]).view_as(x)
            elif abs(contrast) > 1e-6:
                c_mul = 1.0 + float(contrast)
                x = (x - 0.5) * c_mul + 0.5

            # 6. Vibrance & Saturation
            if not oklab and (abs(vibrance) > 1e-6 or abs(saturation) > 1e-6):
                lum = _luma(x)
                if abs(vibrance) > 1e-6:
                    cmax = x.max(dim=-1, keepdim=True).values
                    cmin = x.min(dim=-1, keepdim=True).values
                    sat_est = (cmax - cmin) / (cmax.abs() + 1e-5)
                    vib_w = (1.0 - sat_est.clamp(0.0, 1.0)) * float(vibrance)
                    x = lum + (x - lum) * (1.0 + vib_w)
                if abs(saturation) > 1e-6:
                    x = lum + (x - lum) * max(0.0, 1.0 + float(saturation))

            # 7. 32-bit float Unsharp Mask / Soften
            if abs(sharpness) > 1e-6:
                blurred = _gaussian_blur_rgb(x, 1.5)
                if sharpness > 0:
                    x = x + (x - blurred) * float(sharpness)
                else:
                    amt = min(1.0, abs(float(sharpness)))
                    x = x * (1.0 - amt) + blurred * amt

            x = x.clamp(min=0.0) if preserve_hdr else x.clamp(0.0, 1.0)
            m_sl = mask[s:e] if (mask is not None and mask.ndim == 3 and mask.shape[0] >= e) else mask
            p_sl = protect_mask[s:e] if (protect_mask is not None and protect_mask.ndim == 3 and protect_mask.shape[0] >= e) else protect_mask
            out = _blend_masked(src, x, strength, m_sl, p_sl)
            out_chunks.append(out.cpu())

        return (torch.cat(out_chunks, dim=0),)


# ── 2. OlmCurveEditorC2C (32-bit float Monotonic Cubic Hermite Spline Curves) ──────────────────

CURVE_PRESETS: Dict[str, Dict[str, List[List[float]]]] = {
    "Custom (from curve widget)": {},
    "Linear (Reset)": {"master": [[0.0, 0.0], [1.0, 1.0]]},
    "S-Curve Soft": {"master": [[0.0, 0.0], [0.25, 0.21], [0.5, 0.5], [0.75, 0.79], [1.0, 1.0]]},
    "S-Curve Film": {"master": [[0.0, 0.02], [0.22, 0.16], [0.5, 0.51], [0.78, 0.85], [1.0, 0.98]]},
    "Matte Lift": {"master": [[0.0, 0.07], [0.25, 0.26], [0.75, 0.76], [1.0, 0.97]]},
    "High Contrast": {"master": [[0.0, 0.0], [0.2, 0.10], [0.5, 0.5], [0.8, 0.90], [1.0, 1.0]]},
    "Shadow Boost": {"master": [[0.0, 0.0], [0.2, 0.30], [0.5, 0.56], [1.0, 1.0]]},
    "Highlight Roll-Off": {"master": [[0.0, 0.0], [0.5, 0.52], [0.8, 0.80], [1.0, 0.92]]},
}

DEFAULT_CURVES_JSON = json.dumps({
    "master": [[0.0, 0.0], [1.0, 1.0]],
    "red": [[0.0, 0.0], [1.0, 1.0]],
    "green": [[0.0, 0.0], [1.0, 1.0]],
    "blue": [[0.0, 0.0], [1.0, 1.0]],
})


def _eval_monotonic_lut(points: List[List[float]], samples: int = 4096) -> np.ndarray:
    """Fritsch-Carlson monotonic cubic Hermite spline -> 4096-entry 32-bit float LUT (zero overshoot)."""
    pts = sorted([(float(p[0]), float(p[1])) for p in points if len(p) >= 2], key=lambda p: p[0])
    # Deduplicate x
    clean: List[Tuple[float, float]] = []
    for x, y in pts:
        xc = max(0.0, min(1.0, x))
        yc = max(0.0, min(1.0, y))
        if clean and abs(xc - clean[-1][0]) < 1e-5:
            clean[-1] = (xc, yc)
        else:
            clean.append((xc, yc))
    if len(clean) < 2:
        return np.linspace(0.0, 1.0, samples, dtype=np.float32)

    xs = np.array([p[0] for p in clean], dtype=np.float64)
    ys = np.array([p[1] for p in clean], dtype=np.float64)
    n = len(xs)
    dx = np.diff(xs)
    dy = np.diff(ys)
    d = dy / np.maximum(dx, 1e-8)

    m = np.zeros(n, dtype=np.float64)
    m[0] = d[0]
    m[-1] = d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0.0:
            m[i] = 0.0
        else:
            m[i] = 0.5 * (d[i - 1] + d[i])
    for i in range(n - 1):
        if abs(d[i]) < 1e-8:
            m[i] = 0.0
            m[i + 1] = 0.0
        else:
            a = m[i] / d[i]
            b = m[i + 1] / d[i]
            s = a * a + b * b
            if s > 9.0:
                tau = 3.0 / math.sqrt(s)
                m[i] = tau * a * d[i]
                m[i + 1] = tau * b * d[i]

    grid = np.linspace(0.0, 1.0, samples, dtype=np.float64)
    out = np.empty(samples, dtype=np.float64)
    idx = np.clip(np.searchsorted(xs, grid, side="right") - 1, 0, n - 2)
    h = np.maximum(xs[idx + 1] - xs[idx], 1e-8)
    t = np.clip((grid - xs[idx]) / h, 0.0, 1.0)
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    out = h00 * ys[idx] + h10 * h * m[idx] + h01 * ys[idx + 1] + h11 * h * m[idx + 1]
    out = np.where(grid <= xs[0], ys[0], np.where(grid >= xs[-1], ys[-1], out))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_1d_lut_gpu(ch: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Linear-interpolated 4096-entry 1D float32 LUT lookup on GPU (sub-16-bit precision)."""
    n = int(lut.shape[0]) - 1
    pos = ch.clamp(0.0, 1.0) * float(n)
    lo = pos.floor().long().clamp(0, n)
    hi = (lo + 1).clamp(0, n)
    frac = pos - lo.float()
    return lut[lo] * (1.0 - frac) + lut[hi] * frac


class OlmCurveEditorC2C:
    CATEGORY = "C2C/Color"
    DESCRIPTION = "Changes tone and colour with curves you draw, or with a preset curve."
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "preset": (list(CURVE_PRESETS.keys()), {"default": "Custom (from curve widget)",
                    "tooltip": "A ready-made master curve. Custom uses the curve you draw."}),
                "curves_json": ("STRING", {
                    "default": DEFAULT_CURVES_JSON,
                    "multiline": False,
                    "tooltip": "JSON control points for master/red/green/blue channels (edited via the interactive Curve widget).",
                }),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How much of the result is mixed over the input. 0 = the input unchanged, 1 = the "
                               "full effect."}),
                "preserve_hdr": ("BOOLEAN", {"default": True,
                                             "tooltip": "Keep scene-linear highlights (> 1.0) intact above the 0..1 curve range."}),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional. The effect is applied where the mask is white and not where it is "
                               "black."}),
                "protect_mask": ("MASK", {
                    "tooltip": "Optional. White areas are kept as they are in the input."}),
            },
        }

    def execute(
        self,
        image: torch.Tensor,
        preset: str = "Custom (from curve widget)",
        curves_json: str = DEFAULT_CURVES_JSON,
        strength: float = 1.0,
        preserve_hdr: bool = True,
        mask: Optional[torch.Tensor] = None,
        protect_mask: Optional[torch.Tensor] = None,
    ):
        try:
            data = json.loads(curves_json) if curves_json else {}
        except Exception:
            data = {}
        if preset != "Custom (from curve widget)" and preset in CURVE_PRESETS:
            data = {**data, **CURVE_PRESETS[preset]}

        dev = _device()
        lut_m = torch.from_numpy(_eval_monotonic_lut(data.get("master", [[0, 0], [1, 1]]))).to(dev)
        lut_r = torch.from_numpy(_eval_monotonic_lut(data.get("red", [[0, 0], [1, 1]]))).to(dev)
        lut_g = torch.from_numpy(_eval_monotonic_lut(data.get("green", [[0, 0], [1, 1]]))).to(dev)
        lut_b = torch.from_numpy(_eval_monotonic_lut(data.get("blue", [[0, 0], [1, 1]]))).to(dev)

        b_total = int(image.shape[0])
        out_chunks: List[torch.Tensor] = []
        for s in range(0, b_total, 16):
            _ic_check()  # L9.525: Stop button
            e = min(b_total, s + 16)
            src = image[s:e, ..., :3].detach().to(device=dev, dtype=torch.float32)
            hdr_res = (src - 1.0).clamp(min=0.0) if preserve_hdr else None
            x = src.clamp(0.0, 1.0)
            r = _apply_1d_lut_gpu(_apply_1d_lut_gpu(x[..., 0], lut_m), lut_r)
            g = _apply_1d_lut_gpu(_apply_1d_lut_gpu(x[..., 1], lut_m), lut_g)
            b = _apply_1d_lut_gpu(_apply_1d_lut_gpu(x[..., 2], lut_m), lut_b)
            graded = torch.stack((r, g, b), dim=-1)
            if hdr_res is not None:
                graded = graded + hdr_res
            m_sl = mask[s:e] if (mask is not None and mask.ndim == 3 and mask.shape[0] >= e) else mask
            p_sl = protect_mask[s:e] if (protect_mask is not None and protect_mask.ndim == 3 and protect_mask.shape[0] >= e) else protect_mask
            out_chunks.append(_blend_masked(src, graded, strength, m_sl, p_sl).cpu())

        return (torch.cat(out_chunks, dim=0),)


# ── 3. OlmLUTProC2C (32-bit float GPU .cube 1D/3D LUT) ─────────────────────────────────────────

def _list_cube_luts() -> List[str]:
    roots: List[Path] = []
    if _fp is not None:
        m = Path(_fp.models_dir)
        roots.extend([m / "luts", m / "LUTs", m / "cube_luts"])
    roots.append(Path.home() / "Desktop" / "ComfyUI" / "comfyui" / "models" / "luts")
    found: List[str] = []
    seen = set()
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.cube")):
            rel = str(p.relative_to(root)).replace("\\", "/")
            if rel not in seen:
                seen.add(rel)
                found.append(rel)
    return found if found else ["(none found — place .cube in models/luts or use custom_lut_path)"]


def _resolve_lut_path(lut_name: str, custom_path: str) -> Path:
    if custom_path and custom_path.strip():
        p = Path(custom_path.strip()).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"OlmLUTProC2C: custom_lut_path not found: {p}")
    candidates: List[Path] = []
    if _fp is not None:
        m = Path(_fp.models_dir)
        candidates.extend([m / "luts" / lut_name, m / "LUTs" / lut_name, m / "cube_luts" / lut_name])
    candidates.append(Path.home() / "Desktop" / "ComfyUI" / "comfyui" / "models" / "luts" / lut_name)
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"OlmLUTProC2C: .cube LUT '{lut_name}' not found in models/luts.")


def parse_cube_lut(path: Path) -> Dict[str, Any]:
    """Parse Adobe/Resolve .cube 1D or 3D LUT into float32 arrays."""
    size_1d = 0
    size_3d = 0
    dom_min = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    dom_max = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    vals: List[List[float]] = []

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            up = line.upper()
            if up.startswith("TITLE"):
                continue
            if up.startswith("LUT_3D_SIZE"):
                size_3d = int(line.split()[-1])
                continue
            if up.startswith("LUT_1D_SIZE"):
                size_1d = int(line.split()[-1])
                continue
            if up.startswith("DOMAIN_MIN"):
                dom_min = np.array([float(x) for x in line.split()[1:4]], dtype=np.float32)
                continue
            if up.startswith("DOMAIN_MAX"):
                dom_max = np.array([float(x) for x in line.split()[1:4]], dtype=np.float32)
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    vals.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue

    arr = np.asarray(vals, dtype=np.float32)
    if size_3d > 0:
        expected = size_3d ** 3
        if arr.shape[0] < expected:
            raise ValueError(f".cube 3D LUT expected {expected} entries, got {arr.shape[0]}")
        # Adobe .cube 3D order: R varies fastest, then G, then B -> shape [B, G, R, 3]
        table = arr[:expected].reshape(size_3d, size_3d, size_3d, 3)
        return {"kind": "3d", "size": size_3d, "table": table, "dom_min": dom_min, "dom_max": dom_max}
    if size_1d > 0:
        if arr.shape[0] < size_1d:
            raise ValueError(f".cube 1D LUT expected {size_1d} entries, got {arr.shape[0]}")
        return {"kind": "1d", "size": size_1d, "table": arr[:size_1d], "dom_min": dom_min, "dom_max": dom_max}
    raise ValueError(f"Unrecognized .cube file (no LUT_3D_SIZE or LUT_1D_SIZE): {path}")


class OlmLUTProC2C:
    CATEGORY = "C2C/Color"
    DESCRIPTION = "Applies a 1D or 3D .cube LUT to a picture or video on the GPU, with strength and masks."
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "lut_name": (_list_cube_luts(), {
                    "tooltip": "The .cube file, from ComfyUI's models/luts folder."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How much of the result is mixed over the input. 0 = the input unchanged, 1 = the "
                               "full effect."}),
                "preserve_hdr": ("BOOLEAN", {"default": True,
                                             "tooltip": "Keep scene-linear highlights (> domain_max) intact after LUT."}),
                "custom_lut_path": ("STRING", {"default": "",
                                               "tooltip": "Optional full path to any .cube LUT file."}),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional. The effect is applied where the mask is white and not where it is "
                               "black."}),
                "protect_mask": ("MASK", {
                    "tooltip": "Optional. White areas are kept as they are in the input."}),
            },
        }

    def execute(
        self,
        image: torch.Tensor,
        lut_name: str,
        strength: float = 1.0,
        preserve_hdr: bool = True,
        custom_lut_path: str = "",
        mask: Optional[torch.Tensor] = None,
        protect_mask: Optional[torch.Tensor] = None,
    ):
        if strength <= 1e-6:
            return (image,)
        path = _resolve_lut_path(lut_name, custom_lut_path)
        lut = parse_cube_lut(path)
        dev = _device()
        dmin = torch.from_numpy(lut["dom_min"]).to(dev).view(1, 1, 1, 3)
        dmax = torch.from_numpy(lut["dom_max"]).to(dev).view(1, 1, 1, 3)
        span = (dmax - dmin).clamp(min=1e-6)

        if lut["kind"] == "3d":
            # grid_sample expects [1, C=3, D=B, H=G, W=R] and grid [1, 1, H_img, W_img, 3] with (x=R, y=G, z=B) in [-1, 1]
            vol = torch.from_numpy(lut["table"]).to(dev).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        else:
            t1d = torch.from_numpy(lut["table"]).to(dev)

        b_total = int(image.shape[0])
        out_chunks: List[torch.Tensor] = []
        for s in range(0, b_total, 16):
            _ic_check()  # L9.525: Stop button
            e = min(b_total, s + 16)
            src = image[s:e, ..., :3].detach().to(device=dev, dtype=torch.float32)
            hdr_res = (src - dmax).clamp(min=0.0) if preserve_hdr else None
            norm = ((src - dmin) / span).clamp(0.0, 1.0)
            if lut["kind"] == "3d":
                bs, h, w, _ = norm.shape
                grid = (norm * 2.0 - 1.0).unsqueeze(1)  # [B, 1, H, W, 3]
                vol_b = vol.expand(bs, -1, -1, -1, -1)
                sampled = F.grid_sample(vol_b, grid, mode="bilinear", padding_mode="border", align_corners=True)
                graded = sampled.squeeze(2).movedim(1, -1)
            else:
                r = _apply_1d_lut_gpu(norm[..., 0], t1d[:, 0])
                g = _apply_1d_lut_gpu(norm[..., 1], t1d[:, 1])
                b = _apply_1d_lut_gpu(norm[..., 2], t1d[:, 2])
                graded = torch.stack((r, g, b), dim=-1)
            if hdr_res is not None:
                graded = graded + hdr_res
            m_sl = mask[s:e] if (mask is not None and mask.ndim == 3 and mask.shape[0] >= e) else mask
            p_sl = protect_mask[s:e] if (protect_mask is not None and protect_mask.ndim == 3 and protect_mask.shape[0] >= e) else protect_mask
            out_chunks.append(_blend_masked(src, graded, strength, m_sl, p_sl).cpu())

        return (torch.cat(out_chunks, dim=0),)


# ── 4. OlmHistogramScopeC2C (32-bit float RGB Histogram + Parade Waveform + HDR Stats) ─────────

class OlmHistogramScopeC2C:
    CATEGORY = "C2C/Color"
    DESCRIPTION = (
        "Draws a histogram and an RGB parade of one frame, and reports its range, clipped whites and "
        "crushed blacks."
    )
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "scope_image", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "The picture or video to measure. It passes through unchanged."}),
                "scope_mode": (["histogram + parade", "histogram only", "rgb parade only"], {"default": "histogram + parade",
                    "tooltip": "Which scopes to draw: the histogram, the RGB parade, or both side by side."}),
                "frame_index": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1,
                                        "tooltip": "Which frame in a video batch to inspect."}),
                "scope_width": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 64,
                    "tooltip": "Width of the scope picture in pixels."}),
                "scope_height": ("INT", {"default": 320, "min": 128, "max": 1024, "step": 32,
                    "tooltip": "Height of the scope picture in pixels."}),
            },
        }

    def execute(
        self,
        image: torch.Tensor,
        scope_mode: str = "histogram + parade",
        frame_index: int = 0,
        scope_width: int = 768,
        scope_height: int = 320,
    ):
        b = int(image.shape[0])
        fi = max(0, min(b - 1, int(frame_index)))
        frame = image[fi, ..., :3].detach().cpu().float().numpy()  # [H, W, 3]
        h_in, w_in, _ = frame.shape

        # Compute full 32-bit HDR telemetry
        peak = float(frame.max())
        mn = float(frame.min())
        hdr_stops = round(math.log2(max(1.0, peak)), 3) if peak > 1.0 else 0.0
        clipped_hi_pct = round(float((frame >= 0.999).any(axis=-1).mean()) * 100.0, 3)
        crushed_lo_pct = round(float((frame <= 0.001).all(axis=-1).mean()) * 100.0, 3)
        ch_stats = {}
        for idx, cname in enumerate(("r", "g", "b")):
            c = frame[..., idx]
            ch_stats[cname] = {
                "min": round(float(c.min()), 5),
                "max": round(float(c.max()), 5),
                "mean": round(float(c.mean()), 5),
                "std": round(float(c.std()), 5),
            }

        sw, sh = int(scope_width), int(scope_height)
        canvas = np.full((sh, sw, 3), 0.055, dtype=np.float32)  # Lone-Wolf dark obsidian
        # Subtle graticule lines (25%, 50%, 75%)
        for frac in (0.25, 0.5, 0.75):
            y = int(round((1.0 - frac) * (sh - 1)))
            canvas[y : y + 1, :, :] = 0.14

        def draw_hist(x0: int, x1: int) -> None:
            bins = max(64, x1 - x0)
            cl = np.clip(frame, 0.0, 1.0)
            colors = ((0.95, 0.25, 0.35), (0.25, 0.90, 0.45), (0.35, 0.55, 1.0))
            for ci in range(3):
                hist, _ = np.histogram(cl[..., ci], bins=bins, range=(0.0, 1.0))
                hist = hist.astype(np.float32)
                mx = float(np.percentile(hist, 99.0)) if hist.max() > 0 else 1.0
                norm_h = np.clip(hist / max(mx, 1e-5), 0.0, 1.0)
                for bx in range(bins):
                    bh = int(round(norm_h[bx] * (sh - 12)))
                    if bh > 0:
                        y_top = sh - 4 - bh
                        for ch_i in range(3):
                            canvas[y_top : sh - 4, x0 + bx, ch_i] = np.clip(
                                canvas[y_top : sh - 4, x0 + bx, ch_i] + colors[ci][ch_i] * 0.55, 0.0, 1.0
                            )

        def draw_parade(x0: int, x1: int) -> None:
            pw = max(3, (x1 - x0) // 3)
            cl = np.clip(frame, 0.0, 1.0)
            # Downsample horizontally to pw columns for fast vectorized waveform
            xs = np.linspace(0, w_in - 1, pw).astype(np.int32)
            sub = cl[:, xs, :]  # [H, pw, 3]
            colors = ((1.0, 0.25, 0.35), (0.25, 0.95, 0.45), (0.35, 0.58, 1.0))
            for ci in range(3):
                ys = np.clip(((1.0 - sub[..., ci]) * (sh - 8) + 4).astype(np.int32), 0, sh - 1)
                col_base = x0 + ci * pw
                # Accumulate density per (y, x)
                acc = np.zeros((sh, pw), dtype=np.float32)
                np.add.at(acc, (ys, np.broadcast_to(np.arange(pw), ys.shape)), 1.0)
                gain_w = 6.0 / max(1.0, float(h_in) ** 0.5)
                intens = np.clip(acc * gain_w, 0.0, 1.0)
                for ch_i in range(3):
                    canvas[:, col_base : col_base + pw, ch_i] = np.clip(
                        canvas[:, col_base : col_base + pw, ch_i] + intens * colors[ci][ch_i], 0.0, 1.0
                    )

        if scope_mode == "histogram only":
            draw_hist(8, sw - 8)
        elif scope_mode == "rgb parade only":
            draw_parade(8, sw - 8)
        else:
            mid = sw // 2
            draw_hist(8, mid - 6)
            canvas[:, mid - 1 : mid + 1, :] = 0.22
            draw_parade(mid + 6, sw - 8)

        scope_tensor = torch.from_numpy(canvas).unsqueeze(0)
        report = json.dumps(
            {
                "frame": fi,
                "frames_total": b,
                "resolution": [w_in, h_in],
                "min": round(mn, 5),
                "max_peak": round(peak, 5),
                "hdr_headroom_ev": hdr_stops,
                "clipped_white_pct": clipped_hi_pct,
                "crushed_black_pct": crushed_lo_pct,
                "channels": ch_stats,
            },
            indent=2,
        )
        return (image, scope_tensor, report)


NODE_CLASS_MAPPINGS = {
    "OlmImageAdjustC2C": OlmImageAdjustC2C,
    "OlmCurveEditorC2C": OlmCurveEditorC2C,
    "OlmLUTProC2C": OlmLUTProC2C,
    "OlmHistogramScopeC2C": OlmHistogramScopeC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OlmImageAdjustC2C": "Image Adjust Pro (Olm/C2C)",
    "OlmCurveEditorC2C": "Curve Editor Pro (Olm/C2C)",
    "OlmLUTProC2C": "3D LUT Pro (Olm/C2C)",
    "OlmHistogramScopeC2C": "Scopes & Histogram Pro (Olm/C2C)",
}
