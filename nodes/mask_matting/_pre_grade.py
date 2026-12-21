"""L9.535 (Neon 2026-12-14 18:14): analysis-only Nuke-style Pre-Key Grade for MaskOpsMEC.

The graded copy of the plate is what the Pass 1 segmenter, the Pass 2 protect segmenter and the Pass 3 matter see;
foreground / preview / despill / clean_foreground stay on the ORIGINAL plate. ``"off"`` returns ``None`` (no copy,
bit-identical outputs).

Modes (``pre_grade_mode``):
  auto_clip_normalize  ONE clip-wide exposure / contrast: luma 1st-99th percentile stretch + a gamma that puts the
                       mean luma at ~0.45, measured over up to 16 evenly sampled frames. Never per frame (that
                       would flicker).
  manual               Nuke Grade: out = clamp((gain * (x + lift)) ** (1 / gamma), 0, 1), then saturation
                       around Rec.709 luma.
  auto_plus_manual     auto first, then manual on top.

Image quality: NOT VERIFIED (no GPU A/B yet); experimental.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import torch

GRADE_MODES = ("off", "auto_clip_normalize", "manual", "auto_plus_manual")
NAMES = ("pre_grade_mode", "pre_lift", "pre_gamma", "pre_gain", "pre_saturation")
TARGET_MEAN = 0.45
_SAMPLE_FRAMES = 16
_SAMPLE_PIXELS = 1 << 20
_LUMA = (0.2126, 0.7152, 0.0722)


def appended_inputs() -> Dict[str, Any]:
    sec: Dict[str, Any] = {}   # c2c_section "Pre-Key Grade" is applied by node._SECTIONS (one place)
    return {
        "pre_grade_mode": (list(GRADE_MODES), {
            "default": "off", **sec,
            "tooltip": "Analysis-only pre-key grade (experimental): the segmenter, the protect pass and the matter "
                       "see a graded copy; foreground / preview / clean_foreground keep the original plate. "
                       "auto_clip_normalize = one clip-wide 1-99% stretch + mean-luma gamma (never per frame); "
                       "manual = Nuke Grade lift/gamma/gain + saturation; auto_plus_manual = both. off = as before.",
        }),
        "pre_lift": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.01, **sec,
                               "tooltip": "Pre-key grade lift (added before gain)."}),
        "pre_gamma": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 4.0, "step": 0.05, **sec,
                                "tooltip": "Pre-key grade gamma (out = x ** (1 / gamma); > 1 brightens mids)."}),
        "pre_gain": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 4.0, "step": 0.05, **sec,
                               "tooltip": "Pre-key grade gain (multiplier)."}),
        "pre_saturation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05, **sec,
                                     "tooltip": "Pre-key grade saturation around Rec.709 luma (1 = unchanged)."}),
    }


def _luma(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] < 3:
        return x[..., 0]
    return x[..., 0] * _LUMA[0] + x[..., 1] * _LUMA[1] + x[..., 2] * _LUMA[2]


def clip_stats(img: torch.Tensor) -> Dict[str, float]:
    """Clip-wide p1 / p99 / gamma from up to 16 evenly spaced frames (one set for the whole clip)."""
    B = int(img.shape[0])
    idx = torch.linspace(0, B - 1, steps=min(B, _SAMPLE_FRAMES)).round().long().unique()
    y = _luma(img[idx, ..., :3].float()).reshape(-1)
    if y.numel() > _SAMPLE_PIXELS:
        step = int(math.ceil(y.numel() / _SAMPLE_PIXELS))
        y = y[::step]
    p1, p99 = (float(v) for v in torch.quantile(y.cpu(), torch.tensor([0.01, 0.99])))
    if p99 - p1 < 1e-3:
        p1, p99 = 0.0, 1.0
    yn = ((y - p1) / (p99 - p1)).clamp(0, 1)
    mean = float(yn.mean())
    g = 1.0
    if 1e-3 < mean < 0.999:
        g = max(0.4, min(2.5, math.log(TARGET_MEAN) / math.log(mean)))   # yn ** g has mean ~0.45
    return {"p1": p1, "p99": p99, "mean_before": float(y.mean()), "auto_gamma_pow": g, "frames_sampled": int(idx.numel())}


def _auto(x: torch.Tensor, st: Dict[str, float]) -> torch.Tensor:
    return (((x - st["p1"]) / (st["p99"] - st["p1"])).clamp(0, 1)) ** st["auto_gamma_pow"]


def _manual(x: torch.Tensor, lift: float, gamma: float, gain: float, sat: float) -> torch.Tensor:
    y = (gain * (x + lift)).clamp(min=0.0) ** (1.0 / max(float(gamma), 1e-6))
    y = y.clamp(0, 1)
    if sat != 1.0 and y.shape[-1] >= 3:
        l = _luma(y).unsqueeze(-1)
        y = (l + sat * (y - l)).clamp(0, 1)
    return y


def make_grade(image: torch.Tensor, mode: str, lift: float = 0.0, gamma: float = 1.0, gain: float = 1.0,
               saturation: float = 1.0) -> Tuple[Optional[Callable[[torch.Tensor], torch.Tensor]],
                                                Optional[Dict[str, Any]]]:
    """L9.577: the clip's grade as a pointwise function. The clip statistics are measured ONCE here (clip_stats, as
    apply always did) and captured; ``fn(x)`` grades any [..., 3] float tensor on any device with those constants
    (_auto / _manual are per pixel), so a source-space clean plate graded by ``fn`` equals the graded clip's
    background exactly. Returns (fn, info) with ``info`` = apply's info without ``mean_luma_after``; (None, None) for
    "off"."""
    mode = str(mode or "off")
    if mode not in GRADE_MODES:
        raise ValueError(f"pre_grade_mode {mode!r} is not one of {', '.join(GRADE_MODES)}.")
    if mode == "off" or not isinstance(image, torch.Tensor) or image.ndim != 4:
        return None, None
    info: Dict[str, Any] = {"mode": mode, "applies_to": ["pass1_segmenter", "pass2_protect", "pass3_matter"],
                            "original_kept_for": ["foreground", "preview", "despill", "clean_foreground"],
                            "image_quality": "NOT VERIFIED (experimental)"}
    st: Optional[Dict[str, float]] = None
    if mode in ("auto_clip_normalize", "auto_plus_manual"):
        st = clip_stats(image[..., :3].float())
        info["auto"] = {k: round(v, 5) if isinstance(v, float) else v for k, v in st.items()}
    man = None
    if mode in ("manual", "auto_plus_manual"):
        man = (float(lift), float(gamma), float(gain), float(saturation))
        info["manual"] = {"lift": man[0], "gamma": man[1], "gain": man[2], "saturation": man[3]}

    def fn(x: torch.Tensor) -> torch.Tensor:
        y = x
        if st is not None:
            y = _auto(y, st)
        if man is not None:
            y = _manual(y, *man)
        return y

    return fn, info


def apply(image: torch.Tensor, mode: str, lift: float = 0.0, gamma: float = 1.0, gain: float = 1.0,
          saturation: float = 1.0) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    """(graded BHWC copy, info summary); (None, None) for "off". Alpha channels (if any) are passed through.
    L9.577: the grade itself is make_grade's function (same operations in the same order: values unchanged)."""
    fn, info = make_grade(image, mode, lift, gamma, gain, saturation)
    if fn is None:
        return None, None
    out = fn(image[..., :3].float()).to(image.dtype)
    if image.shape[-1] > 3:
        out = torch.cat([out, image[..., 3:]], dim=-1)
    info["mean_luma_after"] = round(float(_luma(out[..., :3].float()).mean()), 5)
    return out, info


def signature(mode, lift, gamma, gain, saturation) -> str:
    return f"{mode}|{float(lift)}|{float(gamma)}|{float(gain)}|{float(saturation)}"
