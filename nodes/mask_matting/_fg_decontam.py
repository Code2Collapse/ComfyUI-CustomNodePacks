"""MaskOpsMEC foreground colour decontamination (L9.530 c, 2026-12-14).

Appends one IMAGE output, ``clean_foreground``: the premultiplied foreground F * alpha, where F is the foreground
colour re-estimated at the soft edge so the old background's colour does not ride along into a new comp.

Modes (``fg_decontam``):
    off                  clean_foreground = the existing ``foreground`` output (same tensor; nothing computed)
    blur_fusion          F from blur-fusion FG estimation (_foreground.estimate_foreground, Forte & Pitie 2021)
    blur_fusion_despill  blur_fusion, then a backing-colour spill limiter on F inside the edge band: the backing
                         channel (green / blue, measured from the clear background, alpha < 0.05) is clamped to
                         the mean of the other two channels, scaled by ``fg_despill_strength``.

Experimental: no A/B image-quality evidence yet. Opaque pixels (alpha = 1) keep the plate exactly in blur_fusion.

License: Apache-2.0 (this file).
"""
from __future__ import annotations

import json
from typing import Any, Dict, Sequence

import numpy as np
import torch

from .._value_range import value_range
from ._foreground import estimate_foreground

try:  # L9.530 c follow-up: Stop button between frames (no-op without ComfyUI)
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

DECONTAM_MODES = ("off", "blur_fusion", "blur_fusion_despill")


def backing_channel(image: np.ndarray, alpha: np.ndarray) -> int:
    """1 (green) or 2 (blue): whichever dominates the clear background (alpha < 0.05). Green when unsure."""
    bg = alpha < 0.05
    if int(bg.sum()) < 16:
        return 1
    m = image[bg][:, :3].mean(0)
    return 2 if float(m[2]) > float(m[1]) else 1


def despill(fg: np.ndarray, alpha: np.ndarray, channel: int, strength: float) -> np.ndarray:
    """Clamp the backing channel to the mean of the other two where alpha < 1 (edge band + background)."""
    others = [c for c in (0, 1, 2) if c != channel]
    limit = 0.5 * (fg[..., others[0]] + fg[..., others[1]])
    ch = fg[..., channel]
    excess = np.maximum(ch - limit, 0.0) * float(np.clip(strength, 0.0, 1.0))
    excess = np.where(alpha >= 1.0 - 1e-6, 0.0, excess)
    out = fg.copy()
    out[..., channel] = ch - excess
    return out


def clean_foreground(image_bhwc: torch.Tensor, alpha_bhw: torch.Tensor, mode: str,
                     despill_strength: float = 1.0, radii: Sequence[int] = (90, 6)):
    """(B,H,W,C) image + (B,H,W) alpha -> ((B,H,W,3) premultiplied clean foreground, note dict)."""
    img = image_bhwc[..., :3].float().cpu().numpy()
    a = alpha_bhw.float().cpu().clamp(0, 1).numpy()
    frames = []
    chans = []
    for i in range(img.shape[0]):
        _ic_check()
        f = estimate_foreground(img[i], a[i], radii)
        if mode == "blur_fusion_despill":
            ch = backing_channel(img[i], a[i])
            chans.append("green" if ch == 1 else "blue")
            f = despill(f, a[i], ch, despill_strength)
        frames.append(np.clip(f, *value_range(img[i])) * a[i][..., None])   # L9.655: the plate's own range
    out = torch.from_numpy(np.stack(frames).astype(np.float32))
    note: Dict[str, Any] = {"mode": mode, "method": "blur fusion (Forte & Pitie 2021)", "experimental": True}
    if chans:
        note["backing"] = sorted(set(chans))
        note["despill_strength"] = float(despill_strength)
    return out, note


def append_output(out: Sequence[Any], image_bhwc: torch.Tensor, mode: str, despill_strength: float = 1.0):
    """Return (out_with_info, clean_foreground). ``off`` = (out unchanged, out[18] itself)."""
    mode = str(mode or "off")
    if mode not in DECONTAM_MODES:
        raise ValueError(f"fg_decontam {mode!r} is not one of {', '.join(DECONTAM_MODES)}.")
    if mode == "off":
        return out, out[18]
    alpha = out[1]
    if (not isinstance(alpha, torch.Tensor) or alpha.ndim != 3
            or tuple(alpha.shape) != tuple(image_bhwc.shape[:3])):
        return out, out[18]
    fg, note = clean_foreground(image_bhwc, alpha, mode, despill_strength)
    out = list(out)
    if isinstance(out[7], str):
        try:
            info = json.loads(out[7])
            if isinstance(info, dict):
                info["fg_decontam"] = note
                out[7] = json.dumps(info, default=str)
        except Exception:  # noqa: BLE001
            pass
    return tuple(out), fg.to(out[18].dtype) if isinstance(out[18], torch.Tensor) else fg
