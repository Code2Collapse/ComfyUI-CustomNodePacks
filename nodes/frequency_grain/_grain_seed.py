# PORTED FROM: https://github.com/ausboss/ComfyUI-AusBoss nodes/_grain_helpers.py @ d16aec5 (MIT, (c) 2026 ausboss):
# frame_seed, tone_weight (the "midtone" response). The noise fields, the log-space grain, the stock looks and the
# per-frame HDR rule are C2C's own (L9.589 U2, docs/design/L9.589/up.md).
"""Film Grain's added modes: stock looks, one seed per frame, grain in stops for scene-linear plates."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from . import _ops

FRAME_STEP = 0x9E3779B97F4A7C15          # spreads frame numbers over the seed range (64-bit golden ratio)
SEED_RANGE = 1 << 64
STOPS_PER_DISPLAY = 6.7                  # slope of the sRGB curve at 18 % grey: 1 display unit is about 6.7 stops
STOCK_CUSTOM = "custom (as before)"
SEED_MODES = ("batch (as before)", "per frame (split-safe)")
GRAIN_SPACES = ("display (as before)", "log (scene-linear plates)")

_SHADOW = ("shadow", 0.25)
# Looks chosen by eye, not measurements of a commercial film stock.
FILM_STOCKS: Dict[str, Dict[str, Any]] = {
    "35mm fine (ISO 50 daylight look)":
        {"amount": 10.0, "size": 8.0, "roughness": 35.0, "color": 15.0, "response": ("midtone", 0.35)},
    "35mm medium (ISO 250 look)":
        {"amount": 18.0, "size": 14.0, "roughness": 45.0, "color": 20.0, "response": ("midtone", 0.30)},
    "35mm fast (ISO 500 tungsten look)":
        {"amount": 28.0, "size": 22.0, "roughness": 55.0, "color": 25.0, "response": _SHADOW},
    "16mm (ISO 250 look)":
        {"amount": 32.0, "size": 30.0, "roughness": 60.0, "color": 25.0, "response": ("midtone", 0.25)},
    "16mm pushed (+1 stop look)":
        {"amount": 45.0, "size": 34.0, "roughness": 70.0, "color": 30.0, "response": _SHADOW},
    "Super 8 look":
        {"amount": 55.0, "size": 45.0, "roughness": 75.0, "color": 35.0, "response": ("flat", 1.0)},
    "B&W classic (ISO 400 look)":
        {"amount": 30.0, "size": 22.0, "roughness": 55.0, "color": 0.0, "response": ("midtone", 0.20)},
    "B&W pushed (ISO 1600 look)":
        {"amount": 50.0, "size": 30.0, "roughness": 75.0, "color": 0.0, "response": _SHADOW},
    "digital cinema noise (subtle)":
        {"amount": 8.0, "size": 2.0, "roughness": 20.0, "color": 40.0, "response": _SHADOW},
}


def frame_seed(seed: int, frame: int, moving: bool) -> int:
    """The seed of one frame's grain: the node's seed, or with `moving` one per frame."""
    return (int(seed) + (int(frame) * FRAME_STEP if moving else 0)) % SEED_RANGE


def log_luma(y: torch.Tensor) -> torch.Tensor:
    """Scene-linear brightness as 0..1 over 16 stops: 18 % grey = 0.5."""
    return ((torch.log2(y.clamp_min(1e-6) / 0.18) + 8.0) / 16.0).clamp(0.0, 1.0)


def tone_response(kind: str, floor: float, y: torch.Tensor) -> torch.Tensor:
    if kind == "midtone":
        return floor + (1.0 - floor) * 4.0 * y * (1.0 - y)
    if kind == "shadow":
        return floor + (1.0 - floor) * (1.0 - y).clamp_min(0.0) ** 1.5
    if kind == "flat":
        return torch.ones_like(y)
    raise ValueError(f"Film Grain: unknown tone response {kind!r}.")


def _frame_noise(seed: int, fine: Tuple[int, int], coarse: Tuple[int, int]):
    """One frame's noise on the CPU, so it is the same on every device. Fine first, then coarse."""
    gen = torch.Generator("cpu").manual_seed(seed)
    return torch.randn(1, 3, *fine, generator=gen), torch.randn(1, 3, *coarse, generator=gen)


def grain_extended(
    image: torch.Tensor, amount: float, size: float, roughness: float, color: float, seed: int, animate: bool,
    mask: Optional[torch.Tensor], device: Optional[torch.device],
    response: Optional[Tuple[str, float]], per_frame_seed: bool, frame_offset: int, log_space: bool,
):
    """film_grain with any of the new modes on. (image, notes)."""
    b, h, w, c = image.shape
    dev = device or image.device
    strength = max(0.0, amount) / 100.0 * _ops._GRAIN_MAX_AMOUNT
    if strength <= 0.0:
        return image.clone(), ["amount 0 — input unchanged"]
    color01 = min(max(color, 0.0), 100.0) / 100.0
    rough = min(max(roughness, 0.0), 100.0) / 100.0 * _ops._GRAIN_ROUGH_MAX
    notes = [f"amount {amount:.1f} size {size:.1f} roughness {roughness:.1f} color {color:.1f}",
             f"animate {'on' if animate else 'off'} seed {int(seed)}"]

    mask_full = None
    if mask is not None:
        mm = mask if mask.dim() == 3 else mask.unsqueeze(0)
        mask_full = _ops.resize_mask(mm.to(dev), w, h).clamp(0.0, 1.0)
        notes.append(f"mask applied coverage {_ops._mask_coverage(mask_full):.1f}%")
        if mask_full.shape[0] < b:
            notes.append(f"mask batch {mask_full.shape[0]} < image batch {b}; extra frames reuse the last mask")
    else:
        notes.append("no mask")

    scale = 1.0 + min(max(size, 0.0), 100.0) / 100.0 * _ops._GRAIN_SIZE_SCALE_MAX
    fine_hw = (max(1, round(h / scale)), max(1, round(w / scale)))
    cs = scale * _ops._GRAIN_COARSE_MULT
    coarse_hw = (max(1, round(h / cs)), max(1, round(w / cs)))
    notes.append(f"grain field {fine_hw[1]}x{fine_hw[0]} coarse {coarse_hw[1]}x{coarse_hw[0]}")

    fine = coarse = None
    if per_frame_seed:
        if animate:
            notes.append(f"one seed per frame, first frame is number {int(frame_offset)} of the shot")
        else:
            notes.append("one seed for all frames (animate off)"
                         + ("; frame_offset is not used" if frame_offset else ""))
            fine, coarse = (t.to(dev) for t in _frame_noise(frame_seed(seed, 0, False), fine_hw, coarse_hw))
    else:                                                     # the same draws as the original mode
        n = b if animate else 1
        gen = torch.Generator(device=dev).manual_seed(int(seed) & 0xffffffffffffffff)
        fine = torch.randn(n, 3, *fine_hw, generator=gen, device=dev)
        coarse = torch.randn(n, 3, *coarse_hw, generator=gen, device=dev)

    nc = 3 if c >= 3 else 1                                   # a 1-channel picture gets the shared grain
    whole_hdr = False
    if log_space:
        notes.append(f"grain in stops for scene-linear values ({STOPS_PER_DISPLAY} stops per display unit, matched "
                     "at 18 % grey); not clamped")
    elif not per_frame_seed:
        whole_hdr = bool(image[..., :nc].min() < 0.0) or bool(image[..., :nc].max() > 1.0)
    cw = torch.tensor(_ops._GRAIN_CHANNEL_W, device=dev, dtype=torch.float32)
    weights = (cw / cw.pow(2).mean().sqrt()).view(1, 1, 1, 3)
    out = image.clone()
    hdr_frames = 0

    for s in range(0, b, _ops._GRAIN_FRAME_CHUNK):
        _ops._ic_check()
        e = min(b, s + _ops._GRAIN_FRAME_CHUNK)
        if per_frame_seed and animate:
            drawn = [_frame_noise(frame_seed(seed, frame_offset + i, True), fine_hw, coarse_hw) for i in range(s, e)]
            f_part = torch.cat([d[0] for d in drawn]).to(dev)
            c_part = torch.cat([d[1] for d in drawn]).to(dev)
        else:
            idx = slice(s, e) if animate else slice(0, 1)
            f_part, c_part = fine[idx], coarse[idx]
        field = F.interpolate(f_part, size=(h, w), mode="bilinear", align_corners=False) * (1.0 - rough)
        field = field + F.interpolate(c_part, size=(h, w), mode="bilinear", align_corners=False) * rough
        field = field.permute(0, 2, 3, 1)
        field = field / field.reshape(field.shape[0], -1).std(dim=1).clamp_min(1e-5).view(-1, 1, 1, 1)
        mono = field[..., 1:2]
        grain = mono if nc == 1 else mono * (1.0 - color01) + field * weights * color01
        grain = grain * strength
        if mask_full is not None:
            pick = torch.arange(s, e, device=dev).clamp(max=mask_full.shape[0] - 1)
            grain = grain * mask_full[pick].unsqueeze(-1)

        x = out[s:e, :, :, :nc].to(dev).float()
        luma = _ops.luminance_rgb(x).unsqueeze(-1) if nc == 3 else x
        y = log_luma(luma) if log_space else luma.clamp(0.0, 1.0)
        if log_space:
            hdr = None
        elif per_frame_seed:                                  # decided by the frame alone, so a split changes nothing
            flat = x.reshape(e - s, -1)
            hdr = ((flat.amin(1) < 0.0) | (flat.amax(1) > 1.0)).view(-1, 1, 1, 1)
        else:
            hdr = torch.full((e - s, 1, 1, 1), whole_hdr, device=dev)
        if response is not None:
            weight = tone_response(response[0], float(response[1]), y)
        else:
            weight = _ops._smoothstep(0.0, _ops._GRAIN_ROLLOFF, y)
            top = _ops._smoothstep(0.0, _ops._GRAIN_ROLLOFF, 1.0 - y)
            weight = weight * (top if hdr is None else torch.where(hdr, torch.ones_like(top), top))
        if log_space:
            res = torch.where(x > 0.0, x * torch.exp2(STOPS_PER_DISPLAY * grain * weight), x)
        else:
            res = x + grain * weight
            res = torch.where(hdr, res, res.clamp(0.0, 1.0))
            hdr_frames += int(hdr.sum())
        out[s:e, :, :, :nc] = res.to(device=out.device, dtype=out.dtype)
    if hdr_frames:
        notes.append(f"HDR input: {hdr_frames} of {b} frame(s) not clamped")
    return out, notes


__all__ = ["FILM_STOCKS", "GRAIN_SPACES", "SEED_MODES", "STOCK_CUSTOM", "STOPS_PER_DISPLAY", "frame_seed",
           "grain_extended", "log_luma", "tone_response"]
