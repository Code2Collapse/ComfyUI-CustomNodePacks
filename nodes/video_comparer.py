"""VideoComparerC2C — Nuke-grade A/B media comparer.

Replaces ImageComparerMEC. Accepts IMAGE tensors, AUDIO dicts, or uploaded
files of any common type (PNG/JPG/WEBP/TIFF/EXR/HDR/MP4/MOV/MKV/WEBM/GIF/
WAV/MP3/FLAC/OGG/AAC/M4A).

Note on naming: the class was originally ``VideoComparerMEC`` because it
shipped in the MEC pack. Per the project naming rule (MEC = mask-only
nodes, C2C = everything else) it has been renamed to ``VideoComparerC2C``.
The old key ``VideoComparerMEC`` is still registered as an alias so saved
workflows continue to load.

All visualisations are computed server-side in float32 so 8 vs 16 vs 32-bit
precision differences survive. Output is one preview frame per Queue plus
auxiliary tensors (diff mask, scope image, stats).

Modes (single combo, dispatched by `execute`):
    wipe            - vertical wipe at `wipe_position`
    onion           - alpha blend A*(1-α) + B*α
    diff            - amplified |A-B| (gain + gamma + threshold)
    side_by_side    - A | B horizontally
    per_channel     - 4-up grid of R, G, B, luminance diffs
    false_color     - LUT-mapped diff magnitude (viridis/plasma/turbo/...)
    waveform_scope  - luma waveform per column (Nuke 'waveform')
    parade_scope    - RGB waveform parade
    vectorscope     - Cb/Cr scatter
    histogram_scope - per-channel histogram
    bit_depth_crush - quantize A and B to `bit_depth` then diff (proves the
                      precision claim of HDR sources)
    audio_waveform  - waveform of audio_a/b (overlay)
    audio_spectro   - log-mel spectrogram, A on top half, B on bottom
    audio_loudness  - rolling LUFS (pyloudnorm) curve for A and B

No stubs. Every branch is fully implemented.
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
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ._compare_align import MODES as _ALIGN_MODES
from ._is_changed_util import hash_args_and_kwargs

# L9.589 U3 inputs, appended last after A28 (the layout tests read this list)
APPENDED_AFTER_A28 = ("align_b", "save_name")

_MODES = [
    "wipe",
    "onion",
    "diff",
    "side_by_side",
    "per_channel",
    "false_color",
    "waveform_scope",
    "parade_scope",
    "vectorscope",
    "histogram_scope",
    "bit_depth_crush",
    "audio_waveform",
    "audio_spectro",
    "audio_loudness",
    # Client-side dual-<video> synced player. The server emits the
    # A-frame unchanged so the queued preview is still valid; the JS
    # widget swaps the canvas for two real <video> elements wired to a
    # shared transport (play/pause/seek mirrored between them).
    "synced_player",
]

_BIT_DEPTHS = ["8", "10", "12", "16", "32"]
_CHANNELS = ["rgb", "r", "g", "b", "luminance"]
_LUTS = ["viridis", "plasma", "inferno", "magma", "turbo", "hot", "coolwarm"]
_DIFF_MODES = ["absolute", "signed", "luminance"]


# ──────────────────────────────────────────────────────────────────────────
# Colour LUTs (256 entries, sRGB float)
# ──────────────────────────────────────────────────────────────────────────
def _lut_table(name: str) -> np.ndarray:
    """Return a (256,3) float32 LUT in [0,1]. Hand-rolled — no matplotlib dep."""
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    if name == "viridis":
        r = np.clip(0.267004 + x * (0.993248 - 0.267004) * 0.4 + x ** 2 * 0.6, 0, 1)
        g = np.clip(0.004874 + x * 0.95, 0, 1)
        b = np.clip(0.329415 + np.sin(x * math.pi) * 0.4 - x * 0.5, 0, 1)
    elif name == "plasma":
        r = np.clip(0.05 + x ** 0.55, 0, 1)
        g = np.clip(x ** 1.6 * 0.95, 0, 1)
        b = np.clip(0.6 - x * 0.55 + (1 - x) ** 4 * 0.4, 0, 1)
    elif name == "inferno":
        r = np.clip(x ** 0.5, 0, 1)
        g = np.clip((x - 0.3) * 1.6, 0, 1) ** 1.5
        b = np.clip(np.sin(x * math.pi) * 0.6 + (x > 0.85) * (x - 0.85) * 6, 0, 1)
    elif name == "magma":
        r = np.clip(x ** 0.6, 0, 1)
        g = np.clip((x - 0.25) * 1.5, 0, 1)
        b = np.clip(0.3 + np.sin(x * math.pi) * 0.55, 0, 1)
    elif name == "turbo":
        # Polynomial approximation of Google's Turbo
        r = np.clip(0.13572138 + 4.61539260 * x - 42.66032258 * x ** 2 + 132.13108234 * x ** 3
                    - 152.94239396 * x ** 4 + 59.28637943 * x ** 5, 0, 1)
        g = np.clip(0.09140261 + 2.19418839 * x + 4.84296658 * x ** 2 - 14.18503333 * x ** 3
                    + 4.27729857 * x ** 4 + 2.82956604 * x ** 5, 0, 1)
        b = np.clip(0.10667330 + 12.64194608 * x - 60.58204836 * x ** 2 + 110.36276771 * x ** 3
                    - 89.90310912 * x ** 4 + 27.34824973 * x ** 5, 0, 1)
    elif name == "hot":
        r = np.clip(x * 3, 0, 1)
        g = np.clip(x * 3 - 1, 0, 1)
        b = np.clip(x * 3 - 2, 0, 1)
    else:  # coolwarm
        r = np.clip(0.23 + x * 0.77, 0, 1)
        g = np.clip(0.3 + (1 - abs(x - 0.5) * 2) * 0.55, 0, 1)
        b = np.clip(0.77 - x * 0.77, 0, 1)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────
# Frame ops (work on (H,W,3) float32 in [0,1])
# ──────────────────────────────────────────────────────────────────────────
def _luma(img: np.ndarray) -> np.ndarray:
    return (img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722).astype(np.float32)


def _resize_to(img: np.ndarray, h: int, w: int) -> np.ndarray:
    if img.shape[0] == h and img.shape[1] == w:
        return img
    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    out = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
    return out.squeeze(0).permute(1, 2, 0).contiguous().numpy()


def _match_shape(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    return _resize_to(a, h, w), _resize_to(b, h, w)


def _apply_lut(scalar: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """scalar: HxW in [0,1] -> HxWx3 via LUT (256,3)."""
    idx = np.clip((scalar * 255.0).round().astype(np.int32), 0, 255)
    return lut[idx]


def _quantize(img: np.ndarray, bits: int) -> np.ndarray:
    """Quantize float img to N-bit then back to float — proves precision loss."""
    if bits >= 32:
        return img
    levels = (1 << bits) - 1
    return np.round(img * levels) / max(1, levels)


# ──────────────────────────────────────────────────────────────────────────
# Mode implementations — each takes (a, b, params) and returns HxWx3 float32
# ──────────────────────────────────────────────────────────────────────────
def _mode_wipe(a: np.ndarray, b: np.ndarray, pos: float) -> np.ndarray:
    a, b = _match_shape(a, b)
    h, w = a.shape[:2]
    split = int(round(np.clip(pos, 0, 1) * (w - 1)))
    out = a.copy()
    out[:, split:, :] = b[:, split:, :]
    # draw 2px vertical separator
    if 0 <= split < w:
        out[:, max(0, split - 1):split + 1, :] = np.array([1.0, 0.9, 0.2], dtype=np.float32)
    return out


def _mode_onion(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    a, b = _match_shape(a, b)
    alpha = float(np.clip(alpha, 0, 1))
    return a * (1 - alpha) + b * alpha


def _mode_diff(a: np.ndarray, b: np.ndarray, gain: float, gamma: float,
               thr: float, diff_mode: str) -> tuple[np.ndarray, np.ndarray]:
    a, b = _match_shape(a, b)
    if diff_mode == "signed":
        d_signed = (b - a) * 0.5 + 0.5
        mag = np.abs(b - a).mean(axis=-1)
        out = np.clip((d_signed - 0.5) * gain + 0.5, 0, 1)
    elif diff_mode == "luminance":
        d = np.abs(_luma(a) - _luma(b))
        mag = d.copy()
        d = np.where(d < thr, 0.0, d)
        d = np.clip(d * gain, 0, 1) ** (1.0 / max(1e-3, gamma))
        out = np.stack([d, d, d], axis=-1)
    else:  # absolute (default)
        d = np.abs(a - b)
        mag = d.mean(axis=-1)
        d = np.where(d < thr, 0.0, d)
        d = np.clip(d * gain, 0, 1) ** (1.0 / max(1e-3, gamma))
        out = d
    return out.astype(np.float32), mag.astype(np.float32)


def _mode_side_by_side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    h = min(a.shape[0], b.shape[0])
    a = _resize_to(a, h, a.shape[1] * h // max(1, a.shape[0]))
    b = _resize_to(b, h, b.shape[1] * h // max(1, b.shape[0]))
    return np.concatenate([a, b], axis=1)


def _mode_per_channel(a: np.ndarray, b: np.ndarray, gain: float) -> np.ndarray:
    a, b = _match_shape(a, b)
    h, w = a.shape[:2]
    panels = []
    for c, _name in enumerate(["R", "G", "B"]):
        d = np.clip(np.abs(a[..., c] - b[..., c]) * gain, 0, 1)
        panels.append(np.stack([d, d, d], axis=-1))
    dl = np.clip(np.abs(_luma(a) - _luma(b)) * gain, 0, 1)
    panels.append(np.stack([dl, dl, dl], axis=-1))
    top = np.concatenate([panels[0], panels[1]], axis=1)
    bot = np.concatenate([panels[2], panels[3]], axis=1)
    return np.concatenate([top, bot], axis=0)


def _mode_false_color(a: np.ndarray, b: np.ndarray, gain: float, lut_name: str) -> np.ndarray:
    a, b = _match_shape(a, b)
    d = np.clip(np.abs(a - b).mean(axis=-1) * gain, 0, 1)
    return _apply_lut(d, _lut_table(lut_name))


def _mode_waveform_scope(img: np.ndarray, intensity: float = 0.4) -> np.ndarray:
    """Luma waveform: for each column, histogram-stack of pixel luma."""
    h, w = img.shape[:2]
    out_h = 256
    canvas = np.zeros((out_h, w, 3), dtype=np.float32)
    y = _luma(img)
    # bin per column
    rows = (np.clip(y, 0, 1) * (out_h - 1)).astype(np.int32)
    rows = out_h - 1 - rows  # flip so bright at top
    for col in range(w):
        np.add.at(canvas[:, col, 1], rows[:, col], intensity)  # green channel
    canvas = np.clip(canvas, 0, 1)
    return canvas


def _mode_parade_scope(img: np.ndarray, intensity: float = 0.4) -> np.ndarray:
    h, w = img.shape[:2]
    out_h = 256
    sub_w = w
    panels = []
    for c, col_rgb in enumerate(((1, 0.2, 0.2), (0.2, 1, 0.2), (0.2, 0.5, 1))):
        canvas = np.zeros((out_h, sub_w, 3), dtype=np.float32)
        rows = ((1.0 - np.clip(img[..., c], 0, 1)) * (out_h - 1)).astype(np.int32)
        for col in range(sub_w):
            for cc in range(3):
                np.add.at(canvas[:, col, cc], rows[:, col], intensity * col_rgb[cc])
        panels.append(np.clip(canvas, 0, 1))
    return np.concatenate(panels, axis=1)


def _mode_vectorscope(img: np.ndarray, intensity: float = 0.2) -> np.ndarray:
    h, w = img.shape[:2]
    side = 360
    canvas = np.zeros((side, side, 3), dtype=np.float32)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564
    cr = (r - y) * 0.713
    cx = (side // 2 + cb * side * 0.9).astype(np.int32)
    cy = (side // 2 - cr * side * 0.9).astype(np.int32)
    mask = (cx >= 0) & (cx < side) & (cy >= 0) & (cy < side)
    cx, cy = cx[mask], cy[mask]
    flat_idx = (cy * side + cx)
    # Accumulate per channel
    flat = canvas.reshape(-1, 3)
    np.add.at(flat[:, 0], flat_idx, intensity * 0.6)
    np.add.at(flat[:, 1], flat_idx, intensity)
    np.add.at(flat[:, 2], flat_idx, intensity * 0.6)
    canvas = np.clip(flat.reshape(side, side, 3), 0, 1)
    # draw axes
    canvas[side // 2, :, :] = np.maximum(canvas[side // 2, :, :], 0.25)
    canvas[:, side // 2, :] = np.maximum(canvas[:, side // 2, :], 0.25)
    return canvas


def _mode_histogram(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    out_h = 256
    out_w = 512
    canvas = np.zeros((out_h, out_w, 3), dtype=np.float32)
    for c, col in enumerate(((1, 0.3, 0.3), (0.3, 1, 0.3), (0.3, 0.5, 1))):
        hist, _ = np.histogram(img[..., c], bins=out_w, range=(0, 1))
        if hist.max() > 0:
            hist = hist / hist.max()
        for x in range(out_w):
            y = int((1.0 - hist[x]) * (out_h - 1))
            for cc in range(3):
                canvas[y:, x, cc] = np.maximum(canvas[y:, x, cc], col[cc] * 0.7)
    return canvas


def _mode_bit_depth_crush(a: np.ndarray, b: np.ndarray, bits: int, gain: float,
                          lut_name: str) -> tuple[np.ndarray, np.ndarray]:
    a, b = _match_shape(a, b)
    aq = _quantize(a, bits)
    bq = _quantize(b, bits)
    mag = np.abs(aq - bq).mean(axis=-1)
    lut = _lut_table(lut_name)
    vis = _apply_lut(np.clip(mag * gain, 0, 1), lut)
    return vis.astype(np.float32), mag.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────
# Audio modes
# ──────────────────────────────────────────────────────────────────────────
def _audio_to_mono_np(a: torch.Tensor | None) -> Optional[np.ndarray]:
    if a is None:
        return None
    arr = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
    if arr.ndim == 1:
        return arr.astype(np.float32)
    return arr.mean(axis=0).astype(np.float32)


def _mode_audio_waveform(a_wav: Optional[np.ndarray], b_wav: Optional[np.ndarray],
                         out_w: int = 1024, out_h: int = 360) -> np.ndarray:
    canvas = np.zeros((out_h, out_w, 3), dtype=np.float32)
    canvas[out_h // 2, :, :] = 0.25
    for wav, col in ((a_wav, (1.0, 0.5, 0.2)), (b_wav, (0.2, 0.6, 1.0))):
        if wav is None or wav.size == 0:
            continue
        n = wav.size
        step = max(1, n // out_w)
        # min/max envelope per column
        env = wav[: step * out_w].reshape(out_w, step)
        mn = env.min(axis=1)
        mx = env.max(axis=1)
        for x in range(out_w):
            y0 = int(out_h / 2 - mx[x] * (out_h / 2 - 1))
            y1 = int(out_h / 2 - mn[x] * (out_h / 2 - 1))
            y0, y1 = max(0, min(out_h - 1, y0)), max(0, min(out_h - 1, y1))
            if y0 > y1:
                y0, y1 = y1, y0
            canvas[y0:y1 + 1, x, 0] = np.maximum(canvas[y0:y1 + 1, x, 0], col[0])
            canvas[y0:y1 + 1, x, 1] = np.maximum(canvas[y0:y1 + 1, x, 1], col[1])
            canvas[y0:y1 + 1, x, 2] = np.maximum(canvas[y0:y1 + 1, x, 2], col[2])
    return canvas


def _mode_audio_spectro(a_wav: Optional[np.ndarray], b_wav: Optional[np.ndarray],
                        sr_a: int, sr_b: int, n_fft: int = 1024) -> np.ndarray:
    def _spec(wav: Optional[np.ndarray], sr: int) -> np.ndarray:
        if wav is None or wav.size < n_fft:
            return np.zeros((256, 512, 3), dtype=np.float32)
        try:
            import librosa  # type: ignore
        except ImportError:
            # L9.262 (CNP-NODES-1 audit): the scope came back silently black without librosa
            raise RuntimeError("Video Comparer: the audio spectrogram needs the 'librosa' package, which is not "
                               "installed in ComfyUI's Python. Install it (pip install librosa) or pick another "
                               "mode.") from None
        try:
            S = librosa.stft(wav, n_fft=n_fft, hop_length=n_fft // 4)
            mag = np.abs(S)
            mag_db = librosa.amplitude_to_db(mag, ref=np.max)
            mag_db = (mag_db - mag_db.min()) / max(1e-6, (mag_db.max() - mag_db.min()))
            # resize to 256x512 via simple sampling
            return _resize_to(_apply_lut(mag_db, _lut_table("turbo")), 256, 512)
        except Exception:
            return np.zeros((256, 512, 3), dtype=np.float32)
    sa = _spec(a_wav, sr_a)
    sb = _spec(b_wav, sr_b)
    return np.concatenate([sa, sb], axis=0)


def _mode_audio_loudness(a_wav: Optional[np.ndarray], b_wav: Optional[np.ndarray],
                         sr_a: int, sr_b: int) -> np.ndarray:
    out_h, out_w = 360, 1024
    canvas = np.zeros((out_h, out_w, 3), dtype=np.float32)
    canvas[out_h - 1, :, :] = 0.3
    try:
        import pyloudnorm as pyln  # type: ignore
    except ImportError:
        # L9.262 (CNP-NODES-1 audit): the loudness graph came back silently empty without pyloudnorm
        raise RuntimeError("Video Comparer: the loudness graph needs the 'pyloudnorm' package, which is not installed "
                           "in ComfyUI's Python. Install it (pip install pyloudnorm) or pick another mode.") from None
    for wav, sr, col in ((a_wav, sr_a, (1.0, 0.4, 0.2)), (b_wav, sr_b, (0.2, 0.5, 1.0))):
        if wav is None or wav.size < sr * 0.4 or sr <= 0:
            continue
        meter = pyln.Meter(sr)
        win = max(int(sr * 0.4), 4)
        hop = max(int(sr * 0.1), 1)
        vals: list[float] = []
        for i in range(0, wav.size - win, hop):
            chunk = wav[i:i + win]
            try:
                lufs = meter.integrated_loudness(chunk)
                if math.isfinite(lufs):
                    vals.append(lufs)
            except Exception:
                pass
            if len(vals) >= out_w:
                break
        if not vals:
            continue
        arr = np.array(vals, dtype=np.float32)
        # Map -60..0 LUFS to canvas height
        norm = np.clip((arr - (-60.0)) / 60.0, 0, 1)
        for x in range(min(out_w, arr.size)):
            y = int((1.0 - norm[x]) * (out_h - 1))
            for cc in range(3):
                canvas[y:, x, cc] = np.maximum(canvas[y:, x, cc], col[cc] * 0.85)
    return canvas


# ──────────────────────────────────────────────────────────────────────────
# Source resolution: tensor or uploaded file -> (frames Tensor, audio np)
# ──────────────────────────────────────────────────────────────────────────
def _resolve_source(image: Optional[torch.Tensor], audio: Optional[dict],
                    file_name: Optional[str], frame_idx: int):
    """Return (frame_np HWC float32 [0,1], audio_np mono or None, sr int, info str)."""
    if image is not None and image.numel() > 0:
        idx = max(0, min(frame_idx, image.shape[0] - 1))
        frame = image[idx].detach().cpu().numpy().astype(np.float32)
        if frame.shape[-1] == 4:
            frame = frame[..., :3]
        a_np = None
        sr = 0
        if isinstance(audio, dict) and "waveform" in audio:
            wf = audio["waveform"]
            if hasattr(wf, "shape"):
                # Comfy AUDIO: (1, channels, samples)
                if wf.ndim == 3:
                    wf = wf[0]
                a_np = _audio_to_mono_np(wf)
                sr = int(audio.get("sample_rate", 0))
        return frame, a_np, sr, f"tensor frame {idx}/{image.shape[0]}"

    if file_name:
        from ._video_comparer_io import decode_media
        meta = decode_media(file_name)
        a_np = None
        sr = int(meta.get("audio_sr", 0))
        if meta.get("audio") is not None:
            a_np = _audio_to_mono_np(meta["audio"])
        frame = None
        if meta.get("frames") is not None:
            frames = meta["frames"]
            idx = max(0, min(frame_idx, frames.shape[0] - 1))
            frame = frames[idx].numpy().astype(np.float32)
        return frame, a_np, sr, f"{meta['kind']} {os.path.basename(meta['source_path'])} ({meta['frame_count']}f)"

    return None, None, 0, "empty"


# ──────────────────────────────────────────────────────────────────────────
# Node
# ──────────────────────────────────────────────────────────────────────────
class VideoComparerC2C:
    """Universal A/B comparer for image / video / EXR / HDR / audio."""

    @classmethod
    def INPUT_TYPES(cls):
        try:
            from ._video_comparer_io import list_input_media
            files = list_input_media() or [""]
        except Exception:
            files = [""]
        files = [""] + files if "" not in files else files
        # Re-order so the live dual-video player appears first in the combo
        # AND becomes the default — the previous "wipe" default left users
        # with a static canvas and no obvious way to actually play the
        # videos they had loaded. The player gives play/pause, seek,
        # frame-step (1f forward / back), in/out points, loop and per-frame
        # comparison out of the box.
        _modes_ordered = ["synced_player"] + [m for m in _MODES if m != "synced_player"]
        return {
            "required": {
                "mode": (_modes_ordered, {"default": "synced_player",
                    "tooltip":
                        "synced_player: dual <video> player with shared "
                        "transport — play, pause, seek, frame-step (◀ 1f / "
                        "1f ▶), in/out points, loop, playback rate. Use "
                        "this for real-time A/B comparison of two videos. "
                        "Switch to wipe / onion / diff / side_by_side / "
                        "false_color / bit_depth_crush for overlay analysis."}),
                "bit_depth": (_BIT_DEPTHS, {"default": "32",
                    "tooltip": "Quantization for bit_depth_crush mode."}),
                "wipe_position": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "wipe: where the split sits, 0 = all B, 1 = all A (drag on the canvas too)."}),
                "onion_alpha": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "onion: how much of B shows over A."}),
                "diff_gain": ("FLOAT", {"default": 16.0, "min": 1.0, "max": 1024.0, "step": 1.0,
                    "tooltip": "diff / per_channel / false_color: multiply the difference so small changes show "
                               "(16 = a 1/16 difference reads as white)."}),
                "diff_gamma": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.05,
                    "tooltip": "diff: above 1 lifts faint differences, below 1 hides them (applied after the gain)."}),
                "diff_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.001,
                    "tooltip": "diff: differences smaller than this count as none (hides noise / compression)."}),
                "diff_mode": (_DIFF_MODES, {"default": "absolute",
                    "tooltip": "diff: absolute = |A - B| per channel; signed = grey 0.5 is equal, brighter where B is "
                               "brighter; luminance = brightness difference only."}),
                "false_color_lut": (_LUTS, {"default": "turbo",
                    "tooltip": "false_color: the colour ramp the difference is painted with (dark = equal)."}),
                "scope_intensity": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 1.0, "step": 0.05,
                    "tooltip": "Scopes (waveform, parade, vectorscope, histogram): brightness of the traces."}),
                "frame_index": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "Queue-time modes (scopes, diff mask output): which frame to analyse."}),
                "label_a": ("STRING", {"default": "A", "tooltip": "Name shown for A in the viewer and the info."}),
                "label_b": ("STRING", {"default": "B", "tooltip": "Name shown for B in the viewer and the info."}),
            },
            "optional": {
                "image_a": ("IMAGE", {"tooltip": "A: frames from the graph (or pick file_a instead)."}),
                "image_b": ("IMAGE", {"tooltip": "B: frames from the graph (or pick file_b instead)."}),
                "audio_a": ("AUDIO", {"tooltip": "A's audio, for the audio views."}),
                "audio_b": ("AUDIO", {"tooltip": "B's audio, for the audio views."}),
                "file_a": (files, {"default": files[0] if files else "",
                                   "tooltip": "A: a video / image / EXR from the input folder, when image_a is not "
                                              "wired."}),
                "file_b": (files, {"default": files[0] if files else "",
                                   "tooltip": "B: a video / image / EXR from the input folder, when image_b is not "
                                              "wired."}),
                "preview_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip":
                    "Playback rate of the browser preview made from image_a / image_b batches after a run (the "
                    "tensors carry no frame rate). The preview is downscaled to 1280 px and keeps every frame; "
                    "the server-side modes always use the full-precision frames."}),
                # L9.40 (owner 2026-10-23: "give more power to video comparer") - appended
                "image_c": ("IMAGE", {"tooltip": "Optional third clip for the player's 2 x 2 grid."}),
                "image_d": ("IMAGE", {"tooltip": "Optional fourth clip for the player's 2 x 2 grid."}),
                "file_c": (files, {"default": files[0] if files else "",
                                   "tooltip": "C from the input folder, when image_c is not wired."}),
                "file_d": (files, {"default": files[0] if files else "",
                                   "tooltip": "D from the input folder, when image_d is not wired."}),
                "label_c": ("STRING", {"default": "C", "tooltip": "Name shown for C."}),
                "label_d": ("STRING", {"default": "D", "tooltip": "Name shown for D."}),
                "b_offset": ("INT", {"default": 0, "min": -100000, "max": 100000, "tooltip":
                    "B starts this many frames after A (negative: before). The player and the metrics both use it, "
                    "so frame i of A is compared with frame i - b_offset of B."}),
                "metrics": ("BOOLEAN", {"default": True, "tooltip":
                    "Per-frame PSNR, SSIM (luma) and colour difference (CIEDE2000) of A against B, drawn under the "
                    "player's scrubber; click the worst frame to go there. Computed when the node runs."}),
                "align_b": (list(_ALIGN_MODES), {"default": _ALIGN_MODES[0], "c2c_section": "Align / Save", "tooltip":
                    "Line B up with A before comparing, frame by frame, when a model drew it slightly moved, zoomed "
                    "or turned. The measured move is in change_report. Every view and number then uses the lined-up "
                    "B; the image_b output stays the original."}),
                "save_name": ("STRING", {"default": "", "c2c_section": "Align / Save", "tooltip":
                    "File name for pictures saved with the Erase tool. Empty = 'compare'. A folder or file type in "
                    "the name is ignored; files go into ComfyUI's output folder."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING", "IMAGE", "STRING", "IMAGE", "IMAGE")
    RETURN_NAMES = ("preview", "diff_mask", "scope", "info", "annotated", "change_report", "image_a", "image_b")
    OUTPUT_TOOLTIPS = (
        "The comparison picture of the current mode (frame_index).",
        "How different A and B are per pixel (mean over channels, before gain) - threshold it to find changes.",
        "A histogram of A at frame_index (in histogram_scope mode, the same picture as preview).",
        "What was compared, as one plain-text line: mode, bit depth, both sources and the metrics (the JSON report is change_report).",
        "A at frame_index (B's partner frame via b_offset) with the A/B difference painted as a heat map and a red "
        "box around every changed region, labelled with the changed share. A alone when B is missing.",
        "Change report as JSON, for a Save Text node or automation: per A-frame changed share and mean difference, "
        "the significant frames and frame ranges, boxed regions (full-size A pixels) of the worst frames, and a "
        "summary of B, C and D against A (PSNR / SSIM / colour difference / changed share) ranked best first. A "
        "pixel counts as changed above diff_threshold (0 = 0.02, about 5 / 255); a frame is significant when 0.1 % "
        "or more of it changed.",
        "A, passed on unchanged, so the node can sit in the middle of a graph. With file_a instead of a wire: the one "
        "frame that was compared.",
        "B, passed on unchanged (never the lined-up copy of align_b). With file_b instead of a wire: the one frame "
        "that was compared.",
    )
    FUNCTION = "execute"
    CATEGORY = "C2C/Preview"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Nuke-grade A/B comparer for image / video / EXR / audio.\n"
        "• synced_player (default): dual <video> elements share one "
        "transport — play/pause, seek, frame-step ◀ 1f / 1f ▶, in/out "
        "points, loop, playback rate, live FPS. Frame-perfect via "
        "requestVideoFrameCallback.\n"
        "• Overlay modes: wipe, onion, diff, side_by_side, per_channel, "
        "false_color — all render LIVE in the browser, "
        "no Queue needed (drag canvas to wipe, ←/→ to scrub). bit_depth_crush renders on Queue "
        "(an 8-bit browser canvas cannot show a 10-32 bit crush).\n"
        "• Queue-time modes: scopes (waveform/parade/vector/histogram), "
        "audio waveform/spectrogram/loudness.\n"
        "All comparer presets in one node. Switch between them via the "
        "mode combo at any time."
    )

    @classmethod
    def IS_CHANGED(cls, mode, bit_depth, wipe_position, onion_alpha, diff_gain, diff_gamma,
                   diff_threshold, diff_mode, false_color_lut, scope_intensity, frame_index,
                   label_a, label_b, image_a=None, image_b=None, audio_a=None, audio_b=None,
                   file_a="", file_b="", **kwargs):
        if kwargs.get("align_b", _ALIGN_MODES[0]) in (None, _ALIGN_MODES[0]):   # at the default: the same key as before
            kwargs.pop("align_b", None)
        if not kwargs.get("save_name"):
            kwargs.pop("save_name", None)
        return hash_args_and_kwargs(
            mode, bit_depth, wipe_position, onion_alpha, diff_gain, diff_gamma,
            diff_threshold, diff_mode, false_color_lut, scope_intensity, frame_index,
            label_a, label_b, image_a, image_b, audio_a, audio_b, file_a, file_b, **kwargs,
        )

    def execute(self, mode, bit_depth, wipe_position, onion_alpha, diff_gain, diff_gamma,
                diff_threshold, diff_mode, false_color_lut, scope_intensity, frame_index,
                label_a, label_b,
                image_a=None, image_b=None, audio_a=None, audio_b=None,
                file_a="", file_b="", preview_fps=24.0, image_c=None, image_d=None, file_c="", file_d="",
                label_c="C", label_d="D", b_offset=0, metrics=True, align_b=_ALIGN_MODES[0], save_name=""):
        if align_b not in _ALIGN_MODES:
            raise ValueError(f"Video Comparer: align_b must be one of: {', '.join(_ALIGN_MODES)}. Got {align_b!r}.")
        passed_a, passed_b, align_report = image_a, image_b, None
        if align_b != _ALIGN_MODES[0]:
            fa, fb = _frames_of_all(image_a, file_a), _frames_of_all(image_b, file_b)
            if fa is None or fb is None:
                align_report = {"mode": align_b, "reliable": False, "note": "A and B are both needed to line them up"}
            else:
                from ._compare_align import align_batch
                with torch.no_grad():
                    image_b, align_report = align_batch(fa, fb, int(b_offset), align_b, _ic_check)
        self._ab_frames = (None, None)
        # audit (c2c_backend_audit: b_offset ignored in _compute): the metrics and the change report paired A[i] with
        # B[i - b_offset], but the comparison images paired A[i] with B[i]. With an offset and both clips wired, the
        # composite now gets the same aligned pairs (offset 0: unchanged).
        ca, cb, cfi = image_a, image_b, frame_index
        if int(b_offset) and isinstance(image_a, torch.Tensor) and isinstance(image_b, torch.Tensor):
            lo, hi = _pairs(image_a, image_b, int(b_offset))
            if hi > lo:                                 # no overlap: the old pairing; the report says "no overlap"
                ca, cb = image_a[lo:hi], image_b[lo - int(b_offset):hi - int(b_offset)]
                cfi = min(max(int(frame_index) - lo, 0), hi - lo - 1)
        result = self._compute(mode, bit_depth, wipe_position, onion_alpha, diff_gain, diff_gamma,
                               diff_threshold, diff_mode, false_color_lut, scope_intensity, cfi,
                               label_a, label_b, ca, cb, audio_a, audio_b, file_a, file_b)
        # L9.173 (A25 spec 47 / AusBoss Compare 8): annotated difference report + multi-source summary, appended
        try:
            with torch.no_grad():
                annotated, report = _change_report(
                    image_a, image_b, file_a, file_b, int(b_offset), float(diff_threshold), int(frame_index),
                    {"B": (label_b, image_b, file_b, int(b_offset)), "C": (label_c, image_c, file_c, 0),
                     "D": (label_d, image_d, file_d, 0)}, label_a)
        except Exception as exc:  # noqa: BLE001 - the appended report must not take the comparison down: it says so
            if type(exc).__name__ == "InterruptProcessingException":
                raise
            annotated = result[0]
            report = {"error": f"change report failed: {type(exc).__name__}: {exc}"}
        if align_report is not None:
            report["align"] = align_report
        # L9.589 U3: A and B passed through; a file source gives the frame that was compared, never None
        used, self._ab_frames = self._ab_frames, (None, None)
        if align_report is not None and passed_b is None and file_b:           # the file's own frame, not the lined-up one
            fb = _frames_of_all(None, file_b)
            if fb is not None:
                used = (used[0], fb[max(0, min(int(frame_index), int(fb.shape[0]) - 1))].float().numpy())
        ends = tuple(img if isinstance(img, torch.Tensor) else
                     torch.from_numpy(np.array(fr, dtype=np.float32))[None] if fr is not None else torch.zeros(1, 64, 64, 3)
                     for img, fr in zip((passed_a, passed_b), used))
        result = tuple(result) + (annotated, json.dumps(report)) + ends
        # The widget compares LIVE in the browser but could only load files from the input folder, and this node
        # returned no `ui` payload: with image_a / image_b wired (the usual case) it showed nothing, before or
        # after a Queue (A9, L2.26). Hand it previews of the wired tensors and the server-rendered panel.
        ui = {}
        try:
            from ._video_comparer_io import save_preview_png
            prev = {k: _preview(img, k.upper(), preview_fps)
                    for k, img in (("a", image_a), ("b", image_b), ("c", image_c), ("d", image_d))}
            if any(prev.values()):
                ui["c2c_ab"] = [{**prev, "label_a": label_a, "label_b": label_b, "label_c": label_c,
                                 "label_d": label_d, "b_offset": int(b_offset), "fps": float(preview_fps),
                                 **_pixel_refs_of(image_a, image_b)}]
                ab = ui["c2c_ab"][0]
                if "pixel_a" in ab and "pixel_b" in ab:       # full-precision frames of both: Erase / Align can work
                    from ._compare_erase import remember_pair, tidy_save_name
                    name = tidy_save_name(save_name)
                    ab["pair"] = remember_pair(ab["pixel_a"]["token"], ab["pixel_b"]["token"], int(b_offset), name)
                    ab["save_name"] = name
            if metrics:
                m = _metrics(image_a, image_b, file_a, file_b, int(b_offset))
                if m:
                    if report.get("sources"):          # L9.173: C / D against A ride along (the strip shows A/B)
                        m = dict(m, sources=report["sources"], ranking=report.get("ranking", []))
                    ui["c2c_metrics"] = [m]
            panel = save_preview_png(result[0][0].cpu().numpy(), "panel")
            if panel:
                ui["c2c_preview"] = [{**panel, "mode": mode}]
        except Exception as exc:  # noqa: BLE001 - a preview must never fail the run
            import logging
            logging.getLogger("C2C.VideoComparer").warning("browser preview not written: %s", exc)
        return {"ui": ui, "result": result}

    def _compute(self, mode, bit_depth, wipe_position, onion_alpha, diff_gain, diff_gamma,
                 diff_threshold, diff_mode, false_color_lut, scope_intensity, frame_index,
                 label_a, label_b,
                 image_a=None, image_b=None, audio_a=None, audio_b=None,
                 file_a="", file_b=""):

        for name, img in (("image_a", image_a), ("image_b", image_b)):
            if img is not None and (not isinstance(img, torch.Tensor) or img.ndim != 4):
                raise ValueError(
                    f"VideoComparerC2C: {name} must be IMAGE tensor [B,H,W,C], "
                    f"got {type(img).__name__}"
                    + (f" shape {tuple(img.shape)}" if hasattr(img, "shape") else "")
                )

        with torch.no_grad():
            return self._execute_impl(
                mode, bit_depth, wipe_position, onion_alpha, diff_gain, diff_gamma,
                diff_threshold, diff_mode, false_color_lut, scope_intensity, frame_index,
                label_a, label_b, image_a, image_b, audio_a, audio_b, file_a, file_b,
            )

    def _execute_impl(self, mode, bit_depth, wipe_position, onion_alpha, diff_gain, diff_gamma,
                      diff_threshold, diff_mode, false_color_lut, scope_intensity, frame_index,
                      label_a, label_b,
                      image_a=None, image_b=None, audio_a=None, audio_b=None,
                      file_a="", file_b=""):

        a_frame, a_audio, a_sr, a_info = _resolve_source(image_a, audio_a, file_a, frame_index)
        b_frame, b_audio, b_sr, b_info = _resolve_source(image_b, audio_b, file_b, frame_index)
        self._ab_frames = (a_frame, b_frame)

        # Audio-only modes
        if mode == "audio_waveform":
            scope = _mode_audio_waveform(a_audio, b_audio)
            preview = scope.copy()
            mask = np.zeros(scope.shape[:2], dtype=np.float32)
            info = f"audio waveform | A:{a_info} sr={a_sr} | B:{b_info} sr={b_sr}"
            return self._wrap(preview, mask, scope, info)

        if mode == "audio_spectro":
            scope = _mode_audio_spectro(a_audio, b_audio, a_sr, b_sr)
            preview = scope.copy()
            mask = np.zeros(scope.shape[:2], dtype=np.float32)
            info = f"audio spectrogram | A sr={a_sr} | B sr={b_sr}"
            return self._wrap(preview, mask, scope, info)

        if mode == "audio_loudness":
            scope = _mode_audio_loudness(a_audio, b_audio, a_sr, b_sr)
            preview = scope.copy()
            mask = np.zeros(scope.shape[:2], dtype=np.float32)
            info = f"LUFS rolling | A sr={a_sr} | B sr={b_sr}"
            return self._wrap(preview, mask, scope, info)

        # Visual modes require frames
        if a_frame is None and b_frame is None:
            blank = np.zeros((360, 640, 3), dtype=np.float32)
            return self._wrap(blank, np.zeros(blank.shape[:2], np.float32), blank,
                              "VideoComparerC2C: no inputs (provide image_a/b, audio_a/b, or file_a/b)")
        if a_frame is None:
            a_frame = np.zeros_like(b_frame)
        if b_frame is None:
            b_frame = np.zeros_like(a_frame)

        bits = int(bit_depth)
        mag = np.zeros(a_frame.shape[:2], dtype=np.float32)

        if mode == "wipe":
            preview = _mode_wipe(a_frame, b_frame, wipe_position)
        elif mode == "onion":
            preview = _mode_onion(a_frame, b_frame, onion_alpha)
        elif mode == "diff":
            preview, mag = _mode_diff(a_frame, b_frame, diff_gain, diff_gamma, diff_threshold, diff_mode)
        elif mode == "side_by_side":
            preview = _mode_side_by_side(a_frame, b_frame)
        elif mode == "per_channel":
            preview = _mode_per_channel(a_frame, b_frame, diff_gain)
            mag = np.abs(a_frame - b_frame).mean(axis=-1) if a_frame.shape == b_frame.shape else mag
        elif mode == "false_color":
            preview = _mode_false_color(a_frame, b_frame, diff_gain, false_color_lut)
            ar, br = _match_shape(a_frame, b_frame)
            mag = np.abs(ar - br).mean(axis=-1)
        elif mode == "waveform_scope":
            preview = _mode_waveform_scope(a_frame, scope_intensity)
        elif mode == "parade_scope":
            preview = _mode_parade_scope(a_frame, scope_intensity)
        elif mode == "vectorscope":
            preview = _mode_vectorscope(a_frame, scope_intensity)
        elif mode == "histogram_scope":
            preview = _mode_histogram(a_frame)
        elif mode == "bit_depth_crush":
            preview, mag = _mode_bit_depth_crush(a_frame, b_frame, bits, diff_gain, false_color_lut)
        else:
            preview = a_frame

        # Always also produce a 'scope' panel summarising A
        scope = _mode_histogram(a_frame) if mode != "histogram_scope" else preview

        # Stats
        if a_frame.shape == b_frame.shape:
            mse = float(np.mean((a_frame - b_frame) ** 2))
            psnr = float("inf") if mse <= 1e-12 else float(10 * math.log10(1.0 / mse))
            pct = float(np.mean(np.abs(a_frame - b_frame).max(axis=-1) > diff_threshold) * 100.0)
        else:
            psnr, pct = float("nan"), float("nan")
        info = (f"mode={mode} bits={bits} | A:{a_info} | B:{b_info} | "
                f"shape A={a_frame.shape} B={b_frame.shape} | PSNR={psnr:.2f}dB diff%={pct:.3f}")

        return self._wrap(preview, mag, scope, info)

    @staticmethod
    def _wrap(preview: np.ndarray, mask: np.ndarray, scope: np.ndarray, info: str):
        preview_t = torch.from_numpy(np.clip(preview.astype(np.float32), 0, 1))[None, ...]
        mask_t = torch.from_numpy(np.clip(mask.astype(np.float32), 0, 1))[None, ...]
        scope_t = torch.from_numpy(np.clip(scope.astype(np.float32), 0, 1))[None, ...]
        return (preview_t, mask_t, scope_t, info)


def _preview(images, tag: str, fps: float):
    """A browser preview of an IMAGE batch: one frame -> PNG; a batch -> a full-length H.264 proxy (<= 1280 px) so
    the player and the metrics strip cover the same frames (L9.40; the old 600-frame cap cut long clips short)."""
    from ._video_comparer_io import save_preview_media
    if images is None or not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0:
        return None
    if images.shape[0] == 1:
        return save_preview_media(images, tag, fps)
    from .c2c_video.save_encode import write_proxy
    out = write_proxy(images, fps, f"compare_{tag}")
    if out is None:                        # longer than the proxy limit: the capped preview, said so
        out = save_preview_media(images, tag, fps)
        if out:
            out["capped"] = True
    else:
        out = dict(out, kind="video", fps=float(fps))
    return out


def _pixel_refs_of(image_a, image_b) -> dict:
    """L9.409: float readout on click. A weak-reference token (no copy) + the true size of each wired IMAGE side, so
    the browser maps a click on the (possibly smaller) preview to the source pixel. Keys: pixel_a / pixel_b."""
    from ._pixel_refs import _pixel_register
    out = {}
    for key, img in (("pixel_a", image_a), ("pixel_b", image_b)):
        if isinstance(img, torch.Tensor) and img.ndim == 4 and img.shape[0] > 0:
            out[key] = {"token": _pixel_register(img), "frames": int(img.shape[0]),
                        "w": int(img.shape[2]), "h": int(img.shape[1])}
    return out


def _frames_of(image, file_name):
    if isinstance(image, torch.Tensor) and image.ndim == 4 and image.shape[0] > 0:
        return image[..., :3]
    if file_name:
        try:
            from ._video_comparer_io import decode_media
            meta = decode_media(file_name)
            fr = meta.get("frames")
            return fr[..., :3] if isinstance(fr, torch.Tensor) and fr.ndim == 4 else None
        except Exception:  # noqa: BLE001 - metrics are extra; a file that does not decode just has none
            return None
    return None


def _frames_of_all(image, file_name):
    """As _frames_of, with alpha kept."""
    if isinstance(image, torch.Tensor) and image.ndim == 4 and image.shape[0] > 0:
        return image
    return _frames_of(None, file_name)


def _metrics(image_a, image_b, file_a, file_b, offset: int) -> dict | None:
    """Per-frame metrics of A against B with B shifted by `offset` frames: A frame i <-> B frame i - offset. Lists are
    indexed by A's frame; frames with no B partner hold None."""
    from ._compare_metrics import frame_metrics
    a, b = _frames_of(image_a, file_a), _frames_of(image_b, file_b)
    if a is None or b is None:
        return None
    na, nb = int(a.shape[0]), int(b.shape[0])
    lo, hi = max(0, offset), min(na, nb + offset)
    if hi <= lo:
        return {"frames": na, "pairs": 0, "offset": offset, "note": "A and B do not overlap at this offset"}
    m = frame_metrics(a[lo:hi], b[lo - offset:hi - offset])
    def full(vals):
        out = [None] * na
        for k, v in enumerate(vals):
            out[lo + k] = round(float(v), 4)
        return out
    return {"frames": na, "pairs": hi - lo, "offset": offset, "first": lo,
            "psnr": full(m["psnr"]), "ssim": full(m["ssim"]), "delta_e": full(m["delta_e"]),
            "worst": {k: lo + v for k, v in m["worst"].items()}, "summary": m["summary"]}


# ──────────────────────────────────────────────────────────────────────────
# L9.173: change report (thresholded change detection, regions, significant frames) + multi-source summary
# ──────────────────────────────────────────────────────────────────────────
_CHANGE_DEFAULT_THR = 0.02          # diff_threshold 0 -> about 5 / 255: below that is codec / dither noise
_SIGNIFICANT_SHARE = 0.001          # a frame with 0.1 % changed pixels or more is significant
_REGION_MIN_SHARE = 0.0005          # regions smaller than 0.05 % of the frame are not boxed
_WORK_SIDE = 256                    # change maps are measured at <= 256 px (long side)
_BOXED_FRAMES = 10                  # regions are listed for the worst frames (+ frame_index)


def _small(x: torch.Tensor) -> torch.Tensor:
    h, w = int(x.shape[1]), int(x.shape[2])
    s = min(1.0, _WORK_SIDE / float(max(h, w)))
    if s >= 1.0:
        return x.float()
    size = (max(1, round(h * s)), max(1, round(w * s)))
    return F.interpolate(x.permute(0, 3, 1, 2).float(), size=size, mode="area").permute(0, 2, 3, 1)


def _pairs(a: torch.Tensor, b: torch.Tensor, offset: int):
    na, nb = int(a.shape[0]), int(b.shape[0])
    lo, hi = max(0, offset), min(na, nb + offset)
    return lo, hi


def _regions(changed: np.ndarray, full_h: int, full_w: int, limit: int = 8) -> list:
    import cv2
    m = cv2.dilate(changed.astype(np.uint8), np.ones((3, 3), np.uint8))
    n, _lab, stats, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    h, w = changed.shape
    sx, sy = full_w / float(w), full_h / float(h)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < _REGION_MIN_SHARE * h * w:
            continue
        out.append({"box_xywh": [int(x * sx), int(y * sy), int(math.ceil(bw * sx)), int(math.ceil(bh * sy))],
                    "share": round(area / float(h * w), 5)})
    out.sort(key=lambda r: -r["share"])
    return out[:limit]


def _ranges(frames: list) -> list:
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def _change_report(image_a, image_b, file_a, file_b, b_offset: int, diff_threshold: float, frame_index: int,
                   sources: dict, label_a: str):
    """(annotated IMAGE [1,H,W,3], report dict). A frame i is paired with B frame i - b_offset (as the metrics)."""
    a = _frames_of(image_a, file_a)
    thr = float(diff_threshold) if diff_threshold and diff_threshold > 0 else _CHANGE_DEFAULT_THR
    report: dict = {"reference": label_a, "threshold": thr, "significant_share": _SIGNIFICANT_SHARE}
    if a is None:
        report["note"] = "no A frames: nothing to compare"
        return torch.zeros(1, 64, 64, 3), report
    a = a.float()
    fi = max(0, min(int(frame_index), int(a.shape[0]) - 1))
    b = _frames_of(image_b, file_b)
    annotated = a[fi:fi + 1, ..., :3].clamp(0, 1).cpu()
    if b is None:
        report["note"] = "no B frames: nothing to compare"
    else:
        b = b.float()
        lo, hi = _pairs(a, b, b_offset)
        report.update({"offset": b_offset, "pairs": max(0, hi - lo), "first": lo})
        if hi <= lo:
            report["note"] = "A and B do not overlap at this offset"
        else:
            if tuple(b.shape[1:3]) != tuple(a.shape[1:3]):
                report["note"] = f"B resized from {int(b.shape[2])}x{int(b.shape[1])} to A's size for the comparison"
            H, W = int(a.shape[1]), int(a.shape[2])
            share, mean_d, maps = [None] * int(a.shape[0]), [None] * int(a.shape[0]), {}
            for s0 in range(lo, hi, 16):
                _ic_check()  # L9.525: Stop button
                s1 = min(hi, s0 + 16)
                sa = _small(a[s0:s1, ..., :3])
                sb = b[s0 - b_offset:s1 - b_offset, ..., :3].float()
                sb = F.interpolate(sb.permute(0, 3, 1, 2), size=tuple(sa.shape[1:3]), mode="area" if
                                   sb.shape[1] >= sa.shape[1] else "bilinear").permute(0, 2, 3, 1)
                d = (sa - sb.to(sa.device)).abs()
                ch = d.amax(-1) > thr
                for k in range(s1 - s0):
                    share[s0 + k] = round(float(ch[k].float().mean()), 6)
                    mean_d[s0 + k] = round(float(d[k].mean()), 6)
                    maps[s0 + k] = ch[k].cpu().numpy()
            paired = [i for i in range(lo, hi)]
            sig = [i for i in paired if share[i] >= _SIGNIFICANT_SHARE]
            worst = sorted(paired, key=lambda i: -share[i])[:_BOXED_FRAMES]
            boxed = sorted(set(worst + ([fi] if lo <= fi < hi else [])))
            report.update({"changed_share": share, "mean_abs_diff": mean_d, "significant_frames": sig,
                           "significant_ranges": _ranges(sig),
                           "worst_frame": max(paired, key=lambda i: share[i]),
                           "regions": {str(i): _regions(maps[i], H, W) for i in boxed if share[i] > 0}})
            if lo <= fi < hi:
                annotated = _annotate(a[fi, ..., :3], b[fi - b_offset, ..., :3], thr, maps[fi], share[fi], fi)
    # multi-source: B / C / D against A on the A timeline (C / D start with A)
    summ, rank = {}, []
    for key, (label, img, fname, off) in sources.items():
        m = _metrics(image_a, img, file_a, fname, off) if (key == "B" or img is not None or fname) else None
        if not m or not m.get("pairs"):
            continue
        x = _frames_of(img, fname)
        ch_mean = None
        if x is not None:
            lo2, hi2 = _pairs(a, x, off)
            if hi2 > lo2:
                sa = _small(a[lo2:hi2, ..., :3])
                sx = F.interpolate(x[lo2 - off:hi2 - off, ..., :3].float().permute(0, 3, 1, 2),
                                   size=tuple(sa.shape[1:3]), mode="bilinear",
                                   align_corners=False).permute(0, 2, 3, 1)
                ch_mean = round(float(((sa - sx.to(sa.device)).abs().amax(-1) > thr).float().mean()), 6)
        summ[key] = {"label": label, "offset": off, "pairs": m["pairs"], "changed_share_mean": ch_mean,
                     **{k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in m["summary"].items()},
                     "worst": m["worst"]}
        rank.append((m["summary"]["psnr"]["mean"], key))
    if summ:
        report["sources"] = summ
        report["ranking"] = [k for _p, k in sorted(rank, key=lambda t: -t[0])]
    return annotated.float().clamp(0, 1), report


def _annotate(fa: torch.Tensor, fb: torch.Tensor, thr: float, changed_small: np.ndarray, share: float,
              idx: int) -> torch.Tensor:
    import cv2
    H, W = int(fa.shape[0]), int(fa.shape[1])
    a = fa.float().cpu().numpy()
    bb = fb.float().cpu()
    if tuple(bb.shape[:2]) != (H, W):
        bb = F.interpolate(bb.permute(2, 0, 1)[None], size=(H, W), mode="bilinear",
                           align_corners=False)[0].permute(1, 2, 0)
    d = np.abs(a - bb.numpy()).max(-1)
    heat = _apply_lut(np.clip(d / (4.0 * thr), 0.0, 1.0), _lut_table("turbo"))
    w = np.clip(d / thr, 0.0, 1.0)[..., None] * 0.6
    out = np.clip(a, 0, 1) * (1.0 - w) * 0.85 + heat * w
    out = np.ascontiguousarray(out.astype(np.float32))
    lw = max(1, round(max(H, W) / 400))
    for r in _regions(changed_small, H, W):
        x, y, bw, bh = r["box_xywh"]
        cv2.rectangle(out, (x, y), (min(W - 1, x + bw), min(H - 1, y + bh)), (1.0, 0.15, 0.15), lw)
    cv5 = int(cv2.__version__.split(".")[0]) >= 5      # its filled font is a blob below 0.55
    fs = max(0.55 if cv5 else 0.35, max(H, W) / 1400.0)
    txt = f"frame {idx}: {share * 100:.2f}% changed"
    # OpenCV 5 putText accepts only CV_8U images. OpenCV 4 drew LINE_AA on a float image as plain
    # LINE_8 (anti-aliasing is 8-bit only), so stamping an 8-bit LINE_8 coverage mask is bit-identical.
    org = (6, int(18 * fs / 0.5))

    def cover(thick: int) -> np.ndarray:
        m = np.zeros((H, W), dtype=np.uint8)
        cv2.putText(m, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, 255, thick, cv2.LINE_8)
        return m

    text = cover(lw)
    if cv5:
        # OpenCV 5 spaces the letters by thickness: a thicker copy would not line up, so grow the text instead
        outline = cv2.dilate(text, np.ones((3, 3), np.uint8), iterations=max(1, (lw + 1) // 2))
    else:
        outline = cover(lw + 2)
    out[outline > 0] = 0.0
    out[text > 0] = 1.0
    return torch.from_numpy(out)[None]


# Back-compat alias: old saved workflows reference "VideoComparerMEC"; map
# that key to the renamed class so they still resolve.
VideoComparerMEC = VideoComparerC2C  # noqa: F841 — export for back-compat imports

NODE_CLASS_MAPPINGS = {
    "VideoComparerC2C": VideoComparerC2C,
    # Legacy "VideoComparerMEC" key intentionally NOT registered here — it
    # would surface as a duplicate entry in the node search palette. Saved
    # workflows that reference the old type are migrated at graph-load time
    # by js/video_comparer_c2c.js (LiteGraph type-rewrite hook).
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VideoComparerC2C": "Video Comparer — Wipe/Diff/Scopes/Audio",
}


# A28 (ORDERS 29, docs/audit/A28/PARAM_CNP_A.md "VideoComparerC2C"): which controls show when, read by js/_c2c_node_layout.js.
# Display only: every input keeps its name, order, type and default, is saved and reaches the node's function as before.
# Each mode's settings from its _mode_* signature; file_a..d are read whenever their image socket is NOT wired
# (every mode, _resolve_source :412-438; C / D by the browser player only).
try:
    from ._layout_decl import declare_layout, merge, sections
except ImportError:  # pragma: no cover - loaded outside the pack
    declare_layout = None
if declare_layout is not None:
    _VC_IMAGES = ["image_a", "image_b", "image_c", "image_d"]
    declare_layout(VideoComparerC2C, merge(sections(Labels=["label_a", "label_b", "label_c", "label_d"],
                                                    Player=["preview_fps", "metrics"]), {
        "bit_depth": {"c2c_show_if": {"mode": ["bit_depth_crush"]}},
        "wipe_position": {"c2c_show_if": {"mode": ["wipe"]}},
        "onion_alpha": {"c2c_show_if": {"mode": ["onion"]}},
        "diff_gain": {"c2c_show_if": {"mode": ["diff", "per_channel", "false_color", "bit_depth_crush"]}},
        "diff_gamma": {"c2c_show_if": {"mode": ["diff"]}},
        "diff_threshold": {"c2c_show_if": {"mode": ["diff"]}},
        "diff_mode": {"c2c_show_if": {"mode": ["diff"]}},
        "false_color_lut": {"c2c_show_if": {"mode": ["false_color", "bit_depth_crush"]}},
        "scope_intensity": {"c2c_show_if": {"mode": ["waveform_scope", "parade_scope", "vectorscope"]}},
        "file_a": {"c2c_hide_if_linked": ["image_a"]},
        "file_b": {"c2c_hide_if_linked": ["image_b"]},
        "file_c": {"c2c_hide_if_linked": ["image_c"]},
        "file_d": {"c2c_hide_if_linked": ["image_d"]},
        "preview_fps": {"c2c_show_if_linked": _VC_IMAGES},
    }))
