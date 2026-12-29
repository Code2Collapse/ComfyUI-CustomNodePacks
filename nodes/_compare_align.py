"""Video Comparer: line B up with A (shift, zoom + shift, affine). L9.589 U3.

Measured on small brightness copies (phase correlation, then OpenCV's ECC), applied once at full size in float32.
Where B was moved off its edge, A fills the gap. License: Apache-2.0
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import torch

MODES = ("off (as before)", "shift", "zoom + shift", "affine")
_WORK_SIDE = 960                    # measured at this size at most
_MIN_CC = 0.5                       # below this correlation the match is not trusted
_MAX_MOVE = 0.2                     # nor a corner that moves by more than this share of the picture
_SETTLED = 0.05                     # px: less than this everywhere already lines up; B is not resampled


def _gray(x: np.ndarray, hdr: bool) -> np.ndarray:
    y = np.nan_to_num(x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722)
    return ((y / (1.0 + y)) if hdr else y).astype(np.float32)


def _corner_move(m: np.ndarray, w: int, h: int) -> float:
    pts = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], np.float64)
    return float(np.hypot(*(pts @ m.T - pts[:, :2]).T).max())


def measure(a: np.ndarray, b: np.ndarray, mode: str) -> Tuple[np.ndarray, dict]:
    """(2 x 3 matrix from A pixels to B pixels at full size, report). a, b: the same size, H x W x C float."""
    import cv2
    h, w = a.shape[:2]
    eye = np.eye(2, 3, dtype=np.float64)
    bad = {"dx": 0.0, "dy": 0.0, "scale": 1.0, "rot_deg": 0.0, "worst_corner_px": 0.0, "match": 0.0,
           "reliable": False, "moved": False}
    hdr = bool(max(float(np.nanmax(a[..., :3])), float(np.nanmax(b[..., :3]))) > 1.0)
    ga, gb = np.maximum(a[..., :3], 0.0), np.maximum(b[..., :3], 0.0)
    ga, gb = _gray(ga, hdr), _gray(gb, hdr)
    s = min(1.0, _WORK_SIDE / float(max(h, w)))
    sw, sh = max(8, round(w * s)), max(8, round(h * s))
    if s < 1.0:
        ga, gb = (cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA) for g in (ga, gb))
    if min(sw, sh) < 16 or ga.std() < 1e-4 or gb.std() < 1e-4:
        return eye, bad
    (px, py), _ = cv2.phaseCorrelate(ga.astype(np.float64), gb.astype(np.float64), cv2.createHanningWindow((sw, sh), cv2.CV_64F))
    motion = cv2.MOTION_TRANSLATION if mode == "shift" else cv2.MOTION_AFFINE
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7)
    best = None
    for start in ((px, py), (0.0, 0.0)):                      # phase correlation can be fooled by a repeating pattern
        warp = np.array([[1, 0, start[0]], [0, 1, start[1]]], np.float32)
        try:
            cc, warp = cv2.findTransformECC(ga, gb, warp, motion, criteria, None, 5)
        except cv2.error:
            continue
        if np.isfinite(warp).all() and (best is None or cc > best[0]):
            best = (float(cc), warp.astype(np.float64))
    if best is None:
        return eye, bad
    cc, m = best
    fx, fy = w / sw, h / sh                                   # to full size, pixel centres kept
    up = np.array([[fx, 0, (fx - 1) / 2], [0, fy, (fy - 1) / 2], [0, 0, 1]])
    m = (up @ np.vstack([m, [0, 0, 1]]) @ np.linalg.inv(up))[:2]
    centre = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
    moved_to = m[:, :2] @ centre + m[:, 2]
    if mode == "zoom + shift":
        z = (m[0, 0] + m[1, 1]) / 2.0
        m = np.array([[z, 0, moved_to[0] - z * centre[0]], [0, z, moved_to[1] - z * centre[1]]])
    scale = math.sqrt(abs(np.linalg.det(m[:, :2])))
    off = _corner_move(m, w, h)
    rep = {"dx": round(float(moved_to[0] - centre[0]), 3), "dy": round(float(moved_to[1] - centre[1]), 3),
           "scale": round(scale, 5), "rot_deg": round(math.degrees(math.atan2(m[1, 0], m[0, 0])), 4),
           "worst_corner_px": round(off, 3), "match": round(cc, 4),
           "reliable": bool(cc >= _MIN_CC and off <= _MAX_MOVE * max(h, w) and 0.8 <= scale <= 1.25)}
    rep["moved"] = bool(rep["reliable"] and off >= _SETTLED)
    return m, rep


def align_frame(a: np.ndarray, b: np.ndarray, mode: str) -> Tuple[np.ndarray, dict]:
    """(B lined up with A, at A's size and B's channels, report). Unreliable or already in place: B only resized."""
    import cv2
    from .video_comparer import _resize_to
    h, w = a.shape[:2]
    b = np.ascontiguousarray(_resize_to(np.asarray(b, np.float32), h, w))
    m, rep = measure(a, b, mode)
    if not rep["moved"]:
        return b, rep
    c = b.shape[2]
    flags = cv2.WARP_INVERSE_MAP
    if c == 4:                                                # colours weighted by alpha, so clear pixels do not bleed
        b = np.concatenate([b[..., :3] * b[..., 3:], b[..., 3:]], axis=-1)
    out = cv2.warpAffine(b, m, (w, h), flags=cv2.INTER_CUBIC | flags, borderMode=cv2.BORDER_REPLICATE)
    out = np.clip(out, b.min(axis=(0, 1)), b.max(axis=(0, 1)))           # cubic must not invent darker / brighter values
    if c == 4:
        al = out[..., 3:]
        out = np.concatenate([np.where(al > 1e-6, out[..., :3] / np.maximum(al, 1e-6), 0.0), al], axis=-1)
    have = cv2.warpAffine(np.ones((h, w), np.float32), m, (w, h), flags=cv2.INTER_LINEAR | flags,
                          borderMode=cv2.BORDER_CONSTANT)[..., None]
    fill = np.asarray(a, np.float32)
    if fill.shape[2] != c:
        fill = fill[..., :3] if c == 3 else np.concatenate([fill[..., :3], np.ones((h, w, 1), np.float32)], axis=-1)
    return np.where(have >= 0.999, out, fill).astype(np.float32), rep


def align_batch(a: torch.Tensor, b: torch.Tensor, offset: int, mode: str, check=None) -> Tuple[torch.Tensor, dict]:
    """B lined up with A frame by frame (A frame i with B frame i - offset). A single A picture serves every B frame."""
    from .video_comparer import _resize_to
    nb, na = int(b.shape[0]), int(a.shape[0])
    ch = 4 if int(b.shape[3]) == 4 else 3
    out = torch.empty((nb, int(a.shape[1]), int(a.shape[2]), ch), dtype=torch.float32)
    frames: List[dict] = []
    for j in range(nb):
        if check:
            check()
        fb = _rgb(b[j])
        i = j + offset if na > 1 else 0
        if 0 <= i < na:
            done, rep = align_frame(_rgb(a[i]), fb, mode)
            frames.append({"frame": i, **rep})
        else:
            done = _resize_to(fb, int(a.shape[1]), int(a.shape[2]))
        out[j] = torch.from_numpy(done)
    poor = [f["frame"] for f in frames if not f["reliable"]]
    rep = {"mode": mode, "reliable": bool(frames) and not poor, "frames": frames,
           "note": "All numbers in this report are measured after B was lined up with A; where B had no picture, A "
                   "fills in."}
    if poor:
        rep["not_aligned"] = poor
    return out, rep


def _rgb(x: torch.Tensor) -> np.ndarray:
    x = x.detach().float().cpu()
    if x.shape[-1] not in (3, 4):
        x = x[..., :3] if x.shape[-1] > 4 else x[..., :1].expand(-1, -1, 3)
    return np.ascontiguousarray(x.numpy())


__all__ = ["MODES", "align_batch", "align_frame", "measure"]
