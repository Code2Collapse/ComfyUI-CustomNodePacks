"""Foreground colour estimation from an image and its soft alpha (L9.398 batch M, 2026-12-01).

A matte gives HOW MUCH of each edge pixel is foreground; compositing over a new background also needs WHAT COLOUR
that foreground is. In hair, beads, threads and motion-blurred edges the plate pixel is a mix I = a*F + (1-a)*B, so
using I as the foreground drags the old background's colour onto the new one (a fringe / halo).

Method: "blur fusion" (M. Forte, F. Pitie, "Approximate Fast Foreground Colour Estimation", ICIP 2021), written
here from the paper's equations - no code copied:
    F_hat = blur(I * a) / blur(a)              (local foreground colour)
    B_hat = blur(I * (1 - a)) / blur(1 - a)    (local background colour)
    F     = F_hat + a * (I - a * F_hat - (1 - a) * B_hat)
run twice, first with a large blur radius, then a small one, the second pass using the first pass's F / B.

License: Apache-2.0 (this file).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .._value_range import SDR_RANGE, value_range

EPS = 1e-5


def _box(x: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1) square window, edges replicated. cv2 when present, else scipy, else a cumulative sum."""
    k = 2 * int(r) + 1
    try:
        import cv2
        return cv2.blur(x.astype(np.float32), (k, k), borderType=cv2.BORDER_REPLICATE)
    except Exception:  # noqa: BLE001
        pass
    try:
        from scipy.ndimage import uniform_filter
        size = (k, k) + ((1,) if x.ndim == 3 else ())
        return uniform_filter(x.astype(np.float32), size=size, mode="nearest")
    except Exception:  # noqa: BLE001
        pad = [(r, r), (r, r)] + ([(0, 0)] if x.ndim == 3 else [])
        p = np.pad(x.astype(np.float64), pad, mode="edge")
        c = p.cumsum(0).cumsum(1)
        c = np.pad(c, [(1, 0), (1, 0)] + ([(0, 0)] if x.ndim == 3 else []))
        h, w = x.shape[:2]
        s = c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]
        return (s / (k * k)).astype(np.float32)


def _pass(img: np.ndarray, a: np.ndarray, f: np.ndarray, b: np.ndarray, r: int, lo: float = 0.0, hi: float = 1.0):
    a3 = a[..., None]
    blur_a = _box(a, r)[..., None]
    blur_na = _box(1.0 - a, r)[..., None]
    f_hat = _box(f * a3, r) / (blur_a + EPS)
    b_hat = _box(b * (1.0 - a3), r) / (blur_na + EPS)
    f_new = f_hat + a3 * (img - a3 * f_hat - (1.0 - a3) * b_hat)
    return np.clip(f_new, lo, hi), np.clip(b_hat, lo, hi)


def estimate_foreground(image: np.ndarray, alpha: np.ndarray, radii: Sequence[int] = (90, 6)) -> np.ndarray:
    """(H,W,3) float image + (H,W) alpha 0..1 -> (H,W,3) foreground colour in the image's own range (0..1 for an SDR
    image, L9.655: up to its finite maximum for an HDR one). Where alpha is 0 the value is a
    plausible extension of the nearby foreground (never shown once premultiplied); where alpha is 1 it is the
    image itself. The radii scale with the image: the large pass is capped at a quarter of the short side."""
    img = np.asarray(image, np.float32)[..., :3]
    a = np.clip(np.asarray(alpha, np.float32), 0.0, 1.0)
    if a.shape != img.shape[:2]:
        raise ValueError(f"alpha is {a.shape[1]}x{a.shape[0]} but the image is {img.shape[1]}x{img.shape[0]}.")
    lo, hi = value_range(img)
    limits = () if (lo, hi) == SDR_RANGE else (lo, hi)
    if limits:
        img = np.clip(img, lo, hi)                           # +-inf would turn the blurs into NaN
    short = max(1, min(a.shape))
    f, b = img, img
    for r in radii:
        f, b = _pass(img, a, f, b, max(1, min(int(r), short // 4 or 1)), *limits)
    out = np.where(a[..., None] >= 1.0 - 1e-6, img, f)       # fully opaque pixels keep the plate exactly
    return out.astype(np.float32)
