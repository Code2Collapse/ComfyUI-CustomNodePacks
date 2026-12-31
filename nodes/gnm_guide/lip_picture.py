"""Where the lips really part, read from the picture. New code.

The landmark model reads an open, bearded or teeth-showing mouth too small (its lower line runs across the lower teeth) and
closed lips about 2 px open. Here the mouth of every frame is straightened, the colours of "inside the mouth" (teeth, dark,
gums) and of the lips / skin round it are learned from this very clip, and the border between them is followed across the
mouth on both lips. Nothing looks at another frame's position, so there is no time lag.
"""
from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import cv2
import numpy as np

from .lips import CONTACT_ROW, LipIndex, across

COLS = 41                       # columns across the mouth
HALF = 60                       # rows to each side of its middle, one row = STEP of the face size
STEP = 1e-3
UP, DOWN = 22, 30               # how far (rows) the border may lie outside the landmark line, upper / lower lip
WIDE = 10                       # a landmark opening of this many rows is surely open: its inside teaches the colours
# vertices of the lips' outer outline, subject's right to left (all are GLR landmarks)
OUTER_UP = (10714, 10716, 10720, 10718, 10732, 10734, 12276, 4606, 4604, 4590, 4592, 4588, 4586)
OUTER_LO = (10729, 10727, 10723, 10721, 10712, 12270, 4584, 4593, 4595, 4599, 4601)
INNER_UP = tuple(CONTACT_ROW[u] for u in (1, 5, 8, 11, 14, 17, 20, 23, 27))
INNER_LO = tuple(CONTACT_ROW[57 - u] for u in range(2, 27, 3))
MIN_SPLIT = 0.75                # share of the training pixels the colours must tell apart, else the picture is not used


class LipPicture(NamedTuple):
    upper: np.ndarray           # (T, pairs) px along `across`: from the landmark to the border on the picture (- = higher)
    lower: np.ndarray           # (T, pairs) px, + = lower
    inside: np.ndarray          # (T,) colour between the lips: > 0 mouth inside, < 0 lip or skin (nan = not measured)
    split: float                # how well the colours were told apart on this clip, 0.5 .. 1


class _Mix:
    """A few Gaussians on colours."""

    def __init__(self, x: np.ndarray, k: int):
        x = x[np.random.default_rng(0).permutation(len(x))[:8000]].astype(np.float32)
        cv2.setRNGSeed(0)
        _c, lab, _m = cv2.kmeans(x, min(k, len(x)), None, (3, 30, 1e-3), 3, cv2.KMEANS_PP_CENTERS)
        self.parts = []
        for j in range(k):
            q = x[lab[:, 0] == j]
            if len(q) >= 20:
                c = np.cov(q.T) + np.diag([0.02, 0.003, 0.003])
                self.parts.append((np.log(len(q) / len(x)) - 0.5 * np.linalg.slogdet(c)[1], q.mean(0), np.linalg.inv(c)))

    def __call__(self, x):
        return np.logaddexp.reduce([w - 0.5 * np.einsum("...i,ij,...j", x - m, ic, x - m) for w, m, ic in self.parts])


def _colour(p: np.ndarray) -> np.ndarray:
    """log brightness, red-green, blue-green (relative to the brightness)."""
    p = p.astype(np.float32) / 255
    y = p.mean(-1) + 0.02
    return np.stack([np.log(y), 2 * (p[..., 0] - p[..., 1]) / y, 2 * (p[..., 2] - p[..., 1]) / y], -1)


def _border(gain: np.ndarray, start: np.ndarray, line: np.ndarray, far: np.ndarray) -> np.ndarray:
    """(T, C) row of the lower end of the mouth inside, by dynamic programming over the columns. gain (T, H, C): colour
    evidence per pixel. The border lies between `start` (the upper lip) and `far` and prefers the shape of `line`."""
    T, H, C = gain.shape
    rows = np.arange(H + 1)
    cs = np.concatenate([np.zeros((T, 1, C), gain.dtype), np.cumsum(gain, 1)], 1)
    r = rows[None, :, None]
    first, last = start[:, None], np.maximum(far, start + 1)[:, None]
    unary = -cs + 0.004 * (r - line[:, None]) ** 2 + 1e6 * ((r < first - 1) | (r > last))
    off = np.arange(-6, 7)
    cost, back = unary[:, :, 0], []
    for k in range(1, C):
        slope = (line[:, k] - line[:, k - 1])[:, None]
        pad = np.pad(cost, ((0, 0), (6, 6)), constant_values=1e7)
        cand = np.stack([pad[:, 6 + o:6 + o + H + 1] + 0.3 * (o + slope) ** 2 for o in off])
        j = cand.argmin(0)
        back.append(j)
        cost = np.take_along_axis(cand, j[None], 0)[0] + unary[:, :, k]
    y = cost.argmin(1)
    out = [y]
    for j in back[::-1]:
        y = y + off[j[np.arange(T), y]]
        out.append(y)
    return np.stack(out[::-1], 1).astype(np.float32)


def straighten(frame_at: Callable[[int], np.ndarray], points: np.ndarray, face: np.ndarray, vertices: np.ndarray, ix: LipIndex,
               n: np.ndarray, check=lambda: None):
    """Mouth pictures (T, 2 HALF + 1, COLS, 3) uint8 with straight columns, the outer / inner / inner / outer lip lines on
    them (T, 4, COLS) in rows, and the column of each pair's upper and lower landmark (T, 2, pairs)."""
    pos = {int(v): i for i, v in enumerate(vertices)}
    need = (OUTER_UP, INNER_UP, INNER_LO, OUTER_LO)
    if not all(v in pos for ids in need for v in ids):
        return None
    lines = [np.array([pos[v] for v in ids]) for ids in need]
    T = len(points)
    pics, curves = np.zeros((T, 2 * HALF + 1, COLS, 3), np.uint8), np.zeros((T, 4, COLS), np.float32)
    cols = np.zeros((T, 2, len(ix.upper)), np.float32)
    for t in range(T):
        check()
        p, st = points[t], STEP * float(face[t])
        ax = np.array([n[t, 1], -n[t, 0]])
        a, b = p[ix.corners[0]], p[ix.corners[1]]
        if (b - a) @ ax < 0:
            ax = -ax
        o = (p[ix.upper].mean(0) + p[ix.lower].mean(0)) / 2
        x0, x1 = (a - o) @ ax, (b - o) @ ax
        xs = np.linspace(x0 + 0.08 * (x1 - x0), x1 - 0.08 * (x1 - x0), COLS)
        for k, ids in enumerate(lines):
            x, y = (p[ids] - o) @ ax, (p[ids] - o) @ n[t]
            s = np.argsort(x)
            curves[t, k] = np.interp(xs, x[s], y[s]) / st + HALF
        for k, ids in enumerate((ix.upper, ix.lower)):
            cols[t, k] = np.interp((p[ids] - o) @ ax, xs, np.arange(COLS))
        ys = (np.arange(-HALF, HALF + 1) * st)[:, None]
        mx, my = o[0] + xs[None] * ax[0] + ys * n[t, 0], o[1] + xs[None] * ax[1] + ys * n[t, 1]
        f = frame_at(t)
        # only the window round the mouth is blurred (a 4K frame is large)
        l, u = max(0, int(mx.min()) - 8), max(0, int(my.min()) - 8)
        w = f[u:max(u + 1, int(my.max()) + 9), l:max(l + 1, int(mx.max()) + 9)]
        if not w.size:
            continue
        w = cv2.GaussianBlur(np.ascontiguousarray(w), (0, 0), max(0.5, 1.3 * st))
        pics[t] = cv2.remap(w, (mx - l).astype(np.float32), (my - u).astype(np.float32), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    return pics, curves, cols


def measure(frame_at: Callable[[int], np.ndarray], points: np.ndarray, face: np.ndarray, vertices: np.ndarray, ix: LipIndex,
            check=lambda: None) -> Optional[LipPicture]:
    """points (T, L, 2), face (T,) in the pixels of the frames given. None: the picture cannot tell on this clip (the mouth
    never opens, or lips and mouth inside have the same colour)."""
    n = across(points, ix)
    got = straighten(frame_at, points, face, vertices, ix, n, check)
    if got is None:
        return None
    pics, cur, cols = got
    x = np.stack([_colour(p) for p in pics])
    r = np.arange(x.shape[1])[None, :, None]
    ou, iu, il, ol = (cur[:, k][:, None] for k in range(4))
    wide = il - iu > WIDE
    up, lo = iu, il
    for turn in range(3):                       # the first borders are the landmarks; then learn again from the found ones
        check()
        inn = wide & (r > up + 1.5) & (r < lo - (1.5 if turn else 0.1 * (il - iu)))
        skin = (r > np.maximum(lo, il + (0 if turn else 0.55 * (ol - il))) + 4) & (r < np.maximum(ol, lo + 12))
        hair = (r < up - 4) & (r > np.minimum(ou, up - 12))
        if min(inn.sum(), skin.sum(), hair.sum()) < 1500:
            return None
        gi = _Mix(x[inn], 6)(x)
        a, b = gi - _Mix(x[skin], 4)(x), gi - _Mix(x[hair], 4)(x)
        split = 0.25 * float((a[inn] > 0).mean() + (a[skin] < 0).mean() + (b[inn] > 0).mean() + (b[hair] < 0).mean())
        if split < MIN_SPLIT:
            return None
        a, b = np.clip(a, -1.2, 2), np.clip(b, -1.2, 2)
        lo = _border(a, iu[:, 0], il[:, 0], np.minimum(il + DOWN, np.maximum(ol - 4, il))[:, 0])[:, None]
        up = _border(b[:, ::-1], (2 * HALF + 1 - il)[:, 0], (2 * HALF + 1 - iu)[:, 0],
                     np.minimum(2 * HALF + 1 - iu + UP, 2 * HALF + 1 - np.minimum(ou + 4, iu))[:, 0])[:, None]
        up = np.minimum(2 * HALF + 1 - up, iu)          # the upper landmarks are never too high on open lips
    st = (STEP * face)[:, None]
    at = lambda d, c: np.stack([np.interp(c[t], np.arange(COLS), cv2.GaussianBlur(d[t][None], (0, 0), 1.5)[0])     # noqa: E731
                                for t in range(len(d))])
    du, dl = at((up - iu)[:, 0].astype(np.float32), cols[:, 0]) * st, at((lo - il)[:, 0].astype(np.float32), cols[:, 1]) * st
    mid = (r >= iu) & (r <= np.maximum(il, iu + 3))
    mid[:, :, :8] = mid[:, :, -8:] = False
    return LipPicture(du.astype(np.float32), dl.astype(np.float32), ((a * mid).sum((1, 2)) / mid.sum((1, 2))).astype(np.float32),
                      split)
