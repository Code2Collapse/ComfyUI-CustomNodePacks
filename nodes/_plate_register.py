"""L9.700: match the frames of a moving camera and fill a hole with what other frames show. Not a node.

Used by VFXCleanPlateProC2C (fill_mode = temporal_registered). One plane (homography) per pair of frames: right for a
camera that turns or zooms, and for a flat wall or floor; not for depth. ``plane_error`` measures how far that is off.

Frames come through a function, one at a time, so a 4K clip is never copied. Own code; OpenCV does SIFT and optical flow.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

KEY_EVERY = 10          # frames between key frames
MAX_ERROR_PX = 1.5      # above this a filled area shows double edges
WORK_BYTES = 256 * 2 ** 20   # memory for one band of stacked source pixels


def _norm(H: np.ndarray) -> np.ndarray:
    """Scale to determinant 1. The sign then tells points in front of the camera (w > 0) from points behind it."""
    return H / np.cbrt(np.linalg.det(H))


def _map(H: np.ndarray, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    front = w > 1e-6
    w = np.where(front, w, 1.0)
    return (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w, front


class PlateRegister:
    """get(i) -> frame i, float32 [H, W, 3]; obj(i) -> bool [H, W], True = object, must not be used as plate."""

    def __init__(self, get: Callable[[int], np.ndarray], obj: Callable[[int], np.ndarray], n: int, h: int, w: int,
                 static: bool = False, check: Callable[[], None] = lambda: None):
        self.get, self.obj, self.n, self.h, self.w, self.check = get, obj, n, h, w, check
        self.static = static
        self.long = max(h, w)
        self.win = int(min(31, max(21, self.long // 120))) | 1       # window of the optical flow
        self.H: List[np.ndarray] = [np.eye(3) for _ in range(n)]     # frame i -> first frame of its group
        self.group = [0] * n                                         # frames that could be linked to each other
        self._lk, self._sift = OrderedDict(), OrderedDict()
        self._stretch()
        if not static:
            self._solve()

    # ---- pictures to match on ----
    def _stretch(self) -> None:
        """One log curve for the clip, from its own levels: a plate x20 or x.02 gives the same matching picture."""
        st = max(1, self.long // 480)
        v = []
        for i in np.unique(np.linspace(0, self.n - 1, min(self.n, 8)).round().astype(int)):
            g = self.get(int(i))[::st, ::st].mean(-1)
            v.append(g[np.isfinite(g) & ~self.obj(int(i))[::st, ::st]])
        v = np.concatenate(v)
        if v.size == 0:
            v = np.zeros(1, np.float32)
        lo, mid, hi = (max(0.0, float(q)) for q in np.percentile(v, [0.5, 50.0, 99.5]))
        self.k = max(mid, hi * 1e-3, 1e-30) / 8.0
        self.a = float(np.log1p(lo / self.k))
        self.b = max(float(np.log1p(hi / self.k)) - self.a, 1e-6)
        self.sd = None

    def _grey(self, i: int) -> np.ndarray:
        g = cv2.transform(self.get(i), np.full((1, 3), 1.0 / 3.0, np.float32))
        g = np.nan_to_num(g, copy=False, nan=0.0, posinf=self.k * 1e6, neginf=0.0)
        g = np.log1p(np.maximum(g, 0.0, out=g) / np.float32(self.k))
        return (g - np.float32(self.a)) / np.float32(self.b)

    @staticmethod
    def _keep(store: OrderedDict, i: int, make, size: int = 6):
        if i not in store:
            store[i] = make()
            while len(store) > size:
                store.popitem(last=False)
        store.move_to_end(i)
        return store[i]

    def _blur(self, x: np.ndarray, sigma: float) -> np.ndarray:
        """Wide blur; on large frames at a quarter of the size, where it looks the same and costs 1/10."""
        if self.long <= 1280:
            return cv2.GaussianBlur(x, (0, 0), sigma)
        small = cv2.resize(x, (max(1, self.w // 4), max(1, self.h // 4)), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / 4.0), (self.w, self.h), interpolation=cv2.INTER_LINEAR)

    def _flow_image(self, i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """8-bit picture of the local contrast (an exposure change drops out), its usable area, and the plain 8-bit
        picture for SIFT at 1280 px or less."""
        def make():
            g, ok = self._grey(i), (~self.obj(i)).astype(np.float32)
            s = max(4.0, self.long / 240.0)
            d = cv2.GaussianBlur(g, (0, 0), max(0.8, self.long / 1600.0))
            d -= self._blur(g * ok, s) / np.maximum(self._blur(ok, s), 1e-3)
            if self.sd is None:
                self.sd = max(float(d[ok > 0].std()) if ok.any() else 0.0, 1e-6)
            # the object has its own motion: flat grey here, and no points whose window reaches into it
            d[ok == 0] = 0.0
            m = cv2.erode(ok.astype(np.uint8), np.ones((self.win, self.win), np.uint8))
            q = min(1.0, 1280.0 / self.long)
            if q < 1.0:
                g = cv2.resize(g, (max(1, round(self.w * q)), max(1, round(self.h * q))), interpolation=cv2.INTER_AREA)
            return (np.clip(128.0 + d * (32.0 / self.sd), 0, 255).astype(np.uint8), m,
                    np.clip(g * 255.0, 0, 255).astype(np.uint8))
        return self._keep(self._lk, i, make)

    def _points(self, i: int):
        def make():
            q = min(1.0, 1280.0 / self.long)
            _, m, g = self._flow_image(i)
            if q < 1.0:
                m = cv2.resize(m, g.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            kp, d = cv2.SIFT_create(2000, contrastThreshold=0.02).detectAndCompute(g, m)
            return np.float32([p.pt for p in kp]).reshape(-1, 2) / q, d
        return self._keep(self._sift, i, make)

    # ---- pairs ----
    def _coarse(self, t: int, s: int) -> Optional[np.ndarray]:
        (pa, da), (pb, db) = self._points(t), self._points(s)
        if da is None or db is None or len(da) < 8 or len(db) < 8:
            return None
        pairs = [m for m in cv2.BFMatcher().knnMatch(da, db, k=2) if len(m) == 2]
        good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        if len(good) < 12:
            return None
        H, inl = cv2.findHomography(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]], cv2.RANSAC,
                                    3.0 * max(1.0, self.long / 1280.0))
        if H is None or int(inl.sum()) < 12 or not np.linalg.det(H) > 1e-9:
            return None
        return _norm(H)

    def _track(self, t: int, s: int, guess: np.ndarray, reach: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Corner points of t and where they are in s, to a small part of a pixel; ``guess`` = about where (t -> s).
        ``reach`` = picture halvings: more finds larger leftovers, but mixes in more of the surroundings."""
        (A, ma, _), (B, mb, _) = self._flow_image(t), self._flow_image(s)
        none = np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        mb = cv2.warpPerspective(mb, guess, (self.w, self.h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        p = cv2.goodFeaturesToTrack(A, 1200, 0.01, max(4.0, self.long / 80.0), mask=ma & mb, blockSize=5)
        if p is None or len(p) < 12:
            return none
        B = cv2.warpPerspective(B, guess, (self.w, self.h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
        kw = dict(winSize=(self.win, self.win), maxLevel=reach, criteria=(3, 40, 0.003))
        q, st, _ = cv2.calcOpticalFlowPyrLK(A, B, p, None, **kw)
        r, st2, _ = cv2.calcOpticalFlowPyrLK(B, A, q, None, **kw)
        ok = (st[:, 0] > 0) & (st2[:, 0] > 0) & (np.linalg.norm(r - p, axis=-1)[:, 0] < 0.5)
        p, q = p[ok, 0].astype(np.float64), q[ok, 0].astype(np.float64)
        u, v, front = _map(guess, q[:, 0], q[:, 1])
        return p[front], np.stack([u, v], -1)[front]

    def _link(self, t: int, s: int, guess: np.ndarray) -> Optional[np.ndarray]:
        p, q = self._track(t, s, guess)
        if len(p) < 20:
            return None
        H, inl = cv2.findHomography(p, q, cv2.RANSAC, 1.0)
        if H is None or int(inl.sum()) < max(20, 0.4 * len(p)) or not np.linalg.det(H) > 1e-9:
            return None
        # a few points in one corner do not hold the rest of the picture
        x, y = p[inl[:, 0] > 0].T
        if np.ptp(x) < 0.2 * self.w or np.ptp(y) < 0.2 * self.h:
            return None
        return _norm(H)

    def between(self, t: int, s: int) -> np.ndarray:
        """Pixel of frame t -> pixel of frame s."""
        return _norm(np.linalg.inv(self.H[s]) @ self.H[t])

    def _overlap(self, t: int, s: int, box=None) -> float:
        x0, y0, x1, y1 = box or (0, 0, self.w - 1, self.h - 1)
        gx, gy = np.meshgrid(np.linspace(x0, x1, 17), np.linspace(y0, y1, 9))
        u, v, f = _map(self.between(t, s), gx, gy)
        return float((f & (u >= 0) & (v >= 0) & (u <= self.w - 1) & (v <= self.h - 1)).mean())

    def _solve(self) -> None:
        """Every frame is matched with a key frame, every key frame with the oldest key frame it still overlaps.

        Matching only neighbours adds up their errors (1.3 px after 47 frames, measured); this way a few steps span
        the whole clip."""
        key, keys = 0, [0]
        for t in range(1, self.n):
            self.check()
            step = self._coarse(t, t - 1)
            if step is None:                                  # a cut, or nothing to hold on to: a new group starts
                self.group[t] = self.group[t - 1] + 1
                key, keys = t, [t]
                continue
            self.group[t] = self.group[t - 1]
            self.H[t] = _norm(self.H[t - 1] @ step)
            H = self._link(t, key, self.between(t, key))
            if H is None and key != t - 1:
                key = t - 1
                keys.append(key)
                H = self._link(t, key, step)
            if H is not None:
                self.H[t] = _norm(self.H[key] @ H)
            if t - key >= KEY_EVERY or self._overlap(t, key) < 0.6:
                for old in [k for k in keys if self._overlap(t, k) >= 0.4][:3]:
                    H = self._link(t, old, self.between(t, old))
                    if H is not None:
                        self.H[t] = _norm(self.H[old] @ H)
                        break
                key = t
                keys.append(t)

    # ---- use ----
    def sources(self, t: int, count: int) -> List[int]:
        """The nearest ``count`` other frames that are linked to t, nearest first."""
        o = [s for s in range(self.n) if s != t and self.group[s] == self.group[t]]
        return sorted(o, key=lambda s: (abs(s - t), s))[:count]

    def plane_error(self, t: int, hole: np.ndarray, sources: List[int]) -> Optional[Tuple[float, int]]:
        """(pixels, frame): how far points near the hole are off in the worst of the checked source frames.

        Three quarters of the points are better than this number. None = too few points to tell. Depth shows more the
        farther apart the frames are, but very far apart such points cannot be followed any more and drop out. So
        frames at growing distance are checked, not only the last one."""
        ys, xs = np.nonzero(hole)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        gx, gy = max((x1 - x0) * 0.5, self.long / 16.0), max((y1 - y0) * 0.5, self.long / 16.0)
        far = sorted({min(len(sources) - 1, k) for k in (0, 4, 12, 30, len(sources) - 1)}) if sources else []
        worst = None
        for s in (sources[k] for k in far):
            if self._overlap(t, s, (x0, y0, x1, y1)) < 0.5:
                continue
            H = self.between(t, s)
            p, q = self._track(t, s, H, reach=3)
            near = ((p[:, 0] > x0 - gx) & (p[:, 0] < x1 + gx) & (p[:, 1] > y0 - gy) & (p[:, 1] < y1 + gy)) if len(p) else []
            if np.sum(near) >= 12:
                p, q = p[near], q[near]
            if len(p) < 12:
                continue
            u, v, _ = _map(H, p[:, 0], p[:, 1])
            e = float(np.percentile(np.hypot(u - q[:, 0], v - q[:, 1]), 75))
            if worst is None or e > worst[0]:
                worst = (e, s)
        return worst

    def gain(self, t: int, s: int) -> float:
        """Brightness of frame t against frame s: the median ratio of points both frames show."""
        gx, gy = np.meshgrid(np.linspace(1, self.w - 2, min(160, self.w)).round().astype(int),
                             np.linspace(1, self.h - 2, min(90, self.h)).round().astype(int))
        keep = ~self.obj(t)[gy, gx]
        gx, gy = gx[keep], gy[keep]
        val, ok = self._sample(s, *_map(self.between(t, s), gx.astype(np.float64), gy.astype(np.float64)))
        a, b = self.get(t)[gy, gx].mean(-1), val.mean(-1)
        ok &= np.isfinite(a)
        if ok.sum() < 100:
            return 1.0
        a, b = a[ok], b[ok]
        bright = (a + b) >= np.median(a + b)                  # grain and black level count less there
        a, b = a[bright], b[bright]
        ok = (a > 0) & (b > 0)
        return float(np.median(a[ok] / b[ok])) if ok.sum() >= 50 else 1.0

    def _sample(self, s: int, u: np.ndarray, v: np.ndarray, front: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Frame s at the points u, v (1-D). Returns values [P, 3] and which of them are plate."""
        img, obj = self.get(s), self.obj(s)
        ok = front & (u > -0.5) & (v > -0.5) & (u < self.w - 0.5) & (v < self.h - 0.5)
        out = np.zeros((len(u), 3), np.float32)
        at = np.flatnonzero(ok)
        if not at.size:
            return out, ok
        u, v = u[at], v[at]
        iu, iv = np.clip(np.rint(u).astype(int), 0, self.w - 1), np.clip(np.rint(v).astype(int), 0, self.h - 1)
        y0, x0 = max(0, int(iv.min()) - 3), max(0, int(iu.min()) - 3)
        part = obj[y0:int(iv.max()) + 4, x0:int(iu.max()) + 4].astype(np.uint8)
        wide = cv2.dilate(part, np.ones((5, 5), np.uint8))
        clean = wide[iv - y0, iu - x0] == 0                   # the 4 x 4 pixels of the bicubic filter hold no object
        c = np.flatnonzero(clean)
        if c.size:
            n = 1024                                          # cv2.remap wants a picture, not a list
            pad = -c.size % n
            mu, mv = (np.pad(z[c], (0, pad), mode="edge").reshape(-1, n).astype(np.float32) for z in (u, v))
            r = cv2.remap(img, mu, mv, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            out[at[c]] = r.reshape(-1, 3)[:c.size]
        r = np.flatnonzero(~clean)
        if r.size:                                            # next to the object: bilinear from the plate pixels only
            x0, y0 = np.floor(u[r]).astype(int), np.floor(v[r]).astype(int)
            fx, fy = u[r] - x0, v[r] - y0
            tot, acc = np.zeros(r.size), np.zeros((r.size, 3))
            for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                xx, yy = np.clip(x0 + dx, 0, self.w - 1), np.clip(y0 + dy, 0, self.h - 1)
                wt = wt * ~obj[yy, xx]
                tot += wt
                acc += np.where(wt[:, None] > 0, img[yy, xx], 0.0) * wt[:, None]
            good = tot > 0.5
            out[at[r]] = acc / np.maximum(tot, 1e-6)[:, None]
            ok[at[r[~good]]] = False
        ok &= np.isfinite(out).all(-1)
        return out, ok

    def fill(self, t: int, hole: np.ndarray, sources: List[int], nearest: bool, match_gain: bool,
             grain: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Values [P, 3] for the P pixels of ``hole`` (row order) and which of them another frame showed."""
        at = np.flatnonzero(hole.ravel())
        out, seen = np.zeros((at.size, 3), np.float32), np.zeros(at.size, bool)
        if not sources:
            return out, seen
        gains = {}

        def take(s, idx):
            self.check()                                      # every read: one large hole at 4K takes minutes
            if s not in gains:
                gains[s] = self.gain(t, s) if match_gain else 1.0
            x, y = (idx % self.w).astype(np.float64), (idx // self.w).astype(np.float64)
            val, ok = self._sample(s, *_map(self.between(t, s), x, y))
            return val * np.float32(gains[s]), ok

        if nearest:
            for s in sources:
                left = np.flatnonzero(~seen)
                if not left.size:
                    break
                val, ok = take(s, at[left])
                out[left[ok]], seen[left[ok]] = val[ok], True
            return out, seen

        band = max(1024, WORK_BYTES // (len(sources) * 3 * 4 * 2))
        for i in range(0, at.size, band):
            idx = at[i:i + band]
            stack = np.empty((len(sources), idx.size, 3), np.float32)
            valid = np.empty((len(sources), idx.size), bool)
            for j, s in enumerate(sources):
                stack[j], valid[j] = take(s, idx)
            cnt = valid.sum(0)
            first = stack[valid.argmax(0), np.arange(idx.size)]
            stack[~valid] = np.inf                            # sorts behind every real value
            stack.sort(axis=0)
            p = np.arange(idx.size)
            hi = np.minimum(cnt // 2, len(sources) - 1)
            med = 0.5 * (stack[np.maximum(cnt - 1, 0) // 2, p] + stack[hi, p])
            got = cnt > 0
            med[~got] = 0.0
            if grain > 0.0 and got.any():
                # A median has no grain. Take it from the nearest frame: what that frame has on top of the median,
                # limited to 3 sigma so that a moving object that is not masked does not come back with it.
                d = np.where(got[:, None], first - med, 0.0)
                lim = 3.0 * 1.4826 * np.median(np.abs(d[got]), axis=0)
                med = med + np.float32(grain) * np.clip(d, -lim, lim)
            out[i:i + band], seen[i:i + band] = med, got
        return out, seen
