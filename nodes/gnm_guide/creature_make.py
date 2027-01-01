"""Makes creature files for Face Guide GNM from short descriptions (L9.692). New code, Apache-2.0.

Not used in a run: this is the workshop. A creature is one entry in creature_set.py; everything here is computed, skins too, so
no picture of anybody is in a file. Needs SciPy and the GNM v4 head (gnm_head.npz).

    python nodes/gnm_guide/creature_make.py --head <gnm_head.npz> [--out <folder>] [name ...]        no name: the whole set

How: 1. the head is modelled as a smooth solid (balls, bones, cuts). 2. The skin of the GNM head is laid on it: lip line, eyelids
and nostrils are pinned to their places on the creature, the rest slides until it lies evenly. The lips are one closed line on
the creature, so they open and close exactly as the plate says. 3. The skin is unrolled and painted in 3D. 4. Ears, horns, tusks
and manes are small extra meshes that hang from one point of the skin.

Units: the eye distance of the head model. Origin: the middle of its lips. x to the side, y up, z to the front; everything is
mirrored, so only x > 0 is written down. The actor's eyes are at (.50, 1.16), his mouth is .76 wide. Colours are sRGB 0..1.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import types
import zlib
from typing import Dict, List, Sequence

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

if not __package__:                         # started as a program: give the relative imports their package, without the pack
    __package__ = "c2c_workshop.gnm_guide"
    for _n, _p in (("c2c_workshop", "../.."), ("c2c_workshop.gnm_guide", "..")):
        sys.modules[_n] = types.ModuleType(_n)
        sys.modules[_n].__path__ = [os.path.abspath(os.path.join(__file__, _p))]

from . import creature as CR

SIDE = 576                                  # px of the unrolled skin
MAX_SLOPE = 1.1                            # depth of the lip line per width: more would hide a corner at 35 degrees of turn
EYE_R = .25
ROUNDS = 100
STEPS = 40
S3 = np.float64([.2126, .7152, .0722])


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


# ── the solid ───────────────────────────────────────────────────────────────────────────────────────────────────────
PLAIN = [("ball", (0, 1.45, -1.55), (1.22, 1.40, 1.55), .1), ("bone", (0, -.2, -2.1), (0, -3.2, -2.5), .95, 1.0, .5),
         ("ball", (0, .35, -.95), (.95, 1.1, .90), .4)]         # about a human head without a face


class Solid:
    """parts: ("ball", centre, radii, k) | ("bone", a, b, radius a, radius b, k, (width, height factor)) | ("box", centre, half
    sizes, rounding, k) | ("cut", centre, radii, k). k: how softly it grows together with what came before."""

    def __init__(self, parts: Sequence):
        self.parts, self.mix = list(parts), None

    def __call__(self, p: np.ndarray) -> np.ndarray:
        if self.mix is not None:
            a, b, w = self.mix
            return a(p) * (1 - w) + b(p) * w
        p = np.c_[np.abs(p[:, 0]), p[:, 1:]].astype(np.float32)
        length = lambda q: np.sqrt(np.einsum("ij,ij->i", q, q))                                      # noqa: E731
        d = None
        for kind, a, *r in self.parts:
            a = np.float32(a)
            if kind == "bone":
                b, ra, rb, k = np.float32(r[0]), r[1], r[2], r[3]
                sx, sy = r[4] if len(r) > 4 else (1, 1)
                ax = b - a
                t = np.clip((p - a) @ ax / (ax @ ax), 0, 1)
                q = (p - a - t[:, None] * ax) / np.float32([sx, sy, 1])
                e = (length(q) - (ra + (rb - ra) * t)) * min(sx, sy, 1)
            elif kind == "box":
                size, rnd, k = np.float32(r[0]), r[1], r[2]
                q = np.abs(p - a) - size + rnd
                e = length(np.maximum(q, 0)) + np.minimum(q.max(1), 0) - rnd
            else:
                rad, k = np.float32(r[0]), r[1]
                q = (p - a) / rad
                k0, k1 = length(q), length(q / rad)
                e = np.where(k0 > 1e-6, k0 * (k0 - 1) / np.maximum(k1, 1e-9), -rad.min())
            if d is None:
                d = e
            elif kind == "cut":
                h = np.maximum(k - np.abs(-e - d), 0) / k
                d = np.maximum(d, -e) + h * h * k / 4
            else:
                h = np.maximum(k - np.abs(e - d), 0) / k
                d = np.minimum(d, e) - h * h * k / 4
        return d

    def mixed(self, other: "Solid", w: float) -> "Solid":
        """A solid on the way from `other` (w = 0) to this one (w = 1)."""
        out = Solid(())
        out.mix = other, self, w
        return out

    def both(self, p):
        """(distance, gradient)"""
        d = self(p)
        return d, np.stack([self(p + o) - d for o in np.eye(3) * 4e-3], 1) / 4e-3

    def out(self, p, all_=False, rounds=4):
        """Points under the surface are lifted onto it; all_: points above it are put down too."""
        for _ in range(rounds):
            d, g = self.both(p)
            d = np.clip(d if all_ else np.minimum(d, 0), -.1, .1)
            p = p - d[:, None] * g / np.maximum((g * g).sum(1), .1)[:, None]
        return p

    def grad(self, p):
        return self.both(p)[1]

    def front(self, xy, direction=(0, 0, 1)):
        """The first point met when coming from outside against `direction`. xy (n, 2): where the line crosses z = -.3."""
        d = np.float64(direction)
        p = np.c_[xy, np.full(len(xy), -.3)] + 5 * d
        for _ in range(160):
            p = p - np.clip(self(p), -.02, .25)[:, None] * .7 * d
        return p


# ── the head's own mesh ─────────────────────────────────────────────────────────────────────────────────────────────
class Base:
    """What every creature shares: the outer skin of the GNM head, its holes, its neighbours."""

    def __init__(self, head, sha256: str = ""):
        self.head, self.sha = head, sha256
        v = head.template.numpy().astype(np.float64)
        eyes = [head.group(g) for g in ("left_eye", "right_eye")]
        self.E = float(np.linalg.norm(v[eyes[0]].mean(0) - v[eyes[1]].mean(0)))
        self.M = v[np.r_[CR.UPPER, CR.LOWER]].mean(0) * [0, 1, 1]
        self.p = (v - self.M) / self.E
        self.V = len(v)
        skin = head.group("skin_exterior")
        tri = head.triangles.numpy()
        self.ids = np.flatnonzero(skin)
        new = np.full(self.V, -1)
        new[self.ids] = np.arange(len(self.ids))
        self.tri = new[tri[skin[tri].all(1)]]
        self.h = self.p[self.ids]
        self.up, self.lo = new[CR.UPPER], new[CR.LOWER]
        self.mirror = self._mirror()
        n = len(self.ids)
        e = np.unique(np.sort(np.r_[self.tri[:, :2], self.tri[:, 1:], self.tri[:, [2, 0]]], 1), axis=0)
        self.edges = e
        A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n))
        A = (A + A.T).tocsr()
        self.near = A
        self.mean = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        loops = self._loops()
        self.neck = max(loops, key=len)
        self.lips = next(x for x in loops if self.up[3] in x)
        rest = [x for x in loops if x is not self.neck and x is not self.lips]
        self.rims = [x for x in rest if len(x) == 40]
        self.nostrils = [x for x in rest if len(x) == 22]
        ext = head.group("eye_exteriors")
        self.rim_rings = [self._rings(x, 9) for x in self.rims]
        self.nose_rings = [self._rings(x, 2) for x in self.nostrils]
        self.lip_rings = self._rings(self.lips, 6)
        self.around_eyes = [(r, [x[0] for x in q]) for r, q in zip(self.rims, self.rim_rings)]
        self.eye_side = [float(np.sign(self.h[r][:, 0].mean())) for r in self.rims]
        self.around_lips, way, last = [], np.zeros(len(self.ids)), self.lips
        way[self.up], way[self.lo] = 1, -1
        for ids, w in self.lip_rings:
            way[ids] = np.sign(w @ way[last])
            keep = way[ids] != 0
            self.around_lips.append((ids[keep], way[ids[keep]]))
            last = ids
        edge = np.abs(self.h[self.up, 0]).max()
        self.beside_lips = [ids[np.abs(self.h[ids, 0]) > edge] for ids, _ in self.lip_rings]
        # the same mean for the sliding: near a hole the rows round it hold on to the hole and do not tighten over it
        dist = np.full(len(self.ids), 99)
        for loop, rings in zip(self.rims + self.nostrils + [self.lips], self.rim_rings + self.nose_rings + [self.lip_rings]):
            for k, (ids, _) in enumerate([(loop, None)] + rings + [(r[0], None) for r in self._rings(loop, 12)[len(rings):]]):
                dist[ids] = np.minimum(dist[ids], k)
        A = A.tocoo()
        a, c = dist[A.row], dist[A.col]
        w = np.where(a == c, 1 - .6 * np.exp(-a / 4.), 1 + .8 * np.exp(-np.minimum(a, c) / 3.))
        A = sparse.csr_matrix((w, (A.row, A.col)), A.shape)
        self.plain = self.h.copy()
        for _ in range(60):
            self.plain = self.mean @ self.plain
            self.plain[self.neck] = self.h[self.neck]
        self.slide = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        self.balls = [np.flatnonzero(ext & e) for e in eyes]                        # left (x > 0), right
        q = self.p[self.balls[0]]
        self.ball_c = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q * q).sum(1), rcond=None)[0][:3]
        self.ball_tri = [tri[np.isin(tri, b).all(1)] for b in self.balls]

    def _rings(self, loop, n):
        """The next n rows of points round a hole: [(points, weights to the row before)]."""
        A = (self.mean > 0).astype(np.float64).tocsr()
        seen = np.zeros(len(self.ids), bool)
        seen[loop] = True
        out, last = [], np.asarray(loop)
        for _ in range(n):
            new = np.setdiff1d(np.unique(A[last].indices), np.flatnonzero(seen))
            w = A[new][:, last]
            out.append((new, sparse.diags(1 / np.asarray(w.sum(1)).ravel()) @ w))
            seen[new] = True
            last = new
        return out

    def _mirror(self):
        _, j = cKDTree(self.h).query(self.h * [-1, 1, 1])
        return j

    def _loops(self) -> List[np.ndarray]:
        t = self.tri
        e = np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]
        have = set(map(tuple, e.tolist()))
        nxt = dict(x for x in have if (x[1], x[0]) not in have)
        out = []
        while nxt:
            a, b = nxt.popitem()
            loop = [a]
            while b != a:
                loop.append(b)
                b = nxt.pop(b)
            out.append(np.array(loop))
        return out

    def normals(self, p, tri=None):
        tri = self.tri if tri is None else tri
        f = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        n = np.zeros_like(p)
        for k in range(3):
            np.add.at(n, tri[:, k], f)
        return unit(n), f

    def harmonic(self, pinned, value):
        """Smooth values on the skin with `value` at the points `pinned`."""
        free = np.setdiff1d(np.arange(len(self.ids)), pinned)
        L = (sparse.identity(len(self.ids)) - self.mean).tocsr()
        solve = factorized(L[free][:, free].tocsc())
        out = np.zeros((len(self.ids), value.shape[1]))
        out[pinned] = value
        rhs = -(L[free][:, pinned] @ value)
        out[free] = np.stack([solve(rhs[:, k]) for k in range(value.shape[1])], 1)
        return out


# ── shape: the skin laid on the solid ───────────────────────────────────────────────────────────────────────────────
def lip_line(solid: Solid, m: Dict) -> np.ndarray:
    """(29, 3). m: half (half width), y, smile (corners up), bow (the middle down: a hook or an overhanging lip), power."""
    t = np.linspace(-1, 1, CR.COLUMNS)
    t = np.sign(t) * np.abs(t) ** .92
    x = t * m["half"]
    y = m.get("y", 0.) + m.get("smile", 0.) * np.abs(t) ** m.get("power", 2.) - m.get("bow", 0.) * np.exp(-(t / m.get("bow_width", .35)) ** 2)
    p = solid.front(np.c_[x, y])
    z = (p[:, 2] + p[::-1, 2]) / 2
    c, steep = CR.COLUMNS // 2, m.get("slope", MAX_SLOPE)
    for i in range(c + 1, CR.COLUMNS):          # never so steep that a corner is hidden when the head turns
        z[i] = np.clip(z[i], z[i - 1] - steep * (x[i] - x[i - 1]), z[i - 1] + steep * (x[i] - x[i - 1]))
        z[CR.COLUMNS - 1 - i] = z[i]
    return np.c_[x, y, z]


def rotation(yaw, pitch=0., roll=0.):
    a, b, c = np.radians([yaw, pitch, roll])
    Y = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    X = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    Z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Y @ X @ Z


def warp(at, move, p):
    """Moves the points p smoothly so that the points `at` move by `move` (biharmonic in space, slightly soft)."""
    c = at.mean(0)
    K = lambda a: np.linalg.norm(a[:, None] - at[None], axis=2)                                     # noqa: E731
    n = len(at)
    A = np.zeros((n + 4, n + 4))
    A[:n, :n] = K(at) - .02 * np.eye(n)
    A[:n, n:] = np.c_[np.ones(n), at - c]
    A[n:, :n] = A[:n, n:].T
    w = np.linalg.solve(A, np.r_[move, np.zeros((4, 3))])
    return p + np.concatenate([K(q) @ w[:n] for q in np.array_split(p, 6)]) + np.c_[np.ones(len(p)), p - c] @ w[n:]


class Shaped:
    """The skin on the creature."""

    def __init__(self, b: Base, d: Dict):
        self.b, self.d = b, d
        eye, mouth, nose = d["eye"], d["mouth"], d["nose"]
        solid = Solid(d["solid"])
        # eyes: a ball in the solid, looking along `yaw`
        s = eye.get("size", 1.)
        Q = rotation(eye.get("yaw", 0), -eye.get("pitch", 0))
        out = Q @ [0, 0, 1.]
        at = np.float64(eye["at"])
        flat = solid.front(np.float64([at[:2]]))[0]
        if flat[2] < -2.5:
            raise ValueError("the eye lies beside the head: move eye.at, or put something there")
        self.eye_r = r = EYE_R * s
        centre = flat - out * r * (1 - eye.get("bulge", .5))
        lid = r * (1.10 + .04 * eye.get("heavy", 0))
        cut = [("cut", flat + out * r * .5, np.full(3, r * 1.7), .25)] if eye.get("sunk") else []
        if cut:
            centre = centre - out * eye["sunk"]
        solid = Solid(d["solid"] + cut + [("ball", centre, (lid,) * 3, .10 if not cut else .16)] + d.get("over", []))
        self.solid = solid
        self.eye_c, self.Q = centre, Q
        # pins: eyelids, lips, nostrils, neck
        pin, val = [], []
        both = np.concatenate(b.balls)
        hc = (b.p[both] * [0, 1, 1] + np.abs(b.p[both]) * [1, 0, 0]).mean(0)
        sx, sy = eye.get("open", (1., 1.))
        tilt = rotation(0, 0, eye.get("tilt", 0))[:2, :2].T
        for rim in b.rims:
            q = b.h[rim]
            side = np.sign(q[:, 0].mean())
            q = (q * [side, 1, 1] - hc) / EYE_R
            q = (q - q.mean(0))[:, :2] * [sx, sy] @ tilt
            t = np.linalg.norm(q, axis=1, keepdims=True)
            a = np.arcsin(np.minimum(t, .95))
            q = centre + np.c_[np.sin(a) * q / t, np.cos(a)] @ Q.T * r * 1.05
            pin.append(rim)
            val.append(solid.out(q) * [side, 1, 1])
        self.line = line = lip_line(solid, mouth)
        w = mouth.get("flesh", .10)                            # the lips lie on the solid, also where they are wider than it
        rope = line - [0, 0, w]
        solid = Solid(solid.parts + [("bone", p0, p1, w, w, .06) for p0, p1 in zip(rope[14:-2:3], rope[17::3])] + d.get("top", []))
        self.solid = solid
        for k in (b.up, b.lo):
            pin.append(k)
            val.append(line)
        self.hole = n = solid.front(np.float64([nose["holes"]]))[0]
        for h in b.nostrils:
            q = b.h[h]
            side = np.sign(q[:, 0].mean())
            a = unit((q - q.mean(0))[:, [0, 2]] * [side, 1]) * .006
            pin.append(h)
            val.append(solid.out(np.c_[n[:2] + a, np.full(len(a), n[2])], True) * [side, 1, 1])
        pin.append(b.neck)
        val.append(b.h[b.neck] * [d.get("neck", 1.), 1, d.get("neck", 1.)])
        few = np.concatenate([x[::s_] for x, s_ in zip(pin, (4, 4, 2, 2, 6, 6, 5))])
        pin, val = np.concatenate(pin), np.concatenate(val)
        p = b.plain.copy()                                     # no human nose, ears or lips
        goal = np.zeros_like(p)
        goal[pin] = val
        plain = Solid(PLAIN)
        for i in range(STEPS + ROUNDS):
            if i < STEPS:                                      # the features grow out of a plain head while space is bent, a
                w = (i + 1) / STEPS                            # little at a time: the skin follows and nothing can turn over
                now = solid.mixed(plain, w) if w < 1 else solid
                p = warp(p[few], (goal[few] - p[few]) / (STEPS - i), p)
            else:
                p[pin] = p[pin] + (val - p[pin]) * min(1, (i - STEPS + 1) / 10)
            if i < STEPS or i % 3 == 0 or i > STEPS + ROUNDS - 4:
                dist, g = now.both(p)
                n = unit(g)
            else:
                dist = now(p)
            step = b.slide @ p - p
            step -= (step * n).sum(1, keepdims=True) * n * .95
            if i < STEPS:
                step[pin] = 0
            p = p + .6 * step - np.clip(dist, -.1, .1)[:, None] * g / np.maximum((g * g).sum(1), .1)[:, None] * (.5 if i < STEPS else 1)
            p = (p + p[b.mirror] * [-1, 1, 1]) / 2
            if i > STEPS - 10:
                self._keep_holes_open(p)
        p[pin] = val
        p = self._untangle(p, val, pin)
        p[pin] = val
        self.p = p
        self.n, f = b.normals(p)
        want = unit(solid.grad(p[b.tri].mean(1)))
        size = np.linalg.norm(f, axis=1)
        self.flipped = (unit(f) * want).sum(1) * self._sign(f, want)
        on_lips = np.isin(b.tri, b.lips).all(1)                # not drawn
        self.folds = int(((self.flipped < 0) & (size > 1e-5) & ~on_lips).sum())
        self.n *= self._sign(f, want)
        self.balls = []                                        # as large as the lids are far, in each direction: no gap beside it
        for x, k in zip(b.balls, (1, -1)):
            w = b.p[x] * [k, 1, 1] - b.ball_c
            far = np.linalg.norm(w, axis=1)
            w = unit(w) @ Q.T
            lid = p[b.rims[b.eye_side.index(k)]] * [k, 1, 1] - centre
            size = np.linalg.norm(lid, axis=1)
            near = np.exp(16 * (w @ unit(lid).T - 1))
            size = (near @ size + 1e-3 * size.mean()) / (near.sum(1) + 1e-3) - .012 * r
            far = self._under_the_skin(size * far / np.median(far), w, k)
            self.balls.append((centre + w * far[:, None]) * [k, 1, 1])
        self.ball_dir = [unit(b.p[x] * [k, 1, 1] - b.ball_c) for x, k in zip(b.balls, (1, -1))]

    def _under_the_skin(self, far, w, side):
        """The ball's size `far` in the directions w (n, 3), made smaller where skin lies over it: outside of the lids only."""
        b, c = self.b, self.eye_c
        q = self.p * [side, 1, 1] - c
        t = b.tri[(np.linalg.norm(q[b.tri], axis=2) < 2.5 * self.eye_r).any(1)]
        e = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6.
        q = np.einsum("ek,tkc->etc", e, q[t]).reshape(-1, 3)                                         # points all over the skin
        size = np.linalg.norm(q, axis=1)
        rim = unit(self.p[b.rims[b.eye_side.index(side)]] * [side, 1, 1] - c)
        mid = unit(rim.mean(0))
        X = unit(np.cross([0, 1, 0], mid))
        polar = lambda d: (np.arctan2(d @ np.cross(mid, X), d @ X), np.arccos(np.clip(d @ mid, -1, 1)))      # noqa: E731
        (a0, t0), (a, t) = polar(rim), polar(w)
        o = np.argsort(a0)
        out = t > np.interp(a, a0[o], t0[o], period=2 * np.pi)
        near = np.where(w @ unit(q).T > math.cos(math.radians(11)), size, np.inf).min(1)
        return np.where(out, np.minimum(far, near - .05 * self.eye_r), far)

    def _untangle(self, p, val, pin):
        """Smooths the places where a triangle lies the wrong way round: creases too sharp for the mesh."""
        b, best = self.b, None
        free = np.ones(len(p))
        free[pin] = 0
        drawn = ~np.isin(b.tri, b.lips).all(1)
        for i in range(80):
            _, f = b.normals(p)
            if i % 8 == 0:
                want = unit(self.solid.grad(p[b.tri].mean(1)))
            bad = ((unit(f) * want).sum(1) * self._sign(f, want) < .05) & (np.linalg.norm(f, axis=1) > 1e-6) & drawn
            n = int(bad.sum())
            if best is None or n < best[0]:
                best = n, p
            if not n:
                break
            m = np.zeros(len(p))
            m[b.tri[bad]] = 1
            for _ in range(1 + i // 12):
                m = np.maximum(m, (b.near @ m > 0) * .7)
            p = p + .7 * (m * free)[:, None] * (b.mean @ p - p)
            p = (p + p[b.mirror] * [-1, 1, 1]) / 2
            self._keep_holes_open(p)
        return best[1]

    def _keep_holes_open(self, p):
        """The rows next to an eye or the lips stay outside of them, in their order. Changes p."""
        b = self.b
        for (rim, rings), side in zip(b.around_eyes, b.eye_side):
            q = (p[rim] * [side, 1, 1] - self.eye_c) @ self.Q
            c = q.mean(0) / np.linalg.norm(q.mean(0))
            X = unit(np.cross([0, 1, 0], c))
            F = np.stack([X, np.cross(c, X), c], 1)
            polar = lambda q: (np.arctan2(q @ F[:, 1], q @ F[:, 0]), np.arccos(np.clip(unit(q) @ c, -1, 1)))      # noqa: E731
            a, t = polar(q)
            o = np.argsort(a)
            for k, ids in enumerate(rings, 1):
                q = (p[ids] * [side, 1, 1] - self.eye_c) @ self.Q
                far = np.linalg.norm(q, axis=1)
                a1, t1 = polar(q)
                least = np.interp(a1, a[o], t[o], period=2 * np.pi) + .045 * k - .002 * k * k
                m = (t1 < least) & (far < 2 * self.eye_r)
                d = np.cos(least)[:, None] * c + np.sin(least)[:, None] * (np.cos(a1)[:, None] * F[:, 0] + np.sin(a1)[:, None] * F[:, 1])
                p[ids[m]] = ((d * np.maximum(far, self.eye_r)[:, None]) @ self.Q.T + self.eye_c)[m] * [side, 1, 1]
        x, half = self.line[:, 0], self.line[-1, 0]
        for k, (ids, way) in enumerate(b.around_lips, 1):
            least = .012 * k
            y = np.interp(p[ids, 0], x, self.line[:, 1])
            m = (np.abs(p[ids, 0]) < half) & ((p[ids, 1] - y) * way < least)
            p[ids[m], 1] = (y + way * least)[m]
        end, way = self.line[-1], unit(self.line[-1] - self.line[-3])
        for k, ids in enumerate(b.beside_lips, 1):             # beside the corner: not over the lips
            side = np.sign(b.h[ids, :1]) * [1, 0, 0] + [0, 1, 1]
            short = .012 * k - (p[ids] * side - end) @ way
            p[ids] += np.maximum(short, 0)[:, None] * way * side

    @staticmethod
    def _sign(f, want):
        return np.sign((f * want).sum())

    def spread(self, reach: float) -> np.ndarray:
        """(n, 58): a push on one lip point, fading over `reach` (eye distances) along the skin."""
        b, p = self.b, self.p
        t = b.tri
        n = len(p)
        W = sparse.coo_matrix((n, n)).tocsr()
        for k in range(3):                      # cotangent weights, never below a small positive one: no overshoot
            i, j, o = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]
            a, c = p[i] - p[o], p[j] - p[o]
            w = (a * c).sum(1) / np.maximum(np.linalg.norm(np.cross(a, c), axis=1), 1e-9) / 2
            W = W + sparse.coo_matrix((np.clip(w, .05, 20), (i, j)), (n, n))
        W = W + W.T
        area = np.zeros(n)
        f = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1) / 6
        for k in range(3):
            np.add.at(area, t[:, k], f)
        L = sparse.diags(np.asarray(W.sum(1)).ravel() + area / reach ** 2) - W
        lips = np.r_[b.up, b.lo]
        still = np.r_[np.concatenate(b.rims), b.neck]
        free = np.setdiff1d(np.arange(n), np.r_[lips, still])
        L = L.tocsr()
        solve = factorized(L[free][:, free].tocsc())
        out = np.zeros((n, 58))
        out[lips] = np.eye(58)
        rhs = -(L[free][:, lips]).toarray()
        out[free] = np.stack([solve(rhs[:, k]) for k in range(58)], 1)
        return np.round(np.where(out < .006, 0, out) * 256) / 256


# ── the unrolled skin ───────────────────────────────────────────────────────────────────────────────────────────────
def unroll(sh: Shaped, rounds: int = 9) -> np.ndarray:
    """(n, 2) 0..1, y down. A disc with the neck as its rim, every triangle the right way round (Tutte), then stretched so that
    the face gets most of the picture (Yoshizawa, Belyaev, Seidel 2004: the idea, own code)."""
    b, p = sh.b, sh.p
    n = len(p)
    same = np.arange(n)
    same[b.lo] = b.up                           # the closed lips are one line
    for h in b.nostrils:
        same[h] = h[0]
    extra, tri = [], same[b.tri]
    for h in b.rims:                            # a lid over the eye, so the disc has no holes
        c = n + len(extra)
        extra.append(p[h].mean(0))
        tri = np.r_[tri, np.stack([np.roll(h, -1), h, np.full(len(h), c)], 1)]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    q = np.r_[p, extra]
    N = len(q)
    used = np.unique(tri)
    h = b.h[b.neck]                                                 # once round the neck, its front at the bottom of the picture
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[h, h[:1]], axis=0), axis=1))]
    mid = np.flatnonzero(np.abs(h[:, 0]) < .1)
    ang = (way[:-1] - way[mid[h[mid, 2].argmax()]]) / way[-1] * 2 * np.pi
    ang *= np.sign((np.sin(ang) * h[:, 0]).sum())
    rim = np.c_[np.sin(ang), np.cos(ang)]
    free = np.setdiff1d(used, b.neck)
    size3 = np.linalg.norm(np.cross(q[tri[:, 1]] - q[tri[:, 0]], q[tri[:, 2]] - q[tri[:, 0]]), axis=1) + 1e-9
    c3 = q[tri].mean(1)
    near = np.exp(-(np.linalg.norm((c3 - sh.line.mean(0)) / [1.1, .9, 1.1], axis=1)) ** 2)
    eyes = np.exp(-(np.linalg.norm(np.c_[np.abs(c3[:, 0]), c3[:, 1:]] - sh.eye_c, axis=1) / (2.2 * sh.eye_r)) ** 2)
    nz = np.cross(q[tri[:, 1]] - q[tri[:, 0]], q[tri[:, 2]] - q[tri[:, 0]])
    nz = nz[:, 2] / size3 * np.sign((nz * (c3 - [0, 1, -1])).sum())
    care = (.10 + .9 * smooth((nz + .55) / .8)) * (1 + 2.2 * near + 1.2 * eyes) * (1 - .85 * smooth((-1.0 - c3[:, 1]) / .7))
    want = size3 * care
    i, j = np.r_[tri[:, 0], tri[:, 1], tri[:, 2]], np.r_[tri[:, 1], tri[:, 2], tri[:, 0]]
    w = np.ones(len(i))
    uv = np.zeros((N, 2))
    best = None
    for _ in range(rounds):
        W = sparse.coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), (N, N)).tocsr()
        L = (sparse.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
        solve = factorized(L[free][:, free].tocsc())
        uv[b.neck] = rim
        rhs = -(L[free][:, b.neck] @ rim)
        uv[free] = np.stack([solve(rhs[:, k]) for k in (0, 1)], 1)
        d1, d2 = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
        size2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) + 1e-12
        stretch = np.sqrt(want / size2)
        score = float((stretch ** 2 * want).sum() * size2.sum() / want.sum() ** 2)
        if best is None or score < best[0]:
            best = score, uv.copy()
        vs, cnt = np.zeros(N), np.zeros(N)
        for k in range(3):
            np.add.at(vs, tri[:, k], stretch * want)
            np.add.at(cnt, tri[:, k], want)
        vs = vs / np.maximum(cnt, 1e-12)
        vs[used] /= np.exp(np.log(np.maximum(vs[used], 1e-9)).mean())
        w = w * np.clip((vs[i] + vs[j]) / 2, .2, 5) ** -.8
    uv = best[1]
    sh.stretch = best[0]
    return (uv[same] * .985 + 1) / 2


# ── noise and patterns in 3D ────────────────────────────────────────────────────────────────────────────────────────
class Noise:
    def __init__(self, seed: int):
        self.r = np.random.default_rng(seed)
        self.g = self.r.uniform(-1, 1, (32, 32, 32)).astype(np.float32)

    def __call__(self, p, f, octaves=3, stretch=(1, 1, 1)):
        out, a = 0., 1.
        for o in range(octaves):
            q = p * np.float64(stretch) * f * 2 ** o + 7.3 * o
            i = np.floor(q)
            q = i + smooth(q - i)
            out = out + a * map_coordinates(self.g, q.reshape(-1, 3).T % 32, order=1, mode="grid-wrap").reshape(p.shape[:-1])
            a *= .5
        return out / 1.4

    def cells(self, p, size, surface, stretch=(1, 1, 1)):
        """(distance to the nearest seed, to the second, number of the nearest): cells of about `size` on the surface."""
        st = np.float64(stretch)
        s = surface[self.r.permutation(len(surface))] * st
        keep, tree = [], None
        grid = set()
        for q in s:                             # one seed per box of this size
            k = tuple(np.floor(q / size).astype(int))
            if k not in grid:
                grid.add(k)
                keep.append(q)
        keep = np.array(keep)
        for _ in range(2):                      # even them out
            tree = cKDTree(keep)
            _, j = tree.query(s)
            c = np.zeros_like(keep)
            np.add.at(c, j, s)
            m = np.bincount(j, minlength=len(keep))[:, None]
            keep = np.where(m > 0, c / np.maximum(m, 1), keep)
        tree = cKDTree(keep)
        q = p.reshape(-1, 3) * st
        d, j = tree.query(q, k=2)
        return tuple(x.reshape(p.shape[:-1]) for x in (d[:, 0] / size, d[:, 1] / size, j[:, 0])) + (keep / st,)


def _raster(uv, tri, w, h):
    """(h, w) number of the triangle + 1, 0 = none; (h, w, 3) its corner weights."""
    img = np.zeros((h, w), np.float32)
    px = uv * (w, h) - .5
    for k, t in enumerate(tri):
        cv2.fillConvexPoly(img, np.round(px[t] * 16).astype(np.int32), float(k + 1), cv2.LINE_8, 4)
    num = img.astype(np.int64)
    y, x = np.nonzero(num)
    t = tri[num[y, x] - 1]
    a, b, c = (px[t[:, k]] for k in range(3))
    q = np.c_[x, y]
    cr = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]                                         # noqa: E731
    d = cr(b - a, c - a)
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    e1, e2 = cr(q - a, c - a) / d, cr(b - a, q - a) / d
    e = np.clip(np.stack([1 - e1 - e2, e1, e2], 1), 0, 1)
    full = np.zeros((h, w, 3))
    full[y, x] = e / e.sum(1, keepdims=True)
    return num, full


def _carry(num, bary, tri, value):
    """Values of the corners at every picture point; outside: the nearest one."""
    i = distance_transform_edt(num == 0, return_distances=False, return_indices=True)
    n, e = num[tuple(i)] - 1, bary[tuple(i)]
    return (value[tri[n]] * e[..., None]).sum(2)


def _lic(noise, P, flow, length, steps=9):
    """Short strokes of the noise picture along the 3D direction `flow` on the unrolled skin P."""
    h, w = noise.shape
    Pu, Pv = np.gradient(P, axis=1), np.gradient(P, axis=0)
    a, b, c = (Pu * Pu).sum(-1) + 1e-12, (Pu * Pv).sum(-1), (Pv * Pv).sum(-1) + 1e-12
    r, s = (Pu * flow).sum(-1), (Pv * flow).sum(-1)
    det = np.maximum(a * c - b * b, 1e-14)
    d = np.dstack([(c * r - b * s) / det, (a * s - b * r) / det])            # px for one eye distance
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    d = (d * np.minimum(1, 60 / np.maximum(n * length, 1e-6))).astype(np.float32) * length / steps
    x0, y0 = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out, total = noise.astype(np.float32).copy(), 1.
    for sign in (1, -1):
        x, y = x0.copy(), y0.copy()
        for k in range(steps):
            m = cv2.remap(d, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            x, y = x + sign * m[..., 0], y + sign * m[..., 1]
            g = 1 - k / steps
            out += g * cv2.remap(noise.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            total += g
    return out / math.sqrt(total)


# ── paint ───────────────────────────────────────────────────────────────────────────────────────────────────────────
KEY = unit(np.float64([.18, .62, .76]))


def light(n, ao, wet=0.):
    """Soft light from above and in front. n (..., 3) -> (linear factor, added shine)."""
    d = np.clip(n @ KEY, 0, 1)
    sky = .5 + .5 * n[..., 1]
    half = unit(KEY + [0, 0, 1.])
    shine = np.clip(n @ half, 0, 1) ** 40 * wet
    return (.26 + .20 * sky + .78 * d) * (.35 + .65 * ao), shine * ao


def lin(c):
    return np.float64(c) ** 2.2


class Painter3D:
    """Paints the picture points whose place on the creature is P (h, w, 3), normal N."""

    def __init__(self, sh: Shaped, seed: int):
        self.sh, self.noise = sh, Noise(seed)

    def body(self, P, N, d, ao) -> np.ndarray:
        """d: the description's `skin`. Returns linear colour (h, w, 3)."""
        sh, nz = self.sh, self.noise
        A = np.dstack([np.abs(P[..., 0]), P[..., 1:]])
        rough = nz(P, 3.)
        col = np.broadcast_to(lin(d["colour"]), P.shape).copy()
        vary = d.get("vary", .12)
        col *= np.exp(vary * nz(P, 1.3, 4))[..., None]
        height = np.zeros(P.shape[:2])
        wet = np.full(P.shape[:2], d.get("wet", .03))
        hair = np.full(P.shape[:2], 1.)
        for op, *a in d.get("paint", ()):
            if op == "blob":                    # colour, centre, radii, softness: a soft patch
                c, at, r, soft = a[:4]
                q = np.linalg.norm((A - at) / r, axis=-1) + .16 * rough * d.get("ragged", 1.)
                m = smooth((1 + soft - q) / (2 * soft))[..., None] * (a[4] if len(a) > 4 else 1)
                col = col * (1 - m) + m * lin(c) * np.exp(.6 * vary * nz(P, 2.1, 3))[..., None]
            elif op == "bald":                  # centre, radii, softness: skin without hair
                at, r, soft = a
                q = np.linalg.norm((A - at) / r, axis=-1) + .12 * rough
                hair *= 1 - smooth((1 + soft - q) / (2 * soft))
            elif op == "stripes":               # colour, number, share, centre, radii, kind
                c, f, share, at, r, kind = a
                q = np.linalg.norm((A - at) / r, axis=-1)
                x = {"out": np.arctan2(A[..., 1] - at[1], A[..., 0] + .15) * 1.2, "up": A[..., 1], "side": A[..., 0]}[kind]
                wave = np.sin(x * f * 2 * np.pi + 2.2 * nz(A, 1.1, 2)) - .5 * nz(A, 2.5, 2)
                m = smooth((wave - (1 - 2 * share)) / .5) * smooth((1.15 - q) / .3) * smooth((1.0 + .5 * nz(A, 2., 2)) / .6)
                col = col * (1 - m[..., None]) + m[..., None] * lin(c)
            elif op == "spots":                 # colour, size, share, centre, radii, ring colour or None
                c, size, share, at, r, ring = a
                f1, _f2, k, _ = nz.cells(A, size, np.c_[np.abs(sh.p[:, 0]), sh.p[:, 1:]])
                q = np.linalg.norm((A - at) / r, axis=-1)
                edge = f1 + .18 * nz(P, 2 / size, 2)
                big = share * (.75 + .5 * nz.r.uniform(size=k.max() + 1)[k])
                m = smooth((big - edge) / .12) * smooth((1.1 - q) / .25)
                col = col * (1 - m[..., None]) + m[..., None] * lin(c)
                if ring is not None:
                    m = smooth((big * .55 - edge) / .12) * smooth((1.1 - q) / .25)
                    col = col * (1 - m[..., None]) + m[..., None] * lin(ring)
            elif op == "line":                  # colour, points, width: painted along a path
                c, pts, wid = a[:3]
                flat = np.float64([1, 1, 0 if len(a) > 4 and a[4] else 1])                # a[4]: drawn from the front
                pts = np.float64(pts) * flat
                dist = np.full(P.shape[:2], 9.)
                for u, v in zip(pts[:-1], pts[1:]):
                    t = np.clip(((A * flat - u) @ (v - u)) / ((v - u) @ (v - u)), 0, 1)
                    dist = np.minimum(dist, np.linalg.norm(A * flat - u - t[..., None] * (v - u), axis=-1))
                m = smooth((wid * (1 + .3 * rough) - dist) / (.5 * wid))
                col = col * (1 - m[..., None]) + m[..., None] * lin(c)
                height -= m * (a[3] if len(a) > 3 else 0)
        kind = d.get("cover", "fur")
        amount = d.get("amount", 1.)
        nose = np.float64(self.sh.d["nose"]["at"])
        if kind in ("fur", "feathers"):
            flow = P - (nose + [0, 0, -.35]) + [0, -.15, 0]
            flow[..., 1] += .25 * np.minimum(P[..., 1], 0)
            flow = unit(flow - (flow * N).sum(-1, keepdims=True) * N)
            px = np.linalg.norm(np.gradient(P, axis=1), axis=-1)
            white = nz.r.standard_normal(P.shape[:2])
            long = d.get("hair", .16)
            f = _lic(white, P, flow, long * .5) * smooth(hair * 1.3)
            clump = _lic(cv2.GaussianBlur(white, (0, 0), 2.2) * 4, P, flow, long * .9) * hair * min(1., (long / .18) ** 1.5)
            col *= np.exp(amount * (.13 * f + .16 * clump))[..., None]
            height += (.004 * f + .012 * clump) * amount * np.minimum(1, .004 / np.maximum(px, 1e-4))
        if kind == "feathers":
            size = d.get("size", .2)
            f1, f2, k, seeds = nz.cells(P, size, self.sh.p, (1.4, .7, 1))
            c = seeds[k]
            along = ((P - c) * flow).sum(-1) / size
            edge = smooth((f2 - f1) / .45)
            col *= (1 + hair * ((.88 + .12 * edge) * (1 + .26 * np.clip(along, -.7, .7)) - 1))[..., None]
            height += .007 * edge * amount * hair
        if kind in ("scales", "plates"):
            size = d.get("size", .12)
            s = self.sh.p
            f1, f2, k, seeds = nz.cells(P, size, s, d.get("stretch", (1, 1, 1)))
            small = smooth((f2 - f1) / .30)
            tone = nz.r.uniform(-1, 1, k.max() + 1)[k]
            col *= ((.45 + .55 * small) * (1 + .16 * tone * amount))[..., None]
            height += amount * size * (.16 * small + .10 * np.clip(1 - f1, 0, 1) ** .5)
            wet = wet + .10 * small
        if kind in ("skin", "leather", "rotten"):
            pore = nz(P, 11, 2)
            bend = P + .05 * np.dstack([nz(P + o, 4, 2) for o in (0., 3.1, 6.7)])
            f1, f2, _, _ = nz.cells(bend, {"skin": .075, "leather": .13, "rotten": .10}[kind], sh.p, (.8, 1.5, 1.))
            fine = smooth((.20 - (f2 - f1)) / .20)             # a net of small creases, and a few long soft folds
            fold = smooth((.22 - np.abs(nz(P, 1.5, 3, (.6, 2.6, 1))) * 2) / .22)
            k = {"skin": .5, "leather": 1., "rotten": 1.1}[kind] * amount
            net = 1. if kind == "leather" else .45
            col *= np.exp(-k * (.16 * net * fine + .16 * fold) + .07 * k * pore)[..., None]
            height -= k * (.008 * net * fine + .014 * fold - .004 * pore)
        if kind == "rotten":
            m = smooth((nz(P, 1.5, 4) - .05) / .55)[..., None]
            col = col * (1 - .6 * m) + .6 * m * lin(d.get("second", (.32, .12, .10)))
            height -= .015 * m[..., 0]
        if kind == "stone":
            g = nz(P, 5, 4)
            crack = smooth((.07 - np.abs(nz(P, 1.5, 4))) / .07)
            col *= np.exp(.22 * amount * g - .9 * crack)[..., None]
            height += .02 * g - .03 * crack
        if kind == "bone":
            crack = smooth((.045 - np.abs(nz(P, 1.1, 4))) / .045)
            col *= np.exp(.06 * nz(P, 6, 3) - .35 * crack)[..., None]
            height += .006 * nz(P, 7, 3) - .012 * crack
        if kind == "metal":
            col *= np.exp(.05 * nz(P, 9, 2, (1, .06, 1)))[..., None]
            wear = smooth((nz(P, 2.2, 4) - .42) / .1)[..., None]
            col = col * (1 - .5 * wear) + .5 * wear * lin((.38, .30, .24))
            wet = wet + .55
        return col, height, wet

    def face(self, P, N, d, lips, ao, up) -> np.ndarray:
        """The whole colour of the skin: body, nose, lids, lips, light. lips: distance to the lip line, signed: + above."""
        sh, nz = self.sh, self.noise
        col, height, wet = self.body(P, N, d["skin"], ao)
        A = np.dstack([np.abs(P[..., 0]), P[..., 1:]])
        nose, eye, mouth = sh.d["nose"], sh.d["eye"], sh.d["mouth"]
        # nose leather
        if "pad" in nose:
            q = (A - nose["at"]) / np.r_[nose["pad"], max(nose["pad"]) * 1.4]
            tri_ = 1 + nose.get("taper", .35) * np.clip(q[..., 1], -1, 1)         # wider above
            r = (np.abs(q[..., 0] / tri_) ** 2.4 + np.abs(q[..., 1]) ** 2.4 + np.abs(q[..., 2]) ** 4) ** (1 / 2.4)
            m = smooth((1.06 - r) / .16)
            col = col * (1 - m[..., None]) + m[..., None] * lin(nose["colour"]) * np.exp(.10 * nz(P, 14, 2))[..., None]
            wet = wet * (1 - m) + m * nose.get("wet", .30)
            height = height * (1 - m) + m * .012 * nz(P, 16, 2)
        h = sh.hole
        sx, sy = nose.get("hole", (.07, .05))
        if sx > 0:
            a = math.radians(nose.get("hole_tilt", 25))
            dx, dy, dz = A[..., 0] - h[0], A[..., 1] - h[1], A[..., 2] - h[2]
            u, v = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
            r = np.sqrt((u / sx) ** 2 + (v / sy) ** 2 + (dz / (3 * max(sx, sy))) ** 2)
            m = smooth((1.25 - r) / .5)
            col *= (1 - .93 * m)[..., None]
            wet = wet * (1 - m)
            height -= .05 * smooth((1.9 - r) / 1.1)
        # eyelids
        e = np.linalg.norm(A - sh.eye_c, axis=-1)
        rim = np.min([cKDTree(sh.p[x] * [np.sign(sh.p[x][:, 0].mean()), 1, 1]).query(A.reshape(-1, 3))[0] for x in sh.b.rims[:1]], 0).reshape(e.shape)
        w = eye.get("liner", .05)
        m = smooth((w - rim) / (.6 * w))[..., None] * .92
        col = col * (1 - m) + m * lin(eye.get("lid", (.07, .05, .05)))
        col *= (1 - .35 * smooth((2.3 * sh.eye_r - e) / sh.eye_r) * (1 - m[..., 0]) * eye.get("shade", .6))[..., None]
        # lips and the split below the nose
        if nose.get("split", 0) > 0:
            y0, y1 = mouth.get("y", 0) - mouth.get("bow", 0), nose["at"][1] - .3 * nose.get("pad", (.1, .1))[1]
            in_y = smooth((A[..., 1] - y0 + .05) / .05) * smooth((y1 - A[..., 1]) / .05) * (A[..., 2] > h[2] - .6)
            s = nose["split"]
            m = smooth((s * .05 - A[..., 0]) / (s * .035)) * in_y
            col *= (1 - .80 * m)[..., None]
            height -= .05 * smooth((.12 - A[..., 0]) / .12) * in_y * s
        k = np.abs(lips)
        lw = mouth.get("lip", .06)
        m = smooth((lw * (1 + .25 * nz(P, 3, 2)) - k) / (.45 * lw))[..., None]
        col = col * (1 - m) + m * lin(mouth.get("colour", (.12, .08, .08))) * np.exp(.10 * nz(P, 12, 2, (2.5, .6, 1)))[..., None]
        wet = np.maximum(wet * (1 - m[..., 0]), m[..., 0] * mouth.get("wet", .12))
        seam = smooth((.030 - k) / .024)
        col *= (1 - .85 * seam)[..., None]
        # light
        Pu, Pv = np.gradient(P, axis=1), np.gradient(P, axis=0)
        hu, hv = np.gradient(cv2.GaussianBlur(height, (0, 0), .7), axis=1), np.gradient(cv2.GaussianBlur(height, (0, 0), .7), axis=0)
        cu, cv_ = np.cross(Pv, N), np.cross(N, Pu)
        det = (Pu * cu).sum(-1, keepdims=True)
        g = (hu[..., None] * cu + hv[..., None] * cv_) / np.where(np.abs(det) < 1e-9, 1e-9, det)
        g *= np.minimum(1, .9 / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9))
        n = unit(N - g)
        f, shine = light(n, ao, wet)
        col = .93 * (.86 * col + .14 * (col @ S3)[..., None])      # as a camera sees it: a little less bright and less pure
        return col * f[..., None] + shine[..., None] * np.float64([1, .98, .94]) * .8


def paint_eye(d: Dict, side: int) -> np.ndarray:
    """(side, side, 4) sRGB. Centre = the direction of sight, edge = 90 degrees beside it."""
    S = side * 3
    y, x = (np.mgrid[:S, :S] + .5) / S * 2 - 1
    r, a = np.hypot(x, y) * 90, np.arctan2(y, x)
    iris, pupil = d.get("iris", 40), d.get("pupil", 16)
    nz = np.random.default_rng(5)
    rays = np.interp(a, np.linspace(-np.pi, np.pi, 181), np.r_[q := nz.uniform(-1, 1, 180), q[0]])
    col = np.broadcast_to(lin(d.get("white", (.80, .76, .72))), (S, S, 3)).copy()
    c = lin(d.get("colour", (.45, .28, .10))) * (1 + .22 * rays * (r > pupil))[..., None]
    c *= (.62 + .55 * smooth((r - pupil) / max(iris - pupil, 1)) - .65 * smooth((r - iris * .82) / (iris * .2)))[..., None]
    if "inner" in d:
        m = smooth((pupil + (iris - pupil) * .55 - r) / 8)[..., None]
        c = c * (1 - m) + m * lin(d["inner"])
    m = smooth((iris - r) / 3)[..., None]
    col = col * (1 - m) + m * c
    kind = d.get("shape", "round")
    X, Y = x * 90, y * 90
    if kind == "slit":
        q = np.hypot(X / (pupil * .30), Y / (pupil * 1.75))
    elif kind == "bar":
        q = (np.abs(X / (pupil * 1.5)) ** 3 + np.abs(Y / (pupil * .55)) ** 3) ** (1 / 3)
    elif kind == "none":
        q = np.full_like(r, 9.)
    else:
        q = r / pupil
    col *= (1 - smooth((1.08 - q) / .16))[..., None]
    col *= (.55 + .45 * smooth((y + .62) / .45))[..., None]           # the upper lid's shadow
    glow = d.get("glow", 0)
    if glow:
        col = col * (1 - glow) + glow * lin(d["colour"]) * (1.1 - .3 * (r / 90))[..., None]
    for cx, cy, s, k in ((.13, -.25, .085, 1.), (-.16, .18, .05, .25)):
        col += (k * smooth((s - np.hypot(x - cx, y - cy)) / (.5 * s)))[..., None] * d.get("gloss", 1.)
    out = np.clip(col, 0, 1) ** (1 / 2.2)
    return np.dstack([cv2.resize(out, (side, side), interpolation=cv2.INTER_AREA), np.ones((side, side))])


# ── ears, horns, tusks, manes ───────────────────────────────────────────────────────────────────────────────────────
def _grid(pts):
    """(rows, cols, 3) -> points, triangles, (s, t) 0..1."""
    r, c = pts.shape[:2]
    i = np.arange(r * c).reshape(r, c)
    a, b, d, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    t, s = np.meshgrid(np.linspace(0, 1, r), np.linspace(0, 1, c), indexing="ij")
    return pts.reshape(-1, 3), np.r_[np.c_[a, b, e], np.c_[a, e, d]], np.c_[s.ravel(), t.ravel()]


def leaf(at, height, width, lean=0., turn=0., back=0., cup=.35, tip=1.0, fold=0., round_=.5):
    """An ear. at: its root; lean: degrees outwards; turn: opening to the side; back: tilted back; tip: 1 pointed .. 0 round;
    fold: the upper part hangs down."""
    t, s = np.linspace(0, 1, 15), np.linspace(-1, 1, 11)
    wide = (1 - tip) * np.sqrt(np.clip(1 - (2 * np.clip(t, .35, 1) - 1) ** 2, 0, 1)) + tip * np.clip(1 - t, 0, 1) ** round_
    wide = wide * (.80 + .20 * smooth(t / .3)) * width / 2
    wide[-1] = max(wide[-1], .004)
    x = s[None] * wide[:, None]
    z = cup * (s[None] ** 2 - .6) * wide[:, None] + .02
    bend = np.radians(fold) * smooth((t - .30) / .45)
    dt = np.diff(t, prepend=0) * height
    y, zz = np.cumsum(dt * np.cos(bend)), np.cumsum(dt * np.sin(bend))
    p = np.stack([x, np.broadcast_to(y[:, None], x.shape), z + zz[:, None]], -1)
    return p @ (rotation(turn) @ rotation(0, 0, -lean) @ rotation(0, -back)).T + at


def tube(path, radius, n=10, flat=1.):
    """A horn or a tooth: rings round a path. Closed at the tip."""
    path = np.float64(path)
    k = np.linspace(0, len(path) - 1, 20)
    i = np.arange(len(path))
    if len(path) > 2:
        from scipy.interpolate import CubicSpline
        c = CubicSpline(i, path)(k)
    else:
        c = path[0] + (path[1] - path[0]) * k[:, None]
    r = np.interp(np.linspace(0, 1, 20), np.linspace(0, 1, len(radius)), radius)
    d = unit(np.gradient(c, axis=0))
    c, r, d = np.r_[c, c[-1:]], np.r_[r, 0], np.r_[d, d[-1:]]
    side = np.float64([.1, .2, 1.])
    if np.abs(d @ unit(side)).max() > .9:       # it points that way somewhere: the rings would twist there
        side = np.eye(3)[np.abs(d).max(0).argmin()]
    a = unit(np.cross(d, side))
    b = np.cross(d, a)
    w = np.linspace(0, 2 * np.pi, n + 1)
    return c[:, None] + r[:, None, None] * (np.cos(w)[None, :, None] * a[:, None] + flat * np.sin(w)[None, :, None] * b[:, None])


def ring(centre, inner, outer, z, out_z=-.3, wave=.06, seed=3, arc=(-180, 180), n=65):
    """A mane or a collar behind the head: a flat ring of `outer` (rx, ry up, ry down)."""
    w = np.radians(np.linspace(*arc, n))
    rng = np.random.default_rng(seed)
    q = np.linspace(0, 1, 6)
    half = rng.uniform(-1, 1, n)
    half = np.convolve(np.r_[half[-3:-1], half, half[1:3]], [.1, .25, .3, .25, .1], "valid")
    half = (half + half[::-1]) / 2
    sx, sy = np.sin(w), np.cos(w)
    o = np.stack([sx * outer[0], sy * np.where(sy > 0, outer[1], outer[2])], -1) * (1 + wave * half)[:, None]
    i = np.stack([sx * inner[0], sy * inner[1]], -1)
    xy = i[None] + (o - i)[None] * q[:, None, None]
    return np.dstack([xy + np.float64(centre)[:2], np.broadcast_to((z + out_z * q)[:, None], xy.shape[:2])])


class Parts:
    """Collects the extra meshes and their places in the strip under the skin picture."""

    def __init__(self, sh: Shaped, width: int):
        self.sh, self.w = sh, width
        self.pts, self.tri, self.cells, self.hang, self.uv = [], [], [], [], []
        self.x = self.y = self.row = self.n = 0

    def cell(self, w, h):
        if self.x + w > self.w:
            self.x, self.y, self.row = 0, self.y + self.row, 0
        at = self.x, self.y
        self.x, self.row = self.x + w, max(self.row, h)
        return at

    def add(self, pts, paint, size, anchor=None, both=True):
        p, t, st = _grid(pts)
        f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        if paint.get("solid"):
            mid = np.repeat(pts.mean(1), pts.shape[1], 0)                                          # of the ring of each point
            if (unit(f) * (p[t] - mid[t]).mean(1)).sum() * self.sh.b_sign < 0:
                t = t[:, ::-1]
        else:
            t = np.r_[t, t[:, ::-1]]            # a sheet is seen from both sides
        at = self.cell(*size)
        self.cells.append((at, size, pts, paint))
        b = self.sh.b
        if anchor is None:                      # the nearest point of the skin
            i = int(np.linalg.norm(self.sh.p - p[:pts.shape[1]].mean(0), axis=1).argmin())
            self.last = i, int(b.mirror[i])
        elif anchor != "last":                  # "u8", "l8": 8th point of the upper, lower lip, counted from the corner
            lip, i = (b.up if anchor[0] == "u" else b.lo), int(anchor[1:])
            self.last = int(lip[CR.COLUMNS - 1 - i]), int(lip[i])
        for side in ((1, -1) if both else (1,)):
            a = self.last[side < 0]
            self.pts.append(p * [side, 1, 1] - self.sh.p[a])
            self.hang.append(np.full(len(p), self.sh.b.ids[a]))
            self.tri.append((t if side > 0 else t[:, ::-1]) + self.n)
            self.uv.append((np.float64(at) + 1.5 + st * (np.float64(size) - 3)))
            self.n += len(p)

    def strip(self) -> int:
        return int(math.ceil((self.y + self.row) / 8) * 8)


def paint_part(at, size, pts, d, nz: Noise):
    """Colour (h, w, 4) of one part's cell."""
    w, h = size
    r, c = pts.shape[:2]
    v, u = np.mgrid[:h, :w].astype(np.float64)
    u, v = np.clip((u - 1) / (w - 3), 0, 1), np.clip((v - 1) / (h - 3), 0, 1)
    look = lambda a: map_coordinates(a, [v * (r - 1), u * (c - 1)], order=1)                         # noqa: E731
    P = np.dstack([look(pts[..., k]) for k in range(3)])
    N = unit(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
    kind = d["kind"]
    if kind != "horn":
        N *= np.where(N[..., 2:] < 0, -1, 1)
    else:
        mid = P.mean(1, keepdims=True)
        N *= np.sign((N * (P - mid)).sum(-1, keepdims=True))
    col = np.broadcast_to(lin(d["colour"]), P.shape).copy()
    a = np.ones((h, w))
    rng = nz.r
    hx = cv2.GaussianBlur(rng.standard_normal((h, w)), (0, 0), sigmaX=.8, sigmaY=6) * 3.5            # strands along v
    wet = .03
    ao = np.ones((h, w))
    if kind == "ear":
        edge = np.minimum(u, 1 - u) * 2
        m = smooth((edge - .22 - .05 * hx) / .30) * smooth((.93 - v) / .2)
        col = col * (1 - m[..., None]) + m[..., None] * lin(d.get("inside", (.62, .38, .34)))
        ao = 1 - .62 * smooth((edge - .3) / .6) * (1 - .6 * v)
        tuft = smooth((.55 + .22 * hx - v) / .3) * smooth((edge - .15) / .3) * d.get("tuft", .5) * smooth((.8 + .5 * hx) / .5)
        col = col * (1 - tuft[..., None]) + tuft[..., None] * lin(d.get("tuft_colour", d["colour"]))
        if "tip" in d:
            m = smooth((v - .72 + .04 * hx) / .12)[..., None]
            col = col * (1 - m) + m * lin(d["tip"])
        col *= np.exp(.12 * hx * d.get("fur", 1.))[..., None]
    elif kind == "horn":
        t = v
        f = d.get("rings", 0)
        col = col * (1 - smooth((t - .55) / .4)[..., None]) + smooth((t - .55) / .4)[..., None] * lin(d.get("tip", d["colour"]))
        if f:
            w_ = np.sin(t ** .8 * f * 2 * np.pi + .5 * np.sin(u * 2 * np.pi))
            col *= (1 + .28 * w_ * (1 - .7 * t))[..., None]
        col *= np.exp(.10 * hx)[..., None]
        wet = d.get("wet", .12)
        ao = .45 + .55 * smooth(t / .15)
    elif kind == "mane":
        tone = cv2.GaussianBlur(rng.standard_normal((1, w)), (0, 0), 1.0)[0] * 1.9
        tone = .6 * tone + np.repeat(.7 * rng.standard_normal(w // 7 + 1), 7)[:w]
        tuft = cv2.GaussianBlur(rng.standard_normal((1, w)), (0, 0), 4.)[0] * 3.5
        lengths = np.clip(.80 + .07 * tuft + .05 * tone, .58, .95)
        a = smooth((lengths[None] - v) / (.05 + .16 * v))
        col = col * (1 - smooth((v - .2) / .7)[..., None]) + smooth((v - .2) / .7)[..., None] * lin(d.get("tip", d["colour"]))
        col *= np.exp(.15 * tone[None] + .13 * hx)[..., None]
        ao = .30 + .70 * smooth(v / .55)
        N = unit(N + [0, .3, .6])
    elif kind == "fin":
        ray = np.abs(np.sin(u * d.get("rays", 7) * np.pi)) ** .5
        col *= (.55 + .45 * ray)[..., None]
        col = col * (1 - v[..., None] * .5) + v[..., None] * .5 * lin(d.get("tip", d["colour"]))
        wet = .1
    elif kind == "metal":
        wet = .5
    f, shine = light(N, ao, wet)
    return np.dstack([np.clip(col * f[..., None] + shine[..., None], 0, 1) ** (1 / 2.2), a])


# ── the inside of the mouth ─────────────────────────────────────────────────────────────────────────────────────────
def teeth_row(kind: str, upper: bool) -> List:
    """(place 0..1, width 0..1, height 0..1, shape). Shapes: cut (incisor), cone, saw (shark), peg, flat."""
    def spread(n, a, b, h, shape, k=1.0):
        x = np.linspace(a, b, n + 1)
        return [((x[i] + x[i + 1]) / 2, (x[i + 1] - x[i]) * k, h, shape) for i in range(n)]
    if kind == "human":
        w = [.055, .06, .062, .068, .075, .092] if upper else [.055, .06, .062, .066, .062, .060]
        h = [.6, .68, .74, .88, .80, 1.] if upper else [.68, .78, .84, .96, .88, .84]
        left, x = [], .5 - sum(w)
        for a, b in zip(w, h):
            left.append((x + a / 2, a, b, "cut"))
            x += a
        return left + [(1 - a, b, c, s) for a, b, c, s in left[::-1]]
    if kind in ("carnivore", "fangs"):
        big = 1.
        small = .36 if kind == "carnivore" else .55
        c = .27 if upper else .315
        side = spread(3, .06, c - .05, small * 1.15, "cone")
        front = spread(6, c + .055, 1 - c - .055, small, "cut")
        side += [(c, .075, big if upper else .9, "fang")]
        return side + front + [(1 - a, b, h, s) for a, b, h, s in side[::-1]]
    if kind == "grass":                         # horse: broad incisors above and below
        return spread(6, .24, .76, 1., "cut")
    if kind == "cud":                           # cow, sheep, deer: a pad above, incisors below
        return [] if upper else spread(8, .26, .74, 1., "cut")
    if kind == "rodent":
        return [(.455, .088, 1., "cut"), (.545, .088, 1., "cut")]
    if kind == "shark":
        return spread(13, .05, .95, 1., "saw")
    if kind == "peg":                           # crocodile, lizard, dragon
        x = np.linspace(.05, .95, 15 if upper else 14)
        return [(a, .050, .55 + .45 * abs(math.sin(i * 1.9)), "cone") for i, a in enumerate(x)]
    if kind == "needle":
        x = np.linspace(.08, .92, 17)
        return [(a, .034, .6 + .4 * abs(math.sin(i * 2.3)), "cone") for i, a in enumerate(x)]
    if kind == "snake":
        return [(.34, .05, 1., "fang"), (.66, .05, 1., "fang")] if upper else []
    if kind == "metal":
        return spread(9, .06, .94, 1., "flat", .92)
    if kind == "broken":
        return [t for i, t in enumerate(teeth_row("human", upper)) if i not in ((3, 8) if upper else (2, 6, 7))]
    return []                                   # beaks, frogs, turtles


def mouth_picture(d: Dict, half_px: float, seed: int):
    """(picture RGBA, the `inside` numbers). One picture of the open mouth."""
    scale = .72
    nz = np.random.default_rng(seed)
    W = int(2 * half_px * scale) + 8
    wide = W - 8
    gap = d.get("gape", .62) * wide
    H = int(gap) + 12
    SS = 2
    y, x = (np.mgrid[:H * SS, :W * SS] + .5) / SS
    t = np.clip((x - 4) / wide, 0, 1)
    arc = np.clip(1 - (2 * t - 1) ** 2, 0, 1) ** .5
    yu = 4 + .16 * gap * (1 - arc)
    yl = 4 + .16 * gap + .84 * gap * arc
    a, c = y - yu, yl - y
    depth = np.clip(np.minimum(a, c) / (.5 * gap), 0, 1)
    dark, flesh = lin(d.get("dark", (.085, .045, .045))), lin(d.get("flesh", (.52, .22, .20)))
    near = np.exp(-np.minimum(a, c) / (.16 * gap))
    col = dark + (flesh * .55 - dark) * near[..., None]
    tongue = d.get("tongue", (.66, .33, .31))
    rows = d.get("rows", (.10, .10))
    hu, hl = rows[0] * wide, rows[1] * wide
    if tongue is not None:
        tw = d.get("tongue_width", .56)
        cy, ry, rx = yl.max() - .10 * gap, .40 * gap, tw / 2 * wide
        q = np.hypot((x - W / 2) / rx, np.minimum(y - cy, 0) / ry)
        m = smooth((1 - q) / .07) * (c > -2)
        g = np.clip(1 - q, 0, 1) ** .5
        bumps = cv2.GaussianBlur(nz.standard_normal(x.shape), (0, 0), 3) * 6
        mid = np.exp(-((x - W / 2) / (.06 * wide)) ** 2)
        k = (.35 + .75 * g) * (1 + .05 * bumps) * (1 - .28 * mid)
        col = col * (1 - m[..., None]) + m[..., None] * lin(tongue) * k[..., None]
        col += (.10 * m * np.exp(-((np.abs(x - W / 2) - .12 * wide) / (.05 * wide)) ** 2 - ((y - cy + .24 * gap) / (.08 * gap)) ** 2))[..., None]
    kind = d.get("teeth", "human")
    gum, ivory = lin(d.get("gum", (.58, .30, .29))), lin(d.get("ivory", (.86, .80, .68)))
    for upper, h in ((True, hu), (False, hl)):
        row = teeth_row(kind, upper)
        s = a if upper else c                   # from the lip into the mouth
        if row or (kind == "cud" and upper):
            g = .38 * h if row else .9 * h
            m = smooth((g * (1 + .25 * np.sin(t * 70)) - s) / (.25 * g)) * (s > 0) * smooth((.5 - np.abs(t - .5)) / .05)
            col = col * (1 - m[..., None]) + m[..., None] * gum * (.55 + .6 * np.clip(s / g, 0, 1))[..., None]
        order = sorted(row, key=lambda q: -abs(q[0] - .5))
        for place, width, tall, shape in order:
            u = (t - place) / (width / 2)
            v = (s - .16 * h) / (h * tall - .16 * h)             # 0 gum .. 1 edge
            if shape == "cut":
                edge = (np.abs(u) ** 3.2 * .9 + np.clip(v - .0, 0, 2) ** 9) ** .5
                edge = np.maximum(np.abs(u) / (.86 + .12 * np.clip(v, 0, 1)), 0) ** 4 + np.clip(v, 0, 2) ** 10
            elif shape == "flat":
                edge = np.maximum(np.abs(u), np.clip(v, 0, 2)) ** 12
            elif shape == "saw":
                edge = np.abs(u) / np.maximum(1 - np.clip(v, 0, 1), .02) * .98
                edge = np.where(v > 1, 9, edge)
            else:
                edge = np.abs(u) / np.maximum((1 - np.clip(v, 0, 1)) ** (.62 if shape == "cone" else .55), .02)
                edge = np.where(v > 1, 9, edge)
            m = smooth((1 - edge) / .16) * (v > -.35)
            if not m.any():
                continue
            side = np.clip(1 - np.abs(u) ** 2.4, 0, 1)
            body = (.38 + .62 * side ** .6) * (.60 + .40 * smooth(v / .35)) * (1 - .45 * smooth((abs(place - .5) - .1) / .4))
            tone = ivory * (1 + .05 * nz.uniform(-1, 1)) * np.float64([1, 1, 1 - .05 * nz.uniform(0, 1)])
            if d.get("dirty"):
                body = body * (1 - d["dirty"] * smooth((.5 - v) / .5))
            shine = .16 * np.exp(-((u + .25) / .22) ** 2 - ((v - .45) / .25) ** 2)
            col = col * (1 - m[..., None]) + m[..., None] * (tone * body[..., None] + shine[..., None])
    col *= (.50 + .50 * smooth(a / (.10 * gap)))[..., None]                                      # shade of the upper lip
    col *= (.35 + .65 * smooth((.5 - np.abs(t - .5)) / .14))[..., None]
    col = cv2.resize(np.clip(col, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) ** (1 / 2.2)
    xs = np.linspace(4, W - 4, 21)
    q = np.clip(1 - (2 * (xs - 4) / wide - 1) ** 2, 0, 1) ** .5
    up, low = 4 + .16 * gap * (1 - q), 4 + .16 * gap + .84 * gap * q
    ins = dict(upper_edge=[xs.round(2).tolist(), up.round(2).tolist()], lower_edge=[xs.round(2).tolist(), low.round(2).tolist()],
               scale=scale, rows=[round(max(hu, 2) / scale, 2), round(max(hl, 2) / scale, 2)],
               dark=[float(v) for v in np.float64(d.get("dark", (.085, .045, .045)))])
    if not teeth_row(kind, True) or not teeth_row(kind, False):                                   # nothing that could touch
        ins["rows"] = [min(ins["rows"][0], 40.), min(ins["rows"][1], 40.)]
    return np.dstack([col, np.ones((H, W), np.float32)]), ins


# ── one creature ────────────────────────────────────────────────────────────────────────────────────────────────────
def make(b: Base, name: str, d: Dict, path: str) -> Dict:
    """Builds and saves one creature. Returns numbers about it."""
    seed = zlib.crc32(name.encode()) & 0xFFFF
    sh = Shaped(b, d)
    f = np.cross(sh.p[b.tri[:, 1]] - sh.p[b.tri[:, 0]], sh.p[b.tri[:, 2]] - sh.p[b.tri[:, 0]])
    sh.b_sign = float(np.sign((f * sh.n[b.tri].mean(1)).sum()))
    uv = unroll(sh)
    nz = Noise(seed)
    parts = Parts(sh, SIDE)
    ball = 96
    ball_at = parts.cell(ball, ball)
    top = lambda x, y: sh.solid.front(np.float64([[x, y]]))[0]                                       # noqa: E731
    if sh.eye_r > 1.3 * EYE_R:                  # large, wide open eyes: the lids get an inner side, else one looks past the eye
        rim = sh.p[b.rims[b.eye_side.index(1.)]]
        rim = np.r_[rim, rim[:1]] - sh.eye_c
        parts.add(np.stack([sh.eye_c + rim * k for k in (1., .94, .86)]), {"kind": "horn", "colour": d["eye"].get("lid", (.07, .05, .05))}, (48, 16))
    for q in d.get("parts", ()):
        q = dict(q)
        kind, look, size = q.pop("type"), q.pop("look"), q.pop("size", None)
        anchor = q.pop("hang", None)
        both = q.pop("both", True)
        root = sh.line[CR.COLUMNS - 1 - int(anchor[1:])] if anchor and anchor != "last" else 0
        if kind in ("ear", "fin"):
            q["at"] = np.float64(q["at"]) + root
            parts.add(leaf(**q), {"kind": kind, **look}, size or (110, 120), anchor, both)
        elif kind == "horn":
            way, r = np.float64(q["path"]), list(q["radius"])
            if anchor is None:                  # its open end goes deeper into the head
                way, r = np.r_[[way[0] - unit(way[1] - way[0]) * max(.22, r[0])], way], r[:1] + r
            parts.add(tube(**{**q, "path": way, "radius": r}), {"kind": "horn", "solid": True, **look}, size or (64, 120), anchor, both)
        elif kind == "tusk":                    # root relative to the lip point it hangs from
            parts.add(tube([root + o for o in np.float64(q["path"])], q["radius"]), {"kind": "horn", "solid": True, **look}, size or (32, 64), anchor)
        elif kind == "mane":
            parts.add(ring(**q), {"kind": "mane", **look}, size or (SIDE, 120), None, False)
    strip = parts.strip()
    h_all = SIDE + strip
    num, bary = _raster(uv, b.tri, SIDE, SIDE)
    P, N = _carry(num, bary, b.tri, sh.p), unit(_carry(num, bary, b.tri, sh.n))
    tree = cKDTree(np.stack([np.interp(np.linspace(0, 28, 400), np.arange(29), sh.line[:, k]) for k in range(3)], 1))
    dist = tree.query(P.reshape(-1, 3))[0].reshape(SIDE, SIDE)
    ao = 0
    for s, w in ((.06, .25), (.15, .35), (.35, .4)):
        ao = ao + w * np.clip(sh.solid((P + N * s).reshape(-1, 3)).reshape(SIDE, SIDE) / s, 0, 1)
    ao = np.clip(ao * 1.15, 0, 1)
    art = Painter3D(sh, seed + 1)
    face = np.clip(art.face(P, N, d, dist, ao, None), 0, 1) ** (1 / 2.2)
    low = d.get("end", -1.45)                   # the neck fades out below this height
    alpha = smooth((P[..., 1] - low + .12 * nz(P, 2.5, 2)) / .30)
    if "end" not in d:                          # and behind the jaw it is not drawn at all: the plate's own neck stays
        back = -.95 + .45 * smooth((-.60 - P[..., 1]) / .4)                                         # lower down also its front
        alpha *= 1 - smooth((-.25 - P[..., 1]) / .35) * smooth((back + .1 * nz(P, 2.5, 2) - P[..., 2]) / .30)
    pic = np.zeros((h_all, SIDE, 4))
    pic[:SIDE] = np.dstack([face, alpha])
    eye = paint_eye(d["eye"], ball)
    pic[SIDE + ball_at[1]:SIDE + ball_at[1] + ball, ball_at[0]:ball_at[0] + ball] = eye
    for at, size, pts, look in parts.cells:
        pic[SIDE + at[1]:SIDE + at[1] + size[1], at[0]:at[0] + size[0]] = paint_part(at, size, pts, look, nz)
    pic = np.round(pic * 63) / 63               # a smaller file; the steps are below the grain of the skin
    pic[cv2.dilate((pic[..., 3] > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0] = 0
    V = b.V
    UV, off, sp = -np.ones((V, 2)), np.zeros((V, 3)), np.zeros((V, 58))
    UV[b.ids] = uv * [1, SIDE / h_all]
    off[b.ids] = sh.p - b.h
    reach = d["mouth"].get("reach", .45)
    sp[b.ids] = sh.spread(reach)
    for x, q, w in zip(b.balls, sh.balls, sh.ball_dir):
        off[x] = q - b.p[x]
        r = np.arccos(np.clip(w[:, 2], -1, 1)) / (np.pi / 2)
        k = np.minimum(r, .97)[:, None] * unit(w[:, :2] * [1, -1])
        k[:, 0] *= 1 if x is b.balls[0] else -1                                                      # the glint stays on one side
        UV[x] = (np.float64(ball_at) + ball * (k + 1) / 2 + [0, SIDE]) / [SIDE, h_all]
    half = d["mouth"]["half"] * CR.REF
    mouth, ins = mouth_picture(d.get("inside", {}), half, seed)
    hard = d["mouth"].get("hard", False)
    come = 0. if hard else round(min(60, 30 * half / 160), 1)
    meta = dict(id="c2c:" + name, name=d["name"], group=d["group"], head_sha256=b.sha, lip_quality=d.get("quality", "medium"),
                source="computed by creature_make.py, no pictures used", author="Code2Collapse", licence="Apache-2.0", link="",
                changes="", turn_ok_deg=35,
                lips=dict(reach=d["mouth"].get("corner", 1.), up=d["mouth"].get("up", .35), narrow=[come, come], pivot=.5, pucker=[.93, .87],
                          full=[0. if hard else 10., 60., max(60., half * .6)], carry=1.), inside=ins, draw=dict(depth=6.))
    extra = None
    if parts.n:
        puv = np.concatenate(parts.uv)
        extra = dict(points=np.concatenate(parts.pts), tri=np.concatenate(parts.tri), uv=(puv + [0, SIDE]) / [SIDE, h_all],
                     on=np.concatenate(parts.hang))
    UV, off = np.round(UV * 4096) / 4096, np.round(off * 1024) / 1024                                # a tenth of a pixel; packs well
    mouth = np.round(mouth * 63) / 63
    files = lambda **k: CR.save(path, meta, off, sp, UV, pic, mouth, parts=extra, **k)             # noqa: E731
    files()
    files(thumb=portrait(path, b.head))
    return dict(folds=sh.folds, stretch=sh.stretch, points=parts.n, size=(SIDE, h_all), kb=os.path.getsize(path) // 1024)


def portrait(path: str, head, side: int = 176) -> np.ndarray:
    """(side, side, 4) 0..1: the creature from the front, mouth closed. For the picker."""
    import torch

    from . import creature_draw as CD

    b = CR.Bound(CR.load(path, CR.VERTICES), head, np.zeros(head.id_basis.shape[0]))
    flip = np.float32([1, -1, -1])
    v = head.template.numpy() * flip
    v = v - v[np.r_[CR.UPPER, CR.LOWER]].mean(0) + np.float32([0, 0, 14 * b.eye])
    rot = np.tile(np.eye(3, dtype=np.float32), (4, 1, 1))
    rot[0] = np.diag(flip)
    f = 14 * side * .19
    cam = CR.Camera(f, f, side / 2, side * .80)
    s = b.shape(v.astype(np.float32), rot, cam, False)
    d = CD.Painter(b, torch.device("cpu"), 2).draw([CD.moment(s, 1., -1.)], cam, (side, side))
    out = np.zeros((side, side, 4), np.float32)
    h, w = d.alpha.shape
    out[d.y0:d.y0 + h, d.x0:d.x0 + w] = np.dstack([d.rgb.numpy(), d.alpha.numpy()])
    out = np.round(np.clip(out, 0, 1) * 31) / 31
    out[out[..., 3] == 0] = 0
    return out


def main(argv=None) -> int:
    from .creature_set import SET
    from .head import HeadModel
    from .weights import FILES

    a = argparse.ArgumentParser(description="Makes the creature files of Face Guide GNM.")
    a.add_argument("names", nargs="*", help="creatures of creature_set.py; none: all")
    a.add_argument("--head", required=True, help="gnm_head.npz")
    a.add_argument("--out", default=CR.shipped_dir(), help="folder for the files")
    a = a.parse_args(argv)
    wrong = [n for n in a.names if n not in SET]
    if wrong:
        print("not in creature_set.py:", ", ".join(wrong))
        return 2
    os.makedirs(a.out, exist_ok=True)
    b = Base(HeadModel(a.head), FILES["head"].sha256)
    for n in a.names or SET:
        print(n, make(b, n, SET[n], os.path.join(a.out, n + ".npz")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
