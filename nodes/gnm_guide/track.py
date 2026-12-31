"""Follow ONE face through a clip and measure its 729 points on every frame it is really seen.

New code; `scene_cuts` and the idea of a mask gate PORTED FROM: ComfyUI-MFM gnm_native.py
(https://github.com/alisson-anjos/ComfyUI-MFM, commit 342f8514b977938a80e21ffb2bbe223c2c9d0759, Apache-2.0).

Lost-frame rule, measured on the GLR small model (2026-12-31): a face scores 0.975 or more, also with its lower or upper
half covered; background, cloth, noise, black and the plate with the face painted out score 0.88 or less. SEEN sits
between.
Same-person rule, measured the same day: the upper face, laid over that of the frames before by its points and freed of
lighting, correlates 0.92 or more with itself over 60 frames; two other people gave 0.09 or less. SAME sits between.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
from typing import Callable, List, Optional, Sequence

import cv2
import numpy as np

from .landmarks import BoundingBox, LandmarkModel, ROI, Rectangle, extract_tight_box

SEEN = 0.93
FOUND = 0.95
SAME, SAME_AFTER_CUT = 0.40, 0.60
LOOK = 48                   # side of the straightened upper face
CUT = 0.5
AHEAD = 8                   # frames looked at together from the last good box
# (expansion, shift x, shift y) of each view of a frame; the first is the model's own framing
VIEWS = ((0.20, 0.0, 0.0), (0.20, -0.04, -0.02), (0.20, 0.04, 0.02), (0.10, 0.0, 0.0), (0.30, 0.0, 0.0),
         (0.30, 0.03, -0.03), (0.12, -0.02, 0.03), (0.25, -0.03, 0.03))


class NoFaceFound(ValueError):
    pass


@dataclass
class Track:
    points: np.ndarray                          # (T, L, 2) px of the frames given
    sigma: np.ndarray                           # (T, L)
    boxes: np.ndarray                           # (T, 4) xyxy, nan where lost
    confidence: np.ndarray                      # (T,)
    seen: np.ndarray                            # (T,) bool
    faces: List[List[float]]                    # every face found on the frame the choice was made on
    chosen: int = 0
    chosen_frame: int = 0
    notes: List[str] = field(default_factory=list)
    cuts: List[int] = field(default_factory=list)       # first frame of every new shot


class Pool:
    """A few landmark model instances (one thread group each)."""

    def __init__(self, model_dir: str):
        cpus = max(1, os.cpu_count() or 4)
        n = max(1, min(8, cpus // 4))
        self.models = [LandmarkModel(model_dir, num_threads=max(1, min(4, cpus // n))) for _ in range(n)]
        self.pool = ThreadPoolExecutor(max_workers=n)

    @property
    def landmark_vertices(self) -> np.ndarray:
        return self.models[0].landmark_indices

    def close(self):
        self.pool.shutdown(wait=True)
        for m in self.models:
            m.close()

    def run(self, jobs: Sequence[tuple]) -> List[tuple]:
        """jobs = (frame, box, view) -> (points (L, 2), sigma (L,), box or None), in order."""
        n = len(self.models)

        def work(k):
            return [(i, _measure(self.models[k], *jobs[i])) for i in range(k, len(jobs), n)]
        out: List = [None] * len(jobs)
        for f in [self.pool.submit(work, k) for k in range(min(n, len(jobs)))]:
            for i, r in f.result():
                out[i] = r
        return out


def _measure(m, frame, box: Rectangle, view):
    e, dx, dy = view
    b = Rectangle(top_left=box.top_left + np.array([dx, dy], np.float32) * box.size, size=box.size)
    pred = m.predict_from_rois([frame], [ROI.from_box(b, m.roi_size, e)])
    pts = pred.image_coordinates[0]
    tight = extract_tight_box(image_coordinates=pts, normalized_sigmas=pred.normalized_sigmas[0],
                              image_rectangle=Rectangle.from_image(frame), crop_to_image=m.crop_to_image)
    return pts, pred.image_sigmas[0].mean(-1), tight


def _settle(pool, frame, starts: List[Rectangle], steps: int = 3) -> List[BoundingBox]:
    """Let each start box walk onto a face; those that end on one."""
    cur = list(starts)
    for _ in range(steps):
        res = pool.run([(frame, b, VIEWS[0]) for b in cur])
        cur = [r[2] for r in res if r[2] is not None and max(r[2].size) < 4 * max(frame.shape[:2]) and r[2].confidence > 0.7]
        if not cur:
            return []
    return [b for b in cur if b.confidence >= FOUND]


def _apart(a: Rectangle, b: Rectangle) -> float:
    """Distance of the centres in face sizes."""
    return float(np.linalg.norm(a.center - b.center) / max(1.0, max(*a.size, *b.size)))


def find_faces(pool, frame: np.ndarray, extra: Sequence[Rectangle] = ()) -> List[BoundingBox]:
    """Faces of one frame, largest first: the whole frame, then squares of half and a third of it (small faces)."""
    H, W = frame.shape[:2]
    starts = list(extra) + [Rectangle(size=(W, H))]
    for part in (1, 2, 3):
        s = max(64.0, min(H, W) / part)
        if part == 1 and max(H, W) < 1.15 * s:
            continue
        xs = np.linspace(0, W - s, int(np.ceil(1.6 * W / s - 0.6)) or 1)
        ys = np.linspace(0, H - s, int(np.ceil(1.6 * H / s - 0.6)) or 1)
        starts += [Rectangle(top_left=(x, y), size=(s, s)) for y in ys for x in xs]
    out: List[BoundingBox] = []
    for b in sorted(_settle(pool, frame, starts), key=lambda b: -b.confidence):
        if all(_apart(b, o) > 0.35 for o in out):
            out.append(b)
    return sorted(out, key=lambda b: -b.area)


def scene_cuts(pictures: np.ndarray) -> List[int]:
    """First frame of every new shot: the colours of the whole picture change at once and do not come back within 8
    frames (a flash is no cut). pictures (T, h, w, 3) uint8, small ones will do."""
    q = (pictures // 64).reshape(len(pictures), -1, 3).astype(np.int32)
    h = np.stack([np.bincount(x[:, 0] * 16 + x[:, 1] * 4 + x[:, 2], minlength=64) for x in q]).astype(np.float32)
    h /= np.maximum(h.sum(1, keepdims=True), 1)
    dist = lambda a, b: 0.5 * float(np.abs(h[a] - h[b]).sum())                              # noqa: E731
    cuts, i = [], 1
    while i < len(h):
        if dist(i, i - 1) > CUT:
            back = next((j for j in range(i + 1, min(len(h), i + 9)) if dist(j, i - 1) < 0.6 * CUT), None)
            if back is not None:
                i = back + 1
                continue
            cuts.append(i)
        i += 1
    return cuts


class _Looks:
    """What the chosen face looks like: its upper half, straightened by the face points, without light and contrast."""

    def __init__(self, frame, points, rigid):
        self.rigid = rigid
        self.ref = points[rigid]
        lo, hi = self.ref.min(0), self.ref.max(0)
        k = np.maximum(hi - lo, 1) / LOOK
        self.window = np.array([[k[0], 0, lo[0]], [0, k[1], lo[1]], [0, 0, 1]])
        self.kept = [self.of(frame, points)]

    def of(self, frame, points) -> np.ndarray:
        a = np.c_[self.ref, np.ones(len(self.ref))]
        m = (np.linalg.lstsq(a, points[self.rigid], rcond=None)[0].T @ self.window).astype(np.float32)
        g = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY)
        k = float(np.sqrt(abs(np.linalg.det(m[:, :2]))))
        if k > 1.5:                                     # a large face: average first, only round the face
            p = points[self.rigid]
            x0, y0 = np.maximum(p.min(0) - 4 * k, 0).astype(int)
            x1, y1 = np.maximum(p.max(0) + 4 * k, 1).astype(int)
            w = g[y0:y1, x0:x1]
            if w.size:
                g = cv2.GaussianBlur(w, (0, 0), 0.5 * k)
                m = m - np.array([[0, 0, x0], [0, 0, y0]], np.float32)
        c = cv2.warpAffine(g, m, (LOOK, LOOK), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        c = np.log(c.astype(np.float32) + 8)
        c -= cv2.GaussianBlur(c, (0, 0), 8)
        return c / np.sqrt(cv2.GaussianBlur(c * c, (0, 0), 8) + 1e-3)

    def likeness(self, x) -> float:
        n = float(np.sqrt((x * x).mean())) or 1.0
        return max(float((x * y).mean()) / (n * (float(np.sqrt((y * y).mean())) or 1.0)) for y in self.kept)

    def learn(self, x, likeness: float) -> None:
        """The last one always, and up to 24 that look different (another turn of the head)."""
        if likeness < 0.85 and len(self.kept) < 24:
            self.kept.insert(1, x)
        if len(self.kept) == 1:
            self.kept.append(x)
        self.kept[-1] = x


def _cover(mask, box) -> float:
    H, W = mask.shape
    x0, x1 = max(0, int(box.left)), min(W, int(box.right) + 1)
    y0, y1 = max(0, int(box.top)), min(H, int(box.bottom) + 1)
    return float(mask[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else 0.0


def _mask_box(mask) -> Optional[Rectangle]:
    ys, xs = np.nonzero(mask > 0.5)
    if len(xs) < 16:
        return None
    return Rectangle(top_left=(xs.min(), ys.min()), size=(np.ptp(xs) + 1, np.ptp(ys) + 1))


def follow(pool, frame_at: Callable[[int], np.ndarray], T: int, *, face_index: int = 0, views: int = 5,
           mask_at: Optional[Callable[[int], Optional[np.ndarray]]] = None, mask_every_frame: bool = False,
           rigid: Optional[np.ndarray] = None, cuts: Sequence[int] = (), check=lambda: None, tick=lambda f: None) -> Track:
    """face_index 0 = largest face, 1.. = the n-th face from the left on the frame where a face is first found.
    mask_at(i) -> (h, w) 0..1 at the size of the frames; one mask for the clip only picks the face; one per
    frame also decides on its own after a jump or a cut. rigid (L,) bool: the points that do not move with the face's
    expression. cuts: first frames of new shots; there the face counts as lost unless it clearly looks the same."""
    L = len(pool.landmark_vertices)
    tr = Track(np.zeros((T, L, 2), np.float32), np.full((T, L), np.inf, np.float32), np.full((T, 4), np.nan, np.float32),
               np.zeros(T, np.float32), np.zeros(T, bool), [])
    seed, first = None, 0
    probes = list(range(0, T, max(1, min(4, T // 8 or 1))))
    for first in probes:
        check()
        fr = frame_at(first)
        mk = mask_at(first) if mask_at else None
        mb = _mask_box(mk) if mk is not None else None
        if mask_at and mb is None:
            continue
        faces = find_faces(pool, fr, [mb] if mb is not None else [])
        if mb is not None:
            faces = sorted([f for f in faces if _cover(mk, f) >= 0.25], key=lambda f: -_cover(mk, f))
        if not faces:
            continue
        ltr = sorted(faces, key=lambda f: float(f.center[0]))
        if mask_at or face_index <= 0:
            seed = faces[0]
        elif face_index <= len(ltr):
            seed = ltr[face_index - 1]
        else:
            raise NoFaceFound(f"Face Guide GNM: face_index is {face_index}, but frame {first} shows {len(ltr)} "
                              f"face(s). Use 0 (largest) or 1 to {len(ltr)}, counted from the left.")
        tr.faces = [[float(x) for x in f.xyxy] for f in ltr]
        tr.chosen = next(i for i, f in enumerate(ltr) if f is seed) + 1
        break
    if seed is None:
        raise NoFaceFound("Face Guide GNM: no face was found " + ("inside face_mask" if mask_at else "in the clip")
                          + f" ({len(probes)} frames checked). The face must be at least about 100 px tall; crop closer, "
                            "or wire a face_mask over it.")
    tr.chosen_frame = first
    use = VIEWS[:max(1, min(int(views), len(VIEWS)))]
    if rigid is None or np.count_nonzero(rigid) < 8:
        rigid = np.ones(L, bool)
    looks = _Looks(frame_at(first), pool.run([(frame_at(first), seed, VIEWS[0])])[0][0], rigid)
    done = [0]
    tr.cuts = [int(c) for c in cuts]
    shot = np.searchsorted(np.asarray(tr.cuts, int), np.arange(T), side="right")
    own = {int(shot[first])}                            # shots in which the face has been recognised

    def accept(i, frame, box, points, ref, gap) -> str:
        """'' = this is still our face, else why not."""
        if box is None or box.confidence < SEEN:
            return "no face at the last position"
        if _apart(box, ref) > min(1.2, 0.5 + 0.08 * gap):
            return "the face jumped away"
        if not 0.6 < box.height / max(ref.height, 1.0) < 1.67:
            return "the face size jumped"
        if mask_every_frame and mask_at:
            mk = mask_at(i)
            if mk is not None and _cover(mk, box) < 0.15:
                return "outside face_mask"
            if mk is not None:
                return ""                                                   # the mask says which face it is
        new = int(shot[i]) not in own
        x = looks.of(frame, points)
        like = looks.likeness(x)
        if like < (SAME_AFTER_CUT if new else SAME):
            return "another picture after a scene cut" if new else "a different-looking face"
        looks.learn(x, like)
        own.add(int(shot[i]))
        return ""

    def sweep(order: List[int]):
        ref, gap, at = Rectangle(top_left=seed.top_left, size=seed.size), 0, 0
        while at < len(order):
            check()
            ids = order[at:at + AHEAD]
            frames = [frame_at(i) for i in ids]
            firsts = pool.run([(f, ref, VIEWS[0]) for f in frames])
            good = []
            base, g0 = ref, gap
            for k, (i, f) in enumerate(zip(ids, frames)):
                pts, _s, box = firsts[k]
                why = accept(i, f, box, pts, base, g0)
                if why:
                    here = _mask_box(mask_at(i)) if mask_every_frame and mask_at else None
                    near = _settle(pool, f, [here or base], 3)
                    if near:
                        pts, _s, box = pool.run([(f, near[0], VIEWS[0])])[0]
                        why = accept(i, f, box, pts, here or base, g0)
                if why:
                    g0 += 1
                    tr.notes.append(f"{i}|{why}")
                else:
                    good.append((i, f, box))
                    base, g0 = box, 0
            res = pool.run([(f, b, v) for _i, f, b in good for v in use])
            for k, (i, f, b) in enumerate(good):
                r = res[k * len(use):(k + 1) * len(use)]
                conf = float(np.mean([x[2].confidence if x[2] is not None else 0.0 for x in r]))
                tr.points[i] = np.mean([x[0] for x in r], 0)
                tr.sigma[i] = np.mean([x[1] for x in r], 0)
                p = tr.points[i]
                tr.boxes[i] = np.concatenate([p.min(0), p.max(0)])
                tr.confidence[i], tr.seen[i] = conf, conf >= SEEN
                if not tr.seen[i]:
                    tr.notes.append(f"{i}|the points are not reliable")
            if good:
                x = tr.boxes[good[-1][0]]
                base = Rectangle(top_left=x[:2], size=x[2:] - x[:2])
            ref, gap = base, g0
            at += len(ids)
            done[0] += len(ids)
            tick(done[0] / T)

    sweep(list(range(first, T)))
    if first:
        sweep(list(range(first - 1, -1, -1)))
    for a, _b in runs(~tr.seen):                          # say when a face is somewhere else: it was NOT used
        if len([n for n in tr.notes if n.startswith("elsewhere")]) < 4:
            check()
            other = find_faces(pool, frame_at(a))
            if other:
                c = other[0].center
                tr.notes.append(f"elsewhere|frame {a}: a face is at x {c[0]:.0f}, y {c[1]:.0f}; it was not used there")
    return tr


def runs(flags: np.ndarray) -> List[tuple]:
    """[(start, end)) of every stretch of True."""
    f = np.concatenate([[False], np.asarray(flags, bool), [False]])
    d = np.flatnonzero(f[1:] != f[:-1])
    return [(int(a), int(b)) for a, b in zip(d[::2], d[1::2])]
