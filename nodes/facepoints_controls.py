"""User controls for Face Landmarks (FacepointsLandmarksC2C), A27 FACE-001.

Pure functions, no model: colours, alpha drawing, processing / output resolution maps, face-mask operations,
temporal landmark stabilisation and stable face identity. The node (nodes/facepoints_landmarks.py) calls them; every
default reproduces the node's earlier output exactly.

Coordinates: points are (x, y) in pixels of the image they belong to. A Resample maps source pixels to another size:
x' = x * sx, y' = y * sy (pixel corners at 0, so a full-size box maps exactly).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ── colours ────────────────────────────────────────────────────────────────────────────────────────────────────────

_HEX = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def parse_hex(value: str, what: str) -> Tuple[int, int, int]:
    """'#RRGGBB' / 'RRGGBB' / '#RGB' -> (r, g, b) 0..255. Anything else is an error that names the control."""
    m = _HEX.match(str(value or "").strip())
    if not m:
        raise ValueError(f"{what}: '{value}' is not a colour - write it as #RRGGBB (e.g. #FF8C00)")
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_to_bgr(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """The node draws with OpenCV on BGR canvases; the controls are RGB (what a colour picker shows)."""
    return int(rgb[2]), int(rgb[1]), int(rgb[0])


def bgr_to_hex(bgr: Sequence[int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(int(bgr[2]), int(bgr[1]), int(bgr[0]))


def scale_colour(bgr: Sequence[int], k: float) -> Tuple[int, int, int]:
    return tuple(int(v * k) for v in bgr)


# ── drawing with real alpha ────────────────────────────────────────────────────────────────────────────────────────

def _circles(target, pts, colours, radius) -> None:
    import cv2
    for (x, y), col in zip(pts, colours):
        if np.isfinite(x) and np.isfinite(y):
            cv2.circle(target, (int(round(x)), int(round(y))), int(radius), col, -1, lineType=cv2.LINE_AA)


def draw_points(canvas: np.ndarray, pts: np.ndarray, colour, radius: int, alpha=None, factor=None) -> None:
    """Filled anti-aliased dots, in point order.

    factor (per point, 0..1) scales a point's colour (the old 'faint' look). alpha (scalar or per point, 0..1):
    fully opaque points are drawn straight onto the canvas in point order - exactly the old drawing; points below 1
    are drawn on a copy and alpha-blended over the canvas, one blend per alpha level (real transparency, not
    darkening). Alpha 0 draws nothing."""
    import cv2
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    n = len(pts)
    a = np.ones(n) if alpha is None else np.broadcast_to(np.asarray(alpha, np.float64), (n,)).copy()
    f = np.ones(n) if factor is None else np.broadcast_to(np.asarray(factor, np.float64), (n,)).copy()
    cols = [colour if f[i] >= 1 else scale_colour(colour, f[i]) for i in range(n)]
    a = np.round(a, 4)
    for level in sorted(set(a.tolist()), reverse=True):
        sel = np.nonzero(a == level)[0]
        if level <= 0 or len(sel) == 0:
            continue
        if level >= 1:
            _circles(canvas, pts[sel], [cols[i] for i in sel], radius)
            continue
        layer = canvas.copy()
        _circles(layer, pts[sel], [cols[i] for i in sel], radius)
        cv2.addWeighted(layer, float(level), canvas, 1.0 - float(level), 0.0, dst=canvas)


def point_alpha(conf: Optional[np.ndarray], n: int, threshold: float, mode: str, low_opacity: float,
                opacity: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """(alpha per point, colour factor per point) for low-confidence handling.

    mode 'dim' = the old look: an unsure point keeps its opacity but its colour is scaled by low_opacity;
    'fade' = real transparency at low_opacity; 'hide' = not drawn; 'keep' = drawn like a sure point.
    opacity multiplies every point's alpha (overlay blend strength)."""
    alpha = np.full(n, float(opacity))
    factor = np.ones(n)
    if conf is None or mode == "keep":
        return alpha, factor
    unsure = np.asarray(conf, np.float64) < float(threshold)
    if mode == "dim":
        factor[unsure] = float(low_opacity)
    elif mode == "fade":
        alpha[unsure] *= float(low_opacity)
    elif mode == "hide":
        alpha[unsure] = 0.0
    else:
        raise ValueError(f"unknown low-confidence mode {mode!r}")
    return alpha, factor


# ── resolution ─────────────────────────────────────────────────────────────────────────────────────────────────────

PROCESSING_SIZES = ("source", "512", "768", "1024", "1536", "2048", "custom")
OUTPUT_SIZES = ("original", "512 x 512", "768 x 768", "1024 x 1024", "1280 x 720", "720 x 1280", "1920 x 1080",
                "1080 x 1920", "custom")


@dataclass(frozen=True)
class Resample:
    """Source pixels -> target pixels: x' = x * sx, y' = y * sy."""
    sx: float = 1.0
    sy: float = 1.0
    width: int = 0
    height: int = 0

    @property
    def identity(self) -> bool:
        return self.sx == 1.0 and self.sy == 1.0

    def points(self, p: np.ndarray) -> np.ndarray:
        if self.identity:
            return p
        return np.asarray(p, np.float64) * np.array([self.sx, self.sy])

    def box(self, b: Sequence[float]) -> Tuple[float, ...]:
        """(x0, y0, side) square crop box: the side scales with the mean factor (it stays a square)."""
        if self.identity:
            return tuple(b)
        x0, y0, side = b
        return (x0 * self.sx, y0 * self.sy, side * (self.sx + self.sy) / 2.0)

    def length(self, v):
        """A length in px (std, face size): the mean factor (exact when the aspect is kept)."""
        return v if self.identity else np.asarray(v, np.float64) * (self.sx + self.sy) / 2.0

    def inverse(self, src_w: int, src_h: int) -> "Resample":
        return Resample(1.0 / self.sx, 1.0 / self.sy, src_w, src_h)


def processing_resample(w: int, h: int, preset: str, custom_max: int) -> Resample:
    """Downscale only: the longer side to at most the chosen maximum, aspect kept. 'source' = no change."""
    if preset not in PROCESSING_SIZES:
        raise ValueError(f"resolution_processing: unknown preset {preset!r} (one of {', '.join(PROCESSING_SIZES)})")
    if preset == "source":
        return Resample(1.0, 1.0, w, h)
    limit = int(custom_max) if preset == "custom" else int(preset)
    if limit < 64:
        raise ValueError("resolution_processing_max: at least 64 px")
    if max(w, h) <= limit:
        return Resample(1.0, 1.0, w, h)
    s = limit / float(max(w, h))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    return Resample(nw / w, nh / h, nw, nh)


def output_resample(w: int, h: int, preset: str, cw: int, ch: int, keep_aspect: bool) -> Resample:
    """'original' = the input size. A target W x H: with keep_aspect the image is scaled to fit inside it (the
    output is that fitted size, no padding); without, it is stretched to exactly W x H."""
    if preset not in OUTPUT_SIZES:
        raise ValueError(f"resolution_output: unknown preset {preset!r} (one of {', '.join(OUTPUT_SIZES)})")
    if preset == "original":
        return Resample(1.0, 1.0, w, h)
    if preset == "custom":
        tw, th = int(cw), int(ch)
    else:
        tw, th = (int(v) for v in preset.split(" x "))
    if tw < 16 or th < 16:
        raise ValueError("resolution_output_width / _height: at least 16 px")
    if keep_aspect:
        s = min(tw / w, th / h)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    else:
        nw, nh = tw, th
    if (nw, nh) == (w, h):
        return Resample(1.0, 1.0, w, h)
    return Resample(nw / w, nh / h, nw, nh)


def resize_image(img: np.ndarray, r: Resample) -> np.ndarray:
    import cv2
    if r.identity:
        return img
    shrink = r.width * r.height < img.shape[0] * img.shape[1]
    return cv2.resize(img, (r.width, r.height), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


# ── face mask ──────────────────────────────────────────────────────────────────────────────────────────────────────

MASK_PREVIEWS = ("off", "tint overlay", "outline on overlay")


def chaikin(poly: np.ndarray, iterations: int) -> np.ndarray:
    """Corner cutting (Chaikin): each pass replaces every edge by its 1/4 and 3/4 points - a rounder closed hull."""
    p = np.asarray(poly, np.float64).reshape(-1, 2)
    for _ in range(int(iterations)):
        q = np.roll(p, -1, axis=0)
        p = np.stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q], 1).reshape(-1, 2)
    return p


def hull_polygon(points: np.ndarray, smoothing: int) -> np.ndarray:
    import cv2
    hull = cv2.convexHull(np.round(points).astype(np.int32)).reshape(-1, 2)
    if smoothing <= 0:
        return hull
    return chaikin(hull, smoothing)


def fill_hull(mask_u8: np.ndarray, points: np.ndarray, smoothing: int) -> None:
    """The old mask (smoothing 0: integer convex hull, fillConvexPoly) or a Chaikin-smoothed hull (sub-pixel)."""
    import cv2
    poly = hull_polygon(points, smoothing)
    if smoothing <= 0:
        cv2.fillConvexPoly(mask_u8, poly, 255)
    else:
        cv2.fillPoly(mask_u8, [np.round(poly * 16).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=4)


def shape_mask(mask_u8: np.ndarray, grow: int, shrink: int, feather: float, softness: float,
               threshold: float) -> np.ndarray:
    """uint8 hull mask -> float32 0..1. Order: grow (dilate) -> shrink (erode) -> softness (inward ramp over N px,
    the outer edge stays put) -> feather (Gaussian blur, sigma px) -> threshold (> 0: hard mask at that level)."""
    import cv2
    m = mask_u8
    if grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(grow) + 1, 2 * int(grow) + 1))
        m = cv2.dilate(m, k)
    if shrink > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(shrink) + 1, 2 * int(shrink) + 1))
        m = cv2.erode(m, k)
    out = m.astype(np.float32) / 255.0
    if softness > 0:
        inside = (m > 127).astype(np.uint8)
        dist = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
        out = np.minimum(out, np.clip(dist / float(softness), 0.0, 1.0)).astype(np.float32)
    if feather > 0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=float(feather), sigmaY=float(feather))
    if threshold > 0:
        out = (out >= float(threshold)).astype(np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def preview_mask(overlay_bgr: np.ndarray, mask: np.ndarray, mode: str, colour_bgr=(0, 200, 80),
                 opacity: float = 0.35) -> None:
    import cv2
    if mode == "off":
        return
    if mode == "tint overlay":
        a = (mask * float(opacity))[..., None]
        tint = np.empty_like(overlay_bgr, dtype=np.float32)
        tint[:] = colour_bgr
        overlay_bgr[:] = np.clip(overlay_bgr.astype(np.float32) * (1 - a) + tint * a + 0.5, 0, 255).astype(np.uint8)
    elif mode == "outline on overlay":
        contours, _ = cv2.findContours((mask >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay_bgr, contours, -1, colour_bgr, 1, lineType=cv2.LINE_AA)
    else:
        raise ValueError(f"mask_preview: unknown mode {mode!r} (one of {', '.join(MASK_PREVIEWS)})")


# ── temporal stabilisation ─────────────────────────────────────────────────────────────────────────────────────────

def frame_change(prev_bgr: Optional[np.ndarray], bgr: np.ndarray) -> float:
    """Mean absolute difference of two frames on a 64 px thumbnail, 0..1 (a scene cut is large)."""
    import cv2
    if prev_bgr is None or prev_bgr.shape != bgr.shape:
        return 1.0
    a = cv2.resize(prev_bgr, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.abs(a - b).mean() / 255.0)


@dataclass
class PointFilter:
    """An adaptive (One-Euro style) filter over a set of points: still points are smoothed, moving points follow.

    For each point: speed = |raw - previous output| in units of the face size. The blend toward the new raw point is
    a = base + (1 - base) * min(1, speed / fast), with base = 1 - strength and fast = 1 % + 5 % x strength of the
    face per frame (unless given). Strength 0 = no smoothing (a = 1); near 1 = heavy smoothing of still points. A
    fast move (a turn, a jump, a quick expression) drives a toward 1, so genuine motion is not held back. confidence-aware: a point the model is unsure of moves less toward its new position
    (a scaled by its confidence relative to the previous one). max_offset > 0: the output never lags the raw point
    by more than this many px."""
    strength: float = 0.5
    confidence_aware: bool = True
    max_offset: float = 0.0
    fast: Optional[float] = None           # a move of this fraction of the face per frame counts as fast
    state: Optional[np.ndarray] = None
    conf: Optional[np.ndarray] = None

    def reset(self):
        self.state, self.conf = None, None

    def __call__(self, raw: np.ndarray, conf: Optional[np.ndarray], face_px: float) -> np.ndarray:
        raw = np.asarray(raw, np.float64)
        if self.state is None or self.state.shape != raw.shape or self.strength <= 0:
            self.state, self.conf = raw.copy(), None if conf is None else np.asarray(conf, np.float64).copy()
            return raw.copy()
        speed = np.linalg.norm(raw - self.state, axis=1) / max(1e-6, float(face_px))
        base = 1.0 - min(0.999, float(self.strength))
        fast = self.fast if self.fast else 0.01 + 0.05 * float(self.strength)
        a = base + (1.0 - base) * np.minimum(1.0, speed / fast)
        if self.confidence_aware and conf is not None:
            c = np.asarray(conf, np.float64)
            prev = self.conf if self.conf is not None else c
            rel = c / np.maximum(1e-6, c + prev)              # 0.5 when as sure as before, < 0.5 when less sure
            a = np.clip(a * 2.0 * rel, base * 0.25, 1.0)
        out = self.state + a[:, None] * (raw - self.state)
        if self.max_offset > 0:
            d = out - raw
            n = np.linalg.norm(d, axis=1, keepdims=True)
            over = n[:, 0] > self.max_offset
            out[over] = raw[over] + d[over] / n[over] * self.max_offset
        self.state = out.copy()
        if conf is not None:
            self.conf = np.asarray(conf, np.float64).copy()
        return out


@dataclass
class FaceTrack:
    """One face identity across frames with a filter per point set."""
    ident: int
    centre: np.ndarray
    size: float
    filters: Dict[str, PointFilter] = field(default_factory=dict)
    missed: int = 0


def match_faces(tracks: List[FaceTrack], centres: List[np.ndarray], sizes: List[float]) -> List[Optional[int]]:
    """Greedy nearest match of this frame's faces to existing tracks (centre distance < 0.6 x face size).
    Returns, per face, the index of its track or None (a new face)."""
    pairs = []
    for fi, (c, s) in enumerate(zip(centres, sizes)):
        for ti, t in enumerate(tracks):
            d = float(np.linalg.norm(np.asarray(c) - t.centre))
            if d < 0.6 * max(s, t.size):
                pairs.append((d, fi, ti))
    pairs.sort()
    out: List[Optional[int]] = [None] * len(centres)
    used = set()
    for d, fi, ti in pairs:
        if out[fi] is None and ti not in used:
            out[fi] = ti
            used.add(ti)
    return out


# ── connection lines (pose / contour strength, work order 2026-11-14 Face Landmarks) ──────────────────────────────
# The published point orders of the two standard sets (iBUG 300-W 68 and WFLW 98): (first, last, closed) runs.
LINES_68 = ((0, 16, False), (17, 21, False), (22, 26, False), (27, 30, False), (31, 35, False), (36, 41, True),
            (42, 47, True), (48, 59, True), (60, 67, True))
LINES_98 = ((0, 32, False), (33, 41, True), (42, 50, True), (51, 54, False), (55, 59, False), (60, 67, True),
            (68, 75, True), (76, 87, True), (88, 95, True))
MASK_FACES = ("all faces", "largest face", "face index")


def draw_lines(canvas: np.ndarray, pts: np.ndarray, runs, colour, width: int, alpha: float) -> None:
    """Anti-aliased polylines along the set's contours; alpha < 1 is blended over the canvas (real transparency)."""
    import cv2
    if alpha <= 0:
        return
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    target = canvas if alpha >= 1 else canvas.copy()
    for a, b, closed in runs:
        if b >= len(pts):
            continue
        seg = pts[a:b + 1]
        if not np.isfinite(seg).all():
            continue
        cv2.polylines(target, [np.round(seg * 16).astype(np.int32)], bool(closed), colour, int(width),
                      lineType=cv2.LINE_AA, shift=4)
    if alpha < 1:
        cv2.addWeighted(target, float(alpha), canvas, 1.0 - float(alpha), 0.0, dst=canvas)


# L9.252 F4: a track not seen for this many frames is dropped (5 s at 24 fps - far beyond any normal occlusion), so a
# long crowded clip keeps a bounded track list and a new face entering an old face's spot gets a new identity.
MAX_MISSED_FRAMES = 120


def prune_tracks(tracks: List["FaceTrack"], max_missed: int = MAX_MISSED_FRAMES) -> List["FaceTrack"]:
    return [t for t in tracks if t.missed <= max_missed]


def sticky_largest(sizes: List[float], identities: List[Optional[int]], locked: Optional[int]
                   ) -> Tuple[List[int], Optional[int]]:
    """L9.252 F2: "largest face" on video with identity tracking. The face that is largest when the choice is made is
    kept while it stays in view (it does not jump to another person who is momentarily bigger); a new choice is made
    when it is gone (or after a scene cut, where the caller passes locked=None). Returns (picked, locked identity)."""
    if not sizes:
        return [], locked
    if locked is not None and locked in identities:
        return [identities.index(locked)], locked
    k = int(np.argmax(sizes))
    return [k], identities[k]


def mask_face_selection(sizes: List[float], mode: str, index: int) -> List[int]:
    """Which faces (by position in the output order) fill the face mask."""
    if mode not in MASK_FACES:
        raise ValueError(f"mask_faces must be one of {', '.join(MASK_FACES)}; got {mode!r}")
    n = len(sizes)
    if n == 0 or mode == MASK_FACES[0]:
        return list(range(n))
    if mode == MASK_FACES[1]:
        return [int(np.argmax(sizes))]
    return [int(index)] if 0 <= int(index) < n else []


# ── head parts for face_mask (L9.279, owner 2026-11-17; design docs/research/FACE_PARTS_ROBUST_design.md) ────────────
# 68 set (iBUG 300-W): jaw 0-16, brows 17-21 / 22-26, nose 27-35, eyes 36-41 / 42-47, outer lips 48-59, inner 60-67.

PART_DEFAULT = "whole face (default)"
PART_CUSTOM = "custom list"
PARTS_FEATURES = ("eyes", "eye (image left)", "eye (image right)", "eyelids", "brows", "nose", "lips",
                  "inner mouth / teeth")
PARTS_AREAS = ("around the mouth", "cheeks", "chin + jaw")
PARTS_ESTIMATED = ("forehead (estimated)", "ears (estimated)", "hair (estimated)", "head + hair (estimated)")
# L9.559 (owner via Neon 2026-12-15): creature / prosthetic zones, rebuilt every frame from the live landmarks in the
# face's own axes (head tilt, jaw drop and lip shape drive them). Sizes come from CREATURE_DEFAULTS / creature_* inputs.
PARTS_CREATURE = ("simian muzzle (ape mouth)", "canine teeth / fangs", "pointy ears (elf / monster)",
                  "long nose / snout", "heavy brow ridge", "monster jaw / chin", "forehead horns (estimated)")
MASK_PARTS = (PART_DEFAULT,) + PARTS_FEATURES + PARTS_AREAS + PARTS_ESTIMATED + PARTS_CREATURE + (PART_CUSTOM,)
CREATURE_PRESETS = {
    "off": (),
    "simian / ape": ("simian muzzle (ape mouth)", "canine teeth / fangs", "heavy brow ridge"),
    "pointy ears (elf/monster)": ("pointy ears (elf / monster)",),
    "long nose (goblin/witch)": ("long nose / snout",),
    "fangs / vampire / ape canines": ("canine teeth / fangs",),
    "full monster (ears+nose+brow+fangs)": ("pointy ears (elf / monster)", "long nose / snout", "heavy brow ridge",
                                            "canine teeth / fangs", "monster jaw / chin"),
    "custom": (),
}
CREATURE_DEFAULTS = {"intensity": 1.0, "ear_length": 0.45, "ear_angle": 25.0, "nose_length": 0.35,
                     "muzzle_scale": 1.25, "fang_length": 0.40}
HEAD_REFINE = ("image edges (GrabCut)", "off")


@dataclass
class FaceFrame:
    """A face's own axes (image px): up = chin -> brow middle, right = perpendicular; H = that distance, W = jaw width.
    angle_deg = counter-clockwise tilt of up from the image's up (the _mask_directional convention)."""
    centre: np.ndarray
    up: np.ndarray
    right: np.ndarray
    H: float
    W: float
    angle_deg: float


def face_frame(p68: np.ndarray) -> FaceFrame:
    p = np.asarray(p68, np.float64)
    brow = p[17:27].mean(0)
    chin = p[8]
    v = brow - chin
    H = float(np.hypot(*v)) or 1.0
    up = v / H
    right = np.array([-up[1], up[0]])
    if np.dot(right, p[16] - p[0]) < 0:
        right = -right
    W = float(np.hypot(*(p[16] - p[0]))) or H
    angle = float(np.degrees(np.arctan2(-up[0], -up[1])))
    return FaceFrame((brow + chin) / 2.0, up, right, H, W, angle)


def _poly(mask: np.ndarray, pts, smoothing: int = 0) -> None:
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(pts) < 3 or not np.isfinite(pts).all():
        return
    fill_hull(mask, pts, smoothing)


def _grown(pts, k: float, about=None) -> np.ndarray:
    pts = np.asarray(pts, np.float64)
    c = pts.mean(0) if about is None else np.asarray(about, np.float64)
    return c + (pts - c) * float(k)


def _ellipse(fr: FaceFrame, centre, ax_right: float, ax_up: float, n: int = 48) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return (np.asarray(centre)[None] + np.cos(t)[:, None] * ax_right * fr.right[None]
            + np.sin(t)[:, None] * ax_up * fr.up[None])


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else v * 0.0


def _rot(v, deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a)])


#: the nose tip's position between contour points 0 and 16 (0 = at point 0, 1 = at point 16); frontal faces measure
#: 0.40-0.53 on the owner's G63 clip, a three-quarter turn 0.84, a profile 1.12. Past this distance from the middle the
#: far-side ear is behind the head (its contour points lie along the cheek / nose silhouette), so it gets no ear.
EAR_HIDDEN_TURN = 0.25


def ear_visible(p68: np.ndarray) -> Tuple[bool, bool]:
    """(image-left ear visible, image-right ear visible) from the head turn (L9.559 real-face check: on a profile the
    hidden ear's triangle landed on the nose)."""
    p = np.asarray(p68, np.float64)
    r = p[16] - p[0]
    rr = float(np.dot(r, r))
    if rr <= 1e-9:
        return True, True
    t = float(np.dot(p[30] - p[0], r) / rr)
    return t > EAR_HIDDEN_TURN, t < 1.0 - EAR_HIDDEN_TURN


def ear_tips(p68: np.ndarray, cp: dict) -> List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Per side (image-left first): (base_low, base_high, tip) of a pointed ear, or None for an ear hidden behind the
    head (ear_visible). The base is the jaw line from the ear root (point 0 / 16) to a quarter down it; the tip leaves
    it outward, raised by ear_angle toward the head's up."""
    p = np.asarray(p68, np.float64)
    fr = face_frame(p)
    k = float(cp["intensity"])
    out = []
    for (root, low, sgn), seen in zip(((p[0], p[3], -1.0), (p[16], p[13], 1.0)), ear_visible(p)):
        if not seen:
            out.append(None)
            continue
        out_dir = fr.right * sgn
        # raise toward up: rotate the outward axis by ear_angle, turning toward fr.up
        a = np.radians(float(cp["ear_angle"]))
        d = _unit(out_dir * np.cos(a) + fr.up * np.sin(a))
        tip = root + d * float(cp["ear_length"]) * k * fr.W
        out.append((low, root + fr.up * 0.12 * fr.H, tip))
    return out


def fang_polys(p68: np.ndarray, cp: dict) -> List[np.ndarray]:
    """Four canine triangles: upper ones hang from the upper inner lip a quarter in from each corner, lower ones rise
    from the lower inner lip. Length = fang_length x intensity x 0.25 x face height."""
    p = np.asarray(p68, np.float64)
    fr = face_frame(p)
    L = float(cp["fang_length"]) * float(cp["intensity"]) * 0.25 * fr.H
    w = 0.035 * fr.W
    polys = []
    # inner lips: 60 left corner, 61-63 upper, 64 right corner, 65-67 lower (iBUG order)
    for upper, lower in ((p[61], p[67]), (p[63], p[65])):
        for base, d in ((upper, -fr.up), (lower, fr.up)):
            side = fr.right * w
            polys.append(np.stack([base - side, base + side, base + d * L]))
    return polys


def _catmull_rom_closed(pts: np.ndarray, samples_per_seg: int = 12) -> np.ndarray:
    """Evaluate a smooth closed Catmull-Rom spline through control points (N, 2) -> (N*samples_per_seg, 2).
    Produces organic prosthetic / anatomical silhouettes instead of sharp geometric convex hulls."""
    p = np.asarray(pts, np.float64)
    n = len(p)
    if n < 3:
        return p
    out = []
    ts = np.linspace(0.0, 1.0, max(2, int(samples_per_seg)), endpoint=False)
    t2 = ts * ts
    t3 = t2 * ts
    for i in range(n):
        p0 = p[(i - 1) % n]
        p1 = p[i]
        p2 = p[(i + 1) % n]
        p3 = p[(i + 2) % n]
        seg = 0.5 * (
            (2.0 * p1)[None, :]
            + (-p0 + p2)[None, :] * ts[:, None]
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3)[None, :] * t2[:, None]
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3)[None, :] * t3[:, None]
        )
        out.append(seg)
    return np.concatenate(out, axis=0)


def _draw_smooth_spline(mask: np.ndarray, ctrl_pts: np.ndarray, smoothing: int = 0) -> None:
    """Fill a smooth closed anatomical spline directly into uint8 `mask` (NO convex hull flattening!)."""
    import cv2
    curve = _catmull_rom_closed(ctrl_pts, samples_per_seg=14)
    pts_i = np.round(curve).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts_i], 255, lineType=cv2.LINE_AA)
    if smoothing > 0:
        r = max(1, int(smoothing))
        k = 2 * r + 1
        cv2.GaussianBlur(mask, (k, k), 0, dst=mask)


def rigid_skull_scale(p68: np.ndarray) -> Tuple[float, float, float]:
    """Rigid craniofacial reference metrics that NEVER pump/stretch when the actor opens their mouth:
      - ipd: Interpupillary Distance ||eye_R - eye_L|| (anthropometric canon ~63 mm)
      - ufh: Upper-Face Height ||glabella - subnasale|| (rigid naso-maxillary unit)
      - yaw: 3D head yaw estimate in [-1, 1] (+ = facing image-right)
    """
    p = np.asarray(p68, np.float64)
    fr = face_frame(p)
    eye_l = p[36:42].mean(0)
    eye_r = p[42:48].mean(0)
    ipd = max(4.0, float(np.hypot(*(eye_r - eye_l))))
    glabella = 0.5 * (p[21] + p[22])
    subnasale = p[33]
    ufh = max(4.0, float(np.hypot(*(glabella - subnasale))))
    face_mid = 0.5 * (p[0] + p[16])
    yaw = float(np.clip(np.dot(p[30] - face_mid, fr.right) / max(1e-6, fr.W * 0.5), -1.0, 1.0))
    return ipd, ufh, yaw


def creature_part_mask(part: str, shape, p68: np.ndarray, cp: dict, smoothing: int = 0) -> np.ndarray:
    """uint8 mask of one pin-to-pin anatomical creature / prosthetic zone (PARTS_CREATURE) for one face.

    Anchored to rigid craniofacial skull scales (Interpupillary Distance IPD & Upper-Face Height UFH)
    so talking/jaw-opening NEVER causes non-jaw prosthetics (muzzle upper arch, nose, ears, brow, horns)
    to pump or breathe, while the mandibular chin tracks dynamic speech 1:1. Uses smooth closed
    Catmull-Rom splines with 3D yaw foreshortening (never crude convex-hull polygons).
    """
    m = np.zeros(shape, np.uint8)
    p = np.asarray(p68, np.float64)
    fr = face_frame(p)
    k = float(cp["intensity"])
    ipd, ufh, yaw = rigid_skull_scale(p)
    # 3D yaw foreshortening factors for left (image-left) and right (image-right) hemifaces
    fs_l = 1.0 - 0.30 * max(0.0, -yaw)
    fs_r = 1.0 - 0.30 * max(0.0, yaw)

    if part == "simian muzzle (ape mouth)":
        # True craniofacial simian / vanara prosthetic appliance contour (anchored to rigid IPD & UFH):
        #  - Upper boundary: starts at subnasale (p[33]) + 0.16*UFH along the nasal sill, hugging the alar wings
        #    (p[31], p[35]) so the nasal bridge & eyes remain 100% untouched.
        #  - Lateral boundary: follows the real nasolabial sulcus past the modiolus (p[48], p[54]) with
        #    premaxillary half-width ~ 0.68..0.82 * IPD (proportional to human/simian prosthetic canon).
        #  - Lower boundary: wraps the mentalis (p[7], p[8], p[9]) dynamically with real mandibular drop.
        s = max(0.5, 1.0 + (float(cp["muzzle_scale"]) - 1.0) * k)
        nose_base = p[33]
        nose_tip = p[30]
        chin = p[8]
        jaw_drop = max(0.0, inner_gap(p) / max(1e-6, ufh))
        lat_l = (0.22 + 0.14 * s) * ipd * fs_l
        lat_r = (0.22 + 0.14 * s) * ipd * fs_r
        top_center = nose_base + fr.up * (0.14 * s * ufh) + (nose_tip - nose_base) * 0.22
        top_l = p[31] + fr.up * (0.09 * s * ufh) - fr.right * (0.11 * s * ipd * fs_l)
        nasolab_l = 0.5 * (p[31] + p[48]) - fr.right * (lat_l * 0.88) + fr.up * (0.04 * ufh)
        cheek_l = p[48] - fr.right * lat_l - fr.up * (0.03 * ufh)
        marionette_l = 0.5 * (p[48] + p[6]) - fr.right * (lat_l * 0.58) - fr.up * (0.08 * s * ufh)
        chin_l = p[7] - fr.up * ((0.10 * s + 0.22 * jaw_drop) * ufh) - fr.right * (0.06 * s * ipd * fs_l)
        chin_c = chin - fr.up * ((0.13 * s + 0.30 * jaw_drop) * ufh)
        chin_r = p[9] - fr.up * ((0.10 * s + 0.22 * jaw_drop) * ufh) + fr.right * (0.06 * s * ipd * fs_r)
        marionette_r = 0.5 * (p[54] + p[10]) + fr.right * (lat_r * 0.58) - fr.up * (0.08 * s * ufh)
        cheek_r = p[54] + fr.right * lat_r - fr.up * (0.03 * ufh)
        nasolab_r = 0.5 * (p[35] + p[54]) + fr.right * (lat_r * 0.88) + fr.up * (0.04 * ufh)
        top_r = p[35] + fr.up * (0.09 * s * ufh) + fr.right * (0.11 * s * ipd * fs_r)
        ctrl = np.stack([
            top_center, top_r, nasolab_r, cheek_r, marionette_r,
            chin_r, chin_c, chin_l, marionette_l, cheek_l, nasolab_l, top_l,
        ])
        _draw_smooth_spline(m, ctrl, smoothing)
    elif part == "canine teeth / fangs":
        # Inner mouth + anatomically placed maxillary & mandibular canines (inter-canine width = 0.62 * mouth width)
        gap = inner_gap(p)
        _draw_smooth_spline(m, p[60:68], smoothing)
        if gap > CLOSED_GAP * fr.H or float(cp["fang_length"]) * k > 0.65:
            L = float(cp["fang_length"]) * k * 0.48 * ufh
            w = 0.065 * ipd
            mouth_mid_u = p[62]
            mouth_mid_l = p[66]
            comm_w = float(np.hypot(*(p[54] - p[48])))
            ic_half = 0.31 * comm_w  # 0.62 * oral commissure width (dental canon)
            for sgn, fs in ((-1.0, fs_l), (1.0, fs_r)):
                up_root = mouth_mid_u + fr.right * (sgn * ic_half * fs)
                lo_root = mouth_mid_l + fr.right * (sgn * ic_half * 0.90 * fs)
                for base, d in ((up_root, -fr.up), (lo_root, fr.up)):
                    side = fr.right * (w * fs)
                    ctrl = np.stack([
                        base - side,
                        base - side * 0.55 + d * (L * 0.55),
                        base + d * L,
                        base + side * 0.55 + d * (L * 0.55),
                        base + side,
                    ])
                    _draw_smooth_spline(m, ctrl, 0)
    elif part == "pointy ears (elf / monster)":
        # Sculpted curved pinna/helix silhouette anchored to rigid IPD & UFH (zero pump during speech)
        for (ear, sgn, fs) in zip(ear_tips(p, cp), (-1.0, 1.0), (fs_l, fs_r)):
            if ear is None:
                continue
            low, high, tip = ear
            mid_hi = 0.5 * (high + tip) + fr.up * (0.07 * k * ufh)
            mid_lo = 0.5 * (low + tip) - fr.up * (0.10 * k * ufh) + fr.right * (sgn * 0.05 * ipd * fs)
            root_in = 0.5 * (low + high) - fr.right * (sgn * 0.05 * ipd * fs)
            ctrl = np.stack([high, mid_hi, tip, mid_lo, low, root_in])
            _draw_smooth_spline(m, ctrl, smoothing)
    elif part == "long nose / snout":
        # Rigid skull-scaled nasal bridge -> protruding tip -> flared alar wings
        d = _unit(p[30] - p[27])
        ext = float(cp["nose_length"]) * k * 1.9 * ufh
        tip = p[30] + d * ext
        wing_w = (0.11 + 0.06 * k) * ipd
        ctrl = np.stack([
            p[27] - fr.right * (0.09 * ipd * fs_l),
            p[27] + fr.right * (0.09 * ipd * fs_r),
            p[29] + fr.right * (0.14 * ipd * fs_r),
            p[35] + d * (ext * 0.55) + fr.right * (wing_w * fs_r),
            p[34] + d * (ext * 0.78) + fr.right * (wing_w * 0.5 * fs_r),
            tip,
            p[32] + d * (ext * 0.78) - fr.right * (wing_w * 0.5 * fs_l),
            p[31] + d * (ext * 0.55) - fr.right * (wing_w * fs_l),
            p[29] - fr.right * (0.14 * ipd * fs_l),
        ])
        _draw_smooth_spline(m, ctrl, smoothing)
    elif part == "heavy brow ridge":
        # Rigid supraorbital torus curving cleanly above the orbital rim (never covers eyelids/blinks)
        t_up = (0.14 + 0.14 * k) * ufh
        t_dn = (0.10 + 0.08 * k) * ufh
        glab = 0.5 * (p[21] + p[22])
        ctrl = np.stack([
            p[17] - fr.right * (0.07 * ipd * fs_l),
            p[19] + fr.up * t_up,
            p[21] + fr.up * (t_up * 0.85),
            glab + fr.up * (t_up * 0.55),
            p[22] + fr.up * (t_up * 0.85),
            p[24] + fr.up * t_up,
            p[26] + fr.right * (0.07 * ipd * fs_r),
            p[24] - fr.up * t_dn,
            glab - fr.up * (t_dn * 0.85),
            p[19] - fr.up * t_dn,
        ])
        _draw_smooth_spline(m, ctrl, smoothing)
    elif part == "monster jaw / chin":
        # Heavy mandibular ramus + gonial flare + protruding chin (tracks real jaw opening)
        jaw_ext = (0.20 + 0.24 * k) * ufh
        w_l = (0.14 + 0.14 * k) * ipd * fs_l
        w_r = (0.14 + 0.14 * k) * ipd * fs_r
        ctrl = np.stack([
            p[3] - fr.right * w_l,
            p[48] - fr.right * (w_l * 0.6) + fr.up * (0.05 * ufh),
            p[51] + fr.up * (0.05 * ufh),
            p[54] + fr.right * (w_r * 0.6) + fr.up * (0.05 * ufh),
            p[13] + fr.right * w_r,
            p[11] + fr.right * (w_r * 0.7) - fr.up * (jaw_ext * 0.5),
            p[9] - fr.up * (jaw_ext * 0.9),
            p[8] - fr.up * jaw_ext,
            p[7] - fr.up * (jaw_ext * 0.9),
            p[5] - fr.right * (w_l * 0.7) - fr.up * (jaw_ext * 0.5),
        ])
        _draw_smooth_spline(m, ctrl, smoothing)
    elif part == "forehead horns (estimated)":
        # Rigid skull-anchored frontal eminence horns (+/- 0.42 * IPD from midline, +0.48 * UFH above glabella)
        L = 1.25 * k * ufh
        glab = 0.5 * (p[21] + p[22])
        for sgn, fs in ((-1.0, fs_l), (1.0, fs_r)):
            base = glab + fr.up * (0.48 * ufh) + fr.right * (sgn * 0.42 * ipd * fs)
            d_out = _unit(fr.up * np.cos(np.radians(24)) + fr.right * (sgn * np.sin(np.radians(24)) * fs))
            d_curve = _unit(fr.up * np.cos(np.radians(42)) + fr.right * (sgn * np.sin(np.radians(42)) * fs))
            w = 0.13 * ipd * fs
            tip = base + d_out * (L * 0.55) + d_curve * (L * 0.45)
            mid_in = base + d_out * (L * 0.5) - fr.right * (sgn * w * 0.45)
            mid_out = base + d_out * (L * 0.45) + fr.right * (sgn * w * 0.55)
            ctrl = np.stack([base - fr.right * (sgn * w), mid_in, tip, mid_out, base + fr.right * (sgn * w)])
            _draw_smooth_spline(m, ctrl, smoothing)
    else:
        raise ValueError(f"mask_part: unknown creature part {part!r}; one of {', '.join(PARTS_CREATURE)}")
    return m


INNER_LIPS = tuple(range(60, 68))
CLOSED_GAP = 0.015                                  # x face height: inner lips closer than this count as closed


def inner_gap(p68: np.ndarray) -> float:
    """Mean vertical distance of the inner-lip pairs 61/67, 62/66, 63/65 (px)."""
    p = np.asarray(p68, np.float64)
    return float(np.mean([np.hypot(*(p[a] - p[b])) for a, b in ((61, 67), (62, 66), (63, 65))]))


def creature_offsets(p68: np.ndarray, parts: Sequence[str], cp: dict) -> np.ndarray:
    """(68, 2) additive offsets in image px that morph the 68 landmarks toward the chosen creature anatomy. The inner
    lips (60-67) and the eyes (36-47) get ZERO offset, so mouth opening, M/B/P closures, blinks and gaze stay the
    actor's 1:1 (owner 2026-12-15). Fangs add no 68 point (they are drawn from the inner lips by the 620 morph)."""
    p = np.asarray(p68, np.float64)
    fr = face_frame(p)
    k = float(cp["intensity"])
    off = np.zeros_like(p)
    parts = set(parts)
    if "simian muzzle (ape mouth)" in parts:
        # Anatomical simian muzzle landmark deformation: wider outer mouth & fuller philtrum/lips,
        # flared nostrils, rounded projecting chin — while keeping inner lips (60-67) 100% locked for lip-sync!
        mouth = p[48:60].mean(0)
        s = (float(cp["muzzle_scale"]) - 1.0) * k
        for i in range(48, 60):
            dv = p[i] - mouth
            # Widen laterally slightly more than vertically for authentic simian lip/muzzle fullness
            lat = np.dot(dv, fr.right) * fr.right
            vrt = dv - lat
            off[i] += lat * (s * 1.15) + vrt * (s * 0.85)
        for i in range(31, 36):
            dv = p[i] - p[33]
            off[i] += dv * (s * 0.65)
        for i in range(5, 12):
            off[i] += (p[i] - mouth) * (s * 0.55) - fr.up * (0.025 * s * fr.H)
    if "long nose / snout" in parts:
        d = _unit(p[30] - p[27])
        ext = float(cp["nose_length"]) * k * fr.H
        off[30] += d * ext
        off[31:36] += d * ext * 0.6
        off[28:30] += d[None] * ext * np.array([[0.2], [0.5]])
    if "pointy ears (elf / monster)" in parts:
        for ear, idx in zip(ear_tips(p, cp), ((0, 1, 2), (16, 15, 14))):
            if ear is None:                               # a hidden (far-side) ear is not morphed
                continue
            tip = ear[2]
            for w_, i in zip((1.0, 0.45, 0.15), idx):
                off[i] += (tip - p[idx[0]]) * w_ * 0.5
    if "heavy brow ridge" in parts:
        off[17:27] -= fr.up * 0.04 * k * fr.H
    if "monster jaw / chin" in parts:
        mouth = p[48:60].mean(0)
        for i in range(2, 15):
            off[i] += (p[i] - mouth) * 0.2 * k
        off[5:12] -= fr.up * 0.12 * k * fr.H
    off[36:48] = 0.0
    off[list(INNER_LIPS)] = 0.0
    return off


_SET98_FIXED = np.r_[60:76, 88:98]          # WFLW: eyes, inner lips, pupils


def _spread(pts: np.ndarray, p68: np.ndarray, off68: np.ndarray, fr) -> np.ndarray:
    """The 68 offsets carried to other points of the same face (Gaussian-weighted, sigma = 0.08 face height)."""
    moving = np.abs(off68).sum(1) > 0
    if not moving.any():
        return np.zeros_like(pts)
    sig = 0.08 * fr.H
    dist2 = ((pts[:, None, :] - p68[moving][None]) ** 2).sum(-1)
    w = np.exp(-dist2 / (2.0 * sig * sig))
    return (w[..., None] * off68[moving][None]).sum(1) / np.maximum(w.sum(1), 1.0)[:, None]


def morph_set98(pts98: np.ndarray, p68: np.ndarray, off68: np.ndarray) -> np.ndarray:
    """The 98-point set moved like the 620 points. Eyes, pupils and the inner lips stay exactly."""
    pts, p = np.asarray(pts98, np.float64).copy(), np.asarray(p68, np.float64)
    disp = _spread(pts, p, off68, face_frame(p))
    disp[_SET98_FIXED] = 0.0
    return pts + disp


def morph_dense(pts620: np.ndarray, classes: np.ndarray, p68: np.ndarray, off68: np.ndarray, parts: Sequence[str],
                cp: dict) -> np.ndarray:
    """The 620 points moved by the 68 offsets (Gaussian-weighted, sigma = 0.08 face height; far points stay). Lids,
    iris and the inner mouth stay exactly; with fangs, the 2 upper / 2 lower teeth nearest the canine spots move toward
    the opposite lip but never past it (a closed mouth stays closed)."""
    pts = np.asarray(pts620, np.float64).copy()
    cls = np.asarray(classes)
    p = np.asarray(p68, np.float64)
    fr = face_frame(p)
    moving = np.abs(off68).sum(1) > 0
    if moving.any():
        disp = _spread(pts, p, off68, fr)
        keep = np.isin(cls, ("lid", "iris", "teeth_u", "teeth_l"))
        mouth_in = p[60:68]
        near_mouth = np.linalg.norm(pts[:, None, :] - mouth_in[None], axis=-1).min(1) < 0.02 * fr.H
        disp[keep | near_mouth] = 0.0
        pts = pts + disp
    if "canine teeth / fangs" in set(parts):
        gap = inner_gap(p)
        L = min(float(cp["fang_length"]) * float(cp["intensity"]) * 0.25 * fr.H, gap * 0.9)
        if L > 0 and gap >= CLOSED_GAP * fr.H:
            for name, spots, d in (("teeth_u", (p[61], p[63]), -fr.up), ("teeth_l", (p[67], p[65]), fr.up)):
                idx = np.where(cls == name)[0]
                for s in spots:
                    if len(idx):
                        j = idx[int(np.argmin(np.linalg.norm(pts[idx] - s, axis=1)))]
                        pts[j] = pts[j] + d * L
    return pts


def part_mask(part: str, shape, p68: np.ndarray, pts620: np.ndarray, classes: np.ndarray, mesh: np.ndarray,
              smoothing: int = 0, creature: Optional[dict] = None) -> np.ndarray:
    """uint8 mask (0 / 255) of one named part for one face, image px. 'whole face' is the mesh hull. Creature parts
    use `creature` (CREATURE_DEFAULTS keys; missing keys = the defaults)."""
    if part in PARTS_CREATURE:
        return creature_part_mask(part, shape, p68, {**CREATURE_DEFAULTS, **(creature or {})}, smoothing)
    m = np.zeros(shape, np.uint8)
    p = np.asarray(p68, np.float64)
    fr = face_frame(p)
    cls = np.asarray(classes)
    pts = np.asarray(pts620, np.float64)
    if part in ("whole face", PART_DEFAULT):
        _poly(m, pts[mesh], smoothing)
    elif part in ("eyes", "eye (image left)", "eye (image right)"):
        eyes = sorted([p[36:42], p[42:48]], key=lambda e: float(e[:, 0].mean()))      # image-left first
        pick = eyes if part == "eyes" else [eyes[0] if "left" in part else eyes[1]]
        for e in pick:
            _poly(m, _grown(e, 1.6), smoothing)
    elif part == "eyelids":
        lid = pts[cls == "lid"]
        for e in (p[36:42], p[42:48]):
            near = lid[np.linalg.norm(lid - e.mean(0), axis=1) < 0.25 * fr.W] if len(lid) else lid
            _poly(m, np.concatenate([_grown(e, 1.35), near]) if len(near) else _grown(e, 1.5), smoothing)
    elif part == "brows":
        for b in (p[17:22], p[22:27]):
            _poly(m, np.concatenate([b + fr.up * 0.06 * fr.H, b - fr.up * 0.06 * fr.H]), smoothing)
    elif part == "nose":
        _poly(m, _grown(p[27:36], 1.15), smoothing)
    elif part == "lips":
        _poly(m, p[48:60], smoothing)
    elif part == "inner mouth / teeth":
        teeth = pts[np.isin(cls, ("teeth_u", "teeth_l"))]
        _poly(m, np.concatenate([p[60:68], teeth]) if len(teeth) else p[60:68], smoothing)
    elif part == "around the mouth":
        lips = p[48:60]
        _poly(m, np.concatenate([lips, lips + fr.up * 0.12 * fr.H, lips - fr.up * 0.12 * fr.H,
                                 _grown(lips, 1.25)]), smoothing)
    elif part == "cheeks":
        _poly(m, np.stack([p[1], p[2], p[3], p[4], p[5], p[48], p[31], p[40], p[41], p[36]]), smoothing)
        _poly(m, np.stack([p[15], p[14], p[13], p[12], p[11], p[54], p[35], p[47], p[46], p[45]]), smoothing)
    elif part == "chin + jaw":
        _poly(m, np.concatenate([p[4:13], p[55:60]]), smoothing)
    elif part == "forehead (estimated)":
        b = p[17:27]
        _poly(m, np.concatenate([b, b + fr.up * 0.55 * fr.H]), smoothing)
    elif part == "ears (estimated)":
        for side, sgn in ((p[0:4], -1.0), (p[13:17], 1.0)):
            _poly(m, np.concatenate([side, side + fr.right * sgn * 0.18 * fr.W]), smoothing)
    elif part in ("head + hair (estimated)", "hair (estimated)"):
        brow = p[17:27].mean(0)
        top = brow + fr.up * 0.95 * fr.H
        centre = (top + brow) / 2.0
        head = np.zeros(shape, np.uint8)
        _poly(head, np.concatenate([_ellipse(fr, centre, 0.62 * fr.W * 1.15, 0.475 * fr.H + 0.2 * fr.H),
                                    pts[mesh], p[0:17]]), smoothing)
        if part == "head + hair (estimated)":
            m = head
        else:
            face = np.zeros(shape, np.uint8)
            _poly(face, pts[mesh], smoothing)
            _poly(face, np.concatenate([p[17:27], p[17:27] + fr.up * 0.12 * fr.H]), smoothing)  # brows stay face
            m = np.where(face > 0, 0, head).astype(np.uint8) & above_eyes(shape, p)
    else:
        raise ValueError(f"mask_part: unknown part {part!r}; one of {', '.join(MASK_PARTS)}")
    return m


def above_eyes(shape, p68: np.ndarray, below: float = 0.15) -> np.ndarray:
    """uint8 0 / 255: the side of the face's eye line where the hair grows (along the head's own up), reaching
    `below` x face height under the eye line so sideburns are kept. Hair never comes from the jaw or the neck."""
    p = np.asarray(p68, np.float64)
    fr = face_frame(p)
    eye = p[36:48].mean(0)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    d = (xx - eye[0]) * fr.up[0] + (yy - eye[1]) * fr.up[1]
    return (d > -below * fr.H).astype(np.uint8) * 255


def parse_parts(part: str, custom: str) -> List[str]:
    """The selected parts; custom list = comma separated names (case and spaces ignored), each one checked."""
    if part != PART_CUSTOM:
        return [part]
    names = {n.lower(): n for n in MASK_PARTS if n not in (PART_DEFAULT, PART_CUSTOM)}
    names["whole face"] = "whole face"
    out = []
    for raw in str(custom or "").split(","):
        k = raw.strip().lower()
        if not k:
            continue
        if k not in names:
            raise ValueError(f"mask_parts_custom: '{raw.strip()}' is not a part; use names from mask_part, e.g. "
                             "'eyes, lips, hair (estimated)'")
        out.append(names[k])
    if not out:
        raise ValueError("mask_parts_custom is empty: list the parts, e.g. 'eyes, lips'")
    return out


def refine_head(image_bgr: np.ndarray, estimate_u8: np.ndarray, sure_u8: np.ndarray, iterations: int = 3) -> np.ndarray:
    """Fit an estimated head / hair region to the picture with GrabCut: sure foreground = the face, probable
    foreground = the estimate, probable background = a band around it, background beyond. Runs on a crop scaled to
    <= 256 px, so it is cheap. Returns uint8 0 / 255 (the estimate itself when GrabCut cannot run)."""
    import cv2
    ys, xs = np.nonzero(estimate_u8)
    if len(xs) < 16:
        return estimate_u8
    h, w = estimate_u8.shape
    cx0, cx1, cy0, cy1 = xs.min(), xs.max(), ys.min(), ys.max()
    pw, ph = int(0.4 * (cx1 - cx0 + 1)), int(0.4 * (cy1 - cy0 + 1))
    x0, x1, y0, y1 = max(0, cx0 - pw), min(w, cx1 + pw + 1), max(0, cy0 - ph), min(h, cy1 + ph + 1)
    crop = image_bgr[y0:y1, x0:x1]
    s = min(1.0, 256.0 / max(crop.shape[:2]))
    size = (max(8, int(crop.shape[1] * s)), max(8, int(crop.shape[0] * s)))
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    est = cv2.resize(estimate_u8[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST)
    sure = cv2.resize(sure_u8[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST)
    gc = np.full(est.shape, cv2.GC_BGD, np.uint8)
    k = max(3, int(0.08 * max(size)) | 1)
    band = cv2.dilate(est, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    gc[band > 0] = cv2.GC_PR_BGD
    gc[est > 0] = cv2.GC_PR_FGD
    gc[sure > 0] = cv2.GC_FGD
    if not (gc == cv2.GC_BGD).any() or not (gc == cv2.GC_FGD).any():
        return estimate_u8
    try:
        cv2.grabCut(np.ascontiguousarray(small), gc, None, np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), int(iterations), cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return estimate_u8
    fg = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
    out = np.zeros_like(estimate_u8)
    out[y0:y1, x0:x1] = cv2.resize(fg, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return out


# ── robust detection (L9.280, owner 2026-11-17): analysis + a DETECTION-ONLY enhancement ladder ──────────────────────
# The enhanced copies are only shown to the face finder and the landmark model; every output keeps the original frame.

ROBUST_MODES = ("auto (when a frame finds no face)", "off", "always")


def analyse_frame(bgr: np.ndarray) -> Dict[str, float]:
    """Luma median / 5th / 95th percentile (0..1), colour cast (largest channel-mean ratio - 1) and sharpness
    (variance of the Laplacian of the luma at <= 512 px)."""
    import cv2
    small = bgr if max(bgr.shape[:2]) <= 512 else cv2.resize(
        bgr, (int(bgr.shape[1] * 512 / max(bgr.shape[:2])), int(bgr.shape[0] * 512 / max(bgr.shape[:2]))),
        interpolation=cv2.INTER_AREA)
    luma = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    means = small.reshape(-1, 3).mean(0) + 1e-3
    return {"luma_median": round(float(np.median(luma)), 4), "luma_p05": round(float(np.percentile(luma, 5)), 4),
            "luma_p95": round(float(np.percentile(luma, 95)), 4),
            "colour_cast": round(float(means.max() / means.min() - 1.0), 4),
            "sharpness": round(float(cv2.Laplacian((luma * 255).astype(np.uint8), cv2.CV_32F).var()), 2)}


def _lift_light(bgr: np.ndarray, a: Dict[str, float]) -> np.ndarray:
    """Exposure + gamma toward a median luma of ~0.42, then CLAHE on L (Lab): faces in the dark get contrast back."""
    import cv2
    x = bgr.astype(np.float32) / 255.0
    lo, hi = a["luma_p05"], max(a["luma_p95"], a["luma_p05"] + 1e-3)
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)                                    # stretch the used range
    med = float(np.clip((a["luma_median"] - lo) / (hi - lo), 1e-3, 0.999))
    g = float(np.clip(np.log(0.42) / np.log(med), 0.25, 1.6))
    x = np.power(x, g)
    lab = cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _neutral_colour(bgr: np.ndarray) -> np.ndarray:
    """Grey-world white balance (each channel scaled to the common mean)."""
    x = bgr.astype(np.float32)
    m = x.reshape(-1, 3).mean(0) + 1e-3
    return np.clip(x * (m.mean() / m), 0, 255).astype(np.uint8)


def _luma_only(bgr: np.ndarray) -> np.ndarray:
    import cv2
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.merge([g, g, g])


def _sharpen(bgr: np.ndarray, a: Dict[str, float]) -> np.ndarray:
    """Unsharp mask, stronger the blurrier the frame (sharpness = Laplacian variance; ~100+ is a sharp frame)."""
    import cv2
    amount = float(np.clip(1.8 - a["sharpness"] / 80.0, 0.5, 1.8))
    sigma = float(np.clip(3.0 - a["sharpness"] / 60.0, 1.0, 3.0))
    blur = cv2.GaussianBlur(bgr, (0, 0), sigma)
    return cv2.addWeighted(bgr, 1.0 + amount, blur, -amount, 0)


def enhancement_ladder(bgr: np.ndarray, a: Optional[Dict[str, float]] = None) -> List[Tuple[str, np.ndarray]]:
    """[(name, enhanced BGR copy)] in the order to try, chosen from the analysis: low light, colour cast, blur, and
    every problem at once. Cheap (OpenCV, one frame)."""
    a = a or analyse_frame(bgr)
    dark = a["luma_median"] < 0.3 or a["luma_p95"] < 0.55
    cast = a["colour_cast"] > 0.25
    blurry = a["sharpness"] < 60.0
    import cv2
    rungs: List[Tuple[str, np.ndarray]] = []
    lit = _lift_light(bgr, a)
    rungs.append(("light", lit))
    if dark:                                 # lifting dark footage lifts its sensor noise: smooth first, then lift
        quiet = cv2.bilateralFilter(cv2.GaussianBlur(bgr, (0, 0), 1.2), 7, 40, 7)
        rungs.append(("light + denoise", _lift_light(quiet, analyse_frame(quiet))))
    if cast:
        rungs.append(("colour", _neutral_colour(lit)))
    rungs.append(("luma only", _luma_only(lit)))
    if blurry:
        rungs.append(("deblur", _sharpen(lit, a)))
    both = _sharpen(_neutral_colour(lit), a) if (cast or blurry) else lit
    if cast and blurry:
        rungs.append(("light + colour + deblur", both))
    if not dark and not cast and not blurry:
        rungs.append(("contrast", _sharpen(lit, {**a, "sharpness": 60.0})))
    return rungs
