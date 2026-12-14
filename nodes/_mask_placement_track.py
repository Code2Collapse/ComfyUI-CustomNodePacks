"""MaskPlacementMEC Phase 2 (L9.537): 1/2/4-point match-move tracks and relative animation keys.

Point tracks reuse object_track's pieces (Shi-Tomasi corners, pyramidal Lucas-Kanade with the forward-backward check):
each track point is followed by the median motion of the corners in a small window around it, frame to frame, both
directions from the anchor. The per-frame 3x3 matrix (anchor-frame pixels -> that frame's pixels) is then
  1-point: translation; 2-point: similarity (position + uniform scale + rotation); 4-point: homography (corner pin).
A point that loses its window holds its last position; a frame with too few live points holds the last matrix and says
so. Classic OpenCV, no weights. Animation keys layer a relative move (dx, dy, scale, rot, easing) on top of the track,
about the tracked quad's centre. Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

TRACK_POINT_MODES = ("quad (as before)", "1-point", "2-point", "4-point")
POINTS_NEEDED = {"1-point": 1, "2-point": 2, "4-point": 4}
EASINGS = ("linear", "ease_in", "ease_out", "ease_in_out", "hold")
POINT_MIN_FEATURES = 3        # fewer live corners in a point's window -> that point holds
_LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
_FB_MAX_PX = 1.0


def _gray(frame: np.ndarray) -> np.ndarray:
    f = np.asarray(frame)
    if f.dtype != np.uint8:
        f = (np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) if f.ndim == 3 else f


def default_points(mode: str, quad: np.ndarray) -> np.ndarray:
    """Track points when none are given: the quad's centre (1), its TL and BR corners (2), its 4 corners (4)."""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    if mode == "1-point":
        return q.mean(0, keepdims=True)
    if mode == "2-point":
        return q[[0, 2]].copy()
    return q.copy()


def parse_track_points(blob: str, mode: str, quad: np.ndarray, W: int, H: int) -> np.ndarray:
    """track_points_json -> (k,2) float64 anchor-frame pixels. Empty = default_points. Wrong count/shape -> ValueError."""
    k = POINTS_NEEDED[mode]
    if not blob or not str(blob).strip():
        return default_points(mode, quad)
    try:
        got = json.loads(blob)
    except ValueError as exc:
        raise ValueError(f"MaskPlacementMEC: track_points_json is not valid JSON ({exc}). Use [[x, y], ...] in "
                         "anchor-frame pixels, or leave it empty.") from None
    if isinstance(got, dict):
        got = got.get("points")
    try:
        pts = np.asarray(got, np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        raise ValueError("MaskPlacementMEC: track_points_json must be [[x, y], ...] (anchor-frame pixels).") from None
    if len(pts) != k or not np.all(np.isfinite(pts)):
        raise ValueError(f"MaskPlacementMEC: track_points '{mode}' needs exactly {k} point(s) in track_points_json "
                         f"(got {len(pts)}). Or leave it empty to use the quad.")
    pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
    return pts


def _window_feats(gray: np.ndarray, p: np.ndarray, half: int) -> np.ndarray:
    H, W = gray.shape
    m = np.zeros((H, W), np.uint8)
    x, y = int(round(p[0])), int(round(p[1]))
    m[max(0, y - half):min(H, y + half + 1), max(0, x - half):min(W, x + half + 1)] = 255
    f = cv2.goodFeaturesToTrack(gray, maxCorners=40, qualityLevel=0.01, minDistance=3, mask=m)
    f = np.zeros((0, 2), np.float32) if f is None else f.reshape(-1, 2).astype(np.float32)
    return np.vstack([f, np.asarray(p, np.float32).reshape(1, 2)])     # the point itself rides along


def _step(prev: np.ndarray, cur: np.ndarray, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if not len(pts):
        return pts, np.zeros(0, bool)
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts.reshape(-1, 1, 2), None, **_LK)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None, **_LK)
    nxt, back = nxt.reshape(-1, 2), back.reshape(-1, 2)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - pts, axis=1) < _FB_MAX_PX)
    return nxt, ok


def _similarity(a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    """Exact 2-point similarity taking a[0],a[1] to b[0],b[1]."""
    va, vb = a[1] - a[0], b[1] - b[0]
    la = float(np.hypot(*va))
    if la < 1e-6:
        return None
    s = float(np.hypot(*vb)) / la
    r = math.atan2(vb[1], vb[0]) - math.atan2(va[1], va[0])
    c, si = s * math.cos(r), s * math.sin(r)
    R = np.asarray([[c, -si], [si, c]])
    t = b[0] - R @ a[0]
    return np.asarray([[R[0, 0], R[0, 1], t[0]], [R[1, 0], R[1, 1], t[1]], [0.0, 0.0, 1.0]])


def matrix_from_points(mode: str, a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if mode == "1-point":
        d = b[0] - a[0]
        return np.asarray([[1.0, 0.0, d[0]], [0.0, 1.0, d[1]], [0.0, 0.0, 1.0]])
    if mode == "2-point":
        return _similarity(a, b)
    try:
        m = cv2.getPerspectiveTransform(a.astype(np.float32), b.astype(np.float32))
    except cv2.error:
        return None
    return None if m is None or not np.all(np.isfinite(m)) else m.astype(np.float64)


def point_track(get_frame, n: int, anchor: int, mode: str, points: np.ndarray, window_px: int = 31,
                tick=None) -> Tuple[List[np.ndarray], List[str], List[List[List[float]]]]:
    """(per-frame 3x3 matrices, per-frame status, per-frame point positions). get_frame(t) -> HxWx3 (float 0..1 or
    uint8 RGB). The anchor frame is identity."""
    anchor = min(max(int(anchor), 0), n - 1)
    k = POINTS_NEEDED[mode]
    pts0 = np.asarray(points, np.float64).reshape(k, 2)
    eye = np.eye(3)
    mats: List[np.ndarray] = [eye] * n
    status: List[str] = [""] * n
    where: List[List[List[float]]] = [pts0.tolist()] * n
    half = max(2, int(window_px) // 2)
    a_gray = _gray(get_frame(anchor))
    status[anchor] = "anchor"
    for direction in (1, -1):
        prev_gray, prev_mat = a_gray, eye
        pos = pts0.copy()
        feats = [_window_feats(a_gray, p, half) for p in pos]
        t = anchor + direction
        while 0 <= t < n:
            if tick is not None:
                tick()
            gray = _gray(get_frame(t))
            live = 0
            for j in range(k):
                nxt, ok = _step(prev_gray, gray, feats[j])
                if int(ok.sum()) >= min(POINT_MIN_FEATURES, len(feats[j])):
                    d = np.median(nxt[ok] - feats[j][ok], axis=0)
                    pos[j] = pos[j] + d
                    live += 1
                feats[j] = _window_feats(gray, pos[j], half)            # re-seed around the point every frame
            mat, note = prev_mat, f"held ({live} of {k} points live)"
            if live == k:
                m = matrix_from_points(mode, pts0, pos)
                if m is not None:
                    mat, note = m, f"tracked ({mode})"
            mats[t], status[t], where[t] = mat, note, pos.tolist()
            prev_gray, prev_mat = gray, mat
            t += direction
    return mats, status, where


def point_track_transforms(frames: np.ndarray, anchor: int, mode: str, points: np.ndarray,
                           window_px: int = 31) -> Tuple[List[np.ndarray], List[str], List[List[List[float]]]]:
    def tick():
        try:
            import comfy.model_management as _mm
            _mm.throw_exception_if_processing_interrupted()
        except ImportError:
            pass
    return point_track(lambda t: frames[t], int(frames.shape[0]), anchor, mode, points, window_px, tick)


# ── relative animation keys ───────────────────────────────────────────────────────────────────────────────────────
_ANIM_FORMAT = ('{"keys": [{"frame": f, "dx": px, "dy": px, "scale": 1.0, "rot": degrees, "ease": "linear" | '
                '"ease_in" | "ease_out" | "ease_in_out" | "hold"}]}')


def parse_animation_keys(blob: str) -> Optional[List[Dict[str, Any]]]:
    """animation_keys_json -> sorted keys, or None when empty (= no animation, exactly as before)."""
    if not blob or not str(blob).strip():
        return None
    try:
        got = json.loads(blob)
    except ValueError as exc:
        raise ValueError(f"MaskPlacementMEC: animation_keys_json is not valid JSON ({exc}). Format: {_ANIM_FORMAT}") \
            from None
    if isinstance(got, dict):
        got = got.get("keys")
    if not isinstance(got, list) or not got:
        raise ValueError(f"MaskPlacementMEC: animation_keys_json needs a non-empty key list. Format: {_ANIM_FORMAT}")
    keys: Dict[int, Dict[str, Any]] = {}
    for k in got:
        if not isinstance(k, dict) or "frame" not in k:
            raise ValueError(f"MaskPlacementMEC: every animation key needs a frame. Format: {_ANIM_FORMAT}")
        try:
            f = int(k["frame"])
            v = {"frame": f, "dx": float(k.get("dx", 0.0)), "dy": float(k.get("dy", 0.0)),
                 "scale": float(k.get("scale", 1.0)), "rot": float(k.get("rot", 0.0)),
                 "ease": str(k.get("ease", "linear"))}
        except (TypeError, ValueError):
            raise ValueError(f"MaskPlacementMEC: animation key values must be numbers. Format: {_ANIM_FORMAT}") \
                from None
        if f < 0 or not all(math.isfinite(v[n]) for n in ("dx", "dy", "scale", "rot")):
            raise ValueError("MaskPlacementMEC: animation keys need frame >= 0 and finite dx/dy/scale/rot.")
        if not 0.01 <= v["scale"] <= 100.0:
            raise ValueError("MaskPlacementMEC: animation key scale must be 0.01..100.")
        if v["ease"] not in EASINGS:
            raise ValueError(f"MaskPlacementMEC: animation key ease '{v['ease']}' is unknown; use one of "
                             f"{list(EASINGS)}.")
        keys[f] = v
    return [keys[f] for f in sorted(keys)]


def _ease(u: float, kind: str) -> float:
    u = min(max(u, 0.0), 1.0)
    if kind == "hold":
        return 0.0
    if kind == "ease_in":
        return u * u
    if kind == "ease_out":
        return 1.0 - (1.0 - u) * (1.0 - u)
    if kind == "ease_in_out":
        return u * u * (3.0 - 2.0 * u)
    return u


def animation_at(keys: Sequence[Dict[str, Any]], i: int) -> Tuple[float, float, float, float]:
    """(dx, dy, scale, rot) at frame i: before the first key = the first, after the last = the last; between keys the
    segment's START key's ease shapes the blend."""
    names = ("dx", "dy", "scale", "rot")
    if i <= keys[0]["frame"]:
        return tuple(keys[0][n] for n in names)  # type: ignore[return-value]
    if i >= keys[-1]["frame"]:
        return tuple(keys[-1][n] for n in names)  # type: ignore[return-value]
    for a, b in zip(keys, keys[1:]):
        if a["frame"] <= i <= b["frame"]:
            u = _ease((i - a["frame"]) / max(1, b["frame"] - a["frame"]), a["ease"])
            return tuple(a[n] + (b[n] - a[n]) * u for n in names)  # type: ignore[return-value]
    return tuple(keys[-1][n] for n in names)  # type: ignore[return-value]


def animation_matrix(dx: float, dy: float, scale: float, rot_deg: float, centre: np.ndarray) -> np.ndarray:
    """Scale + rotate about `centre`, then move by (dx, dy). Image y points down, so positive rot turns clockwise."""
    r = math.radians(rot_deg)
    c, s = scale * math.cos(r), scale * math.sin(r)
    cx, cy = float(centre[0]), float(centre[1])
    return np.asarray([[c, -s, cx - c * cx + s * cy + dx], [s, c, cy - s * cx - c * cy + dy], [0.0, 0.0, 1.0]])
