"""Shape-aware stretch of a mask cut-out (L9.463 P1, helper for MaskPlacementMEC - not a node).

Handles (control points) come from either
  * the mask's spine: the longest path of its skeleton (scikit-image skeletonize), extended along its end tangents
    to the mask boundary, resampled by arc length; plus one handle pair across the body at each spine sample
    (local half-width from the distance transform), or
  * pose joints (OpenPose 18 body layout) with points sampled along every bone.
Targets: along the spine every handle is scaled about the anchor by `along` (arc length grows by exactly that
factor), the across handles sit at `across` x the half-width on the new normal; for a pose every bone is scaled by
its group factor down the joint tree from the neck, then the anchor joint is put back.

Solver: Moving Least Squares, rigid variant (Schaefer, McPhail, Warren, SIGGRAPH 2006), written clean-room in
complex form: f(v) = (v - p*) * mu / |mu| + q*, mu = sum_i w_i conj(p_i - p*) (q_i - q*), w_i = 1 / |p_i - v|^4
(alpha 2: local enough that a curved spine stretches by the full factor; alpha 1 measured 2.3 % short).
The map is evaluated on a coarse vertex grid and rendered by MaskPlacementMEC's existing mesh_warp, so alpha and RGB
move by the same map. Pure NumPy / OpenCV / scikit-image, CPU, no weights.

Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

import json
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except Exception:  # noqa: BLE001
    cv2 = None  # type: ignore

SCALE_MODES = ("off", "spine (medial axis)", "pose (joints)")
SCALE_ANCHORS = ("spine start", "spine end", "centre")   # start = the upper (or, when flat, left) end
POSE_GROUPS = ("head", "arms", "torso", "legs")

# OpenPose 18 body: (parent, child, group), a tree rooted at the neck (1)
POSE_BONES = (
    (1, 0, "head"), (0, 14, "head"), (0, 15, "head"), (14, 16, "head"), (15, 17, "head"),
    (1, 2, "arms"), (2, 3, "arms"), (3, 4, "arms"), (1, 5, "arms"), (5, 6, "arms"), (6, 7, "arms"),
    (1, 8, "torso"), (1, 11, "torso"),
    (8, 9, "legs"), (9, 10, "legs"), (11, 12, "legs"), (12, 13, "legs"),
)
NODE = "MaskPlacementMEC"


# -- spine ------------------------------------------------------------------------------------------------------
def _longest_path(skel: np.ndarray) -> np.ndarray:
    """(N,2) x,y pixels of the longest 8-connected path of a skeleton (double BFS; exact on a tree)."""
    ys, xs = np.nonzero(skel)
    idx = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(ys, xs))}
    nbr = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def bfs(start: int):
        prev = {start: -1}
        dist = {start: 0.0}
        q = deque([start])
        last = start
        while q:
            i = q.popleft()
            y, x = int(ys[i]), int(xs[i])
            for dy, dx in nbr:
                j = idx.get((y + dy, x + dx))
                if j is not None and j not in prev:
                    prev[j] = i
                    dist[j] = dist[i] + 1.0
                    q.append(j)
                    if dist[j] > dist[last]:
                        last = j
        return last, prev

    # start from the largest component's first pixel
    a, _ = bfs(0)
    b, prev = bfs(a)
    path = []
    i = b
    while i != -1:
        path.append((float(xs[i]), float(ys[i])))
        i = prev[i]
    return np.asarray(path, np.float64)


def _arclen(pts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def _resample(pts: np.ndarray, n: int) -> np.ndarray:
    s = _arclen(pts)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def _extend_to_boundary(pts: np.ndarray, binm: np.ndarray, back: int = 6) -> np.ndarray:
    """Extend both ends along their tangents while inside the mask (the skeleton stops one half-width short)."""
    H, W = binm.shape
    out = [pts]
    for end in (0, 1):
        p = pts[0] if end == 0 else pts[-1]
        q = pts[min(back, len(pts) - 1)] if end == 0 else pts[max(0, len(pts) - 1 - back)]
        d = p - q
        nd = float(np.linalg.norm(d))
        if nd < 1e-6:
            continue
        d /= nd
        ext = []
        c = p.copy()
        for _ in range(4 * max(H, W)):
            c = c + d * 0.5
            xi, yi = int(round(c[0])), int(round(c[1]))
            if not (0 <= xi < W and 0 <= yi < H) or not binm[yi, xi]:
                break
            ext.append(c.copy())
        if ext:
            e = np.asarray(ext)
            out = [e[::-1]] + out if end == 0 else out + [e]
    return np.concatenate(out, axis=0)


def thin(binm: np.ndarray) -> np.ndarray:
    """1-pixel skeleton by Zhang-Suen thinning (Comm. ACM 1984), used when scikit-image is not installed."""
    ys, xs = np.nonzero(binm)
    if cv2 is None or not len(ys):
        return np.zeros(binm.shape, bool)
    y0, x0 = max(0, int(ys.min()) - 1), max(0, int(xs.min()) - 1)
    im = np.pad(binm[y0:int(ys.max()) + 1, x0:int(xs.max()) + 1].astype(np.uint8), 2)
    kernel = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.float32)       # neighbours P2..P9 = bits 0..7
    bit = (np.arange(256)[:, None] >> np.arange(8)) & 1
    count, turns = bit.sum(1), ((bit == 0) & (np.roll(bit, -1, 1) == 1)).sum(1)
    n, e, so, w = bit[:, 0], bit[:, 2], bit[:, 4], bit[:, 6]
    base = (count >= 2) & (count <= 6) & (turns == 1)
    luts = (base & (n * e * so == 0) & (e * so * w == 0), base & (n * e * w == 0) & (n * so * w == 0))
    changed = True
    while changed:
        changed = False
        for lut in luts:
            code = cv2.filter2D(im, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT).astype(np.int32)
            kill = (im > 0) & lut[code]
            if kill.any():
                im[kill] = 0
                changed = True
    out = np.zeros(binm.shape, bool)
    im = im[2:-2, 2:-2]
    out[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im > 0
    return out


def spine_coords(mask: np.ndarray, thresh: float = 0.5) -> Dict[str, np.ndarray]:
    """Spine of a mask: {'spine': (N,2) x,y arc-length-even samples, 'length': float px, 'halfwidth': (N,)}.

    Raises ValueError (naming the node and the fix) when the mask has no usable spine."""
    try:
        from skimage.morphology import skeletonize
    except ImportError:                                 # L9.513: scikit-image is not in requirements.txt
        skeletonize = thin

    binm = np.asarray(mask) > thresh
    if binm.sum() < 9:
        raise ValueError(f"{NODE}: scale_mode 'spine (medial axis)' needs a source mask with a body; this one is "
                         "empty or a few pixels. Wire a real source_mask, or set scale_mode to 'off'.")
    if cv2 is not None:                                 # keep the largest blob only (stray specks give stray spines)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(binm.astype(np.uint8), connectivity=8)
        if n > 2:
            binm = lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    sm = binm
    if cv2 is not None:                                 # smooth the outline: fewer skeleton spurs
        sm = cv2.morphologyEx(binm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        if sm.sum() < 9:
            sm = binm
    skel = skeletonize(sm)
    if skel.sum() < 2:
        raise ValueError(f"{NODE}: the source mask has no spine (it is a dot or too thin to skeletonize). Use "
                         "scale_mode 'off', or scale the placement quad instead.")
    path = _longest_path(skel)
    if len(path) >= 5 and cv2 is not None:              # de-stair the 8-connected path
        k = np.ones(5) / 5.0
        pad = np.pad(path, ((2, 2), (0, 0)), mode="edge")
        path = np.stack([np.convolve(pad[:, 0], k, "valid"), np.convolve(pad[:, 1], k, "valid")], axis=1)
    path = _extend_to_boundary(path, binm)
    d = path[-1] - path[0]                              # fixed orientation: start = upper end (left when flat)
    if (abs(d[1]) >= abs(d[0]) and d[1] < 0) or (abs(d[1]) < abs(d[0]) and d[0] < 0):
        path = path[::-1]
    n = int(np.clip(round(float(_arclen(path)[-1]) / 8.0), 8, 96))
    spine = _resample(path, n)
    length = float(_arclen(spine)[-1])                  # chord length of ~8 px samples: no pixel-stair inflation
    if cv2 is not None:
        dt = cv2.distanceTransform(binm.astype(np.uint8), cv2.DIST_L2, 5)
        xi = np.clip(np.round(spine[:, 0]).astype(int), 0, binm.shape[1] - 1)
        yi = np.clip(np.round(spine[:, 1]).astype(int), 0, binm.shape[0] - 1)
        hw = dt[yi, xi].astype(np.float64)
    else:
        hw = np.full(n, 1.0)
    return {"spine": spine, "length": length, "halfwidth": hw}


def _normals(pts: np.ndarray) -> np.ndarray:
    t = np.gradient(pts, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.stack([-t[:, 1], t[:, 0]], axis=1)


def spine_handles(sp: Dict[str, np.ndarray], along: float, across: float, anchor: str) -> Tuple[np.ndarray, np.ndarray]:
    """(src, dst) handle arrays for a spine stretch."""
    p = sp["spine"]
    if anchor == "spine start":
        a = p[0]
    elif anchor == "spine end":
        a = p[-1]
    else:
        s = _arclen(p)
        a = np.array([np.interp(s[-1] / 2, s, p[:, 0]), np.interp(s[-1] / 2, s, p[:, 1])])
    q = a + along * (p - a)                       # similar curve: arc length x along exactly
    n_p, n_q = _normals(p), _normals(q)
    d = np.maximum(sp["halfwidth"] * 0.85, 1.0)[:, None]
    src = np.concatenate([p, p + d * n_p, p - d * n_p])
    dst = np.concatenate([q, q + across * d * n_q, q - across * d * n_q])
    return src, dst


# -- pose -------------------------------------------------------------------------------------------------------
def parse_pose_scale(blob: str, default: float) -> Dict[str, float]:
    f = {g: float(default) for g in POSE_GROUPS}
    if not blob or not str(blob).strip():
        return f
    try:
        d = json.loads(blob)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"{NODE}: pose_scale_json is not valid JSON ({exc}). Example: {{\"legs\": 1.15}}.") from exc
    if not isinstance(d, dict):
        raise ValueError(f"{NODE}: pose_scale_json must be an object like {{\"legs\": 1.15, \"arms\": 1.0}}.")
    for k, v in d.items():
        k2 = str(k).lower()
        if k2 == "all":
            f = {g: float(v) for g in POSE_GROUPS}
            continue
        if k2 not in POSE_GROUPS:
            raise ValueError(f"{NODE}: pose_scale_json key '{k}' is unknown; use one of {list(POSE_GROUPS)} or 'all'.")
        f[k2] = float(v)
    for k, v in f.items():
        if not (0.25 <= v <= 4.0):
            raise ValueError(f"{NODE}: pose_scale_json '{k}' = {v} is outside 0.25-4.0.")
    return f


def pose_joints(pose_keypoints, W: int, H: int, min_conf: float = 0.1) -> Dict[int, np.ndarray]:
    """First person of the first POSE_KEYPOINT frame -> {joint index: (x, y) px}. Normalised coords (all <= 1) are
    scaled by the frame's canvas size (or W x H)."""
    frames = list(pose_keypoints) if isinstance(pose_keypoints, (list, tuple)) else [pose_keypoints]
    entry = frames[0] if frames else None
    people = (entry or {}).get("people") or [] if isinstance(entry, dict) else []
    if not people:
        raise ValueError(f"{NODE}: scale_mode 'pose (joints)' found no person in pose_keypoints. Wire a pose "
                         "estimator (DWPose / OpenPose) run on the SOURCE image, or use 'spine (medial axis)'.")
    flat = people[0].get("pose_keypoints_2d") or []
    a = np.asarray(flat, np.float64).reshape(-1, 3) if len(flat) >= 3 else np.zeros((0, 3))
    cw = float(entry.get("canvas_width") or W)
    ch = float(entry.get("canvas_height") or H)
    ok = a[:, 2] > min_conf
    if ok.any() and float(np.abs(a[ok, :2]).max()) <= 1.0:
        a[:, 0] *= cw
        a[:, 1] *= ch
    if cw and ch and (cw != W or ch != H) and ok.any() and float(np.abs(a[ok, :2]).max()) > 1.0:
        a[:, 0] *= W / cw
        a[:, 1] *= H / ch
    return {i: a[i, :2].copy() for i in range(len(a)) if a[i, 2] > min_conf}


def pose_handles(j: Dict[int, np.ndarray], factors: Dict[str, float], anchor: str,
                 samples: int = 4) -> Tuple[np.ndarray, np.ndarray, int]:
    if 1 not in j:
        raise ValueError(f"{NODE}: scale_mode 'pose (joints)' needs the neck joint (OpenPose index 1) in "
                         "pose_keypoints - the bone tree starts there.")
    new = {1: j[1].copy()}
    for _ in range(4):                                  # the tree is shallow: settle in a few passes
        for par, ch, g in POSE_BONES:
            if par in new and ch in j and ch not in new:
                new[ch] = new[par] + factors[g] * (j[ch] - j[par])
    used = sorted(new)
    if len(used) < 3:
        raise ValueError(f"{NODE}: pose_keypoints has fewer than 3 connected joints; nothing to stretch.")
    hips = [k for k in (8, 11) if k in new]
    ankles = [k for k in (10, 13) if k in new]
    if anchor == "spine start":                         # head stays
        fix = [0] if 0 in new else [1]
    elif anchor == "spine end" and ankles:              # feet stay (the lower ankle)
        fix = [max(ankles, key=lambda k: j[k][1])]
    else:                                               # centre: mid-hip stays
        fix = hips or [1]
    shift = np.mean([j[k] for k in fix], axis=0) - np.mean([new[k] for k in fix], axis=0)
    src, dst = [], []
    for k in used:
        src.append(j[k])
        dst.append(new[k] + shift)
    for par, ch, _g in POSE_BONES:                      # points along each bone keep limbs straight
        if par in new and ch in new:
            for t in np.linspace(0, 1, samples + 2)[1:-1]:
                src.append(j[par] + t * (j[ch] - j[par]))
                dst.append(new[par] + shift + t * (new[ch] - new[par]))
    return np.asarray(src, np.float64), np.asarray(dst, np.float64), len(used)


# -- MLS rigid --------------------------------------------------------------------------------------------------
def mls_rigid(v: np.ndarray, src: np.ndarray, dst: np.ndarray, alpha: float = 2.0, eps: float = 1e-8) -> np.ndarray:
    """Forward rigid MLS map of points v (M,2) given handles src->dst (N,2). Exact at the handles."""
    vc = v[:, 0] + 1j * v[:, 1]
    p = src[:, 0] + 1j * src[:, 1]
    q = dst[:, 0] + 1j * dst[:, 1]
    out = np.empty(len(vc), np.complex128)
    for s in range(0, len(vc), 4096):                   # bounded memory: (chunk x N)
        vv = vc[s:s + 4096, None]
        w = 1.0 / (np.abs(p[None] - vv) ** (2 * alpha) + eps)
        ws = w.sum(1, keepdims=True)
        ps = (w * p[None]).sum(1, keepdims=True) / ws
        qs = (w * q[None]).sum(1, keepdims=True) / ws
        mu = (w * np.conj(p[None] - ps) * (q[None] - qs)).sum(1, keepdims=True)
        rot = mu / np.maximum(np.abs(mu), 1e-12)
        out[s:s + 4096] = ((vv - ps) * rot + qs)[:, 0]
    return np.stack([out.real, out.imag], axis=1)


def mls_grid(src: np.ndarray, dst: np.ndarray, sh: int, sw: int, cell: float = 6.0,
             max_cells: int = 96) -> Tuple[np.ndarray, int, int]:
    """Row-major (rows+1)*(cols+1) destination vertices of a uniform source grid over a sw x sh cut-out."""
    rows = int(np.clip(np.ceil(sh / cell), 1, max_cells))
    cols = int(np.clip(np.ceil(sw / cell), 1, max_cells))
    gy, gx = np.meshgrid(np.linspace(0, sh, rows + 1), np.linspace(0, sw, cols + 1), indexing="ij")
    v = np.stack([gx.ravel(), gy.ravel()], axis=1)
    return mls_rigid(v, src, dst), rows, cols
