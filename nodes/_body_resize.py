"""Body resize engine for FootAnchoredPoseAndMaskScaleMEC (L9.513; helper, not a node).

One idea: a body is made of PARTS; a part is a line with a width. A person gets his parts from the pose, a snake is
one line through its mask, a bird is a few lines, "anything" can use one dot or a free cage.

Map. Every short piece i of a part line has an affine map A_i from the plate to the result (length along the line,
width across it). Result pixel y reads plate pixel x = sum(w_i(y) * inv(A_i)(y)) / sum(w_i), with
w_i = 1 / ((distance to piece i / its half width)^2 + eps)^2, so the body is pulled (backward map, no cracks), one
common scale is exact and an unedited part is exactly the identity. Pulled pixels that really belong to another part
(a torso strip beside a lifted arm) are found by going forward again: if x does not land back near y it is not drawn.
The browser preview (js/_body_resize_core.js) is the same arithmetic; tests compare the two.

STATE (the node's edit_json widget; coordinates are pixels of a w x h frame, rescaled when the size changes):
  {"v":1, "w":W, "h":H, "kind":"person|snake|bird|free",
   "size":T, "height":T, "move":T[dx,dy],
   "pin":{"type":"feet"} or {"type":"part","part":ID,"u":T},
   "parts":[{"id","name","on":true,"parent":ID|null,"pu":0..1,
             "src":{"type":"pose","group":G} | {"type":"spine","a":0..1|"mid","b":0..1|"mid"} |
                   {"type":"drawn","pts":T[[x,y],...],"rel":true = points count from the body's middle, so the
                    line travels with the body},
             "r":[half width per control point] (optional), "length":T, "width":T, "widths":T[...per control point],
             "turn":T degrees, "shift":T[[along,across],...per control point]}],
   "flips":[frame,...],
   "cage":{"on":true,"pts":[[u,v],...],"d":T[[du,dv],...]},       0..1 in the body's box
   "paint":[{"f":frame,"to":last frame or -1 = the end,"on":"result|cutout","add":true,"r":px,"pts":[[x,y],...]}]}
  FORMAT 2 (L9.519): {"v":2, "w","h","n", "find":{recipe, "objects":[...]}, "order":[ids], "body":{"<id>": the
  fields above}, "paint":[mask strokes]}; read by from_v2(). An edit that uses nothing new is still written as v1.
  T = a plain value, or keys {"k":[[frame, value, "smooth|linear|hold"], ...]} (the third entry is the way to the
  NEXT key, default smooth). {"probe":1} = only write the window's preview files.

Pure NumPy / OpenCV, CPU, no weights. Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

NODE = "Foot-Anchored Pose & Mask Scale"
GRID_COLS = 240             # columns of the coarse map (shared with the browser)
PROXY_W = 960               # automatic lines are measured at this width, for speed and browser = Python
SPINE_N = 33
W_EPS = 0.01
VALID_LO, VALID_HI = 0.35, 0.7          # going forward again may miss by this many half widths (full .. nothing)
MOVED_LO, MOVED_HI = 0.2, 1.0           # px: below = the plate pixel is untouched

# group -> (OpenPose-18 joints base..tip, half width as a share of the torso length)
POSE_GROUPS = {
    "torso": (("hip", 1), 0.34),
    "head": ((1, "face"), 0.36),
    "r_arm": ((2, 3, 4), 0.14),
    "l_arm": ((5, 6, 7), 0.14),
    "r_leg": ((8, 9, 10), 0.19),
    "l_leg": ((11, 12, 13), 0.19),
}


# ── state ─────────────────────────────────────────────────────────────────────────────────────────────────────
def parse_state(text) -> Optional[dict]:
    """None for empty; the dict otherwise. Plain-words ValueError for a broken one."""
    if text is None or not str(text).strip():
        return None
    try:
        d = json.loads(text) if isinstance(text, str) else text
    except ValueError as exc:
        raise ValueError(f"{NODE}: edit_json is not valid JSON ({exc}). Open the editor and save again, or empty the "
                         "field.") from None
    if not isinstance(d, dict):
        raise ValueError(f"{NODE}: edit_json must be an object written by the editor.")
    if d.get("probe"):
        return {"probe": 1}
    v = int(d.get("v", 1))
    if v > FORMAT:
        raise ValueError(f"{NODE}: this edit was saved by a newer version of the pack. Update the pack to run it.")
    if v == 2:
        d = from_v2(d)
    if not (float(d.get("w") or 0) > 0 and float(d.get("h") or 0) > 0):
        raise ValueError(f"{NODE}: edit_json has no frame size (w, h). Open the editor and save again.")
    if d.get("mask_only"):
        return d
    ids = [p.get("id") for p in d.get("parts") or []]
    if len(set(ids)) != len(ids) or None in ids:
        raise ValueError(f"{NODE}: every part in edit_json needs its own id.")
    return d


FORMAT = 2                  # the newest edit format this file reads


def from_v2(d: dict) -> dict:
    """Format 2 (design section 7) -> the one-body form above. The subject that owns the resize is the first id of
    "order" that has a "body" block; without any block it is a mask-only edit: {"mask_only": True, ...}, which runs the
    node's plain path with its scale widget. "_find" (the recipe), "_subject" and "_v2" travel along; the engine
    ignores keys that start with "_"."""
    find = d.get("find") if isinstance(d.get("find"), dict) else {}
    body = d.get("body") if isinstance(d.get("body"), dict) else {}
    objects = [o for o in find.get("objects") or [] if isinstance(o, dict)]
    order = [str(i) for i in d.get("order") or []] + [str(o.get("id")) for o in objects] + list(body)
    sid = next((i for i in order if isinstance(body.get(i), dict)), None)
    base = {"w": d.get("w"), "h": d.get("h"), "_find": find, "_v2": True}
    if d.get("n") is not None:
        base["n"] = d["n"]
    if sid is None:
        subject = next((o for o in objects if str(o.get("id")) in order[:1]), objects[0] if objects else None)
        return {**base, "mask_only": True, "_subject": subject}
    one = {k: v for k, v in body[sid].items() if k not in ("w", "h", "v")}
    subject = next((o for o in objects if str(o.get("id")) == sid), None)
    return {"v": 1, **base, **one, "_subject": subject}


def ev(track, f: float, default=None):
    """Value of a track at frame f."""
    if track is None:
        return default
    if not isinstance(track, dict):
        return track
    ks = sorted(track.get("k") or [], key=lambda k: k[0])
    if not ks:
        return default
    if f <= ks[0][0]:
        return ks[0][1]
    for a, b in zip(ks, ks[1:]):
        if f < b[0]:
            mode = a[2] if len(a) > 2 else "smooth"
            if mode == "hold":
                return a[1]
            t = (f - a[0]) / (b[0] - a[0])
            if mode != "linear":
                t = t * t * (3 - 2 * t)
            va, vb = np.asarray(a[1], np.float64), np.asarray(b[1], np.float64)
            if va.shape != vb.shape:                    # a point was added later: no blend possible
                return a[1]
            v = va + (vb - va) * t
            return float(v) if v.ndim == 0 else v.tolist()
    return ks[-1][1]


def is_identity(state: dict) -> bool:
    """True when the edit changes nothing (so the plate can be passed through untouched)."""
    def all_are(track, val) -> bool:
        if track is None:
            return True
        vals = [k[1] for k in track.get("k") or []] if isinstance(track, dict) else [track]
        return all(np.allclose(np.asarray(v, np.float64), val) for v in vals)
    if not (all_are(state.get("size"), 1) and all_are(state.get("height"), 1) and all_are(state.get("move"), 0)):
        return False
    for p in state.get("parts") or []:
        if p.get("on", True) and not (all_are(p.get("length"), 1) and all_are(p.get("width"), 1)
                                      and all_are(p.get("widths"), 1) and all_are(p.get("turn"), 0)
                                      and all_are(p.get("shift"), 0)):
            return False
    c = state.get("cage") or {}
    return not (c.get("on", True) and c.get("pts") and not all_are(c.get("d"), 0)) and not state.get("paint")


# ── automatic lines (pose joints, mask spine) ─────────────────────────────────────────────────────────────────
def _smooth(a: np.ndarray, window: int) -> np.ndarray:
    """Edge-padded Gaussian over axis 0 (same kernel as foot_anchor_scale.smooth_track)."""
    w = max(1, int(window)) | 1
    if w == 1 or len(a) < 2:
        return a
    half = w // 2
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / (w / 3.0)) ** 2)
    k /= k.sum()
    flat = a.reshape(len(a), -1)
    pad = np.pad(flat, ((half, half), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, c], k, "valid") for c in range(flat.shape[1])], 1).reshape(a.shape)


def _fill_gaps(vals: List[Optional[np.ndarray]]) -> Optional[np.ndarray]:
    known = [i for i, v in enumerate(vals) if v is not None]
    if not known:
        return None
    arr = np.stack([np.asarray(vals[i], np.float64) for i in known])
    flat = arr.reshape(len(known), -1)
    idx = np.arange(len(vals))
    return np.stack([np.interp(idx, known, flat[:, c]) for c in range(flat.shape[1])], 1).reshape(
        (len(vals),) + arr.shape[1:])


def bridge(mask: np.ndarray) -> np.ndarray:
    """One connected body: pieces cut apart by something in front (a hand around a snake) are joined by a straight
    band at their nearest points. Specks below 3 % of the body are ignored."""
    b = (mask > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 2:
        return mask
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i in np.argsort(-area) if area[i] >= 0.03 * area.sum()]
    if len(keep) < 2:
        return mask
    dt = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    out = mask.astype(np.float32).copy()

    def rim(i):
        c = np.concatenate(cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])[:, 0]
        return c[:: max(1, len(c) // 600)].astype(np.float64)
    have, rest = rim(keep[0]), {i: rim(i) for i in keep[1:]}
    while rest:
        best = None
        for i, c in rest.items():
            d = ((have[:, None] - c[None]) ** 2).sum(2)
            a, e = np.unravel_index(int(d.argmin()), d.shape)
            if best is None or d[a, e] < best[0]:
                best = (d[a, e], i, have[a], c[e])
        _, i, p, q = best
        w = []
        for e in (p, q):                                # the body's own thickness near each end of the gap
            x, y, g = int(e[0]), int(e[1]), max(6, int(0.02 * mask.shape[1]))
            w.append(float(dt[max(0, y - g):y + g + 1, max(0, x - g):x + g + 1].max()))
        # through the middle of both ends, not along their touching corners
        mid = []
        for e, o in ((p, q), (q, p)):
            x, y, g = int(e[0]), int(e[1]), max(6, int(0.02 * mask.shape[1]))
            y0, x0 = max(0, y - g), max(0, x - g)
            win = dt[y0:y + g + 1, x0:x + g + 1]
            yy, xx = np.unravel_index(int(win.argmax()), win.shape)
            mid.append((x0 + xx, y0 + yy))
        cv2.line(out, tuple(int(v) for v in mid[0]), tuple(int(v) for v in mid[1]), 1.0, max(1, int(round(2 * min(w)))))
        have = np.concatenate([have, rest.pop(i)])
    return out


def one_body(mask: np.ndarray) -> np.ndarray:
    """bridge() for the line finder: exactly one solid piece comes out. Slivers of the body between two fingers are
    dropped (they, or a band drawn over them, gave the line finder a ring or a loose crumb to start from), and holes
    that the joining bands closed are filled. Holes of the body itself (a coil) stay open."""
    b = (mask > 0.5).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    core = cv2.morphologyEx(b, cv2.MORPH_OPEN, k3)
    if core.sum() < 0.6 * b.sum():                      # a body of 1-2 px: opening would eat it
        return bridge(mask)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    if n > 2:
        area = stats[1:, cv2.CC_STAT_AREA]
        core = np.isin(lab, [i + 1 for i in range(n - 1) if area[i] >= 0.03 * area.sum()]).astype(np.uint8)
    out = (bridge(core.astype(np.float32)) > 0.5).astype(np.uint8)
    band = cv2.dilate(out & (1 - core), k3)
    if band.any():
        out |= cv2.dilate(out & (1 - core), k3)         # never thinner than the opening inside spine_coords
        n, lab, _, _ = cv2.connectedComponentsWithStats(1 - out, connectivity=4)
        edge = set(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist())
        near = set(np.unique(lab[cv2.dilate(band, k3) > 0]).tolist()) - edge - {0}
        before = cv2.connectedComponentsWithStats(1 - core, connectivity=4)[1]
        rim = set(np.concatenate([before[0], before[-1], before[:, 0], before[:, -1]]).tolist())
        for i in near:                                  # was open to the outside before the bands: not a coil's hole
            if rim & set(np.unique(before[lab == i]).tolist()):
                out[lab == i] = 1
    return out.astype(np.float32)


def line_past(p: np.ndarray, r: np.ndarray, under: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The body's line with every stretch under the occluder redrawn: a smooth curve and an even width from the last
    seen place on one side to the first on the other. What was measured through the occluder is not used."""
    n, (h, w) = len(p), under.shape
    q = np.round(p).astype(int)
    hid = under[np.clip(q[:, 1], 0, h - 1), np.clip(q[:, 0], 0, w - 1)].copy()
    idx = np.flatnonzero(hid)
    for a, b in zip(idx, idx[1:]):                      # slivers between two fingers are no safe ground
        if b - a <= max(3, n // 12):
            hid[a:b] = True
    p, r = p.copy(), r.copy()
    edge = np.flatnonzero(np.diff(np.pad(hid.astype(int), 1)))
    for a, b in zip(edge[::2] - 2, edge[1::2] + 1):     # one point further out: the cut itself bends the ends
        if a < 2 or b > n - 3:
            continue                                    # hidden up to its tip: nothing to aim at
        t = np.linspace(0, 1, b - a + 1)[:, None]
        span = np.linalg.norm(p[b] - p[a])
        ta, tb = (_unit((p[j] - p[i])[None])[0] * span for i, j in ((a - 2, a), (b, b + 2)))
        mid = ((2 * t ** 3 - 3 * t ** 2 + 1) * p[a] + (t ** 3 - 2 * t ** 2 + t) * ta
               + (3 * t ** 2 - 2 * t ** 3) * p[b] + (t ** 3 - t ** 2) * tb)
        p[a:b + 1], r[a:b + 1] = mid, r[a] + (r[b] - r[a]) * t[:, 0]
    return p, r


def behind(mask: np.ndarray, occ: Optional[np.ndarray], line: Optional[tuple] = None) -> np.ndarray:
    """The whole body: the mask plus the part that something in front of it hides. A guess, made only under the
    occluder (and a thin seam around it): bites and cuts about as wide as the occluder are closed, ends are joined.
    line = (points, half widths) of the body's automatic line in mask pixels: when that line is the whole body (a
    snake), the guess keeps to its width."""
    if occ is None:
        return mask
    h, w = mask.shape
    k = min(1.0, PROXY_W / w)
    size = (w, h) if k == 1.0 else (PROXY_W, max(2, int(round(h * k))))
    how = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
    m, o = (a if k == 1.0 else cv2.resize(a.astype(np.float32), size, interpolation=how) for a in (mask, occ))
    b, ob = (m > 0.5).astype(np.uint8), (o > 0.5).astype(np.uint8)
    seam = grow_px(size[0])
    under = dilate(ob, seam) > 0.5
    if not b.any() or not (under & (b > 0)).any():
        return mask
    ys, xs = np.nonzero(b)
    wide = cv2.distanceTransform(np.pad(ob, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    r = float(wide[ys.min():ys.max() + 1, xs.min():xs.max() + 1].max())
    r = min(2.5 * r + seam, 0.15 * size[0])
    p = int(r) + 2                                      # room around the picture, or a body at its edge would shrink
    near = np.pad(cv2.distanceTransform(1 - np.pad(b, p), cv2.DIST_L2, 5) <= r, 1).astype(np.uint8)
    closed = cv2.distanceTransform(near, cv2.DIST_L2, 5)[1 + p:-1 - p, 1 + p:-1 - p] > r
    closed |= one_body(m) > 0.5
    if line is not None:
        tube = np.zeros(b.shape, np.uint8)
        p, hw = line_past(np.asarray(line[0]) * k, np.asarray(line[1]) * k, under)
        for j in range(len(p) - 1):
            q = np.round(np.stack([p[j], p[j + 1]]) * 16).astype(int)
            cv2.line(tube, tuple(q[0].tolist()), tuple(q[1].tolist()), 1, max(1, int(round(hw[j] + hw[j + 1]))), cv2.LINE_8, 4)
        if (tube & b).sum() > 0.9 * b.sum():
            closed = tube > 0
    add = (closed | (b > 0)) & under
    if not (add & (b == 0)).any():
        return mask
    add = cv2.GaussianBlur(add.astype(np.float32), (3, 3), 0)
    if k != 1.0:
        add = cv2.resize(add, (w, h), interpolation=cv2.INTER_LINEAR)
    lim = dilate((occ > 0.5).astype(np.uint8), grow_px(w))
    return np.maximum(mask, np.clip(add, 0, 1) * lim).astype(np.float32)


def covered(mask: np.ndarray, whole: np.ndarray, occ: np.ndarray) -> np.ndarray:
    """Where the body is drawn but the plate shows the thing in front of it: those colours must not be used."""
    c = np.maximum(whole - mask, np.minimum(whole, occ))
    g = 2 * grow_px(mask.shape[1])                      # slivers between two fingers count as covered
    c = np.pad(c, g)
    return np.minimum(whole, np.maximum(c, 1 - dilate(1 - dilate(c, g), g))[g:-g, g:-g]).astype(np.float32)


def skin_under(img: np.ndarray, mask: np.ndarray, occ: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """The plate with soft body colours where something in front covers the body (a stand-in, never real detail)."""
    out = np.array(img[..., :3], np.float32)
    ys, xs = np.nonzero(cov > 0.004)
    if not len(ys):
        return out
    g = grow_px(img.shape[1])
    pad = 6 * g + 8
    box = np.s_[max(0, ys.min() - pad):ys.max() + pad + 1, max(0, xs.min() - pad):xs.max() + pad + 1]
    m, o, c = mask[box], occ[box], cov[box]
    known = ((1 - dilate(1 - m, g)) > 0.9) & (dilate(o, g) < 0.05)
    if not known.any():
        known = (m > 0.5) & (o < 0.5)
    if not known.any():
        return out
    part = out[box]
    fill = push_pull(part, known.astype(np.float32))
    a = np.clip(dilate(c, max(1, g // 2)) * 1.0, 0, 1)[..., None]
    out[box] = part * (1 - a) + fill * a
    return out


def tip_width(s: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Half widths along a line whose ends touch the outline, where the measured width runs to zero: inside the round
    end the width of the place it begins is used, so a tip grows as one piece."""
    r = r.copy()
    for d, v in ((s, r), (s[-1] - s[::-1], r[::-1])):   # v is a view: both ends are written into r
        i = int(np.argmax(d >= v * 1.1))
        while i + 1 < len(v) // 4 and v[i + 1] > v[i] * 1.15:       # still climbing out of the round end
            i += 1
        v[:i] = np.maximum(v[:i], v[i])
    return r


def _reject_short(lines: list, areas: List[float]) -> List[int]:
    """Frames whose line is much too short for the body (measured against the frames around them). Length per body
    area is compared, so a body that enters or leaves the picture is fine."""
    q = np.array([np.nan if p is None else _cum(p)[-1] / max(a, 1.0) for p, a in zip(lines, areas)])
    bad = []
    for t in np.flatnonzero(np.isfinite(q)):
        if q[t] < 0.65 * np.nanmedian(q[max(0, t - 12):t + 13]):
            bad.append(int(t))
    return bad


def spine_raw(masks: np.ndarray, tick: Optional[Callable[[], None]] = None) -> Optional[dict]:
    """The line through a long body on every frame: {'pts':[n,SPINE_N,2], 'r':[n,SPINE_N], 'unsure':[frames]} in mask
    pixels, not smoothed. Frame 0 starts at the upper (or left) end; later frames keep the end nearest to where it
    was on the last good frame. unsure = frames where both choices were about equally near, or whose own line was
    thrown away. Frames without a body or without a believable line are filled in from their neighbours."""
    from ._mask_deform import _arclen, _resample, spine_coords
    lines, rad, areas, unsure = [], [], [], []
    for m in masks:
        _ic_check()  # L9.525: Stop button
        if tick:
            tick()
        areas.append(float((m > 0.5).sum()))
        try:
            sp = spine_coords(one_body(m))
        except ValueError:
            lines.append(None)
            rad.append(None)
            continue
        s = _arclen(sp["spine"])
        lines.append(_resample(sp["spine"], SPINE_N))
        rad.append(np.interp(np.linspace(0, s[-1], SPINE_N), s, tip_width(s, sp["halfwidth"])))
    for t in _reject_short(lines, areas):
        lines[t] = rad[t] = None
        unsure.append(t)
    prev = None
    for t, p in enumerate(lines):
        if p is None:
            continue
        if prev is not None:
            keep = np.linalg.norm(p - prev, axis=1).mean()
            swap = np.linalg.norm(p[::-1] - prev, axis=1).mean()
            if swap < keep:
                p, rad[t] = p[::-1], rad[t][::-1]
            if max(keep, swap) < 1.35 * min(keep, swap):
                unsure.append(t)
        prev = lines[t] = p
    pts = _fill_gaps(lines)
    return None if pts is None else {"pts": pts, "r": np.maximum(_fill_gaps(rad), 1.0), "unsure": sorted(unsure)}


def spine_finish(raw: Optional[dict], smoothing: int, flips: Sequence[int] = ()) -> Optional[dict]:
    """Smoothed line + 'mid' (place of the widest spot: the chest of a bird). flips = frames from which the two ends
    are swapped; nothing is blended across such a frame."""
    if raw is None:
        return None
    n = len(raw["pts"])
    cuts = sorted({int(f) for f in flips if 0 < f < n} | {0, n})
    P, Rr, Mi = [], [], []
    for a, b in zip(cuts, cuts[1:]):
        p, r = raw["pts"][a:b], raw["r"][a:b]
        if sum(1 for f in flips if f <= a) % 2:
            p, r = p[:, ::-1], r[:, ::-1]
        r = _smooth(r, smoothing)
        i0 = SPINE_N // 5
        mid = (np.argmax(r[:, i0:SPINE_N - i0], axis=1) + i0) / (SPINE_N - 1)
        P.append(_smooth(p, smoothing))
        Rr.append(r)
        Mi.append(_smooth(mid[:, None].astype(np.float64), max(int(smoothing), 5))[:, 0])
    return {"pts": np.concatenate(P), "r": np.concatenate(Rr), "mid": np.concatenate(Mi)}


def box_track(masks: Optional[np.ndarray], joints: Optional[np.ndarray], smoothing: int) -> Optional[np.ndarray]:
    """[n,4] x0,y0,x1,y1 around the body: from the mask, else from the joints (with a margin)."""
    out: List[Optional[np.ndarray]] = []
    if masks is not None:
        for m in masks:
            ys, xs = np.nonzero(m > 0.5)
            out.append(None if not len(ys) else np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float))
    elif joints is not None:
        for j in joints:
            ok = np.isfinite(j[:, 0])
            if ok.sum() < 2:
                out.append(None)
                continue
            lo, hi = j[ok].min(0), j[ok].max(0)
            pad = 0.1 * (hi - lo).max()
            out.append(np.array([*(lo - pad), *(hi + pad)], float))
    else:
        return None
    b = _fill_gaps(out)
    return None if b is None else _smooth(b, smoothing)


def centre_track(spine: Optional[dict], box: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """[n,2] the body's middle: the widest spot of its line, else the middle of its box."""
    if spine is not None:
        u = np.linspace(0, 1, SPINE_N)
        return np.array([[np.interp(m, u, p[:, 0]), np.interp(m, u, p[:, 1])] for p, m in zip(spine["pts"], spine["mid"])])
    return None if box is None else np.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1)


def joint_track(bodies: List[Optional[np.ndarray]], smoothing: int) -> Optional[np.ndarray]:
    """bodies: per frame [18,3] (x px, y px, ok) or None -> [n,18,2], gaps filled in time, NaN = never seen."""
    out = np.full((len(bodies), 18, 2), np.nan)
    for j in range(18):
        tr = _fill_gaps([b[j, :2] if b is not None and len(b) > j and b[j, 2] > 0 else None for b in bodies])
        if tr is not None:
            out[:, j] = _smooth(tr, smoothing)
    return out if np.isfinite(out).any() else None


# ── one frame of the body ─────────────────────────────────────────────────────────────────────────────────────
def _pose_line(joints: np.ndarray, group: str) -> Optional[np.ndarray]:
    def get(j):
        if j == "hip":
            ks = (8, 11)
        elif j == "face":
            ks = (0,) if np.isfinite(joints[0, 0]) else (14, 15, 16, 17)
        else:
            ks = (j,)
        pts_ = [joints[k] for k in ks if np.isfinite(joints[k, 0])]
        return np.mean(pts_, 0) if pts_ else None
    pts = []
    for j in POSE_GROUPS[group][0]:
        p = get(j)
        if p is None:
            break
        pts.append(p)
    return np.asarray(pts, np.float64) if len(pts) >= 2 else None


def _cum(p: np.ndarray) -> np.ndarray:
    d = np.diff(p, axis=0)
    return np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])


def _at(line: np.ndarray, us: np.ndarray, u: float) -> np.ndarray:
    return np.array([np.interp(u, us, line[:, 0]), np.interp(u, us, line[:, 1])])


def _catmull(c: np.ndarray, sub: int) -> np.ndarray:
    if len(c) < 3:
        return np.concatenate([np.linspace(c[0], c[1], sub, endpoint=False), c[-1:]])
    e = np.concatenate([[2 * c[0] - c[1]], c, [2 * c[-1] - c[-2]]])
    t = (np.arange(sub) / sub)[:, None]
    out = []
    for i in range(len(c) - 1):
        a, b, d, g = e[i], e[i + 1], e[i + 2], e[i + 3]
        out.append(0.5 * (2 * b + (d - a) * t + (2 * a - 5 * b + 4 * d - g) * t * t + (3 * b - a - 3 * d + g) * t ** 3))
    return np.concatenate(out + [c[-1:]])


def part_source(part: dict, autos: dict, f: int, k: float) -> Optional[dict]:
    """The part's line on the plate: control points, dense line, place (0..1) of both, half width per control point.
    k = pixels per state unit. None = this part is not there (joint never seen, empty mask, ...)."""
    src = part.get("src") or {}
    typ = src.get("type")
    r = None
    if typ == "pose":
        j = autos.get("joints")
        ctrl = _pose_line(j[f], src.get("group")) if j is not None and src.get("group") in POSE_GROUPS else None
        if ctrl is None:
            return None
        dense = np.concatenate([np.linspace(ctrl[i], ctrl[i + 1], 4, endpoint=False) for i in range(len(ctrl) - 1)]
                               + [ctrl[-1:]])
        ci = np.arange(len(ctrl)) * 4
        tor = _pose_line(j[f], "torso")
        ref = float(np.hypot(*(tor[1] - tor[0]))) if tor is not None else float(_cum(ctrl)[-1])
        r = np.full(len(ctrl), max(2.0, POSE_GROUPS[src["group"]][1] * ref))
    elif typ == "spine":
        sp = autos.get("spine")
        if sp is None:
            return None
        a, b = (float(sp["mid"][f]) if x == "mid" else float(x) for x in (src.get("a", 0.0), src.get("b", 1.0)))
        us0, ts = np.linspace(0, 1, SPINE_N), np.linspace(a, b, 25)
        dense = np.stack([np.interp(ts, us0, sp["pts"][f][:, c]) for c in (0, 1)], 1)
        whole = isinstance(src.get("a", 0.0), (int, float)) and isinstance(src.get("b", 1.0), (int, float))
        ci = np.arange(0, 25, 4) if whole else np.arange(0, 25, 8)      # 7 points on a body, 4 on a wing
        ctrl = dense[ci]
        r = np.interp(ts[ci], us0, sp["r"][f])
    elif typ == "drawn":
        c = ev(src.get("pts"), f)
        if not c:
            return None
        ctrl = np.asarray(c, np.float64).reshape(-1, 2) * k
        if src.get("rel") and autos.get("centre") is not None:
            ctrl = ctrl + np.asarray(autos["centre"][f], np.float64)
        dense = ctrl if len(ctrl) == 1 else _catmull(ctrl, 6)
        ci = np.arange(len(ctrl)) * (6 if len(ctrl) > 1 else 1)
    else:
        return None
    if len(dense) == 1:
        us = np.zeros(1)
    else:
        s = _cum(dense)
        if s[-1] < 1e-3:
            return None
        us = s / s[-1]
    if part.get("r"):
        r = np.asarray(part["r"], np.float64).reshape(-1) * k
        if len(r) != len(ctrl):
            r = np.interp(np.linspace(0, 1, len(ctrl)), np.linspace(0, 1, len(r)), r)
    elif r is None:
        r = np.full(len(ctrl), 0.04 * autos["w"])
    return {"ctrl": ctrl, "dense": dense, "us": us, "cu": us[ci], "r": np.maximum(r, 1.0), "pose": typ == "pose"}


def _between(cu: np.ndarray, vals: np.ndarray, us: np.ndarray, soft: bool) -> np.ndarray:
    """Values at control places cu, read at us (soft = eased between neighbours, else straight)."""
    if len(cu) == 1:
        return np.repeat(vals[:1], len(us), 0)
    i = np.clip(np.searchsorted(cu, us, side="right") - 1, 0, len(cu) - 2)
    t = np.clip((us - cu[i]) / np.maximum(cu[i + 1] - cu[i], 1e-9), 0, 1)
    if soft:
        t = t * t * (3 - 2 * t)
    if vals.ndim == 2:
        t = t[:, None]
    return vals[i] + (vals[i + 1] - vals[i]) * t


def _rot(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _per_ctrl(v, n: int, width: int, fill: float) -> np.ndarray:
    """A per-control-point list, padded / cut to n points (a point may have been added after a key was set)."""
    out = np.full((n, width) if width else (n,), fill, np.float64)
    if v is not None and len(v):
        a = np.asarray(v, np.float64)
        a = a.reshape(-1, width) if width else a.reshape(-1)
        out[: min(n, len(a))] = a[:n]
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9)[:, None]


def _tangents(p: np.ndarray) -> np.ndarray:
    """Unit direction at every point of a line: central differences, one-sided at the ends."""
    d = np.empty_like(p)
    d[1:-1] = p[2:] - p[:-2]
    d[0], d[-1] = p[1] - p[0], p[-1] - p[-2]
    return _unit(d)


def _num(track, f, default: float, lo: float = 0.05, hi: float = 20.0) -> float:
    return float(np.clip(float(ev(track, f, default)), lo, hi))


def build_body(state: dict, autos: dict, f: int) -> dict:
    """All line pieces of frame f: plate ends a,b, half width r, result ends qa,qb, half width qr, forward map F and
    backward map B ([m,2,3]). Plus per part 'lines' for drawing and where the pin is."""
    W, H = autos["w"], autos["h"]
    k = W / float(state["w"])
    parts = [p for p in state.get("parts") or [] if p.get("on", True)]
    src = {p["id"]: s for p in parts for s in [part_source(p, autos, f, k)] if s is not None}
    by = {p["id"]: p for p in parts if p["id"] in src}
    made: Dict[str, dict] = {}

    def make(i: str, trail: Tuple[str, ...]):
        if i in made:
            return
        p, s = by[i], src[i]
        up = p.get("parent")
        par = None
        if up in by and up not in trail + (i,):         # a ring of parents: the part becomes a loose one
            make(up, trail + (i,))
            par = made[up]
        L, Wd = _num(p.get("length"), f, 1.0), _num(p.get("width"), f, 1.0)
        turn = float(ev(p.get("turn"), f, 0.0)) + (par["turn"] if par else 0.0)
        dense, us, cu, nc = s["dense"], s["us"], s["cu"], len(s["ctrl"])
        wmul = np.clip(_per_ctrl(ev(p.get("widths"), f), nc, 0, 1.0), 0.05, 20) * Wd
        shift = _per_ctrl(ev(p.get("shift"), f), nc, 2, 0.0) * k
        R = _rot(turn)
        if par:
            pi = int(math.floor(float(p.get("pu") or 0.0) * (len(par["F"]) - 1) + 0.5))
            base = par["F"][min(max(pi, 0), len(par["F"]) - 1)] @ np.array([*dense[0], 1.0])
            root = par["root"]
        else:
            base, root = dense[0], i
        if len(dense) == 1:                             # a dot: length = up/down, width = left/right
            F = np.zeros((1, 2, 3))
            F[0, :, :2] = R @ np.diag([wmul[0], L])
            q = (base + R @ shift[0])[None]
            F[0, :, 2] = q[0] - F[0, :, :2] @ dense[0]
            a, b, qa, qb = dense, dense, q, q
            r, qr = s["r"][:1], s["r"][:1] * math.sqrt(wmul[0] * L)
        else:
            ct = _tangents(dense)[np.searchsorted(us, cu)]
            vec = shift[:, :1] * ct + shift[:, 1:] * np.stack([-ct[:, 1], ct[:, 0]], 1)
            q = base + ((dense - dense[0]) * L + _between(cu, vec, us, not s["pose"])) @ R.T
            um = (us[1:] + us[:-1]) / 2
            r, wm = _between(cu, s["r"], um, True), _between(cu, wmul, um, True)
            a, b, qa, qb = dense[:-1], dense[1:], q[:-1], q[1:]
            d, dq = b - a, qb - qa
            ld, lq = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9), np.maximum(np.hypot(dq[:, 0], dq[:, 1]), 1e-6)
            t, tq = d / ld[:, None], dq / lq[:, None]
            nn, nq = np.stack([-t[:, 1], t[:, 0]], 1), np.stack([-tq[:, 1], tq[:, 0]], 1)
            M = (tq * (lq / ld)[:, None])[:, :, None] * t[:, None, :] + (nq * wm[:, None])[:, :, None] * nn[:, None, :]
            F = np.zeros((len(a), 2, 3))
            F[:, :, :2] = M
            F[:, :, 2] = (qa + qb) / 2 - np.einsum("mij,mj->mi", M, (a + b) / 2)
            qr = r * wm
        made[i] = {"turn": turn, "root": root, "F": F, "a": a, "b": b, "r": r, "qa": qa, "qb": qb, "qr": qr, "q": q}

    for i in by:
        make(i, ())

    size = _num(state.get("size"), f, 1.0)
    G = np.diag([size, size * _num(state.get("height"), f, 1.0)])
    move = np.asarray(ev(state.get("move"), f, [0.0, 0.0]), np.float64) * k
    pin = state.get("pin") or {"type": "feet"}
    feet = autos.get("feet")
    pin_xy = None
    if not made:                                        # no line at all: the whole frame is one body
        box = autos.get("box")
        if feet is not None:
            at = np.asarray(feet[f], np.float64)
        elif box is not None:
            at = np.array([(box[f][0] + box[f][2]) / 2, box[f][3]])
        else:
            at = np.array([W / 2, H / 2])
        F = np.zeros((1, 2, 3))
        F[0, :, :2], F[0, :, 2] = G, at + move - G @ at
        rr, q = np.array([max(W, H) / 4.0]), (at + move)[None]
        made["*"] = {"F": F, "a": at[None], "b": at[None], "r": rr, "qa": q, "qb": q, "qr": rr * size, "q": q}
        pin_xy = at
    for root in dict.fromkeys(m["root"] for m in made.values() if "root" in m):
        mem = [m for m in made.values() if m["root"] == root]
        tgt = pin.get("part")
        if pin.get("type") == "part" and tgt in made and made[tgt]["root"] == root:
            u = _num(pin.get("u"), f, 0.5, 0.0, 1.0)
            at, now = _at(src[tgt]["dense"], src[tgt]["us"], u), _at(made[tgt]["q"], src[tgt]["us"], u)
            pin_xy = at
        elif feet is not None and pin.get("type") == "feet":
            at = np.asarray(feet[f], np.float64)
            now = blend(at[None], *(np.concatenate([m[x] for m in mem]) for x in ("a", "b", "r", "F")))[0]
            pin_xy = at
        else:
            at, now = src[root]["dense"][0], made[root]["q"][0]
            pin_xy = at if pin_xy is None else pin_xy
        for m in mem:                                   # now -> at, then the whole-body size about the pin
            T = (m["F"][:, :, 2] - now) @ G.T + at + move
            m["F"] = np.concatenate([G @ m["F"][:, :, :2], T[:, :, None]], 2)
            for x in ("qa", "qb", "q"):
                m[x] = (m[x] - now) @ G.T + at + move
            m["qr"] = m["qr"] * size
    out = {x: np.concatenate([m[x] for m in made.values()]) for x in ("a", "b", "r", "qa", "qb", "qr", "F")}
    M = out["F"][:, :, :2]
    inv = np.linalg.inv(M)
    out["B"] = np.concatenate([inv, -np.einsum("mij,mj->mi", inv, out["F"][:, :, 2])[:, :, None]], 2)
    out["lines"] = {i: {"src": src[i]["dense"], "dst": made[i]["q"], "ctrl": src[i]["ctrl"], "us": src[i]["us"],
                        "cu": src[i]["cu"], "r": src[i]["r"]} for i in src}
    out["pin"], out["move"] = pin_xy, move
    out["missing"] = [p.get("name") or p["id"] for p in parts if p["id"] not in src]
    return out


def blend(v: np.ndarray, a: np.ndarray, b: np.ndarray, r: np.ndarray, A: np.ndarray, want_r: bool = False):
    """Points v [m,2] through the weighted mix of the affine maps A of the pieces (a,b,half width r)."""
    v = np.asarray(v, np.float64)
    out = np.empty((len(v), 2))
    rr = np.empty(len(v)) if want_r else None
    d = b - a
    dd = np.maximum((d * d).sum(1), 1e-12)
    A6 = A.reshape(len(A), 6)
    for s in range(0, len(v), 8192):
        x = v[s:s + 8192]
        ox, oy = x[:, 0, None] - a[None, :, 0], x[:, 1, None] - a[None, :, 1]
        t = np.clip((ox * d[None, :, 0] + oy * d[None, :, 1]) / dd[None], 0, 1)
        ex, ey = ox - t * d[None, :, 0], oy - t * d[None, :, 1]
        w = 1.0 / ((ex * ex + ey * ey) / (r * r)[None] + W_EPS) ** 2
        w /= w.sum(1, keepdims=True)
        C = w @ A6
        out[s:s + 8192, 0] = C[:, 0] * x[:, 0] + C[:, 1] * x[:, 1] + C[:, 2]
        out[s:s + 8192, 1] = C[:, 3] * x[:, 0] + C[:, 4] * x[:, 1] + C[:, 5]
        if want_r:
            rr[s:s + 8192] = w @ r
    return (out, rr) if want_r else out


# ── cage (thin-plate spline in box units) ─────────────────────────────────────────────────────────────────────
def _tps_u(d2: np.ndarray) -> np.ndarray:
    return np.where(d2 > 1e-18, 0.5 * d2 * np.log(np.maximum(d2, 1e-18)), 0.0)


def tps_fit(p: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth map with p_i -> q_i (needs 3 points that are not on one line)."""
    n = len(p)
    K = _tps_u(((p[:, None] - p[None]) ** 2).sum(2)) + 1e-9 * np.eye(n)
    P = np.concatenate([np.ones((n, 1)), p], 1)
    A = np.block([[K, P], [P.T, np.zeros((3, 3))]])
    return p, np.linalg.solve(A, np.concatenate([q, np.zeros((3, 2))]))


def tps_eval(fit, v: np.ndarray) -> np.ndarray:
    p, c = fit
    n = len(p)
    out = np.empty((len(v), 2))
    for s in range(0, len(v), 8192):
        x = v[s:s + 8192]
        out[s:s + 8192] = _tps_u(((x[:, None] - p[None]) ** 2).sum(2)) @ c[:n] + c[n] + x @ c[n + 1:]
    return out


def cage_fit(state: dict, f: int, forward: bool = False):
    c = state.get("cage") or {}
    if not c.get("on", True) or not c.get("pts"):
        return None
    p = np.asarray(c["pts"], np.float64).reshape(-1, 2)
    d = _per_ctrl(ev(c.get("d"), f), len(p), 2, 0.0)
    if len(p) < 3 or np.abs(d).max() < 1e-9:
        return None
    q = p + d
    if np.linalg.matrix_rank(p - p.mean(0), tol=1e-4) < 2:
        raise ValueError(f"{NODE}: the cage needs at least 3 points that are not on one line.")
    gap = ((q[:, None] - q[None]) ** 2).sum(2) + np.eye(len(q))
    if gap.min() < 1e-8 or np.linalg.matrix_rank(q - q.mean(0), tol=1e-4) < 2:
        i = np.arange(len(q))                           # handles on one spot: nudge, never a singular system
        q = q + np.stack([np.cos(2.4 * i), np.sin(2.4 * i)], 1) * 1e-3
    return tps_fit(p, q) if forward else tps_fit(q, p)


def _in_box(fit, v: np.ndarray, box) -> np.ndarray:
    o = np.asarray(box[:2], float)
    s = np.maximum(np.asarray(box[2:], float) - o, 1e-6)
    return tps_eval(fit, (v - o) / s) * s + o


# ── maps ──────────────────────────────────────────────────────────────────────────────────────────────────────
def smoothstep(lo: float, hi: float, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def grid_shape(W: float, H: float) -> Tuple[int, int]:
    return GRID_COLS, max(2, int(math.floor(GRID_COLS * H / W + 0.5)))


def node_map(state: dict, autos: dict, f: int, body: Optional[dict] = None) -> np.ndarray:
    """[(rows+1),(cols+1),3] for frame f: plate x, plate y, miss (distance after going forward again / half width)."""
    body = body or build_body(state, autos, f)
    cols, rows = grid_shape(autos["w"], autos["h"])
    gx, gy = np.meshgrid(np.linspace(0, autos["w"], cols + 1), np.linspace(0, autos["h"], rows + 1))
    y = np.stack([gx.ravel(), gy.ravel()], 1)
    x, r = blend(y, body["qa"], body["qb"], body["qr"], body["B"], want_r=True)
    back = blend(x, body["a"], body["b"], body["r"], body["F"])
    miss = np.hypot(back[:, 0] - y[:, 0], back[:, 1] - y[:, 1]) / np.maximum(r, 1e-6)
    fit = cage_fit(state, f)
    if fit is not None and autos.get("box") is not None:
        x = _in_box(fit, x, autos["box"][f])
    return np.concatenate([x, miss[:, None]], 1).reshape(rows + 1, cols + 1, 3).astype(np.float32)


def forward_points(state: dict, autos: dict, f: int, v: np.ndarray, body: Optional[dict] = None) -> np.ndarray:
    """Plate points -> result points (pose joints, cage handles)."""
    body = body or build_body(state, autos, f)
    fit = cage_fit(state, f, forward=True)
    if fit is not None and autos.get("box") is not None:
        v = _in_box(fit, v, autos["box"][f])
    return blend(v, body["a"], body["b"], body["r"], body["F"])


def dense_map(nodes: np.ndarray, w: int, h: int, W: float, H: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Node map (in W x H units) -> per-pixel x, y (in w x h pixel indices, for cv2.remap) and miss."""
    rows, cols = nodes.shape[0] - 1, nodes.shape[1] - 1
    mx, my = np.meshgrid((np.arange(w, dtype=np.float32) + 0.5) * (cols / w),
                         (np.arange(h, dtype=np.float32) + 0.5) * (rows / h))
    # displacement, not position: cv2.remap's 1/32 px weights would otherwise show up as a step pattern at 4K
    gx, gy = np.meshgrid(np.linspace(0, W, cols + 1, dtype=np.float32), np.linspace(0, H, rows + 1, dtype=np.float32))
    off = np.dstack([nodes[..., 0] - gx, nodes[..., 1] - gy, nodes[..., 2]])
    g = cv2.remap(off, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ix, iy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return ix + g[..., 0] * (w / W), iy + g[..., 1] * (h / H), g[..., 2]


def rigid_between(b0: dict, b1: dict, which: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pieces of frame 0 with rigid maps to the same pieces on frame 1 (paint that follows the body)."""
    ka, kb, kr = ("a", "b", "r") if which == "cutout" else ("qa", "qb", "qr")
    a, b, a1, e1 = b0[ka], b0[kb], b1[ka], b1[kb]
    d, d1 = b - a, e1 - a1
    ang = np.arctan2(d1[:, 1], d1[:, 0]) - np.arctan2(d[:, 1], d[:, 0])
    c, s = np.cos(ang), np.sin(ang)
    A = np.zeros((len(a), 2, 3))
    A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1] = c, -s, s, c
    A[:, :, 2] = (a1 + e1) / 2 - np.einsum("mij,mj->mi", A[:, :, :2], (a + b) / 2)
    return a, b, b0[kr], A


def stroke_points(state: dict, st: dict, f: int, which: str, W: float, bodies: Callable[[int], dict]) -> np.ndarray:
    """The stroke's points on frame f in W-wide pixels (moved along with the body when f is a later frame)."""
    pts = np.asarray(st["pts"], np.float64).reshape(-1, 2) * (W / float(state["w"]))
    f0 = int(st.get("f", 0))
    if f != f0:
        b0, b1 = bodies(f0), bodies(f)
        if len(b0["a"]) == len(b1["a"]):
            pts = blend(pts, *rigid_between(b0, b1, which))
    return pts


def paint_layer(state: dict, autos: dict, f: int, which: str, w: int, h: int,
                bodies: Callable[[int], dict]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(value, touched) float [h,w] of every stroke that is active on frame f, later strokes over earlier ones."""
    val = touched = None
    for st in state.get("paint") or []:
        f0 = int(st.get("f", 0))
        f1 = int(st.get("to", f0))
        f1 = f if f1 < 0 else max(f0, f1)               # -1 = to the end, also when the clip gets longer
        if st.get("on", "result") != which or not (f0 <= f <= f1) or not st.get("pts"):
            continue
        pts = stroke_points(state, st, f, which, autos["w"], bodies) * (w / autos["w"])
        rad = max(0.5, float(st.get("r", 10)) * w / float(state["w"]))
        if val is None:
            val, touched = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        one = np.zeros((h, w), np.uint8)
        ip = np.round((pts - 0.5) * 16).astype(np.int32)
        for p in ip:
            cv2.circle(one, (int(p[0]), int(p[1])), int(round(rad * 16)), 255, -1, cv2.LINE_AA, 4)
        for p0, p1 in zip(ip, ip[1:]):
            d = (p1 - p0).astype(np.float64)
            ln = float(np.hypot(d[0], d[1]))
            if ln > 1e-6:
                nrm = np.array([-d[1], d[0]]) / ln * rad * 16
                quad = np.round(np.stack([p0 + nrm, p1 + nrm, p1 - nrm, p0 - nrm])).astype(np.int32)
                cv2.fillConvexPoly(one, quad, 255, cv2.LINE_AA, 4)
        o = one.astype(np.float32) / 255.0
        val = val * (1 - o) + (o if st.get("add", True) else 0.0)
        touched = np.maximum(touched, o)
    return None if val is None else (val, touched)


def apply_paint(m: np.ndarray, layer) -> np.ndarray:
    return m if layer is None else np.clip(m * (1 - layer[1]) + layer[0], 0, 1)


def grow_px(w: int) -> int:
    return max(2, int(round(0.005 * w)))


def dilate(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m
    return cv2.dilate(m.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def warp_rgb(img: np.ndarray, mx: np.ndarray, my: np.ndarray, use: np.ndarray) -> Tuple[np.ndarray, tuple]:
    """(colour, roi x0,y0,x1,y1): cubic read for the pixels `use`, held inside the local light range (no halo at hard
    HDR edges). A clear shrink softens the plate first, so fine lines do not flicker."""
    ys, xs = np.nonzero(use)
    h, w = img.shape[:2]
    if not len(ys):
        return np.zeros((0, 0, img.shape[2]), np.float32), (0, 0, 0, 0)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    ax, ay, u = mx[y0:y1, x0:x1], my[y0:y1, x0:x1], use[y0:y1, x0:x1]
    sx0, sy0 = int(np.clip(ax[u].min() - 6, 0, w - 1)), int(np.clip(ay[u].min() - 6, 0, h - 1))
    sx1, sy1 = int(np.clip(ax[u].max() + 7, sx0 + 1, w)), int(np.clip(ay[u].max() + 7, sy0 + 1, h))
    s = img[sy0:sy1, sx0:sx1].astype(np.float32)
    if min(ax.shape) > 2:
        det = np.abs(np.gradient(ax, axis=1) * np.gradient(ay, axis=0) - np.gradient(ax, axis=0) * np.gradient(ay, axis=1))
        shrink = math.sqrt(float(np.median(det[u])))
        if shrink > 1.3:
            s = cv2.GaussianBlur(s, (0, 0), 0.5 * math.sqrt(shrink * shrink - 1))
    ax, ay = np.clip(ax - sx0, -2, sx1 - sx0 + 1), np.clip(ay - sy0, -2, sy1 - sy0 + 1)
    k3, rep = np.ones((3, 3), np.uint8), cv2.BORDER_REPLICATE
    lo = cv2.remap(cv2.erode(s, k3), ax, ay, cv2.INTER_LINEAR, borderMode=rep)
    hi = cv2.remap(cv2.dilate(s, k3), ax, ay, cv2.INTER_LINEAR, borderMode=rep)
    return np.clip(cv2.remap(s, ax, ay, cv2.INTER_CUBIC, borderMode=rep), lo, hi), (x0, y0, x1, y1)


# ── background from other frames ──────────────────────────────────────────────────────────────────────────────
def _small_gray(img: np.ndarray, w: int) -> np.ndarray:
    h = max(2, int(round(img.shape[0] * w / img.shape[1])))
    s = cv2.resize(np.asarray(img[..., :3], np.float32), (w, h), interpolation=cv2.INTER_AREA).mean(2)
    return (np.clip(s, 0, 1) * 255).astype(np.uint8)


def camera_moves(images: np.ndarray, masks: np.ndarray) -> Tuple[np.ndarray, dict]:
    """[n,3,3]: background of frame t -> frame 0, in units of the frame width; from tracked background points
    (homography). A camera that stands still gives exactly the identity."""
    n = len(images)
    C = np.tile(np.eye(3), (n, 1, 1))
    w = min(640, images.shape[2])
    S = np.diag([1.0 / w, 1.0 / w, 1.0])
    lost = moved = 0
    prev = None
    for t in range(n):
        _ic_check()  # L9.525: Stop button
        g = _small_gray(images[t], w)
        m = cv2.resize(masks[t].astype(np.float32), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
        bg = (dilate(m, 4) < 0.05).astype(np.uint8) * 255
        if prev is not None:
            pg, pbg = prev
            p = cv2.goodFeaturesToTrack(pg, 400, 0.01, 7, mask=pbg)
            Hm, ok = np.eye(3), False
            if p is not None and len(p) >= 12:
                q, st, _ = cv2.calcOpticalFlowPyrLK(pg, g, p, None, winSize=(21, 21), maxLevel=3)
                b, sb, _ = cv2.calcOpticalFlowPyrLK(g, pg, q, None, winSize=(21, 21), maxLevel=3)
                miss = np.linalg.norm((b - p).reshape(-1, 2), axis=1)
                good = (st.ravel() > 0) & (sb.ravel() > 0) & (miss < 0.7)
                P, Q = p.reshape(-1, 2)[good], q.reshape(-1, 2)[good]
                if len(P) >= 12:
                    ok = True
                    if float(np.median(np.linalg.norm(Q - P, axis=1))) > 0.12:
                        est, inl = cv2.findHomography(P, Q, cv2.RANSAC, 1.0)
                        ok = est is not None and int(inl.sum()) >= 12
                        if ok:
                            Hm = est
                            moved += 1
            lost += int(not ok)
            C[t] = C[t - 1] @ np.linalg.inv(S @ Hm @ np.linalg.inv(S))
        prev = (g, bg)
    return C, {"camera_moves": moved, "camera_not_found": lost}


def push_pull(img: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Soft colours from the known pixels into the unknown ones (a stand-in, never real detail)."""
    c, k = (img * known[..., None]).astype(np.float32), known.astype(np.float32)
    levels = []
    while min(k.shape) > 2:
        levels.append((c, k))
        c, k = cv2.pyrDown(c), cv2.pyrDown(k)
    tot = float(k.sum())
    out = np.tile((c.sum((0, 1)) / tot if tot > 1e-6 else np.zeros(3)).astype(np.float32), k.shape + (1,))
    for c, k in reversed(levels):
        up = cv2.resize(out, (k.shape[1], k.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.minimum(k * 4, 1)[..., None]
        out = c / np.maximum(k, 1e-4)[..., None] * a + up * (1 - a)
    return out


_OFFS = (1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200, 266, 355, 473)


def reveal(images: np.ndarray, masks: np.ndarray, t: int, need: np.ndarray, cam: np.ndarray,
           grow: int) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """(colour, filmed, roi) for the pixels `need` (bool) of frame t: the same place in the nearest frames where the
    body is not in the way, moved by the background motion; the rest gets soft colours and filmed = 0."""
    n, h, w = len(images), images.shape[1], images.shape[2]
    ys, xs = np.nonzero(need)
    if not len(ys):
        return np.zeros((0, 0, 3), np.float32), np.zeros((0, 0), np.float32), (0, 0, 0, 0)
    pad = 3 * grow + 8
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(w, int(xs.max()) + 1 + pad), min(h, int(ys.max()) + 1 + pad)
    rw, rh = x1 - x0, y1 - y0
    here = np.array(images[t][y0:y1, x0:x1, :3], np.float32)
    bg_here = dilate(masks[t], grow)[y0:y1, x0:x1] < 0.05
    todo = need[y0:y1, x0:x1] & ~bg_here
    filmed = (~todo).astype(np.float32)
    out = here.copy()
    px = np.array([[w, 0, -0.5], [0, w, -0.5], [0, 0, 1.0]])          # width units -> pixel index
    crop = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    total = max(1, int(todo.sum()))
    for off in _OFFS:
        _ic_check()  # L9.525: Stop button
        if off >= n or todo.sum() <= 0.0005 * total:
            break
        for s in (t - off, t + off):
            if not 0 <= s < n or not todo.any():
                continue
            away = (dilate(masks[s], grow) < 0.05).astype(np.float32)
            if np.allclose(cam[s], cam[t], atol=1e-9):
                got, ok = np.array(images[s][y0:y1, x0:x1, :3], np.float32), away[y0:y1, x0:x1]
            else:
                m = crop @ px @ np.linalg.inv(cam[t]) @ cam[s] @ np.linalg.inv(px)
                got = cv2.warpPerspective(np.asarray(images[s][..., :3], np.float32), m, (rw, rh),
                                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                ok = cv2.warpPerspective(away, m, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0)
            take = todo & (ok > 0.99)
            if not take.any():
                continue
            both = bg_here & (ok > 0.99)
            if both.sum() > 200:                        # the light changed between the frames: match the mean
                got = got * np.clip(here[both].mean(0) / np.maximum(got[both].mean(0), 1e-4), 0.7, 1.4)
            out[take] = got[take]
            filmed[take] = 1.0
            todo &= ~take
    if todo.any():
        out[todo] = push_pull(out, (~todo).astype(np.float32))[todo]
    return out, filmed, (x0, y0, x1, y1)


# ── point tracking for drawn lines ────────────────────────────────────────────────────────────────────────────
def track_points(gray: Callable[[int], np.ndarray], pts: np.ndarray, start: int, stop: int,
                 radius: float) -> Tuple[Dict[int, np.ndarray], Optional[int]]:
    """Follow a drawn line from frame start to stop (either direction): each point moves with the median of small
    feature points around it (LK, forward-backward checked). ({frame: pts}, the frame where it got lost or None)."""
    cur = np.asarray(pts, np.float64).copy()
    out = {start: cur.copy()}
    step = 1 if stop >= start else -1
    prev = gray(start)
    rr = max(4.0, radius)
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = np.concatenate([[[0.0, 0.0]], np.stack([np.cos(a), np.sin(a)], 1) * rr * 0.4,
                           np.stack([np.cos(a + .4), np.sin(a + .4)], 1) * rr * 0.8])
    win = (int(np.clip(rr, 11, 41)) | 1,) * 2
    for f in range(start + step, stop + step, step):
        _ic_check()  # L9.525: Stop button
        g = gray(f)
        seeds = (cur[:, None] + ring[None]).reshape(-1, 1, 2).astype(np.float32)
        q, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, seeds, None, winSize=win, maxLevel=4)
        b, sb, _ = cv2.calcOpticalFlowPyrLK(g, prev, q, None, winSize=win, maxLevel=4)
        miss = np.linalg.norm((b - seeds).reshape(-1, 2), axis=1)
        ok = ((st.ravel() > 0) & (sb.ravel() > 0) & (miss < 1.5)).reshape(len(cur), len(ring))
        d = (q - seeds).reshape(len(cur), len(ring), 2)
        mv = [np.median(d[i][ok[i]], axis=0) if ok[i].sum() >= 4 else None for i in range(len(cur))]
        found = [m for m in mv if m is not None]
        if len(found) < max(1, (len(cur) + 1) // 2):
            return out, f
        mean = np.median(np.stack(found), axis=0)
        cur = cur + np.stack([m if m is not None else mean for m in mv])
        out[f] = cur.copy()
        prev = g
    return out, None
