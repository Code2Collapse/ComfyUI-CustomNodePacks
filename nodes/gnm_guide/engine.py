"""Clip -> GNMFit (slow, cached), GNMFit + controls -> mesh and lip numbers (fast, never refits)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import re
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from . import fitter as FT, lip_picture as LQ, lips as LP
from .head import HeadModel
from .track import Pool, Track, follow, runs, scene_cuts

LOG = logging.getLogger("C2C.GNM")
VERSION = 2
LOST_PLATE, LOST_HOLD, LOST_INTERP = "show the plate", "hold the last good frame", "interpolate"
TEETH_FIT, TEETH_CLOSED, TEETH_DARK = "as the head model opens them", "closed teeth", "none (dark mouth)"
THUMB = 24


@dataclass
class GNMFit:
    """What was measured and fitted, in pixels of the input clip. No look, part, smoothing or lip control is in here."""
    size: tuple                 # (W, H)
    landmark_vertices: np.ndarray
    points: np.ndarray          # (T, L, 2)
    weight: np.ndarray          # (T, L) relative precision, 0 = not measured
    boxes: np.ndarray           # (T, 4)
    confidence: np.ndarray      # (T,)
    seen: np.ndarray            # (T,) bool
    identity: np.ndarray        # (I,)
    focal: float
    expression: np.ndarray      # (T, E)
    rot: np.ndarray             # (T, J, 3, 3)
    trans: np.ndarray           # (T, 3)
    lip_up: np.ndarray          # (T, pairs) px from the upper lip points to the lip border on the picture, nan = no answer
    lip_down: np.ndarray        # (T, pairs) the same for the lower lip
    inside: np.ndarray          # (T,) lip_picture's evidence for an open mouth, nan = no answer
    thumbs: np.ndarray          # (T, THUMB, THUMB) uint8, to recognise the clip again
    info: Dict = field(default_factory=dict)

    @property
    def frames(self) -> int:
        return len(self.seen)

    @property
    def face_px(self) -> np.ndarray:
        """(T,) face size = square root of the box area; a lost frame takes the clip's median."""
        s = np.sqrt(np.clip((self.boxes[:, 2] - self.boxes[:, 0]) * (self.boxes[:, 3] - self.boxes[:, 1]), 1, None))
        return np.where(np.isfinite(s), s, np.nanmedian(s)).astype(np.float32)

    @property
    def cut_off(self) -> float:
        """Share of the face box outside the picture (clip median), 0 = the whole face is in the picture."""
        b = self.boxes[np.isfinite(self.boxes).all(1)]
        if not len(b):
            return 0.0
        W, H = self.size
        size = np.clip(b[:, 2:] - b[:, :2], 1e-6, None)
        inside = np.clip(np.minimum(b[:, 2:], (W, H)) - np.maximum(b[:, :2], 0), 0, None)
        return float(np.median(1 - (inside / size).prod(1)))


_ARRAYS = ("landmark_vertices", "points", "weight", "boxes", "confidence", "seen", "identity", "expression", "rot", "trans",
           "lip_up", "lip_down", "inside", "thumbs")

# ── models kept between runs ────────────────────────────────────────────────────────────────────────────────────────
_HEAD: Dict[str, HeadModel] = {}
_POOL: Dict[str, Pool] = {}
LOCK = threading.RLock()
KEEP = threading.local()                    # .on: this node itself is asking for GPU room, its CPU models stay


def release() -> None:
    if getattr(KEEP, "on", False):
        return
    with LOCK:
        _HEAD.clear()
        for p in _POOL.values():
            p.close()
        _POOL.clear()


def head_model(path: str) -> HeadModel:
    with LOCK:
        if path not in _HEAD:
            _HEAD.clear()
            _HEAD[path] = HeadModel(path)
        return _HEAD[path]


def landmark_pool(folder: str) -> Pool:
    with LOCK:
        if folder not in _POOL:
            for p in _POOL.values():
                p.close()
            _POOL.clear()
            _POOL[folder] = Pool(folder)
        return _POOL[folder]


# ── cache of fits: RAM, then user/c2c_cache/gnm_guide (same approach as nodes/facepoints_landmarks.py) ──────────────
_FITS: "OrderedDict[str, GNMFit]" = OrderedDict()
_FITS_MAX = 8
_DISK_MB = 256


def cache_dir() -> str:
    d = os.environ.get("C2C_GNM_CACHE_DIR", "").strip()
    if not d:
        try:
            import folder_paths
            d = os.path.join(folder_paths.get_user_directory(), "c2c_cache", "gnm_guide")
        except Exception:  # noqa: BLE001 - outside ComfyUI
            d = os.path.join(tempfile.gettempdir(), "c2c_gnm_cache")
    os.makedirs(d, exist_ok=True)
    return d


def content_key(image: torch.Tensor, mask: Optional[torch.Tensor], params: dict) -> str:
    """Every pixel the face finder reads (8 bit), the mask and the fit settings."""
    h = hashlib.sha256(json.dumps({"v": VERSION, **params}, sort_keys=True).encode())
    for name, t in (("image", image), ("mask", mask)):
        if t is None:
            continue
        h.update(f"{name}{tuple(t.shape)}".encode())
        for f in t:
            f = f[..., :3] if name == "image" else f
            h.update(memoryview(np.ascontiguousarray(to_u8(f))).cast("B"))
    return h.hexdigest()[:32]


def _small(image: torch.Tensor, n: int) -> np.ndarray:
    """(T, n, n, 3) uint8 samples of every frame."""
    H, W = image.shape[1:3]
    y, x = (((torch.arange(n) + 0.5) * s / n).long() for s in (H, W))
    return np.stack([to_u8(f[y][:, x, :3]) for f in image])


def thumbnails(image: torch.Tensor) -> np.ndarray:
    return _small(image, THUMB).mean(-1).round().astype(np.uint8)


def same_clip(fit: "GNMFit", image: torch.Tensor):
    """(likeness of the pictures -1..1 (median of the frames), identical): was `fit` made on this clip?"""
    a, b = fit.thumbs.astype(np.float32).reshape(fit.frames, -1), thumbnails(image).astype(np.float32).reshape(fit.frames, -1)
    if np.array_equal(a, b):
        return 1.0, True
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    c = (a * b).sum(1) / np.maximum(np.sqrt((a * a).sum(1) * (b * b).sum(1)), 1e-6)
    return float(np.median(c)), False


def to_u8(f: torch.Tensor) -> np.ndarray:
    return (f.detach().to("cpu", torch.float32).nan_to_num(0).clamp(0, 1) * 255).round().to(torch.uint8).numpy()


def cache_get(key: str) -> Optional[GNMFit]:
    with LOCK:
        if key in _FITS:
            _FITS.move_to_end(key)
            return _FITS[key]
    try:
        with np.load(os.path.join(cache_dir(), key + ".npz"), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            fit = GNMFit(size=tuple(meta["size"]), focal=float(meta["focal"]), info=meta["info"],
                         **{k: z[k] for k in _ARRAYS})
    except (OSError, KeyError, ValueError, EOFError):
        return None
    except Exception as exc:  # noqa: BLE001 - a damaged file (zip error) is a miss
        LOG.debug("Face Guide GNM: cached fit unreadable (%s)", exc)
        return None
    _remember(key, fit)
    return fit


def _remember(key, fit):
    with LOCK:
        _FITS[key] = fit
        _FITS.move_to_end(key)
        while len(_FITS) > _FITS_MAX:
            _FITS.popitem(last=False)


def cache_put(key: str, fit: GNMFit) -> None:
    _remember(key, fit)
    tmp = None
    try:
        d = cache_dir()
        tmp = os.path.join(d, f"{key}.{os.getpid()}.tmp")
        meta = json.dumps({"size": list(fit.size), "focal": fit.focal, "info": fit.info})
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, meta=np.array(meta), **{k: getattr(fit, k) for k in _ARRAYS})
        os.replace(tmp, os.path.join(d, key + ".npz"))
        files = sorted((os.path.join(d, n) for n in os.listdir(d) if n.endswith(".npz")), key=os.path.getmtime)
        total = sum(os.path.getsize(f) for f in files)
        for f in files[:-1]:
            if total <= _DISK_MB << 20:
                break
            total -= os.path.getsize(f)
            os.remove(f)
    except OSError as exc:
        LOG.debug("Face Guide GNM: fit not kept on disk (%s)", exc)
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# ── clip -> fit ─────────────────────────────────────────────────────────────────────────────────────────────────────
def fit_clip(image: torch.Tensor, head: HeadModel, pool, device, *, face_mask=None, face_index=0, views=5, fit_width=1920,
             check=lambda: None, tick=lambda f: None) -> GNMFit:
    """image (T, H, W, C) 0..1. One frame at a time is read at the working width; results are in input pixels."""
    import cv2

    T, H, W = image.shape[:3]
    s = min(1.0, fit_width / W) if fit_width and fit_width > 0 else 1.0
    w, h = max(8, int(round(W * s))), max(8, int(round(H * s)))
    recent: "OrderedDict[int, np.ndarray]" = OrderedDict()

    def frame_at(i):
        if i not in recent:
            f = to_u8(image[i, ..., :3])
            recent[i] = np.ascontiguousarray(f if (w, h) == (W, H) else cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA))
            while len(recent) > 12:
                recent.popitem(last=False)
        return recent[i]

    mask_at = None
    if face_mask is not None:
        def mask_at(i):
            m = face_mask[min(i, len(face_mask) - 1)].detach().cpu().float().numpy()
            return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    t0 = time.time()
    lmv = pool.landmark_vertices
    rigid = head.group("skin_exterior")[lmv] & (head.template.numpy()[lmv, 1] > 0.245)              # nose tip and above
    tr: Track = follow(pool, frame_at, T, face_index=face_index, views=views, mask_at=mask_at,
                       mask_every_frame=face_mask is not None and len(face_mask) > 1, rigid=rigid, cuts=scene_cuts(_small(image, 48)), check=check,
                       tick=lambda f: tick(0.65 * f))
    on, pic = np.flatnonzero(tr.seen), None
    if len(on):
        b = tr.boxes[on]
        pic = LQ.measure(lambda i: frame_at(int(on[i])), tr.points[on], np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])),
                         lmv, LP.lip_index(head, lmv), check)
    t1 = time.time()
    k = np.array([W / w, H / h], np.float32)
    info = {"faces": [[round(v, 1) for v in np.multiply(b, [*k, *k])] for b in tr.faces], "face_used": tr.chosen,
            "face_frame": tr.chosen_frame, "notes": tr.notes, "cuts": tr.cuts, "views": int(views), "work_size": [w, h],
            "landmark_seconds": round(t1 - t0, 2)}
    if pic is not None:
        info["picture_split"] = round(pic.split, 3)
    fit = fit_points(head, lmv, tr.points * k, tr.sigma * float(k.mean()), tr.boxes * np.tile(k, 2),
                      tr.confidence, tr.seen, (W, H), device, info=info, check=check, tick=lambda f: tick(0.7 + 0.3 * f))
    fit.thumbs = thumbnails(image)
    if pic is not None:
        fit.lip_up[on], fit.lip_down[on], fit.inside[on] = pic.upper * k.mean(), pic.lower * k.mean(), pic.inside
    return fit


def fit_points(head: HeadModel, lmv, points, sigma, boxes, confidence, seen, size, device, *, info=None,
               check=lambda: None, tick=lambda f: None) -> GNMFit:
    """The numerical part: landmarks -> identity, focal, pose and expression per frame."""
    W, H = size
    T = len(points)
    on = np.flatnonzero(seen)
    if not len(on):
        raise ValueError("Face Guide GNM: the face was not reliable on any frame.")
    t0 = time.time()
    inside = (points >= 0).all(-1) & (points < np.array([W, H])).all(-1) & np.isfinite(sigma)
    weight = np.zeros((T, points.shape[1]), np.float32)
    var = np.square(np.maximum(sigma[on], 1e-3))
    weight[on] = (np.median(var, 1, keepdims=True) / var) ** 0.25 * inside[on]           # MFM's precision power
    unit = np.hypot(boxes[on, 2] - boxes[on, 0], boxes[on, 3] - boxes[on, 1]) / FT.FACE_UNIT
    soft = head.group("upper_lip_region", "lower_lip_region", "chin_region", "teeth", "gums", "tongue", "upper_lip",
                      "lower_lip", "mouth_sock", "eye_interiors")
    centre = (W / 2, H / 2)
    sub = head.subset(lmv, device)
    ten = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=sub.device)            # noqa: E731
    pb = FT.Problem(sub, ten(points[on]), ten(weight[on]), ten(unit), centre)
    keys = torch.as_tensor(np.unique(np.linspace(0, len(on) - 1, min(FT.KEYFRAMES, len(on))).round().astype(int)),
                           device=sub.device)
    best = None
    for n, start in enumerate(FT.FOCAL_STARTS):
        f0 = start * max(W, H)
        pose = FT.pnp_start(sub, points[on], weight[on], f0, centre, unit, (~soft[lmv]).astype(np.float32))
        ident, focal, cost = FT.calibrate(pb, pose, f0, keys, check=check,
                                          tick=lambda f, n=n: tick(0.6 * (n + f) / len(FT.FOCAL_STARTS)))
        if best is None or cost < best[0]:
            best = (cost, ident, focal, pose)
    _, ident, focal, pose = best
    pose = FT.fit_frames(pb, sub.bind(ident), focal, pose, check=check, tick=lambda f: tick(0.6 + 0.4 * f))
    E, J = pose.expression.shape[1], head.num_joints
    ex, ro, tr = np.zeros((T, E), np.float32), np.tile(np.eye(3, dtype=np.float32), (T, J, 1, 1)), np.zeros((T, 3), np.float32)
    ex[on], ro[on], tr[on] = pose.expression.cpu().numpy(), pose.rot.cpu().numpy(), pose.trans.cpu().numpy()
    info = dict(info or {})
    info["fit_seconds"] = round(time.time() - t0, 2)
    return GNMFit((int(W), int(H)), np.asarray(lmv), points.astype(np.float32), weight, boxes.astype(np.float32),
                  confidence.astype(np.float32), np.asarray(seen, bool), ident.cpu().numpy(), float(focal), ex, ro, tr,
                  *(np.full((T, len(LP.PAIRS)), np.nan, np.float32) for _ in range(2)), np.full(T, np.nan, np.float32),
                  np.zeros((T, THUMB, THUMB), np.uint8), info)


# ── fit + controls -> mesh parameters ───────────────────────────────────────────────────────────────────────────────
@dataclass
class Motion:
    pose: FT.Pose                       # T frames (lost ones filled when `drawn`)
    drawn: np.ndarray                   # (T,) bool: the mesh is drawn on this frame
    estimated: np.ndarray               # (T,) bool: drawn although the face was lost
    plate_open: np.ndarray              # (T,) px measured on the clip (picture + points), nan where lost
    points_open: np.ndarray             # (T,) px, by the face points alone
    openness: np.ndarray                # (T,) 1 = drawn as measured, 0 = drawn closed (lip_seal), nan where lost
    mesh_open: np.ndarray               # (T,) px, after every control
    mesh_open_raw: np.ndarray           # (T,) px, before the opening correction
    lip_error: np.ndarray               # (T,) px, median distance of the lip points, nan where lost
    mesh_open_unscaled: np.ndarray      # (T,) px, before mouth_open_scale


def _smooth(x: torch.Tensor, seen: np.ndarray, sigma: float) -> torch.Tensor:
    """Gaussian over time inside each stretch of seen frames. x (T, ...)."""
    if sigma < 0.05:
        return x
    out = x.clone()
    for a, b in runs(seen):
        n = b - a
        t = torch.arange(n, device=x.device, dtype=torch.float32)
        k = torch.exp(-0.5 * ((t[:, None] - t[None]) / sigma) ** 2)
        k = k / k.sum(1, keepdim=True)
        out[a:b] = (k @ x[a:b].reshape(n, -1)).reshape(x[a:b].shape)
    return out


def _to_rotation(M: torch.Tensor) -> torch.Tensor:
    """Nearest rotation of a (blended) matrix."""
    U, _s, Vt = torch.linalg.svd(M)
    d = torch.sign(torch.linalg.det(U @ Vt))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    return U @ D @ Vt


def motion(fit: GNMFit, head: HeadModel, device, *, head_smoothing=0.0, expression_smoothing=0.0, lip_weight=8.0,
           opening_correction=True, open_scale=1.0, lip_seal=0.0, use_picture=True, lost=LOST_PLATE, check=lambda: None) -> Motion:
    T = fit.frames
    on = np.flatnonzero(fit.seen)
    W, H = fit.size
    centre = (W / 2, H / 2)
    sub = head.subset(fit.landmark_vertices, device)
    # a copy: on the CPU as_tensor would share the arrays of `fit`, which must never change
    ten = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=sub.device)               # noqa: E731
    bind = sub.bind(ten(fit.identity))
    full = FT.Pose(ten(fit.expression), ten(fit.rot), ten(fit.trans))
    if head_smoothing > 0:
        full.rot = _to_rotation(_smooth(full.rot, fit.seen, 3.0 * head_smoothing))
        full.trans = _smooth(full.trans, fit.seen, 3.0 * head_smoothing)
    ix = LP.lip_index(head, fit.landmark_vertices)
    target, weight = ten(fit.points[on]), ten(fit.weight[on])
    b = fit.boxes[on]
    unit = ten(np.hypot(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) / FT.FACE_UNIT)
    n = LP.across(target, ix)
    g_points = g_plate = LP.gaps(target, ix, n)
    inside = None
    if use_picture and np.isfinite(fit.inside[on]).any():
        inside, up, down = ten(fit.inside[on]), ten(fit.lip_up[on]).nan_to_num(0), ten(fit.lip_down[on]).nan_to_num(0)
        # the picture may open the lips further than the points do; whether they are closed is decided in `openness`.
        shut = LP.openness(g_points, ten(fit.face_px[on]) * (LP.SEAL_FLOOR / 100), inside)[:, None]
        more = ((down - up) > 0).float() * shut
        g_plate = g_points + more * (down - up)
        target = LP.shifted(target, ix, n, more * up, more * down)
    pose = full[torch.as_tensor(on, device=sub.device)]
    if lip_weight > 1.0 or head_smoothing > 0:                      # after a pose change the lips must land again
        pose = LP.solve_lips(sub, bind, pose, fit.focal, centre, target, weight, unit, ix, lip_weight=max(1.0, lip_weight),
                             lam_e=FT.PRIOR_EXPR, check=check)
    if expression_smoothing > 0:
        full.expression[torch.as_tensor(on, device=sub.device)] = pose.expression
        full.expression = _smooth(full.expression, fit.seen, 3.0 * expression_smoothing)
        pose.expression = full.expression[torch.as_tensor(on, device=sub.device)]

    def measure(ps):
        out = []
        for a in range(0, len(on), 128):
            x = sub.pose(bind, ps.expression[a:a + 128], ps.rot[a:a + 128], ps.trans[a:a + 128]).verts
            out.append(FT.project(x, fit.focal, torch.as_tensor(centre, device=sub.device)))
        uv = torch.cat(out)
        return LP.opening(LP.gaps(uv, ix, n)), (uv - target)[:, ix.lips].norm(dim=-1).median(1).values, uv
    raw, _e, _uv = measure(pose)
    k_open = torch.ones(len(on), device=sub.device)
    if opening_correction:
        want = g_plate
        if lip_seal > 0:
            seal = ten(fit.face_px[on]) * (lip_seal / 100)
            k_open = LP.openness(g_points, seal, inside)
            want = LP.sealed(g_plate, seal, k_open)
        pose = LP.correct_opening(sub, bind, pose, fit.focal, centre, target, unit, ix, want=want, check=check)
    now, err, uv = measure(pose)
    if abs(open_scale - 1.0) > 1e-6:                                # exaggerate / reduce what the mesh now does
        pose = LP.correct_opening(sub, bind, pose, fit.focal, centre, uv, unit, ix, scale=float(open_scale), check=check)
    final, _e2, _uv2 = measure(pose)

    def spread(v):
        o = np.full(T, np.nan, np.float32)
        o[on] = v.cpu().numpy()
        return o
    idx = torch.as_tensor(on, device=sub.device)
    full.put(idx, pose)
    drawn, est = fit.seen.copy(), np.zeros(T, bool)
    if lost != LOST_PLATE and not fit.seen.all():
        for a, b in runs(~fit.seen):
            prev, nxt = a - 1 if a > 0 else None, b if b < T else None
            if lost == LOST_HOLD and prev is None:
                continue                                            # nothing to hold yet: the plate stays
            for t in range(a, b):
                if lost == LOST_HOLD or prev is None or nxt is None:
                    src = prev if prev is not None else nxt
                    full.put(t, full[src])
                else:
                    u = (t - prev) / (nxt - prev)
                    full.expression[t] = (1 - u) * full.expression[prev] + u * full.expression[nxt]
                    full.trans[t] = (1 - u) * full.trans[prev] + u * full.trans[nxt]
                    full.rot[t] = _to_rotation((1 - u) * full.rot[prev] + u * full.rot[nxt])
                drawn[t] = est[t] = True
    return Motion(full, drawn, est, spread(LP.opening(g_plate)), spread(LP.opening(g_points)), spread(k_open), spread(final), spread(raw), spread(err), spread(now))


def parse_delay(text, frames: int) -> Optional[np.ndarray]:
    """mouth_delay_frames: "60: 0, 80: 0.4" -> the delay of every frame, even steps between the points; None when empty."""
    if not str(text or "").strip():
        return None
    bad = lambda t: ValueError(f"Face Guide GNM: mouth_delay_frames: {t} Write frame: delay, for example 60: 0, 80: 0.4.")  # noqa: E731
    at: Dict[int, float] = {}
    for part in re.split(r"[,;\n]", str(text)):
        if not part.strip():
            continue
        m = re.fullmatch(r"\s*(\d{1,7})\s*[:=]\s*(\d*\.?\d+|\d+\.)\s*", part)
        if m is None:
            raise bad(f"{part.strip()[:40]!r} is not understood.")
        k, v = int(m[1]), float(m[2])
        if v > 2:
            raise bad(f"the delay at frame {k} is {v:g}; it must be from 0 to 2 frames.")
        if k in at:
            raise bad(f"frame {k} is there twice.")
        at[k] = v
    if not at:
        raise bad("there is no number in it.")
    ks = sorted(at)
    for a, b in zip(ks[:-1], ks[1:]):
        if at[b] - at[a] > b - a:
            raise bad(f"from frame {a} to {b} the delay grows by more than one frame per frame, so the mouth would run backwards.")
    return np.interp(np.arange(frames), ks, [at[k] for k in ks])


def late_frames(mo: Motion, delay, cuts=()) -> List[List[tuple]]:
    """For every drawn frame the frames (with weights) that make up the mouth of `delay` frames earlier (one number, or one for
    every frame): Catmull-Rom, which
    keeps the peaks of fast lips. Never across lost frames or a scene cut; before the first frame its mouth is held.
    A closure too short to be hit by the new times (a P or B of one frame) is kept: the nearest frame shows it closed."""
    shut = mo.drawn & (np.nan_to_num(mo.openness, nan=1.0) < .5)
    d_ = np.broadcast_to(np.asarray(delay, dtype=float), (len(mo.drawn),))
    out: List[List[tuple]] = [[] for _ in range(len(mo.drawn))]
    for a, b in runs(mo.drawn):
        edges = [a, *(c for c in sorted(cuts) if a < c < b), b]
        for lo, hi in zip(edges[:-1], edges[1:]):
            for t in range(lo, hi):
                at = min(max(t - float(d_[t]), lo), hi - 1)
                k = int(np.floor(at))
                u = at - k
                w = (-.5 * u + u ** 2 - .5 * u ** 3, 1 - 2.5 * u ** 2 + 1.5 * u ** 3, .5 * u + 2 * u ** 2 - 1.5 * u ** 3,
                     -.5 * u ** 2 + .5 * u ** 3)
                sums: Dict[int, float] = {}
                for d, x in zip((-1, 0, 1, 2), w):
                    if x:
                        s = min(max(k + d, lo), hi - 1)
                        sums[s] = sums.get(s, 0.0) + float(x)
                out[t] = sorted(sums.items())
            for c, d in runs(shut[lo:hi]):
                c, d = c + lo, d + lo
                if d == hi or any(all(c <= s < d for s, x in out[t] if x > 0) for t in range(c, min(d + 4, hi))):
                    continue
                middle = (c + d - 1) / 2
                out[min(max(int(round(middle + float(d_[int(middle)]))), lo), hi - 1)] = [(int(middle), 1.0)]
    return out


def late_mouth(mo: Motion, head: HeadModel, late: List[List[tuple]]) -> Motion:
    """The motion to draw with the mouth (lips, jaw, tongue) of late_frames; head, eyes and brows stay on their frame. The
    numbers in it stay those of the clip."""
    cols = torch.tensor([i for i, n in enumerate(head.expression_names) if n.startswith(("lower_face", "tongue"))],
                        device=mo.pose.expression.device)
    pose = mo.pose.clone()
    for t, parts in enumerate(late):
        if parts:
            pose.expression[t, cols] = sum(w * mo.pose.expression[s, cols] for s, w in parts)
    return replace(mo, pose=pose)


def mouth_stats(fit: GNMFit, mo: Motion) -> Dict:
    on = fit.seen
    p, m, r = mo.plate_open[on], mo.mesh_open_unscaled[on], mo.mesh_open_raw[on]
    face = fit.face_px[on]

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 1e-3 and np.std(b) > 1e-3 else None

    def slope(a, b):
        return float(np.polyfit(a, b, 1)[0]) if len(a) > 2 and np.std(a) > 1e-3 else None
    e = mo.lip_error[on]
    wide = mo.openness[on] >= 1                                     # the seal does not touch these
    return {"open_frames": int(wide.sum()), "open_error_px": float(np.abs(p - m)[wide].mean()) if wide.any() else None,
            "corr_open": corr(p[wide], m[wide]), "gain_open": slope(p[wide], m[wide]),
            "corr_before": corr(p, r), "corr_after": corr(p, m), "gain_before": slope(p, r), "gain_after": slope(p, m),
            "opening_error_before_px": float(np.abs(p - r).mean()), "opening_error_after_px": float(np.abs(p - m).mean()),
            "points_gain": slope(p, mo.points_open[on]), "biggest_cut_px": float((p - m)[wide].max()) if wide.any() else 0.0,
            "biggest_cut_frame": int(np.flatnonzero(on)[wide][(p - m)[wide].argmax()]) if wide.any() else 0,
            "lip_error_px": float(np.median(e)), "lip_error_pct": float(np.median(e / face) * 100),
            "lip_error_worst_px": float(e.max()), "lip_error_worst_frame": int(np.flatnonzero(on)[e.argmax()])}


def ranges(flags: np.ndarray) -> str:
    r = [f"{a}" if b - a == 1 else f"{a}-{b - 1}" for a, b in runs(flags)]
    return ", ".join(r[:30]) + (f" and {len(r) - 30} more" if len(r) > 30 else "") if r else "none"


def report(fit: GNMFit, mo: Motion, stats: Dict, lines: List[str], picture: bool = False,
           teeth: str = "Teeth and tongue are not tracked: the head model guesses them from the lips and the jaw.") -> str:
    """Plain text, then one line per frame."""
    i = fit.info
    f = lambda v, n=3: "n/a (the opening never changes)" if v is None else f"{v:.{n}f}"         # noqa: E731
    lost = ~fit.seen
    out = ["FACE GUIDE GNM", *lines,
           f"Face: {len(i.get('faces', [])) or 1} found on frame {i.get('face_frame', 0)}; used face "
           f"{i.get('face_used', 1)} counted from the left. Face size about {np.median(fit.face_px[fit.seen]):.0f} px.",
           f"Frames: {fit.frames}, face seen on {int(fit.seen.sum())}, lost {int(lost.sum())} ({ranges(lost)}), "
           f"drawn from neighbours {int(mo.estimated.sum())} ({ranges(mo.estimated)}).",
           *([f"Scene cuts at frame {', '.join(map(str, i['cuts'][:20]))}. After a cut the face counts as lost unless it clearly "
              "is the same one; a face_mask for every frame chooses it yourself."] if i.get("cuts") else []),
           f"Measured opening against mesh: correlation {f(stats['corr_after'], 4)}, amplitude x{f(stats['gain_after'])}, "
           f"mean error {stats['opening_error_after_px']:.2f} px. Before the opening correction: {f(stats['corr_before'], 4)}, "
           f"x{f(stats['gain_before'])}, {stats['opening_error_before_px']:.2f} px.",
           *([f"Open lips only ({stats['open_frames']} frames): correlation {f(stats['corr_open'], 4)}, amplitude "
              f"x{f(stats['gain_open'])}, mean error {stats['open_error_px']:.2f} px."] if stats["open_frames"] else []),
           f"Lip points: median error {stats['lip_error_px']:.2f} px = {stats['lip_error_pct']:.2f} % of the face size; "
           f"worst frame {stats['lip_error_worst_frame']} with {stats['lip_error_worst_px']:.2f} px.",
           ("The opening is measured from the face points and, where the mouth is open, from the lip borders seen in the "
            f"picture (the points alone read x{f(stats['points_gain'])} of it)." if picture else
            "The opening is measured from the face points only. They can read an open mouth 20 to 25 % too small when a beard or "
            "the teeth hide the lip border; if so, raise mouth_open_scale to about 1.25.")
           + " All errors here are against that measurement, not against the true lips; look at a few frames.",
           teeth]
    shut = np.nan_to_num(mo.openness, nan=1.0) < 1
    if shut.any():
        t = np.flatnonzero(shut)
        out.append(f"Drawn closed by lip_seal (or nearly): {len(t)} frames, opening measured > drawn: "
                   + ", ".join(f"{k}: {mo.plate_open[k]:.1f} > {max(0.0, mo.mesh_open[k]):.1f}" for k in t[:60])
                   + (f" and {len(t) - 60} more" if len(t) > 60 else "") + " px.")
    why: Dict[str, List[int]] = {}
    for n in i.get("notes", []):
        a, _, b = n.partition("|")
        if a == "elsewhere":
            out.append("Note: " + b)
        elif a.isdigit():
            why.setdefault(b, []).append(int(a))
    for reason, fr in why.items():
        flags = np.zeros(fit.frames, bool)
        flags[fr] = True
        flags &= lost
        if flags.any():
            out.append(f"Lost because: {reason} (frames {ranges(flags)})")
    out.append("")
    out.append("frame  state      plate_open_px  mesh_open_px  lip_error_px  lip_error_%")
    face = fit.face_px
    for t in range(fit.frames):
        if fit.seen[t]:
            out.append(f"{t:5d}  seen       {mo.plate_open[t]:13.2f} {mo.mesh_open[t]:13.2f} {mo.lip_error[t]:13.2f} "
                       f"{mo.lip_error[t] / face[t] * 100:12.2f}")
        else:
            out.append(f"{t:5d}  {'estimated' if mo.estimated[t] else 'lost'}")
    return "\n".join(out)


def close_teeth(head: HeadModel, neutral: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """x (N, V, 3) with the lower teeth put against the upper ones as in the neutral head (neutral (V, 3))."""
    up, lo = (torch.as_tensor(np.flatnonzero(head.group(g)), device=x.device)
              for g in ("upper_teeth_and_gums", "lower_teeth_and_gums"))
    if not len(up) or not len(lo):
        return x
    a, b = neutral[up], x[:, up]
    ca, cb = a.mean(0), b.mean(1)
    U, _s, Vt = torch.linalg.svd(torch.einsum("npi,pj->nij", b - cb[:, None], a - ca))
    R = _to_rotation(U @ Vt)
    x = x.clone()
    x[:, lo] = torch.einsum("nij,pj->npi", R, neutral[lo] - ca) + cb[:, None]
    return x


def head_vertices(fit: GNMFit, head: HeadModel, mo: Motion, device, batch: int = 8, closed_teeth: bool = False):
    """Yields (frame number, (V, 3) camera-space vertices on the device) for every drawn frame, a few at a time."""
    sub = head.subset(None, device)
    bind = sub.bind(torch.as_tensor(fit.identity, device=sub.device))
    ids = np.flatnonzero(mo.drawn)
    for a in range(0, len(ids), batch):
        i = torch.as_tensor(ids[a:a + batch], device=mo.pose.trans.device)
        p = mo.pose[i]
        x = sub.pose(bind, p.expression.to(sub.device), p.rot.to(sub.device), p.trans.to(sub.device)).verts
        if closed_teeth:
            x = close_teeth(head, bind[0], x)
        for k, t in enumerate(ids[a:a + batch]):
            yield int(t), x[k]
