"""Foot-Anchored Pose & Mask Scale (owner 2026-11-30, Varanasi R&D doc section 2).

Scale ONE person's pose by a factor (e.g. Hanuman 1.15x taller than the plate) around the point where they stand,
frame by frame, so the feet stay planted, other people keep their size, the skeleton is re-drawn crisp (never an
upscaled picture of thin bones), and the regeneration mask grows with the body.

Per frame t, the anchor (x_f, y_f) is:
  feet     the PLANTED (lowest) ankle: y_f = max(y_RAnkle, y_LAnkle), x_f = mean ankle x (one lifted foot while
           walking does not make the height bounce); with only ONE ankle visible and a mask that reaches lower, the
           mask bottom is used (the hidden ankle is the planted one);
  mask     the bottom of the person's mask, unless it touches the bottom edge of the frame (then the feet are below
           the frame and the mask bottom is not the floor);
  floor    a virtual floor from the torso when the feet are below the frame:
           y_f = y_hip + 1.85 * (y_hip - y_neck), x_f = hip x;
and the anchor track is gap-filled by linear interpolation and smoothed with an edge-padded Gaussian (the first and
last frames are not pulled inward, so the feet do not slide at the ends). Every keypoint of the chosen person becomes
  p' = anchor + s * (p - anchor).
The mask gets the same per-frame transform; regen = dilate(original U scaled) minus the occluder (a person in front).

Keypoints: OpenPose JSON (POSE_KEYPOINT from DWPose / OpenPose preprocessors), COCO-18 body. Coordinates may be pixels
or 0..1 (auto-detected from the canvas size, or set with coord_space). BODY_25 input is refused in words.
The drawing follows the public OpenPose / ControlNet convention (limb table, colours, 0.4/0.6 limb blend).
Reviewed adversarially by agy (Neon) 2026-11-30; every finding fixed and covered by a test.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import copy
import json
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from . import _body_resize as BR
from . import _body_resize_run as BRR
from . import _pose_detect_builtin as PDB

# OpenPose COCO-18 body indices
NECK, R_HIP, L_HIP, R_ANKLE, L_ANKLE = 1, 8, 11, 10, 13
CONF_MIN = 0.3                # body joints
CONF_MIN_FINE = 0.05          # hands / face: DWPose reports them with low confidence
FLOOR_RATIO = 1.85            # virtual floor: hip + 1.85 * (hip - neck), Varanasi doc section 2
MAX_JUMP = 0.25               # person tracking: a centroid may move at most 25% of the canvas between found frames
KEYS = ("pose_keypoints_2d", "face_keypoints_2d", "hand_left_keypoints_2d", "hand_right_keypoints_2d")

# OpenPose body limbs (1-based pairs, as published with OpenPose / ControlNet) and their colours
LIMBS = [(2, 3), (2, 6), (3, 4), (4, 5), (6, 7), (7, 8), (2, 9), (9, 10), (10, 11), (2, 12), (12, 13), (13, 14),
         (2, 1), (1, 15), (15, 17), (1, 16), (16, 18)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
          (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
          (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


# ── keypoint helpers ──────────────────────────────────────────────────────────────────────────────────────────

try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

def _arr(flat) -> Optional[np.ndarray]:
    if not flat or len(flat) < 3:
        return None
    a = np.asarray(flat, np.float64)
    return a[: (len(a) // 3) * 3].reshape(-1, 3)


def _present(a: np.ndarray, i: int, conf: float) -> bool:
    """A joint is there when it is confident, finite and not the (0, 0) 'missing' marker."""
    x, y, c = a[i]
    return bool(c > conf and math.isfinite(x) and math.isfinite(y) and (abs(x) > 1e-2 or abs(y) > 1e-2))


def canvas_of(frames: list, fallback: Tuple[int, int]) -> Tuple[int, int]:
    """The first frame that states its canvas size wins (frame 0 may be empty)."""
    for f in frames:
        if isinstance(f, dict):
            w, h = int(f.get("canvas_width") or 0), int(f.get("canvas_height") or 0)
            if w > 0 and h > 0:
                return w, h
    return fallback


def is_normalized(frames: list, canvas: Tuple[int, int], coord_space: str = "auto") -> bool:
    """normalized | pixel | auto. auto: the 95th percentile of confident coordinates is <= 1.5 (a 0..1 pose may poke a
    little outside the frame; a pixel pose on any canvas of >= 32 px has most points far above 1.5)."""
    if coord_space in ("normalized", "pixel"):
        return coord_space == "normalized"
    vals = []
    for f in frames:
        for p in (f or {}).get("people") or []:
            for k in KEYS:
                a = _arr(p.get(k))
                if a is None:
                    continue
                ok = (a[:, 2] > 0) & np.isfinite(a[:, 0]) & np.isfinite(a[:, 1])
                vals.extend(np.abs(a[ok, :2]).reshape(-1).tolist())
    if not vals:
        return False
    if min(canvas) < 32:
        return float(np.max(vals)) <= 1.0 + 1e-6
    return float(np.percentile(vals, 95)) <= 1.5


def _body(person: dict) -> Optional[np.ndarray]:
    b = _arr(person.get("pose_keypoints_2d"))
    if b is not None and len(b) == 25:
        raise ValueError("This pose is OpenPose BODY_25 (25 body points); this node reads COCO-18 (18 points) as "
                         "DWPose / ControlNet preprocessors give. Use a COCO-18 pose estimator.")
    return b


def _centroid(person: dict) -> Optional[np.ndarray]:
    b = _body(person)
    if b is None:
        return None
    ok = [i for i in range(len(b)) if _present(b, i, CONF_MIN)]
    return b[ok, :2].mean(0) if ok else None


def _bbox_height(person: dict) -> float:
    b = _body(person)
    if b is None:
        return 0.0
    ok = [i for i in range(len(b)) if _present(b, i, CONF_MIN)]
    return float(np.ptp(b[ok, 1])) if len(ok) >= 2 else 0.0


def _mask_share(person: dict, mask: np.ndarray, to_mask: Tuple[float, float]) -> float:
    """Share of the person's confident body joints that fall inside the mask (mask resolution)."""
    b = _body(person)
    if b is None:
        return 0.0
    h, w = mask.shape
    hits = tot = 0
    for i in range(len(b)):
        if _present(b, i, CONF_MIN):
            x, y = int(b[i, 0] * to_mask[0]), int(b[i, 1] * to_mask[1])
            tot += 1
            hits += int(0 <= x < w and 0 <= y < h and mask[y, x] > 0.5)
    return hits / tot if tot else 0.0


def pick_people(frames: list, mode: str, index: int, extent: float, masks: Optional[np.ndarray] = None,
                to_mask: Tuple[float, float] = (1.0, 1.0)) -> List[Optional[int]]:
    """Index of the chosen person in every frame (None = not found this frame).
    mask: the person most inside target_mask, every frame (the safest choice in a two-shot).
    largest / leftmost / rightmost / index: picked on the first frame with people, then followed by nearest body
    centroid - but never across a jump larger than MAX_JUMP of the canvas (so a one-frame dropout of the chosen
    person does not hand the scale to the other actor); the last good position is kept for the next frames."""
    out: List[Optional[int]] = [None] * len(frames)
    prev = None
    gate = MAX_JUMP * extent
    for t, f in enumerate(frames):
        people = (f or {}).get("people") or []
        if mode == "mask" and masks is not None:
            scored = [(i, _mask_share(p, masks[t], to_mask)) for i, p in enumerate(people)]
            scored = [(i, s) for i, s in scored if s > 0.5]
            out[t] = max(scored, key=lambda x: x[1])[0] if scored else None
            continue
        cands = [(i, _centroid(p)) for i, p in enumerate(people)]
        cands = [(i, c) for i, c in cands if c is not None]
        if not cands:
            continue
        if prev is None:
            if mode == "index":
                hit = [i for i, _c in cands if i == index]
                if not hit:
                    continue
                i = hit[0]
            elif mode == "leftmost":
                i = min(cands, key=lambda ic: ic[1][0])[0]
            elif mode == "rightmost":
                i = max(cands, key=lambda ic: ic[1][0])[0]
            else:                                               # largest: the tallest skeleton
                i = max(cands, key=lambda ic: _bbox_height(people[ic[0]]))[0]
        else:
            i, c = min(cands, key=lambda ic: float(np.linalg.norm(ic[1] - prev)))
            if float(np.linalg.norm(c - prev)) > gate:
                continue                                        # nobody near the last position: not found
        out[t] = i
        prev = dict(cands)[i]
    return out


# ── anchors ───────────────────────────────────────────────────────────────────────────────────────────────────

def _mask_anchor(mask: np.ndarray) -> Optional[Tuple[float, float, bool]]:
    """(x, y, touches_bottom): y = lowest mask row, x = mean x over the lowest 3% of the mask's height."""
    ys, xs = np.nonzero(mask > 0.5)
    if len(ys) == 0:
        return None
    y_max = int(ys.max())
    band = max(1, int(round(0.03 * (y_max - int(ys.min()) + 1))))
    sel = ys >= y_max - band + 1
    return float(xs[sel].mean()), float(y_max), y_max >= mask.shape[0] - 2


def frame_anchor(body: Optional[np.ndarray], mask: Optional[np.ndarray], mode: str,
                 mask_scale: Tuple[float, float]) -> Tuple[Optional[Tuple[float, float]], str]:
    """(anchor in pose units, how it was found). mode: auto | feet | mask | floor. mask_scale = pose units per mask px."""
    m = _mask_anchor(mask) if mask is not None else None
    m_pose = (m[0] * mask_scale[0], m[1] * mask_scale[1]) if m is not None else None
    usable_mask = m_pose is not None and (mode == "mask" or not m[2])   # auto: a mask cut by the frame edge is no floor
    order = {"auto": ("feet", "mask", "floor"), "feet": ("feet",), "mask": ("mask",), "floor": ("floor",)}[mode]
    for how in order:
        if how == "feet" and body is not None and len(body) > L_ANKLE:
            ank = [body[i] for i in (R_ANKLE, L_ANKLE) if _present(body, i, CONF_MIN)]
            if len(ank) == 2:
                return (float((ank[0][0] + ank[1][0]) / 2), float(max(ank[0][1], ank[1][1]))), "feet"
            if len(ank) == 1:
                # one ankle hidden: if the mask reaches lower, the hidden one is the planted foot
                if usable_mask and m_pose[1] > ank[0][1]:
                    return (float(ank[0][0]), float(m_pose[1])), "feet+mask"
                return (float(ank[0][0]), float(ank[0][1])), "feet"
        if how == "mask" and usable_mask:
            return m_pose, "mask"
        if how == "floor" and body is not None and len(body) > L_HIP:
            hips = [body[i] for i in (R_HIP, L_HIP) if _present(body, i, CONF_MIN)]
            if hips and _present(body, NECK, CONF_MIN):
                hx = float(np.mean([h[0] for h in hips]))
                hy = float(np.mean([h[1] for h in hips]))
                torso = hy - float(body[NECK, 1])
                if torso > 1e-4:                                # an upright torso: hips below the neck
                    return (hx, hy + FLOOR_RATIO * torso), "floor"
    return None, "none"


def smooth_track(points: List[Optional[Tuple[float, float]]], window: int) -> List[Optional[Tuple[float, float]]]:
    """Linear interpolation across gaps (held flat before the first / after the last found frame), then an
    edge-padded Gaussian of odd width `window` (sigma = window / 3; 1 = off). Edge padding repeats the first / last
    value, so the ends are not pulled toward the middle."""
    n = len(points)
    known = [i for i, p in enumerate(points) if p is not None]
    if not known:
        return [None] * n
    kx = np.asarray([points[i][0] for i in known])
    ky = np.asarray([points[i][1] for i in known])
    idx = np.arange(n)
    arr = np.stack([np.interp(idx, known, kx), np.interp(idx, known, ky)], 1)
    w = max(1, int(window))
    if w % 2 == 0:
        w += 1
    if w == 1 or n < 2:
        return [tuple(map(float, p)) for p in arr]
    half = w // 2
    sigma = w / 3.0
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    out = np.stack([np.convolve(padded[:, c], k, mode="valid") for c in range(2)], 1)
    return [tuple(map(float, p)) for p in out]


# ── transform + draw ──────────────────────────────────────────────────────────────────────────────────────────

def scale_person(person: dict, anchor: Tuple[float, float], s: float) -> dict:
    """Every present point of every key set: p' = anchor + s * (p - anchor). Missing (0,0)/zero-confidence points stay."""
    out = dict(person)
    ax, ay = anchor
    for k in KEYS:
        a = _arr(person.get(k))
        if a is None:
            continue
        a = a.copy()
        for i in range(len(a)):
            if _present(a, i, 0.0):
                a[i, 0] = ax + s * (a[i, 0] - ax)
                a[i, 1] = ay + s * (a[i, 1] - ay)
        out[k] = [float(v) for v in a.reshape(-1)]
    return out


def draw_pose(frame: dict, w: int, h: int, norm: bool, stick: int = 4) -> np.ndarray:
    """OpenPose-style RGB uint8 [h,w,3]: body limbs (blended 0.4/0.6 like ControlNet's renderer) + joints, hands,
    face dots. Line width is in OUTPUT pixels, so a scaled body keeps the native stroke."""
    canvas = np.zeros((h, w, 3), np.uint8)
    sx, sy = (w, h) if norm else (1.0, 1.0)

    def pt(a, i):
        return (float(a[i, 0]) * sx, float(a[i, 1]) * sy)

    for p in (frame or {}).get("people") or []:
        b = _body(p)
        if b is not None and len(b) >= 18:
            for li, (i, j) in enumerate(LIMBS):
                i, j = i - 1, j - 1
                if not (_present(b, i, CONF_MIN) and _present(b, j, CONF_MIN)):
                    continue
                (x1, y1), (x2, y2) = pt(b, i), pt(b, j)
                length = math.hypot(x1 - x2, y1 - y2)
                if length < 1.0:                                # coincident joints: nothing to draw
                    continue
                angle = math.degrees(math.atan2(y1 - y2, x1 - x2))
                layer = canvas.copy()
                poly = cv2.ellipse2Poly((int((x1 + x2) / 2), int((y1 + y2) / 2)), (int(length / 2), stick),
                                        int(angle), 0, 360, 1)
                cv2.fillConvexPoly(layer, poly, COLORS[li])
                canvas = cv2.addWeighted(canvas, 0.4, layer, 0.6, 0)
            for i in range(18):
                if _present(b, i, CONF_MIN):
                    x, y = pt(b, i)
                    cv2.circle(canvas, (int(x), int(y)), stick, COLORS[i], -1)
        for key in ("hand_left_keypoints_2d", "hand_right_keypoints_2d"):
            hnd = _arr(p.get(key))
            if hnd is None or len(hnd) < 21:
                continue
            for ei, (i, j) in enumerate(HAND_EDGES):
                if _present(hnd, i, CONF_MIN_FINE) and _present(hnd, j, CONF_MIN_FINE):
                    hsv = np.uint8([[[int(180 * ei / len(HAND_EDGES)), 255, 255]]])
                    col = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0])
                    (x1, y1), (x2, y2) = pt(hnd, i), pt(hnd, j)
                    cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            for i in range(21):
                if _present(hnd, i, CONF_MIN_FINE):
                    x, y = pt(hnd, i)
                    cv2.circle(canvas, (int(x), int(y)), 3, (0, 0, 255), -1)
        face = _arr(p.get("face_keypoints_2d"))
        if face is not None:
            for i in range(len(face)):
                if _present(face, i, CONF_MIN_FINE):
                    x, y = pt(face, i)
                    cv2.circle(canvas, (int(x), int(y)), 2, (255, 255, 255), -1)
    return canvas


def warp_mask(mask: np.ndarray, anchor_px: Tuple[float, float], s: float) -> np.ndarray:
    """The same scale about the anchor (in mask pixels), linear sampling, outside = 0, result in 0..1."""
    ax, ay = anchor_px
    m = np.float32([[s, 0, (1 - s) * ax], [0, s, (1 - s) * ay]])
    h, w = mask.shape
    out = cv2.warpAffine(mask.astype(np.float32), m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return np.clip(out, 0.0, 1.0)


# ── node ──────────────────────────────────────────────────────────────────────────────────────────────────────

def _frames(pose) -> list:
    if isinstance(pose, str):                                  # some pose editors pass the JSON as text
        try:
            pose = json.loads(pose)
        except ValueError:
            raise ValueError("pose_keypoint is text but not OpenPose JSON.") from None
    if isinstance(pose, dict):
        return [pose]
    if isinstance(pose, (list, tuple)):
        return [f if isinstance(f, dict) else {} for f in pose]
    raise ValueError("pose_keypoint must be a POSE_KEYPOINT (OpenPose JSON frames), e.g. from DWPose Estimator.")


def _mask_frames(mask, n: int) -> Optional[np.ndarray]:
    if mask is None:
        return None
    m = mask.detach().float().cpu().numpy()
    if m.ndim == 4 and m.shape[1] == 1:                        # [B,1,H,W]
        m = m[:, 0]
    if m.ndim == 2:
        m = m[None]
    if m.ndim != 3:
        raise ValueError(f"A mask must be [frames, height, width]; this one has shape {tuple(mask.shape)}.")
    if m.shape[0] == 1 and n > 1:
        m = np.repeat(m, n, 0)
    if m.shape[0] != n:
        raise ValueError(f"The mask has {m.shape[0]} frames but the pose has {n}; give both the same frame count "
                         "(or a single-frame mask).")
    return m


def BA():
    """_body_auto, imported on first use: opening a graph or importing the pack loads no model code."""
    from . import _body_auto
    return _body_auto


def _centre(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    """Middle of the mask's weight in mask pixels (the pin of a found bird, animal or snake), None when empty."""
    m = np.clip(np.asarray(mask, np.float64), 0, 1)
    tot = m.sum()
    if tot <= 1e-6:
        return None
    ys, xs = np.indices(m.shape)
    return (float((xs * m).sum() / tot), float((ys * m).sum() / tot))


def _body_auto_wanted(kw: dict) -> bool:
    """The SAM 2.1 finder/tracker runs at Run only for find = Words or a subject saved by the window. find = Auto (the
    default) leaves an unwired mask to auto_detect, exactly as before L9.519, so old graphs give the same pixels."""
    if str(kw.get("find") or "Auto") == "Words":
        return True
    state = BR.parse_state(kw.get("edit_json") or "") or {}
    return state.get("_subject") is not None and state.get("_find", {}).get("use", "own") != "wired"


# L9.538: element_mode. The creature parts (limbs, wings, spine, cage, keys) stay in the editor window (edit_json,
# _body_resize); without a window edit the mode only picks how the subject is found and where it is pinned.
ELEMENT_MODES = ("auto", "human", "quadruped", "bird", "snake", "rigid_prop")
MASK_MODES = ("quadruped", "bird", "snake", "rigid_prop")      # moved by target_mask, the pose is ignored
CENTRE_MODES = ("bird", "snake")                               # pinned at the middle of the mask


def reveal_of(hole, occluder_mask) -> torch.Tensor:
    """Revealed background to inpaint: hole_mask minus the occluder in front (the holdout)."""
    hole = torch.as_tensor(hole).float()
    if occluder_mask is None or hole.ndim != 3 or not hole.any():
        return hole.clone()
    o = _mask_frames(occluder_mask, hole.shape[0])
    if o.shape[1:] != tuple(hole.shape[1:]):
        o = np.stack([cv2.resize(x, (hole.shape[2], hole.shape[1]), interpolation=cv2.INTER_LINEAR) for x in o])
    return (hole * (1.0 - torch.from_numpy(np.clip(o, 0, 1).astype(np.float32)))).clamp(0, 1)


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class FootAnchoredPoseAndMaskScaleMEC:
    DESCRIPTION = ("Scale ONE person's pose (e.g. 1.15x taller) around the foot they stand on, frame by frame: feet "
                   "stay planted, other people keep their size, the skeleton is re-drawn crisp, and the "
                   "regeneration mask grows with the body (original + scaled, minus an occluder in front). "
                   "Open editor: size, height and single parts of a person, snake, bird or anything else, with "
                   "keyframes and mask paint.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scale": ("FLOAT", {"default": 1.15, "min": 0.5, "max": 2.0, "step": 0.01,
                                    "tooltip": "Size of the chosen person relative to the plate (1.15 = 15% taller)."}),
                "person": (["largest", "leftmost", "rightmost", "index", "mask"], {"default": "largest",
                           "tooltip": "Which person to scale. mask = the one inside target_mask on every frame "
                                      "(safest in a two-shot). The others are picked on the first frame, then "
                                      "followed (never jumping to another actor)."}),
                "person_index": ("INT", {"default": 0, "min": 0, "max": 32,
                                         "tooltip": "Used when person = index (order in the first frame).",
                                         "c2c_show_if": {"person": ["index"]}}),     # A28: only when relevant
                "anchor": (["auto", "feet", "mask", "floor"], {"default": "auto",
                           "tooltip": "auto: planted ankle, else the bottom of target_mask (unless it is cut by the "
                                      "frame edge), else a virtual floor from hips and neck (waist-up shots)."}),
                "smoothing": ("INT", {"default": 5, "min": 1, "max": 31, "step": 2,
                                      "tooltip": "Frames in the Gaussian smoothing of the anchor (1 = off)."}),
                "mask_dilate": ("INT", {"default": 8, "min": 0, "max": 128,
                                        "tooltip": "Pixels the union mask grows before the occluder is removed."}),
                "line_width": ("INT", {"default": 4, "min": 1, "max": 16,
                                       "tooltip": "Skeleton stroke in output pixels (not scaled with the body)."}),
            },
            "optional": {
                # L9.513: was required (first input); optional now, because a snake or a bird has no pose. The input
                # keeps its name and its place as the first socket, so saved links stay.
                "pose_keypoint": ("POSE_KEYPOINT", {"tooltip": "OpenPose JSON frames (COCO-18), e.g. DWPose "
                                                               "Estimator's POSE_KEYPOINT output. Leave it empty for "
                                                               "an animal or an object and wire target_mask."}),
                "target_mask": ("MASK", {"tooltip": "The chosen person's mask (e.g. from SeC / SAM). Enables "
                                                    "regen_mask, the mask anchor and person = mask."}),
                "occluder_mask": ("MASK", {"tooltip": "Anyone in FRONT of the chosen person (e.g. Babu); removed "
                                                      "from regen_mask so nothing bleeds onto them."}),
                "coord_space": (["auto", "pixel", "normalized"], {"default": "auto",
                                "tooltip": "Keypoint units. auto detects 0..1 vs pixels from the canvas size."}),
                "image": ("IMAGE", {"tooltip": "The plate. Shown in the editor window, and needed for guide_image "
                                               "(the resized body on a background filled from other frames)."}),
                "edit_json": ("STRING", {"default": "", "multiline": False, "c2c_hidden": True,
                                         "tooltip": "Written by the editor window (Open editor): parts, sizes, keys "
                                                    "and paint. While it is filled, its Size replaces scale."}),
                "auto_detect": (["auto (when missing)", "off (wired only)", "pose + mask", "pose only", "mask only"],
                                {"default": "auto (when missing)",
                                 "tooltip": "All-in-one mode: when `image` is connected without upstream pose_keypoint "
                                            "or target_mask, run built-in ViTPose-WholeBody + SAM 3 / YOLO-seg inside "
                                            "this single node. Wired pose_keypoint / masks always take priority unless "
                                            "explicitly forced."}),
                "target_prompt": ("STRING", {"default": "", "multiline": False,
                                             "tooltip": "Optional text prompt for built-in subject segmentation "
                                                        "(e.g. 'man in plaid shirt' or 'peacock'). Empty = auto-prompt "
                                                        "from the chosen person's detected pose."}),
                "occluder_prompt": ("STRING", {"default": "", "multiline": False,
                                               "tooltip": "Optional text prompt for built-in foreground occluder "
                                                          "segmentation (subtracted from regen_mask so nothing bleeds "
                                                          "onto people/objects in front)."}),
                "auto_occluder": ("BOOLEAN", {"default": False,
                                              "tooltip": "When built-in segmentation runs and multiple people are in "
                                                         "frame, automatically mask people standing closer to camera "
                                                         "(lower feet) as occluders."}),
                # L9.519 S1, appended after the built-in detection inputs so saved graphs keep their values in place
                "find": (["Auto", "Words", "Off"], {"default": "Auto",
                         "tooltip": "Only when image is wired and target_mask and pose_keypoint are not. Auto: "
                                    "auto_detect above finds the subject (as before). Words: SAM finds what you type, "
                                    "SAM 2.1 cuts and tracks it. Off: never. A subject picked in the window wins."}),
                "find_words": ("STRING", {"default": "", "multiline": False, "c2c_show_if": {"find": ["Words"]},
                               "tooltip": "What to find, for example: vulture, snake. Comma between several."}),
                # L9.538, appended last so saved graphs keep every value in place. auto = exactly as before.
                "element_mode": (list(ELEMENT_MODES), {"default": "auto",
                                 "tooltip": "What the subject is. auto: as before (a person by pose, a found animal "
                                            "pinned on its body). human: always the standing foot. quadruped / "
                                            "rigid_prop: the mask's lowest point stays on the ground, the pose is "
                                            "not used. bird / snake: pinned at the middle of the mask. The editor "
                                            "window (parts, limbs, wings, spine, cage, keys) still wins when used."}),
            },
        }

    RETURN_TYPES = ("POSE_KEYPOINT", "IMAGE", "MASK", "MASK", "STRING", "IMAGE", "MASK", "MASK", "MASK", "MASK")
    RETURN_NAMES = ("pose_keypoint", "pose_image", "regen_mask", "scaled_mask", "report", "guide_image",
                    "hole_mask", "unfilmed_mask", "subject_mask", "reveal_mask")
    OUTPUT_TOOLTIPS = ("The pose with the chosen person scaled (other people unchanged) - wire to a pose-driven model.",
                       "The scaled pose re-drawn as a crisp OpenPose skeleton (native line width).",
                       "Where the model may regenerate: original + scaled body, grown, minus the occluder.",
                       "The chosen person's mask after the same scale (empty when no target_mask).",
                       "JSON: frames, how each anchor was found (feet / mask / floor), coordinate space, canvas.",
                       "The plate with the resized body: warped sharply, the hole filled from other frames, anyone in "
                       "front kept in front. One small black frame when image or target_mask is not connected.",
                       "Where the old body was and the new one is not (background that had to be filled).",
                       "What no frame ever filmed: background behind the old body, and body that someone in "
                       "front was hiding (soft stand-in colours). Let H3 or Wan paint this.",
                       "The subject's clean mask before the resize: the found one, or the wired target_mask. "
                       "Empty when there is no mask.",
                       "Revealed background to inpaint: where the old body was and the new one is not, minus "
                       "occluder_mask (the holdout in front). Empty when there is no mask.")
    FUNCTION = "run"
    CATEGORY = "MEC/Pose"

    @classmethod
    def IS_CHANGED(cls, **kw):
        """The installed finder and tracker, only while automatic work is really on (another PC can pick other
        models); one constant otherwise, so every old graph caches as before. A broken edit_json never raises here:
        it gives one stable value, and execute() reports the error in plain words."""
        if "image" not in kw or "target_mask" in kw or "pose_keypoint" in kw:
            return ""
        try:
            if not _body_auto_wanted(kw):
                return ""
            return BA().fingerprint(kw)
        except Exception:  # noqa: BLE001 - IS_CHANGED must not raise; the run says what is wrong
            return "edit_json_error"

    def run(self, **kw):
        """The graph's entry: execute(), a job of the open window, or only the window's preview files."""
        if BR.parse_state(kw.get("edit_json") or "") == {"probe": 1}:
            body = json.loads(kw["edit_json"])
            if body.get("do"):
                return self._job(body, kw.get("image"))
            return self._probe(**kw, _probe_body=body)
        ui = {}
        out = self.execute(**kw, _ui=ui)
        return {"ui": ui, "result": out}

    @staticmethod
    def _job(body, image):
        auto = BA()
        if body["do"] == "plate":
            ans = auto.store(image) if image is not None else {
                "ok": False, "code": "bad_request", "error": "Connect image to the body node: the editor needs the video."}
        else:
            ans = auto.job(body)
        one = torch.zeros((1, 64, 64))
        return {"ui": {"body_job": [json.dumps(ans)]},
                "result": ([{}], torch.zeros((1, 64, 64, 3)), one, one, json.dumps({"job": body["do"], "ok": ans["ok"]}),
                           torch.zeros((1, 64, 64, 3)), one, one, one, one)}

    def execute(self, pose_keypoint=None, scale=1.15, person="largest", person_index=0, anchor="auto", smoothing=5,
                mask_dilate=8, line_width=4, target_mask=None, occluder_mask=None, coord_space="auto", image=None,
                edit_json="", auto_detect="auto (when missing)", target_prompt="", occluder_prompt="",
                auto_occluder=False, find="Auto", find_words="", element_mode="auto", _ui=None):
        mode = str(element_mode or "auto")
        if mode not in ELEMENT_MODES:
            raise ValueError(f"element_mode must be one of {', '.join(ELEMENT_MODES)}; got {element_mode!r}.")
        state = BR.parse_state(edit_json)
        found = None
        saved = (state or {}).get("_subject") if (state or {}).get("_find", {}).get("use", "own") != "wired" else None
        if image is not None and (saved is not None or (     # a saved own subject wins over a wired mask
                target_mask is None and pose_keypoint is None and str(find or "Auto") == "Words"
                and BA().auto_on(image, None, None, "Words"))):
            found = BA().auto_run(image, find or "Auto", find_words or "", obj=saved)
            target_mask = torch.from_numpy(found.masks)
            if _ui is not None:
                _ui["body_auto"] = [json.dumps({"status": found.status, "used": found.subject,
                                                "chips": [{k: o.get(k) for k in ("id", "label", "is", "keys")}
                                                          for o in found.objects]})]
        if state is not None and state.get("mask_only"):
            state = None                                # only the mask was fixed: the plain path with scale
        res = self._execute(pose_keypoint, scale, person, person_index, anchor, smoothing, mask_dilate, line_width,
                            target_mask, occluder_mask, coord_space, image, state, found,
                            dict(auto_detect=auto_detect, target_prompt=target_prompt,
                                 occluder_prompt=occluder_prompt, auto_occluder=auto_occluder), mode)
        if found is not None or mode != "auto":
            rep = json.loads(res[4])
            if found is not None:
                rep["auto"] = found.report
            if mode != "auto":
                rep["element_mode"] = mode
            res = (*res[:4], json.dumps(rep), *res[5:])
        return (*res, reveal_of(res[6], occluder_mask))

    def _execute(self, pose_keypoint, scale, person, person_index, anchor, smoothing, mask_dilate, line_width,
                 target_mask, occluder_mask, coord_space, image, state, found, builtin, mode="auto"):
        frames, n, tm, om, img, has_pose, auto_info = self._inputs(
            pose_keypoint, target_mask, occluder_mask, image, person, person_index=person_index, **builtin)
        if mode in MASK_MODES:                          # L9.538: an animal or a prop is moved by its mask, not a pose
            if tm is None:
                raise ValueError(f"element_mode = {mode} needs target_mask (wired, or found from `image`).")
            has_pose = False
        fallback = (tm.shape[2], tm.shape[1]) if tm is not None else (512, 512)
        if tm is None and img is not None:
            fallback = (img.shape[2], img.shape[1])
        w, h, norm, pose_w, pose_h, picks, track, how = self._track(
            frames, n, tm, fallback, person, person_index, anchor, smoothing, coord_space, not has_pose)
        subject_mask = (torch.from_numpy(np.clip(tm, 0, 1).astype(np.float32)) if tm is not None
                        else torch.zeros((n, h, w), dtype=torch.float32))
        if state is not None:
            return (*self._edited(state, frames, n, tm, om, img, w, h, norm, pose_w, pose_h, picks, track, how,
                                  int(mask_dilate), int(line_width), int(smoothing), auto_info=auto_info,
                                  move_pose=has_pose), subject_mask)
        centre_pin = (mode in CENTRE_MODES) or (
            mode == "auto" and found is not None and found.pin != "feet" and anchor == "auto")
        if centre_pin and tm is not None:
            track = smooth_track([_centre(tm[t]) for t in range(n)], smoothing)     # a bird hangs on its body

        out_frames, images = [], []
        for t, f in enumerate(frames):
            _ic_check()  # L9.525: Stop button
            nf = copy.deepcopy(f) if isinstance(f, dict) else {}
            if picks[t] is not None and has_pose:
                nf["people"][picks[t]] = scale_person(nf["people"][picks[t]], track[t], float(scale))
            out_frames.append(nf)
            images.append(draw_pose(nf, w, h, norm, int(line_width)))
        pose_image = torch.from_numpy(np.stack(images).astype(np.float32) / 255.0)

        if tm is not None:
            mh, mw = tm.shape[1], tm.shape[2]
            scaled, regen = np.zeros_like(tm), np.zeros_like(tm)
            k = int(mask_dilate)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)) if k > 0 else None
            for t in range(n):
                apx = (track[t][0] * mw / pose_w, track[t][1] * mh / pose_h)
                scaled[t] = warp_mask(tm[t], apx, float(scale)) if picks[t] is not None else np.clip(tm[t], 0, 1)
                u = np.maximum(np.clip(tm[t], 0.0, 1.0), scaled[t])
                if kernel is not None:
                    u = cv2.dilate(u.astype(np.float32), kernel)
                if om is not None:
                    o = om[t]
                    if o.shape != u.shape:
                        o = cv2.resize(o, (u.shape[1], u.shape[0]), interpolation=cv2.INTER_LINEAR)
                    u = u * (1.0 - np.clip(o, 0.0, 1.0))
                regen[t] = np.clip(u, 0.0, 1.0)
            regen_mask, scaled_mask = torch.from_numpy(regen), torch.from_numpy(scaled)
        else:
            regen_mask = torch.zeros((n, h, w), dtype=torch.float32)
            scaled_mask = torch.zeros((n, h, w), dtype=torch.float32)

        counts = {k2: how.count(k2) for k2 in ("feet", "feet+mask", "mask", "floor", "none", "person not found")}
        report = json.dumps({"frames": n, "scale": float(scale), "person_found": sum(p is not None for p in picks),
                             "anchor_from": counts, "coord_space": "normalized" if norm else "pixel",
                             "canvas": [w, h], "mask": "yes" if tm is not None else "no target_mask: regen_mask is empty",
                             **({"builtin": auto_info} if auto_info else {})})
        if tm is None:
            guide, hole, unfilmed = torch.zeros((1, 64, 64, 3)), torch.zeros_like(regen_mask), torch.zeros_like(regen_mask)
        elif img is None:
            guide = torch.zeros((1, 64, 64, 3))
            hole = torch.from_numpy(np.clip(np.clip(tm, 0, 1) - scaled, 0, 1)).float()
            unfilmed = hole.clone()
        else:                                           # no window edit: the plain scale, as a picture
            H, W = img.shape[1], img.shape[2]
            feet = np.asarray(track, np.float64) * (W / pose_w, H / pose_h)
            res = BRR.render({"w": W, "h": H, "size": float(scale)}, {"w": W, "h": H, "feet": feet}, BRR.fit(tm, W, H),
                             BRR.fit(om, W, H), img, int(mask_dilate), [p is None for p in picks])
            guide = torch.from_numpy(res["guide"])
            hole, unfilmed = (torch.from_numpy(BRR.fit(res[k2], tm.shape[2], tm.shape[1])) for k2 in ("hole", "unfilmed"))
        return (out_frames, pose_image, regen_mask, scaled_mask, report, guide, hole, unfilmed, subject_mask)

    @staticmethod
    def _inputs(pose_keypoint, target_mask, occluder_mask, image, person, *,
                person_index=0, auto_detect="auto (when missing)", target_prompt="",
                occluder_prompt="", auto_occluder=False):
        img = None
        if image is not None:
            img = image.detach().float().cpu().numpy()
            if img.ndim != 4 or img.shape[3] < 3:
                raise ValueError(f"image must be [frames, height, width, 3]; this one has shape {tuple(image.shape)}.")

        mode_ad = str(auto_detect or "auto (when missing)")
        want_pose = (img is not None) and (
            mode_ad == "pose + mask" or mode_ad == "pose only"
            or (mode_ad == "auto (when missing)" and pose_keypoint is None and not str(target_prompt or "").strip())
        )
        want_mask = (img is not None) and (
            mode_ad == "pose + mask" or mode_ad == "mask only"
            or (mode_ad == "auto (when missing)" and target_mask is None)
        )
        if pose_keypoint is None and target_mask is None and img is None:
            raise ValueError("Connect `image` (for automatic single-node pose + mask detection), or connect "
                             "`target_mask` / `pose_keypoint`.")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            import comfy.model_management as _mm
            device = str(_mm.get_torch_device())
        except Exception:
            pass

        auto_info: dict = {}
        has_pose = pose_keypoint is not None
        frames = None
        if pose_keypoint is not None and mode_ad not in ("pose + mask", "pose only"):
            frames = _frames(pose_keypoint)
            n = len(frames)
            if n == 0:
                raise ValueError("The pose has no frames.")
        elif want_pose:
            try:
                frames, pose_backend = PDB.detect_pose_builtin(img, device=device)
                n = len(frames)
                has_pose = any(bool((f or {}).get("people")) for f in frames)
                auto_info["pose"] = pose_backend
            except Exception as exc:
                if target_mask is None and not want_mask:
                    raise
                frames = [{"canvas_width": int(img.shape[2]), "canvas_height": int(img.shape[1]), "people": []}
                          for _ in range(int(img.shape[0]))]
                n = len(frames)
                has_pose = False
                auto_info["pose_note"] = f"skipped ({exc})"
        else:
            n = max(target_mask.shape[0] if (target_mask is not None and target_mask.ndim > 2) else 1,
                    img.shape[0] if img is not None else 1)
            frames = [{} for _ in range(n)]

        if img is not None and img.shape[0] != n:
            if img.shape[0] != 1:
                raise ValueError(f"The image has {img.shape[0]} frames but the pose or mask has {n}; give them the same "
                                 "frame count.")
            img = np.repeat(img, n, 0)

        tm = _mask_frames(target_mask, n) if (target_mask is not None and mode_ad not in ("pose + mask", "mask only")) else None
        om = _mask_frames(occluder_mask, n)

        if tm is None and want_mask:
            H, W = int(img.shape[1]), int(img.shape[2])
            if has_pose:
                pick_mode = "largest" if person == "mask" else person
                picks_pre = pick_people(frames, pick_mode, int(person_index), float(max(W, H)))
            else:
                picks_pre = [None] * n
            tm, occ_auto, seg_backend = PDB.segment_subject_builtin(
                img, frames, picks_pre,
                prompt_text=target_prompt,
                occluder_text=occluder_prompt,
                auto_occluder=bool(auto_occluder),
                device=device,
            )
            auto_info["mask"] = seg_backend
            if om is None and occ_auto is not None:
                om = occ_auto
                auto_info["occluder"] = "auto"

        if not has_pose and tm is None:
            raise ValueError("Connect `image` (for built-in pose + mask), or connect `target_mask` / `pose_keypoint`.")
        if person == "mask" and tm is None:
            raise ValueError("person = mask needs target_mask (wired or built-in via `image`).")
        return frames, n, tm, om, img, has_pose, auto_info

    @staticmethod
    def _track(frames, n, tm, fallback, person, person_index, anchor, smoothing, coord_space, no_pose):
        """Who and where: the chosen person and the smoothed standing point on every frame (pose units)."""
        w, h = canvas_of(frames, fallback)
        norm = is_normalized(frames, (w, h), coord_space)
        pose_w, pose_h = (1.0, 1.0) if norm else (float(w), float(h))      # pose units per frame width / height
        to_mask = ((tm.shape[2] / pose_w, tm.shape[1] / pose_h) if tm is not None else (1.0, 1.0))
        picks = ([0] * n if no_pose else
                 pick_people(frames, person, int(person_index), max(pose_w, pose_h), tm, to_mask))

        raw, how = [], []
        for t, f in enumerate(frames):
            people = (f or {}).get("people") or []
            body = _body(people[picks[t]]) if picks[t] is not None and not no_pose else None
            mframe = tm[t] if tm is not None else None
            mscale = (pose_w / tm.shape[2], pose_h / tm.shape[1]) if tm is not None else (1.0, 1.0)
            a, kind = frame_anchor(body, mframe, "mask" if no_pose else anchor, mscale)
            raw.append(a if picks[t] is not None else None)
            how.append(kind if picks[t] is not None else "person not found")
        track = smooth_track(raw, smoothing)
        if no_pose and all(a is None for a in track):
            raise ValueError("target_mask is empty on every frame, so there is nothing to resize. Check the mask.")
        if all(a is None for a in track):
            raise ValueError("No anchor could be found in any frame: the chosen person has no confident ankles, hips "
                             "or neck, and no usable target_mask was given. Wire target_mask or pick another person.")
        return w, h, norm, pose_w, pose_h, picks, track, how

    @staticmethod
    def _autos(frames, n, tm, w, h, norm, pose_w, pose_h, picks, track, smoothing, want_spine, size, tick=None):
        """Joints, standing point, spine and box in pixels of the working frame (size = (W, H))."""
        W, H = size
        k = np.array([W / pose_w, H / pose_h])
        bodies = []
        for t, f in enumerate(frames):
            people = (f or {}).get("people") or []
            b = _body(people[picks[t]]) if picks[t] is not None and people else None
            if b is not None:
                b = np.array([[b[i, 0] * k[0], b[i, 1] * k[1], float(_present(b, i, CONF_MIN))]
                              for i in range(min(18, len(b)))])
            bodies.append(b)
        small = BRR.fit(tm, *BRR.proxy_size(W, H))
        autos = BRR.auto_lines(W, H, small, BR.joint_track(bodies, smoothing), np.asarray(track, np.float64) * k,
                               smoothing, want_spine and small is not None, tick)
        return autos, small

    def _probe(self, pose_keypoint=None, person="largest", person_index=0, anchor="auto", smoothing=5,
               target_mask=None, occluder_mask=None, coord_space="auto", image=None,
               auto_detect="auto (when missing)", target_prompt="", occluder_prompt="", auto_occluder=False,
               _probe_body=None, **_kw):
        subject = (_probe_body or {}).get("subject")
        used = None
        if isinstance(subject, dict) and image is not None and target_mask is None and pose_keypoint is None:
            # L9.519: the subject found in the Mask tab stands in for a wired target_mask (its track is in the store
            # when the tab tracked it, so no model loads then)
            found = BA().auto_run(image, "Auto", "", model=str((_probe_body or {}).get("model") or "auto"), obj=subject)
            target_mask, used = torch.from_numpy(found.masks), found.subject.get("label") or "the subject"
        elif (_probe_body or {}).get("plate_only") and image is not None and target_mask is None and pose_keypoint is None:
            # L9.519: video only and no subject yet: the Mask tab still needs the picture to click on. Plate only, no
            # mask, no model, nothing to resize yet.
            img = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
            n, H, W = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
            entry = BRR.write_preview({"w": W, "h": H, "smoothing": int(smoothing)}, None, None, img, n,
                                      ["No subject yet: find or click it in the Mask tab, then press Refresh frames."])
            one = torch.zeros((1, 64, 64))
            return {"ui": {"body_resize": [entry]},
                    "result": ([{}], torch.zeros((1, 64, 64, 3)), one, one, json.dumps({"preview": entry}),
                               torch.zeros((1, 64, 64, 3)), one, one, one, one)}
        frames, n, tm, om, img, has_pose, auto_info = self._inputs(
            pose_keypoint, target_mask, occluder_mask, image, person,
            person_index=person_index, auto_detect=auto_detect,
            target_prompt=target_prompt, occluder_prompt=occluder_prompt,
            auto_occluder=auto_occluder,
        )
        ref = img if img is not None else tm
        fallback = (ref.shape[2], ref.shape[1]) if ref is not None else (512, 512)
        w, h, norm, pw, ph, picks, track, how = self._track(frames, n, tm, fallback, person, person_index, anchor,
                                                            smoothing, coord_space, not has_pose)
        size = (ref.shape[2], ref.shape[1]) if ref is not None else (w, h)
        autos, small = self._autos(frames, n, tm, w, h, norm, pw, ph, picks, track, int(smoothing), True, size,
                                   BRR.progress(n))
        notes = []
        if auto_info:
            notes.append("Built-in detection: " + ", ".join(f"{k}={v}" for k, v in auto_info.items()))
        gone = [t for t, p in enumerate(picks) if p is None]
        if gone:
            notes.append(f"The person was not found on {len(gone)} of {n} frames (first: {gone[0]}); those frames stay "
                         "as they are.")
        if used:
            notes.append(f"Resizing {used}, the subject of the Mask tab.")
        elif tm is None:
            notes.append("No target_mask connected: only the pose can be edited.")
        entry = BRR.write_preview(autos, small, BRR.fit(om, *BRR.proxy_size(*size)), img, n, notes)
        one = torch.zeros((1, 64, 64))
        return {"ui": {"body_resize": [entry]},
                "result": (frames[:1], torch.zeros((1, 64, 64, 3)), one, one, json.dumps({"preview": entry}),
                           torch.zeros((1, 64, 64, 3)), one, one, one, one)}

    def _edited(self, state, frames, n, tm, om, img, w, h, norm, pose_w, pose_h, picks, track, how, mask_dilate,
                line_width, smoothing, auto_info=None, move_pose=True):
        ref = img if img is not None else tm
        W, H = (ref.shape[2], ref.shape[1]) if ref is not None else (w, h)
        if abs((W / H) / (float(state["w"]) / float(state["h"])) - 1) > 0.02:
            raise ValueError(f"The saved edit was made on a {state['w']:g} x {state['h']:g} frame, but this one is "
                             f"{W} x {H} (another shape). Open the editor and make the edit again for this clip.")
        autos, _small = self._autos(frames, n, tm, w, h, norm, pose_w, pose_h, picks, track, smoothing,
                                    BRR.needs_spine(state), (W, H))
        autos = BRR.with_flips(autos, state)
        bodies = BRR.Bodies(state, autos)
        k = np.array([W / pose_w, H / pose_h])
        skip = [p is None for p in picks]
        out_frames, images = [], []
        for t, f in enumerate(frames):
            _ic_check()  # L9.525: Stop button
            nf = copy.deepcopy(f) if isinstance(f, dict) else {}
            people = nf.get("people") or []
            if not skip[t] and people and move_pose:
                person = people[picks[t]]
                for key in KEYS:
                    a = _arr(person.get(key))
                    if a is None:
                        continue
                    ok = [i for i in range(len(a)) if _present(a, i, 0.0)]
                    if ok:
                        a = a.copy()
                        a[ok, :2] = BR.forward_points(state, autos, t, a[ok, :2] * k, bodies(t)) / k
                        person[key] = [float(v) for v in a.reshape(-1)]
            out_frames.append(nf)
            images.append(draw_pose(nf, w, h, norm, line_width))
        pose_image = torch.from_numpy(np.stack(images).astype(np.float32) / 255.0)
        info = {}
        if tm is not None:
            res = BRR.render(state, autos, BRR.fit(tm, W, H), BRR.fit(om, W, H), img, mask_dilate, skip)
            info = res["info"]
            regen, scaled, hole, unfilmed = (torch.from_numpy(BRR.fit(res[k2], tm.shape[2], tm.shape[1]))
                                             for k2 in ("regen", "scaled", "hole", "unfilmed"))
            guide = torch.from_numpy(res["guide"]) if res["guide"] is not None else torch.zeros((1, 64, 64, 3))
        else:
            regen, scaled, hole, unfilmed = (torch.zeros((n, h, w)) for _ in range(4))
            guide = torch.zeros((1, 64, 64, 3))
        counts = {k2: how.count(k2) for k2 in ("feet", "feet+mask", "mask", "floor", "none", "person not found")}
        report = json.dumps({"frames": n, "edit": state.get("kind") or "yes", "scale": "from the editor window",
                             "parts": [p.get("name") or p["id"] for p in state.get("parts") or [] if p.get("on", True)],
                             "person_found": sum(not s for s in skip), "anchor_from": counts,
                             "coord_space": "normalized" if norm else "pixel", "canvas": [w, h],
                             "mask": "yes" if tm is not None else "no target_mask: the masks are empty",
                             **({"builtin": auto_info} if auto_info else {}), **info})
        return (out_frames, pose_image, regen, scaled, report, guide, hole, unfilmed)


NODE_CLASS_MAPPINGS = {"FootAnchoredPoseAndMaskScaleMEC": FootAnchoredPoseAndMaskScaleMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"FootAnchoredPoseAndMaskScaleMEC": "Foot-Anchored Pose & Mask Scale"}
