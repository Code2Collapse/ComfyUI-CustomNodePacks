"""MaskPlacementMEC — single-node universal mask placement (+ tracking, staged).

The user's tool for "give a ref or a prompt, get that thing's alpha, drag it
onto a frame, and it follows the video": one node that
  1. sources an alpha mask (BYO mask socket, or text prompt via the SAME
     GroundingDINO+SAM pipeline SAMMaskGeneratorMEC runs — delegated, not
     duplicated),
  2. places it with a 4-corner perspective quad (position/scale/rotate/warp)
     authored in the companion editor widget (js/mask_placement_editor.js),
  3. propagates the placement across all frames.

Build slices (design doc: MASK_PLACEMENT_NODE_DESIGN.md at workspace root):
  Slice 1 (THIS): static propagation — same homography every frame. Fully
      usable for stills and locked-off shots.
  Slice 2 (L7.65 P02, 2026-11-18): object_track - the placement follows the image content inside the quad:
      Shi-Tomasi corners tracked by pyramidal Lucas-Kanade (forward-backward checked), a RANSAC homography from
      their anchor positions per frame, re-seeded inside the moving quad; no model weights. A learned tracker
      (Cutie, MIT) stays a possible later engine: it needs a weights download (owner permission).
  Slice 3 (L9.39 row 7, 2026-11-12): landmark_lock - the placement follows a POSE_KEYPOINT stream (OpenPose
      JSON, e.g. Face Landmarks (Facepoints) or DWPose): per frame an affine fitted to the landmarks nearest the
      quad (local follow), a similarity when few are near; frames without enough shared landmarks hold the last
      transform and say so in `info`.

Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from . import _sam_choice

log = logging.getLogger("C2C.MaskPlacement")

try:
    from ._mask_deform import SCALE_ANCHORS, SCALE_MODES
    from ._mask_zorder import Z_ORDER_MODES, contact_band, decide, parse_z_keys, split_object_masks
    from ._mask_placement_track import (TRACK_POINT_MODES, animation_at, animation_matrix, parse_animation_keys,
                                        parse_track_points, point_track_transforms)
except ImportError:  # pragma: no cover - loaded outside the pack
    from _mask_deform import SCALE_ANCHORS, SCALE_MODES  # type: ignore
    from _mask_zorder import Z_ORDER_MODES, contact_band, decide, parse_z_keys, split_object_masks  # type: ignore
    from _mask_placement_track import (TRACK_POINT_MODES, animation_at, animation_matrix,  # type: ignore
                                       parse_animation_keys, parse_track_points, point_track_transforms)

try:
    import cv2
    _CV2_OK = True
except Exception:  # noqa: BLE001
    cv2 = None  # type: ignore
    _CV2_OK = False


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

def _to_np_image(t) -> np.ndarray:
    """(B,H,W,3) float 0..1 numpy from an IMAGE tensor/array."""
    if t is None:
        raise ValueError("image input is None")
    arr = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"expected (B,H,W,3) image, got {arr.shape}")
    return np.clip(arr, 0.0, 1.0, dtype=np.float32)          # one new array (astype + clip made two, audit 2026-11-27)


def _np_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """float32 tensor; a read-only broadcast view (the static placement) becomes an expanded tensor of its one frame."""
    if not arr.flags.writeable and arr.ndim >= 1 and arr.strides[0] == 0:
        return torch.from_numpy(np.array(arr[0])).float().unsqueeze(0).expand(arr.shape[0], *arr.shape[1:])
    return torch.from_numpy(arr).float()


def _to_np_mask(m) -> np.ndarray:
    """(B,H,W) float 0..1 numpy from a MASK tensor/array."""
    arr = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"expected (B,H,W) mask, got {arr.shape}")
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _parse_placement(blob: str, W: int, H: int, default_feather: float = 6.0) -> Tuple[np.ndarray, float]:
    """placement_json -> (4,2) corner array (TL,TR,BR,BL pixel coords) + feather px.

    Empty/invalid json -> a centered quad at 40% of the frame so the node
    produces a sensible result before the editor has ever written anything.
    """
    corners = None
    feather = float(default_feather)   # A22 L9.136: feather_px when the JSON has none (it was a fixed 6)
    if blob and blob.strip():
        try:
            data = json.loads(blob)
            if isinstance(data, dict):
                c = data.get("corners")
                if (isinstance(c, list) and len(c) == 4
                        and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in c)):
                    corners = np.asarray([[float(p[0]), float(p[1])] for p in c],
                                         dtype=np.float32)
                feather = float(data.get("feather", feather))
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            log.warning("placement_json ignored — %s", exc)
    if corners is None:
        w4, h4 = W * 0.30, H * 0.30
        cx, cy = W * 0.5, H * 0.5
        corners = np.asarray([
            [cx - w4, cy - h4], [cx + w4, cy - h4],
            [cx + w4, cy + h4], [cx - w4, cy + h4],
        ], dtype=np.float32)
    return corners, max(0.0, feather)


LOCK_MIN_POINTS = 3            # an affine needs 3 shared points; fewer -> hold the last transform
LOCK_NEAR_POINTS = 24          # the landmarks nearest the quad that drive a local (affine) fit
LOCK_MIN_CONF = 0.3


def _frame_points(entry, person_hint: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """One POSE_KEYPOINT frame -> (points [N,2], confidence [N]) of ONE person: the one whose landmark centroid is
    nearest `person_hint` (or the first). Face points when the person has them, else body points."""
    people = (entry or {}).get("people") or [] if isinstance(entry, dict) else []
    best, best_d = None, None
    for person in people:
        for key in ("face_keypoints_2d", "pose_keypoints_2d"):
            flat = person.get(key) or []
            if len(flat) >= 9:
                a = np.asarray(flat, np.float64).reshape(-1, 3)
                ok = a[:, 2] > LOCK_MIN_CONF
                if ok.sum() >= LOCK_MIN_POINTS:
                    c = a[ok, :2].mean(0)
                    d = 0.0 if person_hint is None else float(np.linalg.norm(c - person_hint))
                    if best is None or d < best_d:
                        best, best_d = a, d
                    break
    if best is None:
        return None, None
    return best[:, :2], best[:, 2]


def landmark_transforms(frames, anchor: int, quad: np.ndarray) -> Tuple[List[np.ndarray], List[str]]:
    """Per frame a 3x3 matrix taking anchor-frame pixels to that frame's pixels, and a status per frame:
    'anchor', 'locked (affine, n pts)', 'locked (similarity, n pts)' or 'held (...)'."""
    n = len(frames)
    anchor = min(max(int(anchor), 0), n - 1)
    centre = np.asarray(quad, np.float64).mean(0)
    a_pts, a_conf = _frame_points(frames[anchor], centre)
    eye = np.eye(3)
    if a_pts is None:
        return [eye] * n, ["held (no landmarks on the anchor frame)"] * n
    radius = float(np.linalg.norm(np.asarray(quad, np.float64) - centre, axis=1).max())
    mats: List[np.ndarray] = [eye] * n
    status: List[str] = [""] * n
    mats[anchor], status[anchor] = eye, "anchor"

    def fit(t: int, prev: np.ndarray, hint: np.ndarray) -> Tuple[np.ndarray, str, np.ndarray]:
        pts, conf = _frame_points(frames[t], hint)
        if pts is None or len(pts) != len(a_pts):
            return prev, "held (no matching landmarks)", hint
        both = (conf > LOCK_MIN_CONF) & (a_conf > LOCK_MIN_CONF)
        idx = np.nonzero(both)[0]
        if len(idx) < LOCK_MIN_POINTS:
            return prev, f"held ({len(idx)} shared landmarks)", hint
        d = np.linalg.norm(a_pts[idx] - centre, axis=1)
        near = idx[np.argsort(d)[:LOCK_NEAR_POINTS]]
        src, dst = a_pts[near].astype(np.float32), pts[near].astype(np.float32)
        local = len(near) >= 6 and float(np.sort(d)[min(len(d), LOCK_NEAR_POINTS) - 1]) <= 3.0 * max(radius, 1.0)
        if local:
            m, _ = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
            kind = "affine"
        else:
            m, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
            kind = "similarity"
        if m is None:
            return prev, "held (fit failed)", hint
        mat = np.vstack([m, [0.0, 0.0, 1.0]])
        return mat, f"locked ({kind}, {len(near)} pts)", pts[both].mean(0)

    for direction in (1, -1):                         # walk out from the anchor both ways, holding on failures
        _ic_check()  # L9.525: Stop button
        prev, hint = eye, a_pts[a_conf > LOCK_MIN_CONF].mean(0)
        t = anchor + direction
        while 0 <= t < n:
            _ic_check()  # L9.525: Stop button
            prev, status[t], hint = fit(t, prev, hint)
            mats[t] = prev
            t += direction
    return mats, status


TRACK_MIN_POINTS = 8          # fewer surviving points than this -> the frame holds the last placement
TRACK_RESEED_BELOW = 40       # re-detect corners inside the current quad when fewer points survive
TRACK_FB_MAX_PX = 1.0         # forward-backward Lucas-Kanade error above this drops a point


def _gray_u8(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor((np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def _quad_region(quad: np.ndarray, H: int, W: int, grow: float = 0.1) -> np.ndarray:
    """uint8 mask of the quad grown by `grow` of its size around its centre (corners at its edge track too)."""
    q = np.asarray(quad, np.float64)
    c = q.mean(0)
    q = c + (q - c) * (1.0 + grow)
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 255)
    return m


def _corners_in(gray: np.ndarray, region: np.ndarray) -> Optional[np.ndarray]:
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=300, qualityLevel=0.01, minDistance=5, mask=region)
    return None if pts is None else pts.reshape(-1, 2).astype(np.float32)


DRIFT_MODES = ("off", "report", "report + re-anchor")    # L9.450 #13 (experimental); "off" = exactly as before
_KF_FORMAT = '[{"frame": f, "corners": [[x, y], [x, y], [x, y], [x, y]]}, ...] (TL, TR, BR, BL frame pixels)'


def parse_reanchor_keyframes(blob: str, n_frames: int, anchor: int) -> Dict[int, np.ndarray]:
    """L9.450 #13: reanchor_keyframes_json -> {frame: (4,2) float64 corners}. Empty -> {}. Anything malformed raises
    ValueError naming what is wrong (frames are output-frame indices, the anchor frame is placement_json's)."""
    if not blob or not str(blob).strip():
        return {}
    try:
        data = json.loads(blob)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"reanchor_keyframes_json is not valid JSON ({exc}). Expected format: {_KF_FORMAT}. "
                         "Clear the field to use only the anchor frame.") from exc
    if not isinstance(data, list):
        raise ValueError(f"reanchor_keyframes_json must be a JSON list. Expected format: {_KF_FORMAT}.")
    out: Dict[int, np.ndarray] = {}
    for i, key in enumerate(data):
        if not isinstance(key, dict) or "frame" not in key or "corners" not in key:
            raise ValueError(f"reanchor_keyframes_json: entry #{i} must be an object with 'frame' and 'corners'. "
                             f"Expected format: {_KF_FORMAT}.")
        f = key["frame"]
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not np.isfinite(f) or float(f) != int(f):
            raise ValueError(f"reanchor_keyframes_json: entry #{i} 'frame' must be a whole number, got {f!r}.")
        f = int(f)
        if not 0 <= f < n_frames:
            raise ValueError(f"reanchor_keyframes_json: frame {f} is outside the clip (frames 0-{n_frames - 1}).")
        if f == int(anchor):
            raise ValueError(f"reanchor_keyframes_json: frame {f} is the anchor_frame, which placement_json already "
                             "places; remove that entry.")
        if f in out:
            raise ValueError(f"reanchor_keyframes_json: frame {f} has more than one entry; give each frame one.")
        c = key["corners"]
        try:
            if not isinstance(c, list) or len(c) != 4 or any(len(p) != 2 or isinstance(p[0], bool)
                                                              or isinstance(p[1], bool) for p in c):
                raise TypeError("need 4 points [x, y]")
            arr = np.asarray([[float(p[0]), float(p[1])] for p in c], np.float64)
        except (TypeError, ValueError, IndexError, KeyError) as exc:
            raise ValueError(f"reanchor_keyframes_json: frame {f} 'corners' must be 4 points [x, y] (TL, TR, BR, "
                             f"BL) ({exc}).") from exc
        if not np.isfinite(arr).all():
            raise ValueError(f"reanchor_keyframes_json: frame {f} has a non-finite corner.")
        out[f] = arr
    return out


def _fit_track(anc: np.ndarray, cur: np.ndarray):
    """The tracker's fit (homography from 12 points, else affine; RANSAC 3 px) -> (3x3 or None, inlier bool mask)."""
    if len(cur) >= 12:
        m, inl = cv2.findHomography(anc, cur, cv2.RANSAC, 3.0)
    else:
        m, inl = cv2.estimateAffine2D(anc, cur, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        m = None if m is None else np.vstack([m, [0.0, 0.0, 1.0]])
    if m is None or inl is None or int(inl.sum()) < TRACK_MIN_POINTS:
        return None, None
    return m, inl.ravel().astype(bool)


def _register_to_keyframe(kf, gray: np.ndarray, mat: np.ndarray, lk: Dict[str, Any]):
    """L9.450 #13: match the keyframe's own corners straight into `gray` (Lucas-Kanade started at the positions the
    current track predicts, forward-backward checked) and refit. Returns (matrix, anchor pts, frame pts, median
    shift px between predicted and matched) or None when too few points match."""
    gray_k, pts_k, anc_k = kf
    if pts_k is None or len(pts_k) < TRACK_MIN_POINTS:
        return None
    pred = cv2.perspectiveTransform(anc_k[None].astype(np.float64), np.asarray(mat, np.float64))[0].astype(np.float32)
    p0 = pts_k.reshape(-1, 1, 2)
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(gray_k, gray, p0, pred.reshape(-1, 1, 2).copy(),
                                          flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, gray_k, nxt, p0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
    nxt, back = nxt.reshape(-1, 2), back.reshape(-1, 2)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - pts_k, axis=1) < TRACK_FB_MAX_PX)
    if int(ok.sum()) < TRACK_MIN_POINTS:
        return None
    a, c, p = anc_k[ok], nxt[ok], pred[ok]
    m, keep = _fit_track(a, c)
    if m is None:
        return None
    shift = float(np.median(np.linalg.norm(c[keep] - p[keep], axis=1)))
    return m, a[keep], c[keep], shift


SAM_BOX_GROW = 0.1            # L9.637: the box prompt = the last good quad's bounding box grown 10 % per side
SAM_MIN_PX = 16               # L9.637: a SAM mask (or its prediction) smaller than this is no evidence
SAM_SCALE_RANGE = (0.5, 2.0)  # L9.637: a re-lock that rescales the object more than this is rejected
SAM_MIN_NCC = 0.6             # L9.637 heuristic: the re-locked quad must look like the anchor's (normalised correlation)
_SAM_EXPECTED_ERRORS = (ImportError, OSError, RuntimeError, MemoryError, ValueError)


def _resolve_core_sam3():
    """L9.637: ComfyUI core SAM 3 through the pack's CoreSAM3 helper (mask_matting/segmenters/_core_sam3.py) ->
    (segment(frame_hwc 0..1 float, box [x0, y0, x1, y1]) -> HxW float mask, tag) or (None, plain reason).
    Uses the handle already loaded, else an INSTALLED sam3.1 / sam3 checkpoint (the same lookup as
    _pose_detect_builtin); never downloads."""
    try:
        try:
            from .mask_matting.segmenters import _core_sam3
            from .mask_matting import utils as MMU
        except ImportError:  # pragma: no cover - loaded outside the pack
            from mask_matting.segmenters import _core_sam3  # type: ignore
            from mask_matting import utils as MMU  # type: ignore
        if not _core_sam3.available():
            return None, ("ComfyUI core SAM 3 is not available (core older than 0.39, or C2C_SAM_CORE=0); fell back "
                          "to the keyframe re-anchor")
        core, tag = None, ""
        h = getattr(_core_sam3, "_current", {}).get("handle")
        if h is not None and getattr(h, "loaded", False):
            core, tag = h, str(getattr(h, "tag", "loaded SAM 3"))
        if core is None:
            import os
            for key in ("sam3.1", "sam3"):
                for fname in MMU.rank_sam31_candidates(MMU.list_backend_files(key)):
                    path = MMU.resolve_backend_weight(key, fname)
                    if path and os.path.isfile(path):
                        tag = f"mask_placement/{os.path.basename(path)}"
                        core = _core_sam3.get(tag, path)
                        break
                if core is not None:
                    break
        if core is None:                               # Comfy-Org's file often sits in models/checkpoints
            import os
            import folder_paths
            try:
                names = [f for f in folder_paths.get_filename_list("checkpoints")
                         if "sam3" in os.path.basename(str(f)).lower()]
            except Exception:  # noqa: BLE001 - no checkpoints folder registered
                names = []
            for fname in MMU.rank_sam31_candidates(names):
                path = folder_paths.get_full_path("checkpoints", fname)
                if path and os.path.isfile(path):
                    tag = f"mask_placement/{os.path.basename(path)}"
                    core = _core_sam3.get(tag, path)
                    break
        if core is None:
            return None, ("no SAM 3 / 3.1 checkpoint is installed (models/sam3.1, models/sam3, or a sam3 file in "
                          "models/checkpoints; nothing is downloaded); fell back to the keyframe re-anchor")
    except _SAM_EXPECTED_ERRORS as exc:
        return None, f"core SAM 3 could not load ({type(exc).__name__}: {exc}); fell back to the keyframe re-anchor"

    def segment(frame: np.ndarray, box) -> np.ndarray:
        with torch.no_grad():
            m, _score = core.mask_from_prompts(np.ascontiguousarray(frame, np.float32), [], [], tuple(box))
        return np.asarray(m, np.float32)
    return segment, tag


def _box_of(q: np.ndarray, H: int, W: int, grow: float = SAM_BOX_GROW) -> List[int]:
    """Bounding box [x0, y0, x1, y1] of the quad `q`, grown by `grow` of its size per side, clipped to the frame."""
    q = np.asarray(q, np.float64)
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    gx, gy = (x1 - x0) * grow, (y1 - y0) * grow
    return [int(np.clip(np.floor(x0 - gx), 0, W - 1)), int(np.clip(np.floor(y0 - gy), 0, H - 1)),
            int(np.clip(np.ceil(x1 + gx), 1, W)), int(np.clip(np.ceil(y1 + gy), 1, H))]


def _centroid_area(m: np.ndarray):
    ys, xs = np.nonzero(np.asarray(m) > 0.5)
    if len(xs) < SAM_MIN_PX:
        return None, 0
    return np.asarray([xs.mean(), ys.mean()], np.float64), int(len(xs))


def _in_box(m: np.ndarray, box: List[int]) -> np.ndarray:
    """The part of a SAM mask inside its own prompt box (a box prompt can spill past the box onto a larger object;
    clipping keeps the reference and the re-prompt comparable)."""
    out = np.zeros_like(np.asarray(m, np.float32))
    x0, y0, x1, y1 = box
    out[y0:y1, x0:x1] = np.asarray(m, np.float32)[y0:y1, x0:x1]
    return out


def _quad_ncc(a_gray: np.ndarray, gray: np.ndarray, quad: np.ndarray, mat: np.ndarray) -> float:
    """Normalised cross-correlation between the anchor frame inside the quad and frame t pulled back by `mat` (how
    much the re-locked quad looks like the anchor's). -1 when under half of the quad stays inside frame t."""
    H, W = gray.shape[:2]
    inv = np.linalg.inv(np.asarray(mat, np.float64))
    back = cv2.warpPerspective(gray.astype(np.float32), inv, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    valid = cv2.warpPerspective(np.ones((H, W), np.float32), inv, (W, H), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.5
    region = _quad_region(quad, H, W, grow=0.0) > 0
    sel = region & valid
    if sel.sum() < max(16, 0.5 * region.sum()):
        return -1.0
    a, b = a_gray.astype(np.float32)[sel], back[sel]
    a, b = a - a.mean(), b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-6 else -1.0


def _sam_relock(sam: Dict[str, Any], frames: np.ndarray, t: int, anchor: int, quad: np.ndarray, mat: np.ndarray,
                last_good: Tuple[int, np.ndarray], gray: np.ndarray, verify):
    """L9.637 (experimental): re-prompt SAM on frame t with the last good quad's box and re-lock the placement.
    The anchor frame is segmented once with the anchor quad's box (the reference); both masks are clipped to their own
    prompt box. The reference carried by the drifted matrix is compared with the new mask: centroid shift + uniform
    scale (sqrt of the area ratio) give a similarity correction on top of the drifted matrix (rotation is not
    re-estimated). SAM only re-locates: `verify(matrix)` then matches the anchor frame's own corners into frame t from
    that start (Lucas-Kanade, forward-backward checked, RANSAC refit, as the keyframe re-anchor does); no match = the
    SAM answer is rejected, and so is a re-lock whose quad correlates below SAM_MIN_NCC with the anchor's.
    -> (matrix, anchor pts, frame pts, record) or a plain reason string."""
    H, W = int(frames.shape[1]), int(frames.shape[2])
    seg = sam["segment"]
    q = np.asarray(quad, np.float64)[None]
    if "ref" not in sam:
        _ic_check()
        ref_box = _box_of(q[0], H, W)
        sam["ref"] = _in_box(seg(frames[anchor], ref_box), ref_box)
    lg_frame, lg_mat = last_good
    box = _box_of(cv2.perspectiveTransform(q, np.asarray(lg_mat, np.float64))[0], H, W)
    _ic_check()
    m = _in_box(seg(frames[t], box), box)
    pred = cv2.warpPerspective(sam["ref"], np.asarray(mat, np.float64), (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    c_ref, _ = _centroid_area(sam["ref"])
    c_m, a_m = _centroid_area(m)
    c_p, a_p = _centroid_area(pred)
    if c_ref is None:
        return "SAM found nothing inside the anchor quad's box (no reference mask)"
    if c_m is None:
        return f"SAM found nothing in the box {box}"
    if c_p is None:
        return "the reference mask leaves the frame under the drifted track"
    s = float(np.sqrt(a_m / a_p))
    if not SAM_SCALE_RANGE[0] <= s <= SAM_SCALE_RANGE[1]:
        return f"SAM mask scale {s:.3f} vs the tracked object is outside {list(SAM_SCALE_RANGE)}: not trusted"
    C = (np.asarray([[1, 0, c_m[0]], [0, 1, c_m[1]], [0, 0, 1]], np.float64)
         @ np.diag([s, s, 1.0])
         @ np.asarray([[1, 0, -c_p[0]], [0, 1, -c_p[1]], [0, 0, 1]], np.float64))
    r = verify(C @ np.asarray(mat, np.float64))
    if r is None:
        return (f"the anchor's detail did not match inside the SAM-located quad (SAM shift "
                f"{float(np.linalg.norm(c_m - c_p)):.2f} px, scale {s:.3f}): not trusted")
    new_mat, anc, cur, vshift = r
    ncc = _quad_ncc(_gray_u8(frames[anchor]), gray, quad, new_mat)
    if ncc < SAM_MIN_NCC:
        return (f"the SAM re-lock does not look like the anchor (correlation {ncc:.3f} < {SAM_MIN_NCC}; SAM shift "
                f"{float(np.linalg.norm(c_m - c_p)):.2f} px): not trusted")
    rec = {"frame": int(t), "box": box, "box_from_frame": int(lg_frame),
           "shift_px": round(float(np.linalg.norm(c_m - c_p)), 3), "scale": round(s, 4),
           "verify_shift_px": round(float(vshift), 3), "correlation": round(ncc, 4), "points": int(len(cur))}
    return new_mat, anc, cur, rec


def _drift_step(drift, t, mat, note, anc, cur, acc, gray, quad, kf_mats, keyframe, lk, sam_relock=None):
    """L9.450 #13: one frame of the drift monitor. At a user keyframe: measure the tracked quad against the user's
    corners (report), and in re-anchor mode lock to them. Elsewhere, in re-anchor mode, once the summed FB error since
    the last lock reaches the threshold (or the frame lost its track and holds), match the nearest keyframe straight
    into this frame and refit."""
    if t in drift["keys"]:
        tracked_q = cv2.perspectiveTransform(np.asarray(quad, np.float64)[None], np.asarray(mat, np.float64))[0]
        drift["keyframe_error_px"][str(t)] = round(float(np.linalg.norm(tracked_q - drift["keys"][t], axis=1).mean()),
                                                   3)
        if drift["reanchor"]:
            _, p, a = keyframe(t)
            mat = kf_mats[t]
            if p is not None and len(p):
                anc, cur = a.copy(), p.copy()
            note = f"keyframe (user corners, {0 if p is None else len(p)} pts)"
            drift["reanchored"].append({"frame": int(t), "keyframe": int(t), "shift_px": drift["keyframe_error_px"][
                str(t)], "points": 0 if p is None else int(len(p))})
            acc = 0.0
    elif drift["reanchor"] and (acc >= drift["threshold"] or note.startswith("held")):   # drifted, or lost
        k = min(kf_mats, key=lambda f: (abs(f - t), f))
        if sam_relock is not None and abs(k - t) > drift["sam"]["near"]:   # L9.637: no keyframe near -> ask SAM
            s = sam_relock(t, mat, gray)
            if isinstance(s, str):
                drift["sam_failed"].append({"frame": int(t), "reason": s})
            else:
                mat, anc, cur, rec = s
                rec["drift_est_before_px"] = round(acc, 3)
                drift["sam_reprompts"].append(rec)
                drift["reanchored"].append({"frame": int(t), "keyframe": None, "sam": True,
                                            "shift_px": rec["shift_px"], "points": rec["points"],
                                            "drift_est_before_px": round(acc, 3)})
                note = (f"sam re-anchored (box from frame {rec['box_from_frame']}, {rec['points']} pts, shift "
                        f"{rec['shift_px']:.2f} px, scale {rec['scale']:.3f})")
                drift["drift_est_px"][t] = 0.0
                return mat, note, anc, cur, 0.0
        r = _register_to_keyframe(keyframe(k), gray, mat, lk)
        if r is None:
            drift["reanchor_failed_frames"].append(int(t))
        else:
            mat, anc, cur, shift = r
            note = f"re-anchored (keyframe {k}, {len(cur)} pts, shift {shift:.2f} px)"
            drift["reanchored"].append({"frame": int(t), "keyframe": int(k), "shift_px": round(shift, 3),
                                        "points": int(len(cur)), "drift_est_before_px": round(acc, 3)})
            acc = 0.0
    drift["drift_est_px"][t] = round(acc, 4)
    return mat, note, anc, cur, acc


def object_track_transforms(frames: np.ndarray, anchor: int, quad: np.ndarray,
                            drift: Optional[Dict[str, Any]] = None) -> Tuple[List[np.ndarray], List[str]]:
    """Per frame a 3x3 matrix taking anchor-frame pixels to that frame's pixels (as landmark_transforms), from the
    image content inside the quad: Shi-Tomasi corners tracked frame to frame by pyramidal Lucas-Kanade with a
    forward-backward check, then a RANSAC homography (affine when few points) from their anchor positions. Classic
    OpenCV, no model weights. Frames where too few points survive hold the last transform and say so.

    L9.450 #13 (experimental, opt-in): `drift` = {"reanchor": bool, "threshold": px, "keys": {frame: corners}} turns
    on the drift monitor; it is filled in place with per-frame telemetry. None = exactly the old path.
    L9.637 (experimental, opt-in): drift["sam"] = {"near": frames, "resolve": _resolve_core_sam3} adds a core SAM 3
    re-prompt (box = the last good quad) at drift events with no keyframe within `near` frames; absent = as before."""
    n, H, W = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    anchor = min(max(int(anchor), 0), n - 1)
    eye = np.eye(3)
    mats: List[np.ndarray] = [eye] * n
    status: List[str] = [""] * n
    a_gray = _gray_u8(frames[anchor])
    a_pts = _corners_in(a_gray, _quad_region(quad, H, W))
    if drift is not None:
        drift.update(fb_median_px=[None] * n, drift_est_px=[None] * n, keyframe_error_px={}, reanchored=[],
                     reanchor_failed_frames=[])
        if drift.get("sam") is not None:               # L9.637: only when the SAM re-prompt is on
            drift.update(sam_reprompts=[], sam_failed=[])
    if a_pts is None or len(a_pts) < TRACK_MIN_POINTS:
        return mats, ["held (no trackable detail inside the quad on the anchor frame)"] * n
    status[anchor] = "anchor"
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    q32 = np.asarray(quad, np.float32)[None]
    kf_cache: Dict[int, Any] = {}
    if drift is not None:
        drift["drift_est_px"][anchor] = 0.0
        kf_cache[anchor] = (a_gray, a_pts, a_pts.copy())
        kf_mats = {anchor: eye}
        for f, c in drift["keys"].items():
            kf_mats[f] = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), c.astype(np.float32)).astype(
                np.float64)

    def keyframe(f: int):
        if f not in kf_cache:                          # the keyframe's corners in its user quad, + their anchor coords
            g = _gray_u8(frames[f])
            p = _corners_in(g, _quad_region(drift["keys"][f], H, W))
            a = (None if p is None else
                 cv2.perspectiveTransform(p[None].astype(np.float64), np.linalg.inv(kf_mats[f]))[0].astype(np.float32))
            kf_cache[f] = (g, p, a)
        return kf_cache[f]

    sam_relock = None
    last_good: List[Tuple[int, np.ndarray]] = [(anchor, eye)]
    if drift is not None and drift.get("sam") is not None:     # L9.637 (experimental): SAM re-prompt on drift
        sam = drift["sam"]

        def sam_relock(t: int, mat: np.ndarray, gray: np.ndarray):
            if "segment" not in sam:                   # resolved at the first drift event only (never otherwise)
                seg, tag = sam["resolve"]()
                sam["segment"] = seg
                sam["backend"] = tag if seg is not None else None
                sam["note"] = ("core SAM 3 re-prompts with the last good quad's box when no keyframe is within "
                               f"{sam['near']} frames" if seg is not None else tag)
            if sam["segment"] is None:
                return sam["note"]
            try:
                return _sam_relock(sam, frames, t, anchor, quad, mat, last_good[0], gray,
                                   lambda m0: _register_to_keyframe(keyframe(anchor), gray, m0, lk))
            except _SAM_EXPECTED_ERRORS as exc:
                return f"SAM re-prompt failed ({type(exc).__name__}: {exc})"

    for direction in (1, -1):                         # walk out from the anchor both ways, as landmark_lock does
        _ic_check()  # L9.525: Stop button
        last_good[0] = (anchor, eye)
        prev_mat, prev_gray = eye, a_gray
        anc, cur = a_pts.copy(), a_pts.copy()          # anchor-frame position of each point / its position now
        acc = 0.0                                      # L9.450: summed median FB error since the last lock
        t = anchor + direction
        while 0 <= t < n:
            _ic_check()  # L9.525: Stop button
            gray = _gray_u8(frames[t])
            if len(cur):
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, cur.reshape(-1, 1, 2), None, **lk)
                back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, nxt, None, **lk)
                nxt, back = nxt.reshape(-1, 2), back.reshape(-1, 2)
                fb = np.linalg.norm(back - cur, axis=1)
                ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < TRACK_FB_MAX_PX)
                anc, cur = anc[ok], nxt[ok]
                if drift is not None and ok.any():
                    med = float(np.median(fb[ok]))
                    drift["fb_median_px"][t] = round(med, 4)
                    acc += med
            mat, note = prev_mat, f"held ({len(cur)} tracked points)"
            if len(cur) >= TRACK_MIN_POINTS:
                if len(cur) >= 12:
                    m, inl = cv2.findHomography(anc, cur, cv2.RANSAC, 3.0)
                    kind = "homography"
                else:
                    m, inl = cv2.estimateAffine2D(anc, cur, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                    m = None if m is None else np.vstack([m, [0.0, 0.0, 1.0]])
                    kind = "affine"
                if m is not None and inl is not None and int(inl.sum()) >= TRACK_MIN_POINTS:
                    keep = inl.ravel().astype(bool)
                    anc, cur = anc[keep], cur[keep]
                    mat, note = m, f"tracked ({kind}, {int(keep.sum())} pts)"
            if drift is not None:
                mat, note, anc, cur, acc = _drift_step(drift, t, mat, note, anc, cur, acc, gray, quad, kf_mats,
                                                       keyframe, lk, sam_relock)
                if sam_relock is not None and (acc == 0.0 or acc < drift["threshold"]) and not note.startswith("held"):
                    last_good[0] = (t, mat)            # L9.637: the box for the next SAM re-prompt comes from here
            mats[t], status[t] = mat, note
            if len(cur) < TRACK_RESEED_BELOW and note.startswith("tracked"):
                region = _quad_region(cv2.perspectiveTransform(q32, mat)[0], H, W)
                new = _corners_in(gray, region)
                if new is not None and len(new):
                    back_to_anchor = cv2.perspectiveTransform(new[None], np.linalg.inv(mat))[0].astype(np.float32)
                    anc, cur = np.vstack([anc, back_to_anchor]), np.vstack([cur, new])
            prev_mat, prev_gray = mat, gray
            t += direction
    return mats, status


MESH_MAX_CELLS = 16           # rows / cols of mesh_keyframes_json, each
MESH_INTERPS = ("linear", "smooth")
_MESH_FORMAT = ('{"rows": R, "cols": C, "interp": "linear" | "smooth", "keys": [{"frame": f, "points": [[x, y], '
                '...]}, ...]} with (R+1)*(C+1) points per key, row-major from the top-left')


def _mesh_int(v, name: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or float(v) != int(v):
        raise ValueError(f"mesh_keyframes_json: '{name}' must be a whole number from {lo} to {hi}, got {v!r}. "
                         f"Expected format: {_MESH_FORMAT}.")
    v = int(v)
    if not lo <= v <= hi:
        raise ValueError(f"mesh_keyframes_json: '{name}' must be from {lo} to {hi}, got {v}. "
                         f"Expected format: {_MESH_FORMAT}.")
    return v


def parse_mesh_keyframes(blob: str) -> Optional[Dict[str, Any]]:
    """mesh_keyframes_json -> {"rows", "cols", "interp", "keys": [(frame, points (N,2) float64), ...] sorted by
    frame}, or None for an empty string. Anything malformed raises ValueError naming what is wrong."""
    if not blob or not str(blob).strip():
        return None
    try:
        data = json.loads(blob)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"mesh_keyframes_json is not valid JSON ({exc}). Expected format: {_MESH_FORMAT}. "
                         "Clear the field to use the placement quad.") from exc
    if not isinstance(data, dict):
        raise ValueError(f"mesh_keyframes_json must be a JSON object. Expected format: {_MESH_FORMAT}.")
    rows = _mesh_int(data.get("rows", 1), "rows", 1, MESH_MAX_CELLS)
    cols = _mesh_int(data.get("cols", 1), "cols", 1, MESH_MAX_CELLS)
    interp = data.get("interp", "linear")
    if interp not in MESH_INTERPS:
        raise ValueError(f"mesh_keyframes_json: 'interp' must be one of {list(MESH_INTERPS)}, got {interp!r}.")
    raw_keys = data.get("keys")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise ValueError(f"mesh_keyframes_json needs a non-empty 'keys' list. Expected format: {_MESH_FORMAT}.")
    n_pts = (rows + 1) * (cols + 1)
    keys: List[Tuple[int, np.ndarray]] = []
    seen = set()
    for k_i, key in enumerate(raw_keys):
        if not isinstance(key, dict) or "frame" not in key or "points" not in key:
            raise ValueError(f"mesh_keyframes_json: key #{k_i} must be an object with 'frame' and 'points'. "
                             f"Expected format: {_MESH_FORMAT}.")
        frame = _mesh_int(key["frame"], f"keys[{k_i}].frame", 0, 10 ** 7)
        if frame in seen:
            raise ValueError(f"mesh_keyframes_json: frame {frame} has more than one key; give each frame one key.")
        seen.add(frame)
        pts = key["points"]
        if not isinstance(pts, list) or len(pts) != n_pts:
            got = len(pts) if isinstance(pts, list) else type(pts).__name__
            raise ValueError(f"mesh_keyframes_json: key for frame {frame} has {got} points; a {rows}x{cols} mesh "
                             f"needs exactly {n_pts} ((rows+1)*(cols+1)), row-major from the top-left.")
        try:
            arr = np.asarray([[float(p[0]), float(p[1])] for p in pts], dtype=np.float64)
            if any(len(p) != 2 or isinstance(p[0], bool) or isinstance(p[1], bool) for p in pts):
                raise TypeError("each point is [x, y]")
        except (TypeError, ValueError, IndexError, KeyError) as exc:
            raise ValueError(f"mesh_keyframes_json: key for frame {frame} has a point that is not two numbers "
                             f"[x, y] ({exc}).") from exc
        if not np.isfinite(arr).all():
            raise ValueError(f"mesh_keyframes_json: key for frame {frame} has a non-finite coordinate.")
        keys.append((frame, arr))
    keys.sort(key=lambda kv: kv[0])
    return {"rows": rows, "cols": cols, "interp": interp, "keys": keys}


def mesh_points_at(keys: List[Tuple[int, np.ndarray]], i: int, interp: str = "linear") -> np.ndarray:
    """The mesh points for output frame i: hold the first key before it, the last after it, and between keys a and b
    interpolate every point with t = (i - fa) / (fb - fa) (smooth: t*t*(3-2t))."""
    if interp not in MESH_INTERPS:
        raise ValueError(f"mesh interp must be one of {list(MESH_INTERPS)}, got {interp!r}.")
    if i <= keys[0][0]:
        return keys[0][1].copy()
    if i >= keys[-1][0]:
        return keys[-1][1].copy()
    for (fa, pa), (fb, pb) in zip(keys[:-1], keys[1:]):
        if fa <= i <= fb:
            t = (i - fa) / float(fb - fa)
            if interp == "smooth":
                t = t * t * (3.0 - 2.0 * t)
            return pa + (pb - pa) * t
    return keys[-1][1].copy()                        # unreachable for sorted keys


def mesh_boundary(points: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """The outline of a row-major (rows+1)x(cols+1) point grid: top L->R, right T->B, bottom R->L, left B->T."""
    g = np.asarray(points).reshape(rows + 1, cols + 1, 2)
    return np.concatenate([g[0, :], g[1:, -1], g[-1, -2::-1], g[-2:0:-1, 0]], axis=0)


def mesh_warp(src: np.ndarray, points: np.ndarray, rows: int, cols: int, W: int, H: int) -> np.ndarray:
    """Warp `src` (sh x sw [x C]) onto a rows x cols grid of destination points (row-major from the top-left,
    (rows+1)*(cols+1) of them, frame pixels) by inverse mapping: per cell the homography from the destination cell
    quad to the matching source cell, its pixels rasterised with fillPoly, then one cv2.remap (bilinear, outside = 0).
    """
    sh, sw = int(src.shape[0]), int(src.shape[1])
    g = np.asarray(points, np.float64).reshape(rows + 1, cols + 1, 2)
    map_x = np.full((H, W), -1.0, np.float32)
    map_y = np.full((H, W), -1.0, np.float32)
    for r in range(rows):
        for c in range(cols):
            dst = np.asarray([g[r, c], g[r, c + 1], g[r + 1, c + 1], g[r + 1, c]], np.float64)   # TL,TR,BR,BL
            area = 0.5 * abs(float(np.dot(dst[:, 0], np.roll(dst[:, 1], 1)) - np.dot(dst[:, 1], np.roll(dst[:, 0], 1))))
            if area < 1e-6:
                continue                                 # a collapsed cell covers no pixels
            srcq = np.asarray([[c / cols * sw, r / rows * sh], [(c + 1) / cols * sw, r / rows * sh],
                               [(c + 1) / cols * sw, (r + 1) / rows * sh], [c / cols * sw, (r + 1) / rows * sh]],
                              np.float32)
            Hc = cv2.getPerspectiveTransform(dst.astype(np.float32), srcq).astype(np.float64)
            verts = np.round(dst).astype(np.int32)
            x0, y0 = max(0, int(verts[:, 0].min())), max(0, int(verts[:, 1].min()))
            x1, y1 = min(W, int(verts[:, 0].max()) + 1), min(H, int(verts[:, 1].max()) + 1)
            if x1 <= x0 or y1 <= y0:
                continue                                 # the cell lies outside the frame
            cell = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(cell, [(verts - np.asarray([x0, y0], np.int32)).reshape(-1, 1, 2)], 1)
            ys, xs = np.nonzero(cell)
            if not len(ys):
                continue
            ys, xs = ys + y0, xs + x0
            v = Hc @ np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(len(xs))])
            ok = np.abs(v[2]) > 1e-12
            w = np.where(ok, v[2], 1.0)
            map_x[ys, xs] = np.where(ok, v[0] / w, -1.0).astype(np.float32)
            map_y[ys, xs] = np.where(ok, v[1] / w, -1.0).astype(np.float32)
    return cv2.remap(src.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


def _fit_batch_hw(arr: np.ndarray, B: int, H: int, W: int, name: str, notes: List[str]) -> np.ndarray:
    """(B',H',W') float -> (B,H,W): bilinear resize when the size differs, B'=1 broadcasts, B'<B holds its last
    frame, B'>B keeps the first B. Size / length fixes are noted."""
    if arr.shape[1:] != (H, W):
        notes.append(f"{name} resized from {arr.shape[2]}x{arr.shape[1]} to {W}x{H} (bilinear).")
        arr = np.stack([cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR) for a in arr])
    if arr.shape[0] == 1 and B > 1:
        arr = np.repeat(arr, B, axis=0)
    elif arr.shape[0] < B:
        notes.append(f"{name} has {arr.shape[0]} frame(s) for {B}; its last frame is held.")
        arr = np.concatenate([arr, np.repeat(arr[-1:], B - arr.shape[0], axis=0)], axis=0)
    return np.clip(arr[:B].astype(np.float32), 0.0, 1.0)


def _depth_np(d) -> np.ndarray:
    """IMAGE (B,H,W,C) -> (B,H,W) channel mean, float 0..1."""
    arr = d.detach().cpu().float().numpy() if hasattr(d, "detach") else np.asarray(d, np.float32)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4 or arr.shape[0] < 1:
        raise ValueError(f"depth_map must be an IMAGE (B,H,W,C); got shape {tuple(arr.shape)}. Wire a depth image "
                         "(e.g. from a depth estimator).")
    return np.clip(arr.astype(np.float32).mean(axis=-1), 0.0, 1.0)


def _tight_bbox(alpha: np.ndarray, thresh: float = 0.02) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(alpha > thresh)
    if len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _check_scale(scale: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """L9.463 P1: None when the stretch is off (the old code path, untouched); else the validated settings."""
    if scale is None:
        return None
    mode = str(scale.get("mode", "off"))
    if mode not in SCALE_MODES:
        raise ValueError(f"MaskPlacementMEC: scale_mode '{mode}' is unknown; use one of {list(SCALE_MODES)}.")
    if mode == "off":
        return None
    out = dict(scale, mode=mode)
    for k in ("along", "across"):
        v = float(scale.get(k, 1.0))
        if not (0.25 <= v <= 4.0) or not np.isfinite(v):
            raise ValueError(f"MaskPlacementMEC: scale_{k} = {v} is outside 0.25-4.0.")
        out[k] = v
    anchor = str(scale.get("anchor", "centre"))
    if anchor not in SCALE_ANCHORS:
        raise ValueError(f"MaskPlacementMEC: scale_anchor '{anchor}' is unknown; use one of {list(SCALE_ANCHORS)}.")
    out["anchor"] = anchor
    out["vacated"] = bool(scale.get("vacated", False))
    if mode == SCALE_MODES[2] and scale.get("pose") is None:
        raise ValueError("MaskPlacementMEC: scale_mode 'pose (joints)' needs the pose_keypoints input wired (a pose "
                         "estimator on the source image). Or use 'spine (medial axis)'.")
    return out


def _stretch_cutout(alpha: np.ndarray, rgb: Optional[np.ndarray], scale: Dict[str, Any], crop_xy: Tuple[int, int],
                    pad: bool = True, src_hw: Optional[Tuple[int, int]] = None):
    """L9.463 P1: MLS-rigid stretch of the cut-out. Returns (alpha', rgb', (ox, oy), info): the crop pixel (x, y)
    lives at (x + ox, y + oy) of the new canvas. pad=False keeps the crop size (mesh mode: clipped)."""
    from . import _mask_deform as md
    sh, sw = alpha.shape
    if scale["mode"] == md.SCALE_MODES[1]:
        sp = md.spine_coords(alpha)
        src, dst = md.spine_handles(sp, scale["along"], scale["across"], scale["anchor"])
        info: Dict[str, Any] = {"mode": "spine", "spine_length_px": round(sp["length"], 2),
                                "spine_length_after_px": round(sp["length"] * scale["along"], 2)}
    else:
        factors = md.parse_pose_scale(scale.get("pose_json", ""), scale["along"])
        fh, fw = src_hw if src_hw else (sh, sw)
        j = md.pose_joints(scale["pose"], fw, fh)
        j = {k: v - np.asarray(crop_xy, np.float64) for k, v in j.items()}    # source px -> crop px
        src, dst, nj = md.pose_handles(j, factors, scale["anchor"])
        info = {"mode": "pose", "joints": nj, "factors": factors}
    info.update({"along": scale["along"], "across": scale["across"], "anchor": scale["anchor"],
                 "handles": int(len(src))})
    pts, rows, cols = md.mls_grid(src, dst, sh, sw)
    ox = oy = 0
    Wc, Hc = sw, sh
    if pad:
        ys, xs = np.nonzero(alpha > 0.02)
        ext = md.mls_rigid(np.stack([xs, ys], 1).astype(np.float64)[::max(1, len(xs) // 20000)], src, dst)
        ext = np.concatenate([ext, pts], 0)
        x0, y0 = np.floor(ext.min(0)) - 2
        x1, y1 = np.ceil(ext.max(0)) + 2
        ox, oy = int(max(0.0, -x0)), int(max(0.0, -y0))
        Wc, Hc = int(max(sw, x1) + ox), int(max(sh, y1) + oy)
        lim = 8 * max(sw, sh, 64)
        Wc, Hc = min(Wc, lim), min(Hc, lim)
        pts = pts + np.asarray([ox, oy], np.float64)
    else:
        info["note"] = "mesh_keyframes_json is set: the stretch stays inside the source crop (clipped at its edge)"
    a = np.clip(mesh_warp(alpha.astype(np.float32), pts, rows, cols, Wc, Hc), 0.0, 1.0)
    r = mesh_warp(rgb.astype(np.float32), pts, rows, cols, Wc, Hc) if rgb is not None else None
    info["grid"] = [rows, cols]
    info["area_ratio"] = round(float(a.sum() / max(float(alpha.sum()), 1e-9)), 4)
    return a, r, (ox, oy), info


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class MaskPlacementMEC:
    DESCRIPTION = (
        "Universal mask placement: source an alpha (wire a mask, or give a text "
        "prompt + SAM model and it segments the object for you), place it with a "
        "draggable 4-corner perspective quad, and propagate across the video. "
        "track_mode landmark_lock follows wired landmarks (POSE_KEYPOINT, e.g. Face Landmarks (Facepoints) or "
        "DWPose) frame by frame; object_track follows the image content inside the quad (feature tracking, no "
        "model). How-to: docs/mask-placement.md."
    )

    @classmethod
    def INPUT_TYPES(cls):
        gdino_models = ["none"]
        try:
            from .sam_mask_generator import MODEL_REGISTRY  # type: ignore
            for name, reg in MODEL_REGISTRY.items():
                if reg.get("family") == "groundingdino":
                    gdino_models.append(name)
        except Exception:  # noqa: BLE001 — SAM stack optional for BYO-mask use
            pass
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Video frames or a single still (B,H,W,3)."}),
                "prompt": ("STRING", {"default": "", "multiline": False,
                    "tooltip": "What to cut out, e.g. 'dog', 'car', 'mouth'. Needs sam_model "
                               "(+ a GroundingDINO model) wired. Ignored when source_mask is wired."}),
                "grounding_model": (gdino_models, {"default": gdino_models[-1] if len(gdino_models) > 1 else "none",
                    "tooltip": "GroundingDINO model for text->box grounding (same list as SAM Mask Generator)."}),
                "track_mode": (["static", "object_track", "landmark_lock", "auto"], {"default": "static",
                    "tooltip": "How the placement follows the video. static: same place every frame. "
                               "landmark_lock: follows the wired `landmarks` (face or body points nearest the "
                               "quad). object_track: follows the image content inside the quad (feature tracking, no model; "
                               "frames with too little detail hold and `info` says so). auto: landmark_lock when "
                               "landmarks are wired, else static."}),
                "anchor_frame": ("INT", {"default": 0, "min": 0, "max": 99999,
                    "tooltip": "The frame the quad was placed on (and segmented from, when using prompt "
                               "without ref_image)."}),
                "placement_json": ("STRING", {"default": "", "multiline": True,
                    "tooltip": "Editor-owned: {\"corners\":[[x,y]x4 TL,TR,BR,BL], \"feather\":px} in "
                               "anchor-frame pixel coords. Empty = centered 60%-size quad."}),
                "feather_px": ("INT", {"default": 6, "min": 0, "max": 128,
                    "tooltip": "Edge feather (Gaussian, px) applied to the placed alpha. "
                               "placement_json's feather wins when present."}),
            },
            "optional": {
                "source_mask": ("MASK", {"tooltip": "BYO alpha (e.g. SAM Mask Generator / matting output). "
                                                     "Skips prompt segmentation entirely."}),
                "source_image": ("IMAGE", {"tooltip": "RGB that source_mask cuts out of (for the placed_rgb "
                                                       "output). When absent, the mask is placed without pixels."}),
                "ref_image": ("IMAGE", {"tooltip": "Segment the prompt from THIS image instead of the video's "
                                                    "anchor frame (e.g. a photo of the dog you want)."}),
                "sam_model": ("SAM_MODEL", {"tooltip": "From SAM Model Loader — needed only for prompt-based "
                                                        "segmentation."}),
                # L7.97 (owner 2026-10-12): appended last; off = never download
                "allow_download": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Download the grounding model for a text prompt if it is not installed. Off: an installed copy is used wherever it is.",
                }),
                # L9.39 row 7: appended last (a socket, not a widget: saved widget values keep their slots)
                "landmarks": ("POSE_KEYPOINT", {"tooltip": "Per-frame landmarks (OpenPose JSON) for track_mode "
                                                           "landmark_lock / auto, e.g. from Face Landmarks "
                                                           "(Facepoints) or a DWPose estimator. One entry per "
                                                           "frame, pixel coordinates."}),
                # L9.172 (spec item 83): appended last, after A28 (APPENDED_AFTER_A28); every default = as before
                "mesh_keyframes_json": ("STRING", {"default": "", "multiline": True,
                    "tooltip": "Animated mesh warp. Empty = the placement quad, exactly as before. JSON "
                               "{\"rows\":R,\"cols\":C,\"interp\":\"linear\"|\"smooth\",\"keys\":[{\"frame\":f,"
                               "\"points\":[[x,y],...]}]}: R and C 1-16 (default 1), each key (R+1)*(C+1) points "
                               "ROW-MAJOR from the top-left in frame pixels - a 1x1 mesh is TL,TR,BL,BR (placement_json "
                               "is TL,TR,BR,BL). Frames before the first key hold it, after the last hold it, between "
                               "keys each point is interpolated (smooth = ease in/out). The source cut-out is split "
                               "into the same grid and each cell is warped onto its mesh cell. Replaces the quad for "
                               "warping; with landmark_lock / object_track the quad still drives tracking and each "
                               "frame's mesh is moved by that frame's tracking transform."}),
                "occlusion_mask": ("MASK", {"tooltip": "Things in FRONT of the placement: the placed alpha is "
                                                         "multiplied by (1 - this mask). Resized (bilinear) to the "
                                                         "frames when needed; one frame applies to all, a shorter "
                                                         "batch holds its last frame."}),
                "depth_map": ("IMAGE", {"tooltip": "Depth image (channel mean used, 0..1). Pixels nearer than "
                                                   "placement_depth occlude the placement. Same resize / batch "
                                                   "rules as occlusion_mask; combined with it by maximum."}),
                "placement_depth": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Depth of the placed object on the depth_map's 0..1 'nearness' scale: pixels with "
                               "nearness above this are in front of it and hide it."}),
                "depth_near_is_white": ("BOOLEAN", {"default": True,
                    "tooltip": "On: white (1) in depth_map is near (Depth Anything / MiDaS style). Off: white is far "
                               "(nearness = 1 - depth)."}),
                "depth_softness": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 0.5, "step": 0.005,
                    "tooltip": "Width of the depth edge: occluder = clamp((nearness - placement_depth) / softness + "
                               "0.5, 0, 1). 0 = hard step (nearness > placement_depth)."}),
                # L9.463 P1: appended last; scale_mode 'off' = exactly as before
                "scale_mode": (list(SCALE_MODES), {"default": "off",
                    "tooltip": "Shape-aware stretch of the cut-out before it is placed (image and mask together, "
                               "the same on every frame). off = as before. spine = along the mask's medial axis "
                               "(snake, tail, arm): length x scale_along, thickness x scale_across. pose = bones "
                               "of pose_keypoints scaled (taller person: legs, not the head)."}),
                "scale_along": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.01,
                    "tooltip": "Length factor along the spine (pose: the default factor of every bone group)."}),
                "scale_across": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.01,
                    "tooltip": "Thickness factor across the spine (spine mode only). 1 = keep the width."}),
                "scale_anchor": (list(SCALE_ANCHORS), {"default": "centre",
                    "tooltip": "The point that stays put: spine start / end / centre. Pose: head / lower foot / "
                               "mid-hip."}),
                "pose_keypoints": ("POSE_KEYPOINT", {"tooltip": "pose mode: OpenPose-18 body joints of the SOURCE "
                                                                "image (the one source_mask cuts from); the first "
                                                                "frame and first person are used."}),
                "pose_scale_json": ("STRING", {"default": "",
                    "tooltip": "pose mode: per-group factors, e.g. {\"legs\": 1.15}. Groups: head, arms, torso, "
                               "legs, all. Missing groups use scale_along."}),
                "include_vacated": ("BOOLEAN", {"default": False,
                    "tooltip": "Add the un-stretched placement to `masks` too (union), so an inpaint also "
                               "regenerates the background the stretch uncovered."}),
                # L9.463 P2: appended last; z_order_mode 'scalar (as before)' = exactly as before
                "object_masks": ("MASK", {"tooltip": "Other objects of the shot (hand, snake...), stacked by object: "
                                                     "K x frames masks (object 0 frames 0..B-1, then object 1...). "
                                                     "Their order against the placement is set by z_order_mode; "
                                                     "contact_region shows where they touch the placement."}),
                "z_order_mode": (list(Z_ORDER_MODES), {"default": "scalar (as before)",
                    "tooltip": "scalar = as before (occlusion_mask / depth_map vs placement_depth). per-frame depth "
                               "= each object is in front of or behind the placement per frame, decided by "
                               "depth_map nearness only where they touch (z_keys_json still wins). manual keys = "
                               "only z_keys_json (objects start behind the placement)."}),
                "z_keys_json": ("STRING", {"default": "",
                    "tooltip": "Manual order keys, held until the next key: {\"41\": [[\"0\", \"placement\"]]} = "
                               "object 0 over the placement from frame 41; [\"placement\", \"0\"] = placement on top; "
                               "[\"auto\", \"0\"] = back to the depth decision. Keys always win."}),
                "contact_band_px": ("INT", {"default": 12, "min": 0, "max": 256, "step": 1,
                    "tooltip": "Contact band radius in pixels: the order is judged, and contact_region drawn, where "
                               "the placement and an object are within this distance."}),
                "z_hysteresis_frames": ("INT", {"default": 3, "min": 1, "max": 120, "step": 1,
                    "tooltip": "A depth flip must hold this many touching frames in a row before the order switches "
                               "(stops flicker when both are at nearly the same depth)."}),
                # L9.537 Phase 2: appended last; every default = exactly as before
                "track_points": (list(TRACK_POINT_MODES), {"default": TRACK_POINT_MODES[0],
                    "tooltip": "Match-move from track points (wins over track_mode on a clip). quad (as before) = "
                               "track_mode decides. 1-point = position only; 2-point = position + scale + rotation; "
                               "4-point = corner pin (homography). Each point follows the image detail in a small "
                               "window (Lucas-Kanade, no model); a lost point holds and info says so."}),
                "track_points_json": ("STRING", {"default": "",
                    "tooltip": "Track points [[x, y], ...] in anchor-frame pixels (1, 2 or 4 of them). Empty = from "
                               "the quad: its centre (1), TL + BR corners (2), all 4 corners (4)."}),
                "track_window_px": ("INT", {"default": 31, "min": 7, "max": 201, "step": 2,
                    "tooltip": "Size of the square window of detail each track point follows (px)."}),
                "animation_keys_json": ("STRING", {"default": "", "multiline": True,
                    "tooltip": "Relative animation on top of the track (or the static placement). Empty = none. "
                               "{\"keys\": [{\"frame\": f, \"dx\": px, \"dy\": px, \"scale\": 1.0, \"rot\": "
                               "degrees, \"ease\": \"linear\"|\"ease_in\"|\"ease_out\"|\"ease_in_out\"|\"hold\"}]}. "
                               "Scale/rot are about the placement's centre; the ease of a key shapes the move to the "
                               "next key; frames outside the keys hold the nearest key."}),
                # L9.450 #13: appended last; drift_monitor 'off' = exactly as before
                "drift_monitor": (list(DRIFT_MODES), {"default": DRIFT_MODES[0],
                    "tooltip": "EXPERIMENTAL, track_mode object_track only. off = as before. report = per-frame drift "
                               "telemetry in `info` (median forward-backward error, its sum since the last lock, and "
                               "the error against each reanchor_keyframes_json keyframe). report + re-anchor = also "
                               "lock to the user's corners on each keyframe, and when the summed error reaches "
                               "drift_threshold_px, or the track is lost (held frame), re-match the nearest keyframe "
                               "(or the anchor) straight into that frame. No model; a SAM re-prompt is not part of "
                               "it."}),
                "drift_threshold_px": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 100.0, "step": 0.1,
                    "tooltip": "report + re-anchor: re-match the nearest keyframe once the summed per-frame median "
                               "forward-backward error since the last lock reaches this many pixels (an estimate of "
                               "accumulated drift, not a measurement). 0 = every frame."}),
                "reanchor_keyframes_json": ("STRING", {"default": "", "multiline": True,
                    "tooltip": "Extra user keyframes for the drift monitor: [{\"frame\": f, \"corners\": [[x, y] x4 "
                               "TL, TR, BR, BL]}] in that frame's pixels (the anchor frame is placement_json's). "
                               "Empty = the anchor frame only."}),
                # L9.637: appended last; drift_sam_reprompt False = exactly as before
                "drift_sam_reprompt": ("BOOLEAN", {"default": False,
                    "tooltip": "EXPERIMENTAL (no quality claim), drift_monitor 'report + re-anchor' with track_mode "
                               "object_track only. When the drift threshold is reached (or the track is lost) and "
                               "no keyframe (the anchor or reanchor_keyframes_json) lies within "
                               "drift_sam_keyframe_near frames, ComfyUI core SAM 3 is prompted with the last good "
                               "quad's box on that frame; the mask moves the placement (position + scale) and "
                               "the anchor frame's detail must then match there (else SAM's answer is rejected). Uses an installed SAM 3 / 3.1 checkpoint "
                               "(models/sam3.1, models/sam3 or models/checkpoints) and never downloads; none installed = the keyframe "
                               "re-anchor as before, and `info` says so. One SAM pass per re-prompt (slow on CPU)."}),
                "drift_sam_keyframe_near": ("INT", {"default": 5, "min": 0, "max": 99999,
                    "tooltip": "drift_sam_reprompt: a keyframe within this many frames of the drifted frame is "
                               "re-matched as before instead of asking SAM."}),
                # L7.66: the SAM model dropdown (appended LAST; "none" = as before)
                _sam_choice.INPUT: _sam_choice.spec("text prompt", "allow_download"),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "IMAGE", "STRING", "MASK", "MASK", "IMAGE", "MASK")
    RETURN_NAMES = ("masks", "placed_rgb", "overlay_preview", "info", "occluder", "contact_region", "placed_plate",
                    "tracked_mask")
    OUTPUT_TOOLTIPS = (
        "Per-frame placed alpha (B,H,W float 0..1). Feed to inpaint/composite.",
        "Per-frame RGB of the placed source pixels over black (use with `masks` to composite).",
        "Frames with the placement tinted + quad drawn — visual verification.",
        "JSON: source mode, quad, per-frame status, and which tracking actually ran.",
        "The occluder applied to `masks` (B,H,W 0..1): max of occlusion_mask and the depth_map test; all zeros "
        "when neither is wired. `masks` = placed alpha x (1 - occluder); placed_rgb is not changed.",
        "Where the placement and each object_masks object touch (dilated intersection, contact_band_px); all zeros "
        "without object_masks. Use it as the inpaint mask to regenerate only the grip.",
        "The input frames with placed_rgb composited over them by `masks` (holdout applied): plate x (1 - masks) + "
        "placed_rgb x masks. Without source pixels it is the plate unchanged.",
        "The tracked placement alpha BEFORE the occluder holdout (B,H,W 0..1); `masks` = this x (1 - occluder).",
    )
    FUNCTION = "execute"
    CATEGORY = "MEC/Masking"

    # ── mask sourcing ────────────────────────────────────────────────
    def _source_alpha(self, images_np, prompt, grounding_model, anchor_frame,
                      source_mask, source_image, ref_image, sam_model):
        """Returns (alpha HxW float, rgb HxWx3 float or None, mode string)."""
        if source_mask is not None:
            alpha = _to_np_mask(source_mask)[0]
            rgb = None
            if source_image is not None:
                si = _to_np_image(source_image)[0]
                if si.shape[:2] == alpha.shape:
                    rgb = si
                else:
                    log.warning("source_image size %s != source_mask %s — placing mask only.",
                                si.shape[:2], alpha.shape)
            return alpha, rgb, "byo_mask"

        if prompt and prompt.strip():
            if sam_model is None:
                raise ValueError(
                    "MaskPlacementMEC: a text prompt needs a SAM model: pick one in 'sam_model_name' (or wire "
                    "'sam_model'). Or wire 'source_mask' directly."
                )
            from .sam_mask_generator import SAMMaskGeneratorMEC  # delegated, not duplicated
            if ref_image is not None:
                seg_src = _to_np_image(ref_image)[0]
                seg_tensor = torch.from_numpy(seg_src[None])
            else:
                idx = min(int(anchor_frame), images_np.shape[0] - 1)
                seg_src = images_np[idx]
                seg_tensor = torch.from_numpy(seg_src[None])
            gen = SAMMaskGeneratorMEC()
            result = gen.generate(
                sam_model=sam_model, image=seg_tensor,
                points_json="[]", bbox_json="",
                text_prompt=str(prompt), negative_text_prompt="",
                grounding_model=str(grounding_model),
                text_threshold=0.25, text_box_threshold=0.3,
                multimask_output=True, mask_index=0, score_threshold=0.0,
                apply_bbox_crop=False, refine_iterations=2,
                auto_negative_points=False, edge_refine="guided", edge_radius=8,
            )
            alpha = _to_np_mask(result[0])[0]
            return alpha, seg_src, "prompt_segmentation"

        raise ValueError(
            "MaskPlacementMEC has no mask source: wire 'source_mask', or give a "
            "text 'prompt' + 'sam_model' (+ optionally 'ref_image')."
        )

    @classmethod
    def VALIDATE_INPUTS(cls, sam_model_name=_sam_choice.NONE):
        return _sam_choice.validate(sam_model_name)

    # ── main ─────────────────────────────────────────────────────────
    def execute(self, images, prompt, grounding_model, track_mode, anchor_frame,
                placement_json, feather_px,
                source_mask=None, source_image=None, ref_image=None, sam_model=None, allow_download=False,
                landmarks=None, mesh_keyframes_json="", occlusion_mask=None, depth_map=None, placement_depth=0.5,
                depth_near_is_white=True, depth_softness=0.02, scale_mode="off", scale_along=1.0, scale_across=1.0,
                scale_anchor="centre", pose_keypoints=None, pose_scale_json="", include_vacated=False,
                object_masks=None, z_order_mode="scalar (as before)", z_keys_json="", contact_band_px=12,
                z_hysteresis_frames=3, track_points=TRACK_POINT_MODES[0], track_points_json="",
                track_window_px=31, animation_keys_json="", drift_monitor=DRIFT_MODES[0], drift_threshold_px=2.0,
                reanchor_keyframes_json="", drift_sam_reprompt=False, drift_sam_keyframe_near=5,
                sam_model_name=_sam_choice.NONE):
        scale = {"mode": scale_mode, "along": scale_along, "across": scale_across, "anchor": scale_anchor,
                 "pose": pose_keypoints, "pose_json": pose_scale_json, "vacated": include_vacated,
                 # L9.463 P2 rides along in the same dict (no positional signature change)
                 "z": {"objects": object_masks, "mode": z_order_mode, "keys": z_keys_json,
                       "band": contact_band_px, "hyst": z_hysteresis_frames},
                 # L9.537 Phase 2 rides along too
                 "p2": {"points": track_points, "points_json": track_points_json, "window": track_window_px,
                        "anim": animation_keys_json},
                 # L9.450 #13 rides along too
                 "drift": {"mode": drift_monitor, "threshold": drift_threshold_px, "keys": reanchor_keyframes_json,
                           # L9.637 rides along too
                           "sam": drift_sam_reprompt, "sam_near": drift_sam_keyframe_near},
                 # L7.66 rides along too: the dropdown is loaded only when the prompt path runs
                 "sam_pick": (sam_model_name, allow_download)}
        from ._download_policy import allow_downloads
        with allow_downloads(allow_download):
            return self._execute_guarded(images, prompt, grounding_model, track_mode, anchor_frame, placement_json,
                                         feather_px, source_mask, source_image, ref_image, sam_model, landmarks,
                                         mesh_keyframes_json, occlusion_mask, depth_map, placement_depth,
                                         depth_near_is_white, depth_softness, scale)

    def _execute_guarded(self, images, prompt, grounding_model, track_mode, anchor_frame,
                         placement_json, feather_px,
                         source_mask=None, source_image=None, ref_image=None, sam_model=None, landmarks=None,
                         mesh_keyframes_json="", occlusion_mask=None, depth_map=None, placement_depth=0.5,
                         depth_near_is_white=True, depth_softness=0.02, scale=None):
        # A22 L9.136: this was a second _execute_impl, so the later definition replaced it and the cv2 check and
        # no_grad never ran (without cv2: an AttributeError on None).
        if not _CV2_OK:
            raise RuntimeError("MaskPlacementMEC needs opencv-python (cv2) installed.")
        with torch.no_grad():
            return self._execute_impl(
                images, prompt, grounding_model, track_mode, anchor_frame,
                placement_json, feather_px, source_mask, source_image,
                ref_image, sam_model, landmarks, mesh_keyframes_json, occlusion_mask, depth_map, placement_depth,
                depth_near_is_white, depth_softness, scale,
            )

    def _execute_impl(self, images, prompt, grounding_model, track_mode, anchor_frame,
                      placement_json, feather_px,
                      source_mask, source_image, ref_image, sam_model, landmarks=None,
                      mesh_keyframes_json="", occlusion_mask=None, depth_map=None, placement_depth=0.5,
                      depth_near_is_white=True, depth_softness=0.02, scale=None):
        mesh = parse_mesh_keyframes(mesh_keyframes_json)     # L9.172: malformed -> ValueError before any work
        zcfg = (scale or {}).pop("z", None) if isinstance(scale, dict) else None
        p2 = (scale or {}).pop("p2", None) if isinstance(scale, dict) else None
        sam_pick = (scale or {}).pop("sam_pick", None) if isinstance(scale, dict) else None
        dcfg = (scale or {}).pop("drift", None) if isinstance(scale, dict) else None
        dcfg = dcfg or {"mode": DRIFT_MODES[0], "threshold": 2.0, "keys": ""}
        if dcfg["mode"] not in DRIFT_MODES:
            raise ValueError(f"MaskPlacementMEC: drift_monitor '{dcfg['mode']}' is unknown; use one of "
                             f"{list(DRIFT_MODES)}.")
        p2 = p2 or {"points": TRACK_POINT_MODES[0], "points_json": "", "window": 31, "anim": ""}
        if p2["points"] not in TRACK_POINT_MODES:
            raise ValueError(f"MaskPlacementMEC: track_points '{p2['points']}' is unknown; use one of "
                             f"{list(TRACK_POINT_MODES)}.")
        anim = parse_animation_keys(p2["anim"])              # L9.537: malformed -> ValueError before any work
        if zcfg is not None and zcfg["mode"] not in Z_ORDER_MODES:
            raise ValueError(f"MaskPlacementMEC: z_order_mode '{zcfg['mode']}' is unknown; use one of "
                             f"{list(Z_ORDER_MODES)}.")
        scale = _check_scale(scale)                          # L9.463 P1: bad values -> ValueError before any work
        images_np = _to_np_image(images)
        B, H, W = images_np.shape[0], images_np.shape[1], images_np.shape[2]
        drift: Optional[Dict[str, Any]] = None
        drift_info: Optional[Dict[str, Any]] = None
        if dcfg["mode"] != DRIFT_MODES[0]:            # L9.450 #13: malformed -> ValueError before any work
            thr = float(dcfg["threshold"])
            if not np.isfinite(thr) or thr < 0:
                raise ValueError(f"MaskPlacementMEC: drift_threshold_px must be 0 or more, got {dcfg['threshold']}.")
            drift = {"reanchor": dcfg["mode"] == DRIFT_MODES[2], "threshold": thr,
                     "keys": parse_reanchor_keyframes(dcfg["keys"], B, min(max(int(anchor_frame), 0), B - 1))}
        elif str(dcfg["keys"] or "").strip():
            drift_info = {"mode": "off", "note": "reanchor_keyframes_json is set but drift_monitor is off: not used."}
        sam_unused: Optional[Dict[str, Any]] = None
        if dcfg.get("sam", False):                    # L9.637: malformed -> ValueError before any work
            near = dcfg.get("sam_near", 5)
            if isinstance(near, bool) or not isinstance(near, (int, float, np.integer, np.floating)) or \
                    not np.isfinite(float(near)) or float(near) < 0 or float(near) != int(near):
                raise ValueError(f"MaskPlacementMEC: drift_sam_keyframe_near must be a whole number, 0 or more, got "
                                 f"{near!r}.")
            if drift is not None and drift["reanchor"]:
                drift["sam"] = {"near": int(near), "resolve": _resolve_core_sam3}
            else:
                sam_unused = {"enabled": False, "note": "drift_sam_reprompt needs drift_monitor 'report + re-anchor' "
                                                        f"(this run: '{dcfg['mode']}'): not used."}
                if drift is None:
                    drift_info = {**(drift_info or {"mode": "off"}), "sam_reprompt": sam_unused}

        if sam_pick and source_mask is None and str(prompt or "").strip():       # L7.66
            sam_model = _sam_choice.pick(self, sam_model, *sam_pick)
        alpha_src, rgb_src, source_mode = self._source_alpha(
            images_np, prompt, grounding_model, anchor_frame,
            source_mask, source_image, ref_image, sam_model,
        )

        # Tight-crop the source so the quad maps the OBJECT, not dead space.
        bb = _tight_bbox(alpha_src)
        if bb is None:
            raise ValueError(
                "MaskPlacementMEC: the source mask is empty — nothing to place. "
                "Check the prompt/threshold or the wired mask."
            )
        sx1, sy1, sx2, sy2 = bb
        alpha_crop = alpha_src[sy1:sy2, sx1:sx2]
        rgb_crop = rgb_src[sy1:sy2, sx1:sx2] if rgb_src is not None else None
        sh, sw = alpha_crop.shape
        quad_rect = np.asarray([[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32)
        scale_info: Optional[Dict[str, Any]] = None
        stretched_cover = None
        if scale is not None:
            # L9.463 P1: stretch the cut-out once (so every frame gets the identical shape) into a padded canvas;
            # the placement keeps mapping the ORIGINAL crop rect, so the shape grows past the quad, anchored.
            alpha0, Hm_pad = alpha_crop, None
            # L9.537 follow-up: a 4th all-ones channel rides through the same stretch, so the plate knows where the
            # stretched picture really has pixels (the padded canvas is black elsewhere)
            rgba = (np.concatenate([rgb_crop.astype(np.float32), np.ones(rgb_crop.shape[:2] + (1,), np.float32)], -1)
                    if rgb_crop is not None else None)
            alpha_crop, rgba, (ox, oy), scale_info = _stretch_cutout(
                alpha_crop, rgba, scale, (sx1, sy1), pad=mesh is None, src_hw=alpha_src.shape[:2])
            rgb_crop = np.ascontiguousarray(rgba[..., :3]) if rgba is not None else None
            stretched_cover = np.ascontiguousarray(rgba[..., 3]) if rgba is not None else None
            quad_rect = quad_rect + np.asarray([ox, oy], np.float32)
            T_pad = np.asarray([[1, 0, -ox], [0, 1, -oy], [0, 0, 1]], np.float64)

        corners, feather = _parse_placement(placement_json, W, H, float(feather_px))
        if feather <= 0:
            feather = float(feather_px)

        # Homography: source rect -> user quad.
        src_rect = np.asarray([[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32)
        Hm = cv2.getPerspectiveTransform(src_rect, corners.astype(np.float32))
        Hm0 = Hm
        if scale is not None:
            Hm = Hm @ T_pad

        warped_alpha = cv2.warpPerspective(
            alpha_crop.astype(np.float32), Hm, (W, H),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        if feather > 0.5:
            k = max(1, int(round(feather)) * 2 + 1)
            warped_alpha = cv2.GaussianBlur(warped_alpha, (k, k), feather * 0.5)
        warped_alpha = np.clip(warped_alpha, 0.0, 1.0)

        if rgb_crop is not None:
            warped_rgb = cv2.warpPerspective(
                rgb_crop.astype(np.float32), Hm, (W, H),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
            )
            # L9.537 follow-up: where placed_rgb has source pixels (0..1, bilinear at the edge) - the plate blends by
            # masks x cover so the feather outside the warped picture never mixes in black (dark ring)
            ones_crop = (stretched_cover if scale is not None and stretched_cover is not None
                         else np.ones(rgb_crop.shape[:2], np.float32))
            cover0 = cv2.warpPerspective(ones_crop, Hm, (W, H), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        else:
            warped_rgb = np.zeros((H, W, 3), np.float32)
            ones_crop, cover0 = None, None
        cover = None

        requested = str(track_mode)
        effective = "static"
        note = ""
        frame_status: List[str] = []
        lm = list(landmarks) if isinstance(landmarks, (list, tuple)) else ([landmarks] if landmarks else [])
        if requested in ("landmark_lock", "auto") and B > 1 and lm:
            if len(lm) < B:                        # a short stream holds its last frame (a still's landmarks too)
                lm = lm + [lm[-1]] * (B - len(lm))
            mats, frame_status = landmark_transforms(lm[:B], int(anchor_frame), corners)
            effective = "landmark_lock"
            held = sum(s.startswith("held") for s in frame_status)
            if held:
                note = f"{held} of {B} frame(s) held the last placement (not enough shared landmarks)."
        elif requested == "landmark_lock" and B > 1:
            note = "track_mode='landmark_lock' needs the `landmarks` input wired - placement propagated statically."
        elif requested == "object_track" and B > 1:
            mats, frame_status = object_track_transforms(images_np, int(anchor_frame), corners, drift)
            effective = "object_track"
            held = sum(s.startswith("held") for s in frame_status)
            if held:
                note = (f"{held} of {B} frame(s) held the last placement (too little trackable detail inside the "
                        "quad). Place the quad over textured content, or use landmark_lock for a face or body.")
        point_info: Optional[Dict[str, Any]] = None
        if p2["points"] != TRACK_POINT_MODES[0] and B > 1:
            # L9.537 Phase 2: point match-move wins over track_mode
            pts0 = parse_track_points(p2["points_json"], p2["points"], corners, W, H)
            mats, frame_status, where = point_track_transforms(images_np, int(anchor_frame), p2["points"], pts0,
                                                               int(p2["window"]))
            effective = f"point_track ({p2['points']})"
            held = sum(s.startswith("held") for s in frame_status)
            note = (f"{held} of {B} frame(s) held the last placement (a track point lost its detail)." if held
                    else "")
            point_info = {"mode": p2["points"], "points": pts0.tolist(), "window_px": int(p2["window"]),
                          "held_frames": int(held), "points_per_frame": [[[round(v, 2) for v in p] for p in f]
                                                                         for f in where]}
        if drift is not None:                         # L9.450 #13: telemetry only when the monitor is on
            drift_info = {"mode": dcfg["mode"], "experimental": True, "threshold_px": drift["threshold"],
                          "keyframes": sorted(drift["keys"])}
            if effective == "object_track":
                drift_info.update({k: drift[k] for k in ("fb_median_px", "drift_est_px", "keyframe_error_px",
                                                          "reanchored", "reanchor_failed_frames") if k in drift})
            else:
                drift_info["note"] = (f"drift_monitor runs with track_mode object_track only (this run: {effective}); "
                                      "nothing was measured.")
            if sam_unused is not None:                # L9.637: new key only when drift_sam_reprompt is on
                drift_info["sam_reprompt"] = sam_unused
            elif drift.get("sam") is not None:
                sam = drift["sam"]
                if effective == "object_track":
                    drift_info["sam_reprompt"] = {
                        "enabled": True, "experimental": True, "keyframe_near_frames": sam["near"],
                        "backend": sam.get("backend"),
                        "note": sam.get("note", "no drift event far from a keyframe: SAM was not asked (not loaded)"),
                        "reprompts": drift.get("sam_reprompts", []), "failed": drift.get("sam_failed", [])}
                else:
                    drift_info["sam_reprompt"] = {"enabled": False, "note": "drift_sam_reprompt runs with track_mode "
                                                                            "object_track only: not used."}
        if note:
            log.info("MaskPlacementMEC: %s", note)
        use_mats = effective != "static"
        if anim is not None:
            # L9.537: relative animation keys on top of the track (static: on top of the one placement)
            if not use_mats:
                mats = [np.eye(3)] * B
            q32 = np.asarray(corners, np.float64)[None]
            new_mats = []
            for i in range(B):
                _ic_check()  # L9.525: Stop button
                c = cv2.perspectiveTransform(q32, np.asarray(mats[i], np.float64))[0].mean(0)
                new_mats.append(animation_matrix(*animation_at(anim, i), centre=c) @ np.asarray(mats[i], np.float64))
            mats, use_mats = new_mats, True

        if mesh is not None:
            # L9.172: the animated mesh replaces the quad for warping; tracking (computed from the quad above) moves
            # each frame's interpolated mesh points by that frame's matrix.
            rows, cols = mesh["rows"], mesh["cols"]
            masks = np.empty((B, H, W), np.float32)
            placed = np.empty((B, H, W, 3), np.float32)
            quads = []
            for i in range(B):
                try:
                    import comfy.model_management as _mm
                    _mm.throw_exception_if_processing_interrupted()
                except ImportError:
                    pass
                pts = mesh_points_at(mesh["keys"], i, mesh["interp"])
                if use_mats:
                    pts = cv2.perspectiveTransform(pts[None].astype(np.float64), np.asarray(mats[i], np.float64))[0]
                a = mesh_warp(alpha_crop, pts, rows, cols, W, H)
                if feather > 0.5:
                    k = max(1, int(round(feather)) * 2 + 1)
                    a = cv2.GaussianBlur(a, (k, k), feather * 0.5)
                masks[i] = np.clip(a, 0.0, 1.0)
                placed[i] = mesh_warp(rgb_crop, pts, rows, cols, W, H) if rgb_crop is not None else 0.0
                if ones_crop is not None:
                    if cover is None:
                        cover = np.empty((B, H, W), np.float32)
                    cover[i] = mesh_warp(ones_crop, pts, rows, cols, W, H)
                quads.append(mesh_boundary(pts, rows, cols))
        elif use_mats:
            src_rect3 = quad_rect
            masks = np.empty((B, H, W), np.float32)
            placed = np.empty((B, H, W, 3), np.float32)
            quads = []
            for i in range(B):
                try:
                    import comfy.model_management as _mm
                    _mm.throw_exception_if_processing_interrupted()
                except ImportError:
                    pass
                Ht = mats[i] @ Hm
                a = cv2.warpPerspective(alpha_crop.astype(np.float32), Ht, (W, H), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                if feather > 0.5:
                    k = max(1, int(round(feather)) * 2 + 1)
                    a = cv2.GaussianBlur(a, (k, k), feather * 0.5)
                masks[i] = np.clip(a, 0.0, 1.0)
                placed[i] = (cv2.warpPerspective(rgb_crop.astype(np.float32), Ht, (W, H), flags=cv2.INTER_LINEAR,
                                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                             if rgb_crop is not None else 0.0)
                if ones_crop is not None:
                    if cover is None:
                        cover = np.empty((B, H, W), np.float32)
                    cover[i] = cv2.warpPerspective(ones_crop, Ht, (W, H), flags=cv2.INTER_LINEAR,
                                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                quads.append(cv2.perspectiveTransform(src_rect3[None].astype(np.float32), Ht)[0])
        else:
            # same placement on every frame: read-only views of the one placed frame (audit 2026-11-27: np.repeat
            # held B full copies of each - 4.4 GiB at 124 x 2048 x 1080 - for one picture); returned as expanded
            # tensors, like core's Convert Mask to Image
            masks = np.broadcast_to(warped_alpha[None], (B, H, W))
            placed = np.broadcast_to(warped_rgb[None], (B, H, W, 3))
            quads = [corners] * B

        if scale is not None and scale["vacated"]:
            # L9.463 P1: union with the un-stretched placement (static / tracked; the mesh uses its own warp)
            vac = np.empty((B, H, W), np.float32)
            for i in range(B):
                _ic_check()  # L9.525: Stop button
                if mesh is not None:
                    pts = mesh_points_at(mesh["keys"], i, mesh["interp"])
                    if use_mats:
                        pts = cv2.perspectiveTransform(pts[None].astype(np.float64), np.asarray(mats[i], np.float64))[0]
                    a = mesh_warp(alpha0, pts, mesh["rows"], mesh["cols"], W, H)
                else:
                    Ht0 = (mats[i] @ Hm0) if use_mats else Hm0
                    a = cv2.warpPerspective(alpha0.astype(np.float32), Ht0, (W, H), flags=cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                if feather > 0.5:
                    k = max(1, int(round(feather)) * 2 + 1)
                    a = cv2.GaussianBlur(a, (k, k), feather * 0.5)
                vac[i] = np.maximum(np.clip(a, 0.0, 1.0), masks[i])
            masks = vac

        tracked = masks                                       # L9.537: tracked_mask = before the holdout
        # L9.172: occlusion - things in front of the placement cut it out of `masks` (placed_rgb unchanged).
        occ = np.zeros((B, H, W), np.float32)
        occ_info: Optional[Dict[str, Any]] = None
        contact = np.zeros((B, H, W), np.float32)
        z_info: Optional[Dict[str, Any]] = None
        zmode = zcfg["mode"] if zcfg is not None else Z_ORDER_MODES[0]
        objs = None
        if zcfg is not None and zcfg["objects"] is not None:
            objs = split_object_masks(_to_np_mask(zcfg["objects"]), B, H, W)
        if zmode != Z_ORDER_MODES[0]:
            if objs is None:
                raise ValueError(f"MaskPlacementMEC: z_order_mode '{zmode}' needs the object_masks input wired "
                                 "(the other objects, stacked by object). Or set z_order_mode to 'scalar (as "
                                 "before)'.")
            K = objs.shape[0]
            zkeys = parse_z_keys(zcfg["keys"], K, B)
            near = None
            if zmode == "per-frame depth":
                if depth_map is None:
                    raise ValueError("MaskPlacementMEC: z_order_mode 'per-frame depth' needs depth_map wired (a "
                                     "depth image of the shot). Or use 'manual keys'.")
                z_notes: List[str] = []
                depth = _fit_batch_hw(_depth_np(depth_map), B, H, W, "depth_map", z_notes)
                near = depth if bool(depth_near_is_white) else 1.0 - depth
            occ_z, contact, front, zstats = decide(np.asarray(masks, np.float32), objs, zmode, near, zkeys,
                                                   int(zcfg["band"]), int(zcfg["hyst"]),
                                                   max(float(depth_softness), 1e-3))
            if occlusion_mask is not None:
                occ_z = np.maximum(occ_z, _fit_batch_hw(_to_np_mask(occlusion_mask), B, H, W, "occlusion_mask", []))
            before = np.asarray(masks).reshape(B, -1).sum(axis=1)
            hidden = (masks * occ_z).reshape(B, -1).sum(axis=1)
            frac = np.where(before > 0, hidden / np.maximum(before, 1e-12), 0.0)
            masks = masks * (1.0 - occ_z)
            occ = occ_z.astype(np.float32)
            z_info = {"mode": zmode, "objects": int(K), "band_px": int(zcfg["band"]),
                      "hysteresis_frames": int(zcfg["hyst"]), "key_frames": sorted(zkeys),
                      "per_object": zstats, "front_by_frame": front.astype(int).tolist(),
                      "occluded_fraction": round(float(frac.mean()), 4)}
        elif objs is not None:
            # scalar mode: masks / occluder exactly as before; contact_region still reported
            for k in range(objs.shape[0]):
                _ic_check()  # L9.525: Stop button
                for i in range(B):
                    _ic_check()  # L9.525: Stop button
                    contact[i] = np.maximum(contact[i], contact_band(np.asarray(masks[i]), objs[k, i],
                                                                     int(zcfg["band"])).astype(np.float32))
        if zmode == Z_ORDER_MODES[0] and (occlusion_mask is not None or depth_map is not None):
            occ_notes: List[str] = []
            if occlusion_mask is not None:
                occ = np.maximum(occ, _fit_batch_hw(_to_np_mask(occlusion_mask), B, H, W, "occlusion_mask", occ_notes))
            if depth_map is not None:
                depth = _fit_batch_hw(_depth_np(depth_map), B, H, W, "depth_map", occ_notes)
                near = depth if bool(depth_near_is_white) else 1.0 - depth
                s, pd = float(depth_softness), float(placement_depth)
                occ_d = (near > pd).astype(np.float32) if s <= 0 else np.clip((near - pd) / s + 0.5, 0.0, 1.0)
                occ = np.maximum(occ, occ_d.astype(np.float32))
            before = masks.reshape(B, -1).sum(axis=1)
            hidden = (masks * occ).reshape(B, -1).sum(axis=1)
            frac = np.where(before > 0, hidden / np.maximum(before, 1e-12), 0.0)
            masks = masks * (1.0 - occ)
            occ_info = {"mask": occlusion_mask is not None, "depth": depth_map is not None,
                        "placement_depth": float(placement_depth),
                        "occluded_fraction": round(float(frac.mean()), 4)}
            if occ_notes:
                occ_info["notes"] = occ_notes

        # Overlay preview: original frames + green tint + quad outline. images_np is this node's own copy (made by
        # _to_np_image), so the overlay is drawn into it in place - no second full copy (audit 2026-11-27); the
        # editor backdrop frame is taken first.
        _bk = min(int(anchor_frame), B - 1)
        backdrop = images_np[_bk].copy()
        # L9.537: placed_plate, before the overlay is drawn into images_np
        # L9.537 follow-up: placed_rgb is premultiplied by its coverage (black outside the warped picture), so the
        # plate is img x (1 - m x cover) + placed x m - no dark ring where the feathered mask passes the picture
        # edge. Built frame by frame into one array (no full-clip temporaries, RAM budget).
        if rgb_crop is not None:
            plate = np.empty_like(images_np)
            for i in range(B):
                m_i = np.asarray(masks[i], np.float32)
                c_i = cover0 if cover is None else cover[i]
                np.multiply(images_np[i], (1.0 - m_i * np.clip(c_i, 0.0, 1.0))[..., None], out=plate[i])
                plate[i] += np.asarray(placed[i], np.float32) * m_i[..., None]
        else:
            plate = images_np.copy()
        overlay = images_np
        tint = np.zeros_like(overlay[0])
        tint[..., 1] = 1.0
        for i in range(B):
            try:
                import comfy.model_management as _mm
                _mm.throw_exception_if_processing_interrupted()
            except ImportError:
                pass
            a3 = masks[i][..., None] * 0.45
            quad_i = np.asarray(quads[i]).astype(np.int32).reshape(-1, 1, 2)
            overlay[i] = overlay[i] * (1.0 - a3) + tint * a3
            frame_u8 = (overlay[i] * 255).astype(np.uint8)
            cv2.polylines(frame_u8, [quad_i], True, (60, 180, 255), 2, cv2.LINE_AA)
            for cx, cy in np.asarray(quads[i]):
                cv2.circle(frame_u8, (int(cx), int(cy)), 5, (60, 180, 255), -1, cv2.LINE_AA)
            overlay[i] = frame_u8.astype(np.float32) / 255.0

        from ._download_policy import sam_model_status  # owner D7.91 status line
        info_d: Dict[str, Any] = {
            "source_mode": source_mode,
            "model_status": ("not used (source_mask wired)" if source_mode == "byo_mask"
                             else sam_model_status(sam_model)),
            "source_bbox": [sx1, sy1, sx2, sy2],
            "corners": corners.tolist(),
            "feather_px": feather,
            "frames": int(B),
            "track_mode_requested": requested,
            "track_mode_effective": effective,
            "frame_status": frame_status,
            "note": note,
        }
        n_src = int(source_mask.shape[0]) if (source_mask is not None and getattr(source_mask, "ndim", 0) == 3) else 1
        if source_mode == "byo_mask" and n_src > 1:
            # audit 2026-11-27 (c2c_backend_audit mask_placement.py:603 "static frame-0 cutout"): say it, never silently
            info_d["source_note"] = (f"source_mask has {n_src} frames; the cutout is one still taken from its frame 0 "
                                     "(frames 1.. are not used); track_mode moves that still with the video.")
            log.warning("MaskPlacementMEC: %s", info_d["source_note"])
        if mesh is not None:                          # L9.172: new keys only when the feature is on
            info_d["mesh"] = {"rows": mesh["rows"], "cols": mesh["cols"], "keys": len(mesh["keys"]),
                              "interp": mesh["interp"],
                              "note": "the mesh replaces the placement_json quad for warping (the quad only seeds "
                                      "tracking)"}
        if occ_info is not None:
            info_d["occlusion"] = occ_info
        if scale_info is not None:                    # L9.463 P1: new key only when the feature is on
            info_d["scale"] = scale_info
        if z_info is not None:                        # L9.463 P2: new key only when the feature is on
            info_d["z_order"] = z_info
        if point_info is not None:                    # L9.537: new keys only when the feature is on
            info_d["point_track"] = point_info
        if anim is not None:
            info_d["animation"] = {"keys": len(anim), "frames": [k["frame"] for k in anim]}
        if drift_info is not None:                    # L9.450 #13: new key only when the feature is on
            info_d["drift"] = drift_info
        info = json.dumps(info_d)

        # Anchor-frame preview for the editor backdrop (b64, downscaled).
        ui_payload: Dict[str, Any] = {}
        try:
            import base64
            idx = _bk
            frame_u8 = (backdrop * 255).astype(np.uint8)
            scale = min(1.0, 640.0 / max(H, W))
            if scale < 1.0:
                frame_u8 = cv2.resize(frame_u8, (int(W * scale), int(H * scale)),
                                      interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame_u8[:, :, ::-1],
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                ui_payload = {
                    "mp_preview": ["data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")],
                    "mp_size": [[int(W), int(H)]],
                    "mp_anchor": [int(idx)],
                }
        except Exception as exc:  # noqa: BLE001 — preview is best-effort
            log.debug("editor preview skipped: %s", exc)
        if drift_info is not None:                    # Neon drift strip (js/mask_placement_editor.js reads mp_drift[0])
            ui_payload["mp_drift"] = [drift_info]

        return {
            "ui": ui_payload,
            "result": (
                _np_to_tensor(masks),
                _np_to_tensor(placed),
                torch.from_numpy(overlay).float(),
                info,
                torch.from_numpy(occ).float(),
                torch.from_numpy(contact).float(),        # L9.463 P2: appended output (old links 0-4 unchanged)
                torch.from_numpy(np.ascontiguousarray(plate)).float(),   # L9.537: appended outputs 6-7
                # L9.537 follow-up: own memory, never the `masks` array (outputs 0 and 7 must not alias)
                _np_to_tensor(np.array(tracked) if (tracked is masks and tracked.flags.writeable) else tracked),
            ),
        }


NODE_CLASS_MAPPINGS = {"MaskPlacementMEC": MaskPlacementMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"MaskPlacementMEC": "Mask Placement — Prompt/Ref → Place → Track"}


# A28 (ORDERS 29, docs/audit/A28/PARAM_CNP_A.md "MaskPlacementMEC"): which controls show when, read by js/_c2c_node_layout.js.
# Display only: every input keeps its name, order, type and default, is saved and reaches the node's function as before.
# The prompt path (prompt, grounding_model, allow_download) is skipped while source_mask is wired (:257-268);
# the quad editor writes placement_json. track_mode still accepts object_track (old saves validate).
try:
    from ._layout_decl import declare_layout, merge, sections
except ImportError:  # pragma: no cover - loaded outside the pack
    declare_layout = None
if declare_layout is not None:
    declare_layout(MaskPlacementMEC, {
        "prompt": {"c2c_hide_if_linked": ["source_mask"]},
        "grounding_model": {"c2c_hide_if_linked": ["source_mask"]},
        "placement_json": {"c2c_hidden": True},
        "allow_download": {"c2c_section": "Model setup", "c2c_hide_if_linked": ["source_mask"]},
        # L9.172 (appended after A28)
        "mesh_keyframes_json": {"c2c_section": "Mesh"},
        "placement_depth": {"c2c_section": "Occlusion", "c2c_show_if_linked": ["depth_map"]},
        "depth_near_is_white": {"c2c_section": "Occlusion", "c2c_show_if_linked": ["depth_map"]},
        "depth_softness": {"c2c_section": "Occlusion", "c2c_show_if_linked": ["depth_map"]},
        # L9.463 P1
        # L9.463 live round 2 (A28): the stretch controls show only while a stretch is on; scale_across is read by
        # spine only, pose_scale_json by pose only (_stretch_cutout)
        "scale_mode": {"c2c_section": "Shape stretch"},
        "scale_along": {"c2c_section": "Shape stretch", "c2c_show_if": {"scale_mode": {"not": ["off"]}}},
        "scale_across": {"c2c_section": "Shape stretch", "c2c_show_if": {"scale_mode": ["spine (medial axis)"]}},
        "scale_anchor": {"c2c_section": "Shape stretch", "c2c_show_if": {"scale_mode": {"not": ["off"]}}},
        "pose_scale_json": {"c2c_section": "Shape stretch", "c2c_show_if": {"scale_mode": ["pose (joints)"]}},
        "include_vacated": {"c2c_section": "Shape stretch", "c2c_show_if": {"scale_mode": {"not": ["off"]}}},
        # L9.463 P2: keys are read by per-frame depth / manual keys only; hysteresis by per-frame depth only (decide)
        "z_order_mode": {"c2c_section": "Layer order"},
        "z_keys_json": {"c2c_section": "Layer order",
                        "c2c_show_if": {"z_order_mode": ["per-frame depth", "manual keys"]}},
        "contact_band_px": {"c2c_section": "Layer order", "c2c_show_if_linked": ["object_masks"]},
        "z_hysteresis_frames": {"c2c_section": "Layer order", "c2c_show_if_linked": ["object_masks"],
                                "c2c_show_if": {"z_order_mode": ["per-frame depth"]}},
        # L9.450 #13
        "drift_monitor": {"c2c_section": "Drift monitor (experimental)"},
        "drift_threshold_px": {"c2c_section": "Drift monitor (experimental)",
                               "c2c_show_if": {"drift_monitor": ["report + re-anchor"]}},
        "reanchor_keyframes_json": {"c2c_section": "Drift monitor (experimental)",
                                    "c2c_show_if": {"drift_monitor": {"not": ["off"]}}},
        # L9.637
        "drift_sam_reprompt": {"c2c_section": "Drift monitor (experimental)",
                               "c2c_show_if": {"drift_monitor": ["report + re-anchor"]}},
        "drift_sam_keyframe_near": {"c2c_section": "Drift monitor (experimental)",
                                    "c2c_show_if": {"drift_monitor": ["report + re-anchor"]}},
        # L7.66
        "sam_model_name": {"c2c_hide_if_linked": ["source_mask", "sam_model"]},
    })

# L9.172 (spec item 83): the inputs appended after A28, in order (read by tests/test_a28_cnp_a_layout.py)
APPENDED_AFTER_A28 = ("mesh_keyframes_json", "occlusion_mask", "depth_map", "placement_depth", "depth_near_is_white",
                      "depth_softness",
                      # L9.463 P1
                      "scale_mode", "scale_along", "scale_across", "scale_anchor", "pose_keypoints", "pose_scale_json",
                      "include_vacated",
                      # L9.463 P2
                      "object_masks", "z_order_mode", "z_keys_json", "contact_band_px", "z_hysteresis_frames",
                      # L9.537 Phase 2
                      "track_points", "track_points_json", "track_window_px", "animation_keys_json",
                      # L9.450 #13
                      "drift_monitor", "drift_threshold_px", "reanchor_keyframes_json",
                      # L9.637
                      "drift_sam_reprompt", "drift_sam_keyframe_near",
                      # L7.66
                      "sam_model_name")
