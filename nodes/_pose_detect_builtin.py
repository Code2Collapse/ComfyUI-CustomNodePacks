"""Built-in single-node pose detection (YOLO + ViTPose WholeBody ONNX) and subject/occluder segmentation
(Core SAM 3 / YOLOv8-seg fallback) for FootAnchoredPoseAndMaskScaleMEC.

Allows Foot-Anchored Pose & Mask Scale to run end-to-end from ONLY an `image` input — zero external
DWPose / SAM / SeC nodes required — while keeping wired `pose_keypoint`, `target_mask`, and
`occluder_mask` as optional overrides for saved workflows.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

logger = logging.getLogger("MEC.PoseMaskBuiltin")

# COCO-17 -> OpenPose COCO-18 mapping (index 1 is synthetic neck = midpoint of shoulders 5 & 6)
_COCO17_TO_OP18 = [0, -1, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _check_interrupt() -> None:
    """Let ComfyUI's Cancel through between frames (L9.519); a no-op outside ComfyUI. Changes no pixel."""
    try:
        import comfy.model_management as mm
    except Exception:  # noqa: BLE001 - tests and tools run without ComfyUI
        return
    mm.throw_exception_if_processing_interrupted()


def _models_dir() -> str:
    try:
        import folder_paths
        return str(getattr(folder_paths, "models_dir", "") or "")
    except Exception:
        return ""


def _find_model(subfolders: Tuple[str, ...], predicates) -> Optional[str]:
    root = _models_dir()
    if not root:
        return None
    for sub in subfolders:
        d = os.path.join(root, sub)
        if not os.path.isdir(d):
            continue
        files = sorted(os.listdir(d))
        for pred in predicates:
            for f in files:
                p = os.path.join(d, f)
                if os.path.isfile(p) and pred(f.lower()):
                    return p
    return None


def _ort_providers(device: str) -> List[str]:
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:
        return ["CPUExecutionProvider"]
    if str(device).startswith("cuda") and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _detect_people_yolo_onnx(sess, img_rgb_u8: np.ndarray, conf_thr: float = 0.30) -> List[Tuple[float, float, float, float, float]]:
    """Run YOLOv10 / YOLO26 ONNX [1,3,640,640] -> list of (x0, y0, x1, y1, score) for person (class 0)."""
    h, w = img_rgb_u8.shape[:2]
    scale = min(640.0 / w, 640.0 / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x, pad_y = (640 - nw) // 2, (640 - nh) // 2
    resized = cv2.resize(img_rgb_u8, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    inp = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: inp})[0]  # [1, 300, 6]
    dets = out[0] if out.ndim == 3 else out
    boxes: List[Tuple[float, float, float, float, float]] = []
    for row in dets:
        if len(row) < 6:
            continue
        x0, y0, x1, y1, sc, cls_id = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), int(round(float(row[5])))
        if cls_id != 0 or sc < conf_thr:
            continue
        x0 = max(0.0, min(float(w), (x0 - pad_x) / scale))
        y0 = max(0.0, min(float(h), (y0 - pad_y) / scale))
        x1 = max(0.0, min(float(w), (x1 - pad_x) / scale))
        y1 = max(0.0, min(float(h), (y1 - pad_y) / scale))
        if (x1 - x0) >= 8.0 and (y1 - y0) >= 8.0:
            boxes.append((x0, y0, x1, y1, sc))
    return boxes


def _vitpose_crop_and_run(sess, img_rgb_u8: np.ndarray, boxes: List[Tuple[float, float, float, float, float]]) -> List[dict]:
    """Run ViTPose-WholeBody ONNX [B,3,256,192] on person boxes -> OpenPose COCO-18 + hands + face dicts."""
    if not boxes:
        return []
    in_h, in_w = 256, 192
    aspect = in_w / float(in_h)
    crops = []
    metas = []
    for (x0, y0, x1, y1, _sc) in boxes:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        bw, bh = (x1 - x0) * 1.25, (y1 - y0) * 1.25
        if bw > aspect * bh:
            bh = bw / aspect
        else:
            bw = bh * aspect
        bw, bh = max(bw, 16.0), max(bh, 16.0)
        src = np.float32([[cx - bw * 0.5, cy - bh * 0.5], [cx + bw * 0.5, cy - bh * 0.5], [cx - bw * 0.5, cy + bh * 0.5]])
        dst = np.float32([[0, 0], [in_w, 0], [0, in_h]])
        M = cv2.getAffineTransform(src, dst)
        crop = cv2.warpAffine(img_rgb_u8, M, (in_w, in_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        norm = (crop.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
        crops.append(norm.transpose(2, 0, 1))
        metas.append((cx - bw * 0.5, cy - bh * 0.5, bw, bh))

    batch = np.stack(crops, axis=0)
    in_name = sess.get_inputs()[0].name
    heatmaps = sess.run(None, {in_name: batch})[0]  # [N, 133, Hh, Hw]
    hh, hw = heatmaps.shape[2], heatmaps.shape[3]

    people: List[dict] = []
    for idx, hm in enumerate(heatmaps):
        ox, oy, bw, bh = metas[idx]
        n_kpts = hm.shape[0]
        flat = hm.reshape(n_kpts, -1)
        max_idx = np.argmax(flat, axis=1)
        scores = flat[np.arange(n_kpts), max_idx]
        py = (max_idx // hw).astype(np.float64)
        px = (max_idx % hw).astype(np.float64)
        # Sub-pixel quarter-step refinement (standard ViTPose / DARK-lite shift)
        for k in range(n_kpts):
            ix, iy = int(px[k]), int(py[k])
            if 1 <= ix < hw - 1:
                px[k] += 0.25 * float(np.sign(hm[k, iy, ix + 1] - hm[k, iy, ix - 1]))
            if 1 <= iy < hh - 1:
                py[k] += 0.25 * float(np.sign(hm[k, iy + 1, ix] - hm[k, iy - 1, ix]))
        gx = ox + (px + 0.5) * (bw / float(hw))
        gy = oy + (py + 0.5) * (bh / float(hh))

        # Build COCO-18 body array
        body18 = np.zeros((18, 3), dtype=np.float64)
        for op_i, c17_i in enumerate(_COCO17_TO_OP18):
            if c17_i == -1:
                # Neck = midpoint of left/right shoulders (5, 6)
                c5, c6 = float(scores[5]), float(scores[6])
                if c5 > 0.1 and c6 > 0.1:
                    body18[op_i] = [0.5 * (gx[5] + gx[6]), 0.5 * (gy[5] + gy[6]), min(c5, c6)]
            elif c17_i < n_kpts:
                body18[op_i] = [gx[c17_i], gy[c17_i], float(scores[c17_i])]

        person_dict: dict = {"pose_keypoints_2d": [float(v) for v in body18.reshape(-1)]}
        if n_kpts >= 133:
            face = np.stack([gx[23:91], gy[23:91], scores[23:91]], axis=1)
            lhand = np.stack([gx[91:112], gy[91:112], scores[91:112]], axis=1)
            rhand = np.stack([gx[112:133], gy[112:133], scores[112:133]], axis=1)
            person_dict["face_keypoints_2d"] = [float(v) for v in face.reshape(-1)]
            person_dict["hand_left_keypoints_2d"] = [float(v) for v in lhand.reshape(-1)]
            person_dict["hand_right_keypoints_2d"] = [float(v) for v in rhand.reshape(-1)]
        people.append(person_dict)
    return people


def detect_pose_builtin(img_bhwc: np.ndarray, device: str = "cuda") -> Tuple[list, str]:
    """Detect OpenPose COCO-18 (+ hands/face) keypoints for every frame in img_bhwc [N,H,W,3] float 0..1.

    Order of preference:
      1. Local YOLO + ViTPose-WholeBody ONNX in models/detection/ (best quality: body + hands + face)
      2. Ultralytics YOLO-pose if available
    Returns (openpose_frames_list, backend_label).
    """
    n, h, w = int(img_bhwc.shape[0]), int(img_bhwc.shape[1]), int(img_bhwc.shape[2])
    vit_path = _find_model(("detection", "onnx", "vitpose"), [
        lambda f: "vitpose" in f and f.endswith(".onnx"),
    ])
    yolo_path = _find_model(("detection", "onnx", "yolo"), [
        lambda f: "yolov10" in f and f.endswith(".onnx"),
        lambda f: "yolo" in f and f.endswith(".onnx") and "pose" not in f and "face" not in f,
    ])
    if vit_path and yolo_path:
        import onnxruntime as ort
        provs = _ort_providers(device)
        yolo_sess = ort.InferenceSession(yolo_path, providers=provs)
        vit_sess = ort.InferenceSession(vit_path, providers=provs)
        frames = []
        try:
            for t in range(n):
                _check_interrupt()
                u8 = np.clip(img_bhwc[t, :, :, :3] * 255.0, 0, 255).astype(np.uint8)
                boxes = _detect_people_yolo_onnx(yolo_sess, u8)
                people = _vitpose_crop_and_run(vit_sess, u8, boxes)
                frames.append({"canvas_width": w, "canvas_height": h, "people": people})
        finally:
            del yolo_sess, vit_sess
        return frames, f"builtin:ViTPose-ONNX({os.path.basename(vit_path)}+{os.path.basename(yolo_path)})"

    raise RuntimeError(
        "Built-in pose detection needs a YOLO + ViTPose ONNX pair in ComfyUI/models/detection/ "
        "(e.g. yolov10m.onnx + vitpose_h_wholebody_model.onnx), or wire an external pose_keypoint input."
    )


def _person_box_and_points(person: dict, w: int, h: int, conf_min: float = 0.3) -> Tuple[Optional[Tuple[int, int, int, int]], List[Tuple[float, float]]]:
    """Tight padded bbox + confident body points for a single COCO-18 person dict."""
    raw = person.get("pose_keypoints_2d")
    if not raw or len(raw) < 3:
        return None, []
    a = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
    pts: List[Tuple[float, float]] = []
    for x, y, c in a:
        if c > conf_min and np.isfinite(x) and np.isfinite(y) and (abs(x) > 1e-2 or abs(y) > 1e-2):
            pts.append((float(x), float(y)))
    if not pts:
        return None, []
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bw, bh = max(16.0, max(xs) - min(xs)), max(16.0, max(ys) - min(ys))
    pad_x, pad_y = 0.20 * bw + 12.0, 0.14 * bh + 12.0
    x0 = max(0, int(round(min(xs) - pad_x)))
    y0 = max(0, int(round(min(ys) - pad_y)))
    x1 = min(w, int(round(max(xs) + pad_x)))
    y1 = min(h, int(round(max(ys) + pad_y)))
    # Sample up to 5 representative body points (neck, hips, shoulders/nose) for clean SAM prompting
    key_idx = [1, 0, 2, 5, 8, 11]
    sel = [(float(a[i, 0]), float(a[i, 1])) for i in key_idx
           if i < len(a) and a[i, 2] > conf_min and (abs(a[i, 0]) > 1e-2 or abs(a[i, 1]) > 1e-2)]
    return (x0, y0, x1, y1), (sel or pts[:4])


_SAM3_FALLBACK_LOGGED: set = set()
# Errors a missing, incompatible or unloadable model (or a full GPU) raises. Anything else on the SAM 3 path is a bug in
# this module (L9.614: wrong CoreSAM3 call signatures raised TypeError and fell back to YOLO without a trace).
_SAM3_EXPECTED_ERRORS = (ImportError, OSError, RuntimeError, MemoryError)


def _log_sam3_fallback(reason: str, exc: Optional[BaseException] = None) -> None:
    """Say ONCE per reason (and exception class) why the built-in segmentation left Core SAM 3 for YOLO-seg."""
    key = (reason, type(exc).__name__ if exc is not None else None)
    if key in _SAM3_FALLBACK_LOGGED:
        return
    _SAM3_FALLBACK_LOGGED.add(key)
    if exc is None:
        logger.info("[FootAnchorBuiltin] %s; trying YOLO-seg fallback.", reason)
    elif isinstance(exc, _SAM3_EXPECTED_ERRORS):
        logger.warning("[FootAnchorBuiltin] %s (%s: %s); trying YOLO-seg fallback.", reason, type(exc).__name__, exc)
    else:
        logger.error("[FootAnchorBuiltin] %s with an unexpected %s: %s; trying YOLO-seg fallback.", reason,
                     type(exc).__name__, exc, exc_info=exc)


def _np_mask(m) -> torch.Tensor:
    """A CoreSAM3 mask (HxW ndarray or tensor) as a CPU float32 tensor clamped to 0..1."""
    if isinstance(m, torch.Tensor):
        return m.detach().to("cpu", torch.float32).clamp(0, 1)
    return torch.from_numpy(np.ascontiguousarray(np.asarray(m, dtype=np.float32))).clamp(0, 1)


def segment_subject_builtin(
    img_bhwc: np.ndarray,
    frames: list,
    picks: List[Optional[int]],
    *,
    prompt_text: str = "",
    occluder_text: str = "",
    auto_occluder: bool = False,
    device: str = "cuda",
) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
    """Segment the target subject (and optional occluder) directly inside FootAnchoredPoseAndMaskScaleMEC.

    Uses ComfyUI's core SAM 3 (models/sam3/ or models/sam3.1/) with automatic pose-guided box + positive/negative
    prompts (or text prompt if given), falling back to ultralytics person_yolov8m-seg.pt if SAM 3 is absent.
    Returns (target_mask [N,H,W] float32, occluder_mask or None, backend_label).
    """
    n, h, w = int(img_bhwc.shape[0]), int(img_bhwc.shape[1]), int(img_bhwc.shape[2])

    # Find first frame where the chosen subject exists
    seed_t = next((t for t, p in enumerate(picks) if p is not None and (frames[t].get("people") or [])), 0)
    pos_box, pos_pts, neg_pts = None, [], []
    if frames and seed_t < len(frames):
        ppl = (frames[seed_t] or {}).get("people") or []
        pi = picks[seed_t]
        if pi is not None and 0 <= pi < len(ppl):
            pos_box, pos_pts = _person_box_and_points(ppl[pi], w, h)
            for j, other in enumerate(ppl):
                if j == pi:
                    continue
                _, opts = _person_box_and_points(other, w, h)
                neg_pts.extend(opts[:2])

    # 1) Primary: ComfyUI Core SAM 3 (already installed via models/sam3/sam3.safetensors or models/sam3.1/)
    try:
        from .mask_matting.segmenters import _core_sam3
        from .mask_matting import utils as MMU
        if _core_sam3.available():
            ckpt = None
            for k in ("sam3.1", "sam3"):
                for fname in MMU.list_backend_files(k):
                    cand = MMU.resolve_backend_weight(k, fname)
                    if cand and os.path.isfile(cand):
                        ckpt = cand
                        break
                if ckpt:
                    break
            if ckpt:
                core = _core_sam3.get(f"builtin/{os.path.basename(ckpt)}", ckpt)
                img_t = torch.from_numpy(np.ascontiguousarray(img_bhwc[..., :3])).float()
                # L9.614: CoreSAM3 takes one HxWx3 float32 numpy frame and positional prompts:
                # detect(frame, text, pos, neg, boxes) -> [{"mask": HxW ndarray, ...}] and
                # mask_from_prompts(frame, pos, neg, box) -> (HxW ndarray, score).
                seed_np = np.ascontiguousarray(np.asarray(img_bhwc[seed_t, :, :, :3], dtype=np.float32))
                # Seed frame mask
                seed_mask = None
                txt = str(prompt_text or "").strip()
                if txt and pos_box is None:
                    det = core.detect(seed_np, txt, [], [], [])
                    if det:
                        seed_mask = _np_mask(det[0]["mask"])
                if seed_mask is None and (pos_box is not None or pos_pts):
                    m, _score = core.mask_from_prompts(seed_np, list(pos_pts), list(neg_pts), pos_box)
                    seed_mask = _np_mask(m)
                    if float(seed_mask.max()) <= 0.0:
                        seed_mask = None                  # SAM found nothing on the pose prompts: try the words
                if seed_mask is None:
                    det = core.detect(seed_np, txt or "person", [], [], [])
                    if det:
                        seed_mask = _np_mask(det[0]["mask"])
                if seed_mask is not None:
                    target_m = _track_core_bidir(core, img_t, seed_t, seed_mask)
                    occ_m = None
                    occ_txt = str(occluder_text or "").strip()
                    if occ_txt:
                        odet = core.detect(seed_np, occ_txt, [], [], [])
                        if odet:
                            occ_seed = torch.zeros((h, w), dtype=torch.float32)
                            for d in odet:
                                occ_seed = torch.maximum(occ_seed, _np_mask(d["mask"]))
                            occ_m = _track_core_bidir(core, img_t, seed_t, occ_seed)
                    elif auto_occluder and neg_pts:
                        # Other people in frame whose ankles/bottom sit LOWER (closer to camera) than target
                        ppl = (frames[seed_t] or {}).get("people") or []
                        pi = picks[seed_t]
                        if pi is not None and pos_box is not None:
                            t_bottom = pos_box[3]
                            occ_seed = torch.zeros((h, w), dtype=torch.float32)
                            found_occ = False
                            for j, other in enumerate(ppl):
                                if j == pi:
                                    continue
                                obox, opts = _person_box_and_points(other, w, h)
                                if obox is not None and obox[3] > t_bottom + 4:
                                    om, _score = core.mask_from_prompts(seed_np, list(opts), list(pos_pts[:2]), obox)
                                    occ_seed = torch.maximum(occ_seed, _np_mask(om))
                                    found_occ = True
                            if found_occ:
                                occ_m = _track_core_bidir(core, img_t, seed_t, occ_seed)
                    return target_m, occ_m, f"builtin:CoreSAM3({os.path.basename(ckpt)})"
                _log_sam3_fallback("Core SAM 3 found no subject on the seed frame")
            else:
                _log_sam3_fallback("no SAM 3 / 3.1 weights in models/sam3 or models/sam3.1")
        else:
            _log_sam3_fallback("ComfyUI core SAM 3 is not available")
    except Exception as exc:  # noqa: BLE001 - a missing / unloadable model falls back; the reason is logged
        if type(exc).__name__ == "InterruptProcessingException":
            raise                                         # Cancel stays a cancel, not a YOLO run
        _log_sam3_fallback("Core SAM 3 segmentation failed", exc)

    # 2) Fallback: Ultralytics person_yolov8m-seg.pt
    seg_path = _find_model(("ultralytics/segm", "yolo"), [
        lambda f: "seg" in f and f.endswith(".pt"),
    ])
    if seg_path:
        from ultralytics import YOLO
        ym = YOLO(seg_path)
        masks_out = np.zeros((n, h, w), dtype=np.float32)
        for t in range(n):
            _check_interrupt()
            u8 = np.clip(img_bhwc[t, :, :, :3] * 255.0, 0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
            res = ym.predict(bgr, verbose=False, conf=0.25)[0]
            if res.masks is None or len(res.masks.data) == 0:
                continue
            cand_m = res.masks.data.detach().cpu().numpy()
            # Pick mask that overlaps the chosen person's keypoints most (or largest mask)
            ppl = (frames[t] or {}).get("people") or []
            pi = picks[t] if t < len(picks) else None
            best_idx, best_score = 0, -1.0
            _, tpts = _person_box_and_points(ppl[pi], w, h) if (pi is not None and pi < len(ppl)) else (None, [])
            for k in range(len(cand_m)):
                mk = cv2.resize(cand_m[k].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                if tpts:
                    sc = sum(1.0 for x, y in tpts if 0 <= int(x) < w and 0 <= int(y) < h and mk[int(y), int(x)] > 0.5)
                else:
                    sc = float(mk.sum())
                if sc > best_score:
                    best_score = sc
                    best_idx = k
            masks_out[t] = np.clip(cv2.resize(cand_m[best_idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
        return masks_out, None, f"builtin:YOLO-Seg({os.path.basename(seg_path)})"

    raise RuntimeError(
        "Built-in subject segmentation needs SAM 3 (models/sam3/sam3.safetensors) or YOLOv8-seg "
        "(models/ultralytics/segm/person_yolov8m-seg.pt), or wire an external target_mask input."
    )


def _track_core_bidir(core, img_t: torch.Tensor, seed_t: int, seed_mask: torch.Tensor) -> np.ndarray:
    """Track a single seed_mask forward and backward from seed_t via CoreSAM3.track()."""
    n, h, w = int(img_t.shape[0]), int(img_t.shape[1]), int(img_t.shape[2])
    out = np.zeros((n, h, w), dtype=np.float32)
    if n == 1:
        out[0] = seed_mask.detach().cpu().numpy()
        return out
    seed_ohw = seed_mask.unsqueeze(0)  # [1, H, W]
    # Forward [seed_t .. n-1]
    fwd_tr = core.track(img_t[seed_t:], seed_ohw)
    for i in range(n - seed_t):
        _check_interrupt()
        out[seed_t + i] = fwd_tr.frame(i)[0].detach().cpu().numpy()
    # Backward [seed_t .. 0]
    if seed_t > 0:
        back_clip = torch.flip(img_t[:seed_t + 1], dims=[0])
        back_tr = core.track(back_clip, seed_ohw)
        for i in range(1, seed_t + 1):
            _check_interrupt()
            out[seed_t - i] = back_tr.frame(i)[0].detach().cpu().numpy()
    return np.clip(out, 0.0, 1.0)
