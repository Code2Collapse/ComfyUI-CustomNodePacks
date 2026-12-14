"""Dense 620-point facial expression mesh + speaking micro-texture control renderer.

Used by FacepointsLandmarksC2C (ComfyUI-CustomNodePacks) and mirrored into
MiniMaxH3_SwapControl / MiniMaxH3_ControlHints (ComfyUI-MiniMax-H3-Suite) so ANY
ControlNet (H3 Fun ControlNet-Union 2.0, Wan, Flux, SDXL, LTX, Qwen) receives:
  1. Full 620-point Delaunay facial expression topology (lmk 416 + skin 150 +
     lid 36 + teeth_u 7 + teeth_l 9 + iris 2) with crisp jaw, brow, eyelid,
     lip, teeth, and pupil tracking — automatically rejecting spurious edges
     that bridge across open mouths or open eyes.
  2. Resolution-independent, face-masked dynamic speaking micro-textures
     (nasolabial folds, marionette lines, lip creases, brow furrows, crow's feet,
     chin dimpling, teeth edges) extracted in CIE Lab luminance strictly inside
     the tracked facial hull so zero background or hair clutter leaks in.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

CONTROL_RENDER_MODES: Tuple[str, ...] = (
    "dots (default)",
    "620 dense mesh (jaw + expression + teeth)",
    "620 mesh + speaking micro-textures (all models)",
    "speaking micro-textures only (face-masked HED)",
    "openpose_face + dense_jaw_mouth",
)

MICRO_TEXTURE_SCALES: Tuple[str, ...] = (
    "speaking folds",
    "fine pores + creases",
    "broad expression",
)

# Standard iBUG-68 open/closed chains (jaw 0..16, brows, nose, eyes, outer+inner lips)
_CHAINS_68 = (
    ("jaw", tuple(range(0, 17)), False, (255, 190, 130)),
    ("brow_l", tuple(range(17, 22)), False, (255, 115, 180)),
    ("brow_r", tuple(range(22, 27)), False, (255, 115, 180)),
    ("nose_b", tuple(range(27, 31)), False, (115, 230, 80)),
    ("nose_w", tuple(range(31, 36)), False, (115, 230, 80)),
    ("eye_l", tuple(range(36, 42)), True, (90, 240, 255)),
    ("eye_r", tuple(range(42, 48)), True, (90, 240, 255)),
    ("lip_out", tuple(range(48, 60)), True, (115, 75, 255)),
    ("lip_in", tuple(range(60, 68)), True, (160, 120, 255)),
)


def _poly_contains(poly: np.ndarray, mx: float, my: float) -> bool:
    if poly is None or len(poly) < 3:
        return False
    return cv2.pointPolygonTest(poly.astype(np.float32), (float(mx), float(my)), False) > 0.0


def render_dense_620_mesh(
    canvas_bgr: np.ndarray,
    pts620: np.ndarray,
    classes: np.ndarray,
    p68: Optional[np.ndarray] = None,
    iris: Optional[np.ndarray] = None,
    *,
    line_w: int = 1,
    include_jaw: bool = True,
    include_mouth: bool = True,
    include_teeth: bool = True,
    include_skin_mesh: bool = True,
    mesh_opacity: float = 0.65,
) -> None:
    """Draw 620-point Delaunay expression wireframe + crisp jaw/lid/mouth/teeth/iris contours onto BGR canvas."""
    h, w = canvas_bgr.shape[:2]
    pts = np.asarray(pts620, dtype=np.float64)
    cls_arr = np.asarray(classes)
    finite = np.isfinite(pts).all(axis=1) & (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if int(finite.sum()) < 6:
        return

    valid_pts = pts[finite]
    face_sz = float(max(16.0, (valid_pts.max(0) - valid_pts.min(0)).max()))
    max_edge = 0.135 * face_sz

    # Build open-mouth and eye-aperture exclusion polygons so Delaunay triangles never bridge across an open mouth/eye
    mouth_hole = None
    eye_l_hole = None
    eye_r_hole = None
    if p68 is not None and len(p68) >= 68:
        p68a = np.asarray(p68, dtype=np.float64)
        if np.isfinite(p68a[60:68]).all():
            # Only treat mouth interior as a hole when mouth is actually parted
            m_open = float(np.linalg.norm(p68a[62] - p68a[66]))
            if m_open > 0.015 * face_sz:
                mouth_hole = p68a[60:68]
        if np.isfinite(p68a[36:42]).all():
            eye_l_hole = p68a[36:42]
        if np.isfinite(p68a[42:48]).all():
            eye_r_hole = p68a[42:48]

    # 1. Delaunay triangulation on lmk + skin (+ lid) points for dense cheek/forehead/nasolabial/jaw topology
    if include_skin_mesh:
        mesh_layer = np.zeros_like(canvas_bgr)
        keep_mask = finite & ((cls_arr == "lmk") | (cls_arr == "skin") | (cls_arr == "lid"))
        m_pts = pts[keep_mask]
        m_cls = cls_arr[keep_mask]
        if len(m_pts) >= 6:
            subdiv = cv2.Subdiv2D((0, 0, w, h))
            # Map rounded coords to class kind for clean per-region tinting
            coord_kind = {}
            for (x, y), k in zip(m_pts, m_cls):
                ix = max(0, min(w - 1, int(round(x))))
                iy = max(0, min(h - 1, int(round(y))))
                if (ix, iy) not in coord_kind:
                    coord_kind[(ix, iy)] = str(k)
                    try:
                        subdiv.insert((float(ix), float(iy)))
                    except cv2.error:
                        pass
            try:
                edges = subdiv.getEdgeList()
            except cv2.error:
                edges = np.zeros((0, 4), dtype=np.float32)
            for e in edges:
                x1, y1, x2, y2 = float(e[0]), float(e[1]), float(e[2]), float(e[3])
                if not (0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h):
                    continue
                dist = float(np.hypot(x2 - x1, y2 - y1))
                if dist < 1.0 or dist > max_edge:
                    continue
                mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                if mouth_hole is not None and _poly_contains(mouth_hole, mx, my):
                    continue
                if eye_l_hole is not None and _poly_contains(eye_l_hole, mx, my):
                    continue
                if eye_r_hole is not None and _poly_contains(eye_r_hole, mx, my):
                    continue
                k1 = coord_kind.get((int(round(x1)), int(round(y1))), "lmk")
                k2 = coord_kind.get((int(round(x2)), int(round(y2))), "lmk")
                if k1 == "lid" or k2 == "lid":
                    col = (85, 200, 120)
                elif k1 == "skin" or k2 == "skin":
                    col = (60, 130, 210)
                else:
                    col = (195, 145, 70)
                cv2.line(
                    mesh_layer,
                    (int(round(x1)), int(round(y1))),
                    (int(round(x2)), int(round(y2))),
                    col,
                    max(1, int(line_w)),
                    cv2.LINE_AA,
                )
        alpha = float(np.clip(mesh_opacity, 0.0, 1.0))
        if alpha > 0.0:
            blended = np.clip(canvas_bgr.astype(np.float32) + mesh_layer.astype(np.float32) * alpha, 0, 255)
            canvas_bgr[:] = blended.astype(np.uint8)

    # 2. Crisp structural contours (jaw, brows, nose, eyes, outer + inner lips) from 68-pt set
    if p68 is not None and len(p68) >= 68:
        p68a = np.asarray(p68, dtype=np.float64)
        cw = max(1, int(line_w))
        for name, idxs, closed, col in _CHAINS_68:
            if name == "jaw" and not include_jaw:
                continue
            if name in ("lip_out", "lip_in") and not include_mouth:
                continue
            seg = p68a[list(idxs)]
            if not np.isfinite(seg).all():
                continue
            ip = np.round(seg).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas_bgr, [ip], closed, col, cw, cv2.LINE_AA)

    # 3. Upper & lower teeth chains (crucial for pin-to-pin speaking lip/teeth articulation)
    if include_teeth and include_mouth:
        for t_cls, col in (("teeth_u", (220, 130, 255)), ("teeth_l", (245, 175, 255))):
            tp = pts[finite & (cls_arr == t_cls)]
            if len(tp) >= 2:
                # Sort left-to-right along the dental arch
                order = np.argsort(tp[:, 0])
                tp = tp[order]
                ip = np.round(tp).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas_bgr, [ip], False, col, max(1, int(line_w)), cv2.LINE_AA)
                for x, y in tp:
                    cv2.circle(canvas_bgr, (int(round(x)), int(round(y))), max(1, int(line_w)), col, -1, cv2.LINE_AA)

    # 4. Dense eyelid ring points (36 pts)
    lid_pts = pts[finite & (cls_arr == "lid")]
    for x, y in lid_pts:
        cv2.circle(canvas_bgr, (int(round(x)), int(round(y))), max(1, int(line_w)), (110, 235, 110), -1, cv2.LINE_AA)

    # 5. Pupils / Iris gaze markers (high-contrast white/gold cross + dot so 16x VAE patchify keeps gaze)
    ir = np.asarray(iris, dtype=np.float64) if iris is not None and len(iris) else pts[finite & (cls_arr == "iris")]
    for x, y in ir:
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        ix, iy = int(round(x)), int(round(y))
        r = max(2, int(line_w) + 1)
        cv2.line(canvas_bgr, (ix - r, iy), (ix + r, iy), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(canvas_bgr, (ix, iy - r), (ix, iy + r), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas_bgr, (ix, iy), max(1, r - 1), (0, 230, 255), -1, cv2.LINE_AA)


def extract_speaking_micro_textures(
    bgr: np.ndarray,
    face_mask_u8: Optional[np.ndarray],
    p68: Optional[np.ndarray] = None,
    pts620: Optional[np.ndarray] = None,
    *,
    strength: float = 0.75,
    detail_scale: str = "speaking folds",
) -> np.ndarray:
    """Extract face-masked dynamic speaking micro-textures & creases (BGR uint8, black outside face).

    Captures nasolabial folds, marionette creases, brow furrows, crow's feet, lip-edge wrinkles,
    chin dimpling, and jaw contour shadows in CIE Lab luminance — immune to skin hue shifts and
    zeroed smoothly outside the tracked face hull so background/hair never pollutes the ControlNet.
    """
    h, w = bgr.shape[:2]
    if strength <= 0.0:
        return np.zeros((h, w, 3), dtype=np.uint8)

    # Determine face size for resolution-independent DoG sigmas
    ref_pts = None
    if p68 is not None and len(p68) >= 17 and np.isfinite(p68).any():
        ref_pts = np.asarray(p68, dtype=np.float64)
        ref_pts = ref_pts[np.isfinite(ref_pts).all(axis=1)]
    elif pts620 is not None and len(pts620) >= 6:
        ref_pts = np.asarray(pts620, dtype=np.float64)
        ref_pts = ref_pts[np.isfinite(ref_pts).all(axis=1)]

    face_sz = float(max(32.0, (ref_pts.max(0) - ref_pts.min(0)).max())) if (ref_pts is not None and len(ref_pts) >= 4) else float(min(h, w) * 0.45)

    # Build smooth face-interior matte (eroded slightly from hull border + feathered so hull edge isn't a fake line)
    if face_mask_u8 is not None and int(face_mask_u8.max()) > 0:
        mask_f = face_mask_u8.astype(np.float32) / 255.0
        if mask_f.shape[:2] != (h, w):
            mask_f = cv2.resize(mask_f, (w, h), interpolation=cv2.INTER_LINEAR)
    elif ref_pts is not None and len(ref_pts) >= 3:
        m = np.zeros((h, w), dtype=np.uint8)
        hull = cv2.convexHull(np.round(ref_pts).astype(np.int32).reshape(-1, 1, 2))
        cv2.fillConvexPoly(m, hull, 255)
        mask_f = m.astype(np.float32) / 255.0
    else:
        mask_f = np.ones((h, w), dtype=np.float32)

    feather_sigma = max(1.5, 0.022 * face_sz)
    mask_soft = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
    mask_soft = np.clip(mask_soft, 0.0, 1.0)

    # CIE Lab L-channel (0..1) with gentle bilateral denoise to strip sensor grain while keeping real creases
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lum = lab[:, :, 0].astype(np.float32) / 255.0

    # Resolution-adaptive scales
    if detail_scale == "fine pores + creases":
        s_denoise = max(0.5, 0.0022 * face_sz)
        s_mid = max(1.2, 0.009 * face_sz)
        s_broad = max(3.0, 0.026 * face_sz)
        w_fine, w_fold, w_grad = 0.50, 0.35, 0.55
    elif detail_scale == "broad expression":
        s_denoise = max(1.2, 0.006 * face_sz)
        s_mid = max(2.8, 0.018 * face_sz)
        s_broad = max(6.0, 0.045 * face_sz)
        w_fine, w_fold, w_grad = 0.15, 0.55, 0.65
    else:  # "speaking folds" (default VFX DI balance)
        s_denoise = max(0.8, 0.0038 * face_sz)
        s_mid = max(2.0, 0.013 * face_sz)
        s_broad = max(4.5, 0.034 * face_sz)
        w_fine, w_fold, w_grad = 0.30, 0.50, 0.60

    l_clean = cv2.GaussianBlur(lum, (0, 0), sigmaX=s_denoise, sigmaY=s_denoise)
    l_mid = cv2.GaussianBlur(lum, (0, 0), sigmaX=s_mid, sigmaY=s_mid)
    l_broad = cv2.GaussianBlur(lum, (0, 0), sigmaX=s_broad, sigmaY=s_broad)

    # Dark creases & speaking folds (positive where a crease/fold is darker than surrounding skin)
    fine_crease = np.clip(l_mid - l_clean, 0.0, 1.0)
    mid_fold = np.clip(l_broad - l_mid, 0.0, 1.0)

    # Soft HED-style Scharr gradient on cleaned luminance (captures lip edges, eyelids, jaw shadow, teeth edges)
    gx = cv2.Scharr(l_clean, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(l_clean, cv2.CV_32F, 0, 1) / 16.0
    grad = np.sqrt(gx * gx + gy * gy)

    # Normalize each component robustly inside the face mask (98th percentile so lighting changes stay consistent)
    inside = mask_soft > 0.35
    def _norm(arr: np.ndarray, floor_p: float) -> np.ndarray:
        if inside.any():
            vals = arr[inside]
            hi = float(np.percentile(vals, 98.5))
            lo = float(np.percentile(vals, floor_p))
        else:
            hi, lo = float(np.max(arr)), 0.0
        denom = max(hi - lo, 1e-4)
        return np.clip((arr - lo) / denom, 0.0, 1.0)

    n_fine = _norm(fine_crease, 45.0)
    n_fold = _norm(mid_fold, 40.0)
    n_grad = _norm(grad, 35.0)

    combined = w_fine * n_fine + w_fold * n_fold + w_grad * n_grad

    # Boost dynamic speaking expression zones (mouth/nasolabial/chin/jaw + brows/eyes) using landmarks
    if p68 is not None and len(p68) >= 68 and np.isfinite(p68).all():
        boost = np.ones((h, w), dtype=np.float32)
        zone_map = np.zeros((h, w), dtype=np.float32)
        # Mouth + nasolabial + chin triangle (nose base 31..35, mouth 48..67, chin 6..10)
        speak_idx = list(range(31, 36)) + list(range(48, 68)) + list(range(6, 11))
        sp = np.round(p68[speak_idx]).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillConvexPoly(zone_map, cv2.convexHull(sp), 1.0)
        # Brows + eyes (17..26, 36..47)
        eye_idx = list(range(17, 27)) + list(range(36, 48))
        ep = np.round(p68[eye_idx]).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillConvexPoly(zone_map, cv2.convexHull(ep), 0.75)
        zone_blur = cv2.GaussianBlur(zone_map, (0, 0), sigmaX=max(2.0, 0.04 * face_sz), sigmaY=max(2.0, 0.04 * face_sz))
        boost = 0.85 + 0.45 * zone_blur
        combined = combined * boost

    # Gamma-shape for clean dark background + crisp bright expression creases
    out_f = np.power(np.clip(combined * float(strength), 0.0, 1.0), 0.85) * mask_soft
    u8 = np.round(np.clip(out_f * 255.0, 0.0, 255.0)).astype(np.uint8)
    return cv2.merge([u8, u8, u8])


def render_expression_control(
    bgr: np.ndarray,
    canvas_bgr: np.ndarray,
    pts620: np.ndarray,
    classes: np.ndarray,
    p68: Optional[np.ndarray],
    iris: Optional[np.ndarray],
    face_mask_u8: Optional[np.ndarray],
    *,
    mode: str,
    line_w: int = 1,
    micro_strength: float = 0.75,
    micro_scale: str = "speaking folds",
    include_jaw: bool = True,
    include_mouth: bool = True,
) -> None:
    """Render any of the VFX production facial expression modes into `canvas_bgr` in-place."""
    if mode == "speaking micro-textures only (face-masked HED)":
        tex = extract_speaking_micro_textures(
            bgr, face_mask_u8, p68=p68, pts620=pts620,
            strength=micro_strength, detail_scale=micro_scale,
        )
        canvas_bgr[:] = np.maximum(canvas_bgr, tex)
        return

    if mode == "620 mesh + speaking micro-textures (all models)":
        tex = extract_speaking_micro_textures(
            bgr, face_mask_u8, p68=p68, pts620=pts620,
            strength=micro_strength, detail_scale=micro_scale,
        )
        # Keep micro-textures subtle underneath the crisp 620-point expression mesh so neither overpowers the other
        canvas_bgr[:] = np.maximum(canvas_bgr, np.round(tex.astype(np.float32) * 0.80).astype(np.uint8))
        render_dense_620_mesh(
            canvas_bgr, pts620, classes, p68=p68, iris=iris,
            line_w=line_w, include_jaw=include_jaw, include_mouth=include_mouth,
            include_teeth=True, include_skin_mesh=True, mesh_opacity=0.60,
        )
        return

    if mode == "620 dense mesh (jaw + expression + teeth)":
        render_dense_620_mesh(
            canvas_bgr, pts620, classes, p68=p68, iris=iris,
            line_w=line_w, include_jaw=include_jaw, include_mouth=include_mouth,
            include_teeth=True, include_skin_mesh=True, mesh_opacity=0.72,
        )
        return

    if mode == "openpose_face + dense_jaw_mouth":
        render_dense_620_mesh(
            canvas_bgr, pts620, classes, p68=p68, iris=iris,
            line_w=line_w, include_jaw=include_jaw, include_mouth=include_mouth,
            include_teeth=True, include_skin_mesh=False, mesh_opacity=0.0,
        )
        return
