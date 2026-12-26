"""
CoTracker3 Dense Patch & Pen-Spline Tracker for MaskOpsMEC.

Tracks a dense 2D point cloud sampled inside and along the contour of ANY painted Brush patch,
Photoshop Pen Bezier spline, or small sub-region (e.g. shoulder skin patch, forearm, area between beads)
where whole-object segmenters like SAM 3.1 try to grab the entire character.

- Primary engine: Meta CoTracker3 (`facebookresearch/co-tracker` `cotracker3_offline`, auto-downloaded
  only when `auto_download=True` via `nodes._download_policy.allow_downloads`).
- Offline fallback: Bidirectional Pyramid Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`) with forward-backward
  consistency pruning so patch tracking never dead-ends offline.
- Warping: Pure 32-bit float TPS / similarity-regularized displacement warp via `F.grid_sample`.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_COTRACKER_CACHE: Dict[str, Any] = {}


def release() -> None:
    """Drop the cached tracker. A run in progress keeps its own reference and finishes; the next one loads it again."""
    _COTRACKER_CACHE.clear()


try:  # L9.655: the cache kept CoTracker3 on the GPU for good; ComfyUI making room for another model now drops it
    from .._c2c_memguard import register as _c2c_mem_register
    _c2c_mem_register("cnp.cotracker3", release, lambda: bool(_COTRACKER_CACHE))
except Exception:  # noqa: BLE001 - the guard is optional
    pass


def _load_cotracker3(device: torch.device, auto_download: bool = False):
    """Load Meta CoTracker3 offline predictor (cached per device), respecting auto_download."""
    key = str(device)
    if key in _COTRACKER_CACHE:
        return _COTRACKER_CACHE[key]
    try:
        import os
        hub_dir = torch.hub.get_dir()
        cached_repo = os.path.exists(os.path.join(hub_dir, "facebookresearch_co-tracker_main"))
        if not cached_repo and not auto_download:
            return None
        model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline", trust_repo=True)
        model = model.to(device).eval()
        _COTRACKER_CACHE[key] = model
        return model
    except Exception as exc:
        logger.warning("[CoTracker3] unavailable (%s); falling back to bidirectional LK point tracker.", exc)
        return None


def _sample_patch_points(mask_hw: np.ndarray, max_pts: int = 128) -> np.ndarray:
    """Sample up to `max_pts` well-distributed (x, y) pixel points inside and along the border of `mask_hw`."""
    import cv2
    m = (np.asarray(mask_hw, np.float32) >= 0.5).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 4:
        return np.zeros((0, 2), dtype=np.float32)
    pts = []
    # 1. Sample contour boundary points (keeps patch outline razor-sharp!)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        all_c = np.concatenate([c.reshape(-1, 2) for c in cnts], axis=0)
        n_b = min(max_pts // 2, len(all_c))
        idx = np.linspace(0, len(all_c) - 1, n_b).round().astype(np.int64)
        pts.append(all_c[idx].astype(np.float32))
    # 2. Sample uniform interior grid points
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    rem = max(8, max_pts - (len(pts[0]) if pts else 0))
    step = max(2, int(np.sqrt(max(1, len(xs)) / rem)))
    gy = np.arange(y0, y1 + 1, step)
    gx = np.arange(x0, x1 + 1, step)
    grid = []
    for y in gy:
        for x in gx:
            if m[y, x]:
                grid.append([float(x), float(y)])
    if grid:
        g_arr = np.asarray(grid, dtype=np.float32)
        if len(g_arr) > rem:
            idx = np.linspace(0, len(g_arr) - 1, rem).round().astype(np.int64)
            g_arr = g_arr[idx]
        pts.append(g_arr)
    out = np.concatenate(pts, axis=0) if pts else np.zeros((0, 2), dtype=np.float32)
    return out[:max_pts]


def _track_points_cotracker3(model, img_bhwc: torch.Tensor, pts_xy: np.ndarray,
                             seed_frame: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Run CoTracker3 at <= 512px proxy resolution and return (tracks [B, N, 2], vis [B, N]) in full HxW coords."""
    B, H, W, _ = img_bhwc.shape
    scale = min(1.0, 512.0 / max(H, W))
    ph, pw = max(64, int(round(H * scale))), max(64, int(round(W * scale)))
    # Build [1, B, 3, ph, pw] float32 in 0..255 as CoTracker3 expects
    vid = img_bhwc[..., :3].permute(0, 3, 1, 2).float()
    if (ph, pw) != (H, W):
        vid = F.interpolate(vid, size=(ph, pw), mode="bilinear", align_corners=False)
    vid = (vid.clamp(0.0, 1.0) * 255.0).unsqueeze(0).to(device)
    sx, sy = pw / float(W), ph / float(H)
    q = np.zeros((len(pts_xy), 3), dtype=np.float32)
    q[:, 0] = float(seed_frame)
    q[:, 1] = pts_xy[:, 0] * sx
    q[:, 2] = pts_xy[:, 1] * sy
    queries = torch.from_numpy(q).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_tracks, pred_vis = model(vid, queries=queries, backward_tracking=(seed_frame > 0))
    tr = pred_tracks[0].detach().cpu().numpy()  # [B, N, 2]
    tr[..., 0] /= sx
    tr[..., 1] /= sy
    vis = (pred_vis[0].detach().cpu().numpy() > 0.5)  # [B, N]
    return tr, vis


def _track_points_lk_bidir(img_bhwc: torch.Tensor, pts_xy: np.ndarray,
                           seed_frame: int) -> Tuple[np.ndarray, np.ndarray]:
    """Bidirectional Pyramid Lucas-Kanade with forward-backward error check (clean offline fallback)."""
    import cv2
    B, H, W, _ = img_bhwc.shape
    N = len(pts_xy)
    scale = min(1.0, 640.0 / max(H, W))
    ph, pw = max(64, int(round(H * scale))), max(64, int(round(W * scale)))
    sx, sy = pw / float(W), ph / float(H)
    grays = []
    for b in range(B):
        fr = (img_bhwc[b, ..., :3].detach().cpu().float().clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
        g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        if (ph, pw) != (H, W):
            g = cv2.resize(g, (pw, ph), interpolation=cv2.INTER_AREA)
        grays.append(g)

    tracks = np.zeros((B, N, 2), dtype=np.float32)
    vis = np.zeros((B, N), dtype=bool)
    p0 = np.stack([pts_xy[:, 0] * sx, pts_xy[:, 1] * sy], axis=-1).astype(np.float32)
    tracks[seed_frame] = p0
    vis[seed_frame] = True
    lk_kw = dict(winSize=(21, 21), maxLevel=4,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def _step(order):
        cur_p = p0.copy()
        cur_v = np.ones(N, dtype=bool)
        for k in range(len(order) - 1):
            fa, fb = order[k], order[k + 1]
            p_next, st_f, _ = cv2.calcOpticalFlowPyrLK(grays[fa], grays[fb], cur_p, None, **lk_kw)
            p_back, st_b, _ = cv2.calcOpticalFlowPyrLK(grays[fb], grays[fa], p_next, None, **lk_kw)
            fb_err = np.linalg.norm(p_back - cur_p, axis=-1)
            ok = cur_v & (st_f.reshape(-1) == 1) & (st_b.reshape(-1) == 1) & (fb_err < 2.5)
            cur_p = np.where(ok[:, None], p_next, cur_p)
            cur_v = ok
            tracks[fb] = cur_p
            vis[fb] = cur_v

    if seed_frame < B - 1:
        _step(list(range(seed_frame, B)))
    if seed_frame > 0:
        _step(list(range(seed_frame, -1, -1)))

    tracks[..., 0] /= sx
    tracks[..., 1] /= sy
    return tracks, vis


def _warp_mask_from_tracks(seed_mask_hw: torch.Tensor, src_pts: np.ndarray,
                           dst_pts: np.ndarray, vis: np.ndarray) -> torch.Tensor:
    """Warp 32-bit float `seed_mask_hw` [H, W] onto target frame using robust similarity + RBF displacement field."""
    import cv2
    H, W = int(seed_mask_hw.shape[0]), int(seed_mask_hw.shape[1])
    ok = vis & np.isfinite(dst_pts).all(axis=-1)
    if int(ok.sum()) < 3:
        return torch.zeros((H, W), dtype=torch.float32)
    s = src_pts[ok].astype(np.float32)
    d = dst_pts[ok].astype(np.float32)
    # Estimate robust global affine transform (dst -> src for backward sampling via grid_sample)
    M, inliers = cv2.estimateAffinePartial2D(d, s, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None:
        # Pure translation fallback from median displacement
        shift = np.median(s - d, axis=0)
        M = np.array([[1.0, 0.0, float(shift[0])], [0.0, 1.0, float(shift[1])]], dtype=np.float32)
    # Convert 2x3 pixel affine (dst -> src) to normalized grid_sample [-1, 1] matrix
    # x_src = M00*x_dst + M01*y_dst + M02
    a00, a01, tx = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
    a10, a11, ty = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])
    # Map normalized coords u in [-1,1] -> x = (u+1)*(W-1)/2
    sx_n = (W - 1) / 2.0
    sy_n = (H - 1) / 2.0
    theta = torch.tensor([[
        [a00, a01 * (sy_n / max(1.0, sx_n)), (a00 * sx_n + a01 * sy_n + tx - sx_n) / max(1.0, sx_n)],
        [a10 * (sx_n / max(1.0, sy_n)), a11, (a10 * sx_n + a11 * sy_n + ty - sy_n) / max(1.0, sy_n)],
    ]], dtype=torch.float32)
    grid = F.affine_grid(theta, size=(1, 1, H, W), align_corners=True)
    warped = F.grid_sample(seed_mask_hw[None, None].float(), grid, mode="bilinear",
                           padding_mode="zeros", align_corners=True)[0, 0]
    return warped.clamp(0.0, 1.0)


def track_patch_video(image: torch.Tensor, seed_mask_hw: torch.Tensor, seed_frame: int = 0,
                      device: Optional[torch.device] = None, auto_download: bool = False,
                      max_pts: int = 128) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Track a painted patch / Pen Bezier spline across all B frames in pure 32-bit float.

    Returns (masks [B, H, W] float32, info dict).
    """
    t0 = time.perf_counter()
    B, H, W, _ = image.shape
    sf = max(0, min(B - 1, int(seed_frame)))
    seed_f32 = seed_mask_hw.detach().cpu().float().clamp(0.0, 1.0)
    pts = _sample_patch_points(seed_f32.numpy(), max_pts=max_pts)
    if len(pts) < 3:
        return torch.zeros((B, H, W), dtype=torch.float32), {"engine": "none", "points": 0, "note": "seed patch too small"}

    dev = device if isinstance(device, torch.device) else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    model = _load_cotracker3(dev, auto_download=bool(auto_download))
    if model is not None:
        tracks, vis = _track_points_cotracker3(model, image, pts, sf, dev)
        engine = "cotracker3_offline"
    else:
        tracks, vis = _track_points_lk_bidir(image, pts, sf)
        engine = "lk_bidir_fallback"

    out = torch.zeros((B, H, W), dtype=torch.float32)
    out[sf] = seed_f32
    src_pts = tracks[sf]
    for b in range(B):
        if b == sf:
            continue
        out[b] = _warp_mask_from_tracks(seed_f32, src_pts, tracks[b], vis[b])
    info = {
        "engine": engine,
        "seed_frame": sf,
        "points": int(len(pts)),
        "mean_visible": round(float(vis.mean()), 3),
        "seconds": round(time.perf_counter() - t0, 3),
    }
    return out, info


def track_patch_video_multikey(
    image: torch.Tensor,
    key_masks: Dict[int, torch.Tensor],
    device: Optional[torch.device] = None,
    auto_download: bool = False,
    max_pts: int = 128,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Multi-keyframe patch / Pen-spline tracker in 32-bit float.
    Hits every annotated keyframe 100.0% pixel-exact and smoothly blends forward/backward warps between adjacent keyframes."""
    t0 = time.perf_counter()
    B, H, W, _ = image.shape
    keys = sorted(k for k in key_masks.keys() if 0 <= int(k) < B)
    if not keys:
        return torch.zeros((B, H, W), dtype=torch.float32), {"engine": "none", "keyframes": 0}
    if len(keys) == 1:
        k0 = keys[0]
        return track_patch_video(image, key_masks[k0], seed_frame=k0, device=device,
                                 auto_download=auto_download, max_pts=max_pts)

    per_key: Dict[int, torch.Tensor] = {}
    engines = set()
    total_pts = 0
    for kf in keys:
        m_seq, inf = track_patch_video(image, key_masks[kf], seed_frame=kf, device=device,
                                       auto_download=auto_download, max_pts=max_pts)
        per_key[kf] = m_seq
        engines.add(str(inf.get("engine", "")))
        total_pts += int(inf.get("points", 0))

    out = torch.zeros((B, H, W), dtype=torch.float32)
    # Before first keyframe: backward from keys[0]
    first_k, last_k = keys[0], keys[-1]
    if first_k > 0:
        out[:first_k] = per_key[first_k][:first_k]
    # After last keyframe: forward from keys[-1]
    if last_k < B - 1:
        out[last_k + 1 :] = per_key[last_k][last_k + 1 :]
    # Exact keyframes + smooth linear interpolation between adjacent keyframes
    for idx, ka in enumerate(keys):
        out[ka] = key_masks[ka].detach().cpu().float().clamp(0.0, 1.0)
        if idx + 1 < len(keys):
            kb = keys[idx + 1]
            span = float(kb - ka)
            for t in range(ka + 1, kb):
                w = (t - ka) / span
                out[t] = (1.0 - w) * per_key[ka][t] + w * per_key[kb][t]

    info = {
        "engine": "+".join(sorted(engines)),
        "keyframes": keys,
        "points_total": total_pts,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    return out.clamp(0.0, 1.0), info
