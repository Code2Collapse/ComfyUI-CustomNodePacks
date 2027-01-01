"""L9.530 step b (2026-12-14): flow-warped temporal alpha smoothing for MaskOpsMEC.

For every frame t >= 1 the previous SMOOTHED alpha is warped onto frame t with dense optical flow (OpenCV DIS, no
weights) and EMA-blended into frame t's alpha - only inside the unknown trimap band (solid fg / bg never move) and
only where the warp is photometrically trustworthy (the warped previous image matches frame t), so occlusions and
disocclusions keep the current frame's own alpha.

Flow direction (memory flow-warp-direction): to pull frame t-1 onto frame t's pixel grid we need, for each pixel of
frame t, where it came from in t-1 - the flow t -> t-1 (``calcOpticalFlow(cur, prev)``), sampled with
``cv2.remap(prev, x + fx, y + fy)``.

"off" (default) = this module never runs: every output exactly as before. Experimental: no A/B evidence yet.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

try:
    import c2c_rust_core as _c2c_rs
    _HAS_C2C_RUST = True
except Exception:
    _c2c_rs = None
    _HAS_C2C_RUST = False

SMOOTH_MODES = ("off", "flow_ema", "flow_bidir_median")
PHOTO_TOL = 0.08          # Cinema-grain tolerant 3x3-mean RGB abs error (0..1) for optical-flow trust


_REMAP_VARIANT: Optional[int] = None    # L9.607 X9: which native remap reproduces this cv2.remap (-1 = none)


def _native_remap_variant() -> int:
    """L9.607 X9: OpenCV 4.x remaps float maps on a 1/32 px grid, 5.x with exact fractions and fused multiply-adds;
    the native kernel has both. This probes the installed cv2.remap once against each and returns the one that is
    bit-identical (0 or 1), or -1 (then the Python path runs)."""
    global _REMAP_VARIANT
    if _REMAP_VARIANT is not None:
        return _REMAP_VARIANT
    _REMAP_VARIANT = -1
    try:
        import cv2
        fn = getattr(_c2c_rs, "remap_linear_replicate_rs", None)
        if fn is None:
            return _REMAP_VARIANT
        rng = np.random.default_rng(1607)
        h, w = 23, 31
        src = (rng.random((h, w, 3), dtype=np.float32) * np.float32(1.7)).astype(np.float32)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx = np.ascontiguousarray(gx + rng.normal(0.0, 2.5, (h, w)).astype(np.float32))
        my = np.ascontiguousarray(gy + rng.normal(0.0, 2.5, (h, w)).astype(np.float32))
        ref3 = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        src1 = np.ascontiguousarray(src[..., 0])
        ref1 = cv2.remap(src1, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for variant in (0, 1):
            out3 = np.asarray(fn(src, mx, my, variant))
            out1 = np.asarray(fn(src1[..., None], mx, my, variant))[..., 0]
            if np.array_equal(out3, ref3) and np.array_equal(out1, ref1):
                _REMAP_VARIANT = variant
                break
    except Exception:  # noqa: BLE001 - any probe failure keeps the Python path
        _REMAP_VARIANT = -1
    return _REMAP_VARIANT


def _interrupt_check() -> None:
    try:
        import comfy.model_management as mm
    except Exception:  # noqa: BLE001 - outside ComfyUI (tests)
        return
    mm.throw_exception_if_processing_interrupted()


#: L7.155: frames of the bidirectional median are independent; OpenCV and numpy release the GIL on whole-frame work
_FLOW_WORKERS = 6


def _map_frames(fn, frames: Sequence[int], h: int, w: int) -> list:
    """[fn(i, dis) for i in frames] on a few threads, in frame order. Each thread has its own DIS object (it keeps
    buffers), each frame's arithmetic is unchanged, so the results are those of the plain loop. Workers are capped so
    the temporaries (~80 bytes per pixel and thread) stay under 2 GB. Stop works between frames."""
    import os
    import threading

    import cv2
    local = threading.local()

    def one(i):
        _interrupt_check()
        dis = getattr(local, "dis", None)
        if dis is None:
            dis = local.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        return fn(i, dis)

    n = max(1, min(_FLOW_WORKERS, len(frames), (os.cpu_count() or 2) // 2, (2 << 30) // max(1, 80 * h * w)))
    if n == 1:
        return [one(i) for i in frames]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=n, thread_name_prefix="c2c-flow") as ex:
        jobs = [ex.submit(one, i) for i in frames]
        try:
            return [j.result() for j in jobs]
        except BaseException:
            for j in jobs:
                j.cancel()
            raise


def _mean3(x: np.ndarray) -> np.ndarray:
    """x[..., :3].mean(axis=-1), the same bits for float32, several times faster (numpy's loop over 3 values is slow)."""
    m = x[..., 0] + x[..., 1]
    m += x[..., 2]
    m /= np.float32(3)
    return m


def _median3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """np.median(np.stack((a, b, c)), axis=0), the same bits, without sorting. A nan stays a nan in both."""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    np.minimum(hi, c, out=hi)
    return np.maximum(lo, hi, out=hi)


def _gray_u8(img_hwc: np.ndarray) -> np.ndarray:
    g = _mean3(img_hwc) if img_hwc.shape[-1] >= 3 else img_hwc[..., 0]
    return np.clip(g * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _backward_maps(flow_cur_to_prev: np.ndarray):
    h, w = flow_cur_to_prev.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return gx + flow_cur_to_prev[..., 0], gy + flow_cur_to_prev[..., 1]


def smooth_alpha(image_bhwc: torch.Tensor, alpha_bhw: torch.Tensor, trimap_bhw: Optional[torch.Tensor],
                 strength: float):
    """Returns (smoothed alpha (B,H,W) float32 CPU, frames_blended:int)."""
    import cv2

    a = alpha_bhw.float().cpu().clamp(0, 1).numpy().copy()
    B, H, W = a.shape
    img = image_bhwc[..., :3].float().cpu().numpy()
    if img.shape[:3] != (B, H, W):
        raise ValueError(f"temporal_smooth: image {tuple(img.shape[:3])} does not match alpha {(B, H, W)}.")
    if trimap_bhw is not None and tuple(trimap_bhw.shape) == (B, H, W):
        t = trimap_bhw.float().cpu().numpy()
        band = (t > 0.01) & (t < 0.99)
    else:
        band = (a > 0.01) & (a < 0.99)
    s = float(min(max(strength, 0.0), 1.0))
    if B < 2 or s <= 0.0:
        return torch.from_numpy(a), 0
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    prev_g = _gray_u8(img[0])
    blended = 0
    for i in range(1, B):
        _interrupt_check()
        cur_g = _gray_u8(img[i])
        flow = dis.calc(cur_g, prev_g, None)               # t -> t-1: where each pixel of t was in t-1
        mx, my = _backward_maps(flow)
        warped_a = cv2.remap(a[i - 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped_i = cv2.remap(np.ascontiguousarray(img[i - 1]), mx, my, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        err = cv2.blur(_mean3(np.abs(warped_i - img[i])), (3, 3))   # a patch, not one pixel
        trust = np.clip(1.0 - err / PHOTO_TOL, 0.0, 1.0)
        w = (s * trust) * band[i]
        if bool((w > 0).any()):
            a[i] = (1.0 - w) * a[i] + w * warped_a
            blended += 1
        prev_g = cur_g
    return torch.from_numpy(a.astype(np.float32)), blended


def smooth_alpha_bidir_median(
    image_bhwc: torch.Tensor,
    alpha_bhw: torch.Tensor,
    trimap_bhw: Optional[torch.Tensor],
    strength: float = 0.85,
):
    """Motion-compensated bidirectional 3-frame median (t-1 -> t AND t+1 -> t via half-res DIS optical flow).
    Kills single-frame SAM3 boundary chatter & matte flicker WITHOUT smearing fast-moving edges."""
    import cv2

    a = alpha_bhw.float().cpu().clamp(0, 1).numpy().copy()
    B, H, W = a.shape
    s = float(min(max(strength, 0.0), 1.0))
    if B < 3 or s <= 0.0:
        return torch.from_numpy(a), 0
    img = image_bhwc[..., :3].float().cpu().numpy()
    if img.shape[:3] != (B, H, W):
        return torch.from_numpy(a), 0

    # Compute DIS flow at half-res (capped <= 640px) for ~6x speed on 2K/4K plates, then upsample flow smoothly
    f_scale = min(1.0, 640.0 / float(max(H, W)))
    fw, fh = max(32, int(round(W * f_scale))), max(32, int(round(H * f_scale)))
    def _gray(i, _dis):
        g = _gray_u8(img[i])
        return cv2.resize(g, (fw, fh), interpolation=cv2.INTER_AREA) if f_scale < 0.99 else g

    grays = _map_frames(_gray, range(B), H, W)

    # Native path (L9.607 X9): the v2 kernel runs this function's Python algorithm step for step (flow resize,
    # remap, 3x3 error blur, disagree zone, min trust, median of the raw warps) and reproduces it bit for bit when the
    # probe finds the installed OpenCV's remap variant. Older wheels (other algorithm) and unknown OpenCV builds take
    # the Python path below, so installing the wheel no longer changes the output.
    native_ok = _HAS_C2C_RUST and hasattr(_c2c_rs, "bidir_flow_median_fuse_v2_rs") and int(img.shape[-1]) == 3
    variant = _native_remap_variant() if native_ok else -1
    if variant >= 0:
        # L9.607 X8: DIS returns the flow at the GRAY size - grays are resized only when f_scale < 0.99 and fw/fh are
        # floored at 32, so (fh, fw) is not always that size (360x644, or a side < 32, failed to broadcast).
        gh, gw = int(grays[0].shape[0]), int(grays[0].shape[1])
        fl_prev = np.empty((B - 2, gh, gw, 2), dtype=np.float32)
        fl_next = np.empty((B - 2, gh, gw, 2), dtype=np.float32)

        def _flows(i, dis):
            fl_prev[i - 1] = dis.calc(grays[i], grays[i - 1], None)
            fl_next[i - 1] = dis.calc(grays[i], grays[i + 1], None)

        _map_frames(_flows, range(1, B - 1), H, W)
        if trimap_bhw is not None and tuple(trimap_bhw.shape) == (B, H, W):
            tri_np = np.ascontiguousarray(trimap_bhw.float().cpu().numpy(), dtype=np.float32)
        else:
            tri_np = np.ascontiguousarray(a, dtype=np.float32)
        resize = f_scale < 0.99
        out_rs, blended = _c2c_rs.bidir_flow_median_fuse_v2_rs(
            np.ascontiguousarray(img, dtype=np.float32),
            np.ascontiguousarray(a, dtype=np.float32),
            tri_np,
            fl_prev,
            fl_next,
            float(s),
            float(PHOTO_TOL),
            bool(resize),
            float(W / float(fw)) if resize else 1.0,
            float(H / float(fh)) if resize else 1.0,
            int(variant),
        )
        return torch.from_numpy(np.asarray(out_rs, dtype=np.float32)), int(blended)

    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out = a.copy()

    def _warp_from(src_idx: int, cur_idx: int, dis):
        fl = dis.calc(grays[cur_idx], grays[src_idx], None)
        if f_scale < 0.99:
            fl = cv2.resize(fl, (W, H), interpolation=cv2.INTER_LINEAR)
            fl[..., 0] *= (W / float(fw))
            fl[..., 1] *= (H / float(fh))
        mx, my = gx + fl[..., 0], gy + fl[..., 1]
        wa = cv2.remap(a[src_idx], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wi = cv2.remap(np.ascontiguousarray(img[src_idx]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err = cv2.blur(_mean3(np.abs(wi - img[cur_idx])), (3, 3))
        trust = np.clip(1.0 - err / PHOTO_TOL, 0.0, 1.0)
        return wa, trust

    def _median(i, dis) -> int:
        wa_p, tr_p = _warp_from(i - 1, i, dis)
        wa_n, tr_n = _warp_from(i + 1, i, dis)
        # Motion-compensated 3-tap median kills single-frame pops & edge chatter!
        med = _median3(wa_p, a[i], wa_n)
        # Apply across both the unknown trimap band AND any frame-to-frame boundary disagreement
        disagree = np.maximum(np.abs(wa_p - a[i]), np.abs(wa_n - a[i])) > 0.04
        if trimap_bhw is not None and tuple(trimap_bhw.shape) == (B, H, W):
            t = trimap_bhw[i].float().cpu().numpy()
            zone = ((t > 0.01) & (t < 0.99)) | disagree
        else:
            zone = ((a[i] > 0.01) & (a[i] < 0.99)) | disagree
        trust = np.minimum(tr_p, tr_n)
        w = (s * trust) * zone.astype(np.float32)
        if bool((w > 0).any()):
            out[i] = (1.0 - w) * a[i] + w * med
            return 1
        return 0

    blended = sum(_map_frames(_median, range(1, B - 1), H, W))
    return torch.from_numpy(out.astype(np.float32)), blended


def apply_to_outputs(out: Sequence[Any], image_bhwc: torch.Tensor, mode: str, strength: float, *,
                     premultiply: bool = True, split_masks: bool = True, edge_band_radius: int = 4):
    """alpha (1) smoothed; preview (2) when premultiplied, foreground (18), edge/inside/outside (10-12) re-made;
    info (7) gets "temporal_smooth". ``mode`` "off" returns ``out`` itself (same object, bit-identical)."""
    mode = str(mode or "off")
    if mode == "off":
        return out
    if mode not in SMOOTH_MODES:
        raise ValueError(f"temporal_smooth {mode!r} is not one of {', '.join(SMOOTH_MODES)}.")
    out = list(out)
    alpha = out[1] if len(out) > 1 else None
    note: Dict[str, Any] = {"mode": mode, "strength": float(strength), "flow": "cv2 DIS (t -> t-1)",
                            "experimental": True}
    if not isinstance(alpha, torch.Tensor) or alpha.ndim != 3 or int(alpha.shape[0]) < 2:
        note["skipped"] = "needs a video alpha (2+ frames)"
        return tuple(_with_note(out, note))
    tri = out[3] if len(out) > 3 and isinstance(out[3], torch.Tensor) else None
    if tri is not None and tri.ndim == 4:
        tri = tri[..., 0]
    if mode == "flow_bidir_median":
        new_a, n = smooth_alpha_bidir_median(image_bhwc, alpha, tri, strength)
    else:
        new_a, n = smooth_alpha(image_bhwc, alpha, tri, strength)
    note["frames_blended"] = int(n)
    out[1] = new_a.to(alpha.dtype)
    img = image_bhwc[..., :3].float().cpu()
    if len(out) > 8 and isinstance(out[8], torch.Tensor) and tuple(out[8].shape) == tuple(img.shape):
        img = out[8].float().cpu()
    if tuple(img.shape[:3]) == tuple(new_a.shape):
        fg = (img * new_a.unsqueeze(-1)).clamp(0, 1)
        if premultiply and isinstance(out[2], torch.Tensor):
            out[2] = fg
        if len(out) > 18 and isinstance(out[18], torch.Tensor):
            out[18] = fg if premultiply else fg.clone()
    if split_masks and len(out) > 12:
        from . import _vfx
        e, i, o = _vfx.edge_inside_outside(new_a, edge_radius=int(edge_band_radius))
        out[10], out[11], out[12] = e.cpu(), i.cpu(), o.cpu()
    return tuple(_with_note(out, note))


def _with_note(out, note):
    if len(out) > 7 and isinstance(out[7], str):
        try:
            info = json.loads(out[7])
        except Exception:  # noqa: BLE001
            return out
        if isinstance(info, dict):
            info["temporal_smooth"] = note
            out[7] = json.dumps(info, default=str)
    return out
