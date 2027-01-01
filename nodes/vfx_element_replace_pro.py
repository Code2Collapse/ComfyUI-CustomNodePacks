"""
VFXElementReplacePrepC2C & VFXElementCompositeProC2C — Production 32-bit Float
Face / Mouth / Element Replacement Prep & Multi-Band Seamless Compositor.

Designed to make local image-edit models (Qwen Image 2.1, MiniMax H3 Image, Flux 3 Klein,
Fibo 2, SDXL) beat cloud API models on real 2K-4K VFX plates:

1. VFXElementReplacePrepC2C:
   - Crops plate + edit_mask tightly around the edit zone with configurable surrounding context
     (giving the diffusion model 3x-5x more pixel density on the mouth/face/element while keeping
     head pose, eyes, beard, and lighting direction in-frame).
   - Auto-crops ref_image to its face (or optional ref_mask) at matching resolution so 100% of
     reference tokens carry crisp anatomy & skin micro-detail instead of background clutter.
   - Emits a zero-conflict ControlNet guide (original plate outside the dilated edit zone,
     neutralized inside the edit zone so Canny/Depth never fights the new anatomy!).
   - All resampling uses pure 32-bit float separable Lanczos-3 (zero 8-bit truncation, HDR-safe).

2. VFXElementCompositeProC2C:
   - Sub-pixel phase-correlation / ECC spatial alignment on the untouched border ring (cancels
     VAE/DiT 1-4 px drift so stitched faces never shift or double-edge).
   - Ring-calibrated linear-light color & exposure matching (affine / mean_std / reinhard_lab)
     fitted strictly on the preserved ring around the edit zone.
   - 6-level Burt-Adelson Laplacian pyramid seamless blending in 32-bit float (wide smooth
     lighting/skin-tone transition + crisp hair/pore boundary with zero halo).
   - Real plate sensor-grain / film-noise extraction & luminance-matched synthesis inside the
     edited area so generated skin matches native cinema plate sharpness and grain.
   - Bit-exact original plate preservation outside edit_mask and inside protect_mask.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json
import logging
import math
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import obsidian_image_rs as _rs_vfx
    _HAS_RUST_VFX = True
except Exception:
    _rs_vfx = None
    _HAS_RUST_VFX = False

from ._hdr_range import HdrRange, keep_outside, non_finite, outside_sdr, tell_front_end
from ._value_range import value_range
from .face_crop_pro import (
    _parse_stitch_data,
    _box_from_mask_frame,
    _detect_face_box_np,
    _gaussian_blur_2d,
    _lanczos_resize_nchw,
    _snap,
)


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

LOG = logging.getLogger("C2C.ElementReplace")


def _detect_face_box_robust(
    rgb_u8: np.ndarray,
    face_index: int = 0,
    min_frac: float = 0.08,
) -> Optional[Tuple[float, float, float, float]]:
    """Multi-stage face box detector that works on dark-lit, heavily bearded, and stylized/creature faces."""
    h, w = rgb_u8.shape[:2]
    min_abs = float(min(h, w)) * float(max(0.03, min_frac))
    # Stage 1: existing detector (YuNet / Haar)
    bx = _detect_face_box_np(rgb_u8, face_index)
    if bx is not None and (bx[2] - bx[0]) >= min_abs and (bx[3] - bx[1]) >= min_abs:
        return bx
    # Stage 2: CLAHE contrast-lifted multi-cascade OpenCV detection (catches dark cinema & bearded faces!)
    sc = min(1.0, 960.0 / float(max(h, w)))
    sw, sh = max(32, int(round(w * sc))), max(32, int(round(h * sc)))
    min_s = max(40, int(round(min(sw, sh) * max(0.05, float(min_frac)))))
    gray = cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    for min_nb in (5, 3):
        for g_img in (gray_eq, gray):
            for xml in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
                cpath = getattr(cv2.data, "haarcascades", "") + xml
                det = cv2.CascadeClassifier(cpath)
                if det.empty():
                    continue
                found = det.detectMultiScale(g_img, scaleFactor=1.06, minNeighbors=min_nb, minSize=(min_s, min_s))
                if len(found) > 0:
                    boxes = sorted(found.tolist(), key=lambda bb: bb[2] * bb[3], reverse=True)
                    x0, y0, bw, bh = boxes[min(int(face_index), len(boxes) - 1)]
                    if (bw / sc) >= min_abs and (bh / sc) >= min_abs:
                        return (x0 / sc, y0 / sc, (x0 + bw) / sc, (y0 + bh) / sc)
    return None


def _dilate_mask_bhw(m_bhw: torch.Tensor, radius: int) -> torch.Tensor:
    r = int(radius)
    if r <= 0:
        return m_bhw
    k = 2 * r + 1
    # L9.647: the square k x k max pool as a row pass then a column pass. A square window's max is the max of its
    # rows' maxima and both passes pad with -inf, so the values are bit-identical; the work is 2k instead of k*k per
    # pixel (r=60 on CPU: minutes -> well under a second per 512^2 frame).
    x = F.max_pool2d(m_bhw.unsqueeze(1), kernel_size=(1, k), stride=1, padding=(0, r))
    return F.max_pool2d(x, kernel_size=(k, 1), stride=1, padding=(r, 0)).squeeze(1)


def _erode_mask_bhw(m_bhw: torch.Tensor, radius: int) -> torch.Tensor:
    r = int(radius)
    if r <= 0:
        return m_bhw
    return 1.0 - _dilate_mask_bhw(1.0 - m_bhw, r)


def _pad_reflect(x: torch.Tensor, pad: Tuple[int, int, int, int]) -> torch.Tensor:
    """``F.pad(mode="reflect")``; a side as long as the pad or shorter (where F.pad raises) keeps reflecting back and
    forth, as ``numpy.pad`` does (L9.657)."""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if max(pad[0], pad[1]) < w and max(pad[2], pad[3]) < h:
        return F.pad(x, pad, mode="reflect")
    for dim, n, a, b in ((-1, w, pad[0], pad[1]), (-2, h, pad[2], pad[3])):
        if a or b:
            i = torch.arange(-a, n + b, device=x.device).remainder(max(1, 2 * (n - 1)))
            x = x.index_select(dim, torch.where(i >= n, 2 * (n - 1) - i, i))
    return x


def _gaussian_blur_rgb(x_nchw: torch.Tensor, sigma: float) -> torch.Tensor:
    s = float(sigma)
    if s <= 0.15:
        return x_nchw
    ks = max(3, int(math.ceil(s * 3.0)) * 2 + 1)
    half = ks // 2
    coords = torch.arange(-half, half + 1, device=x_nchw.device, dtype=torch.float32)
    kern = torch.exp(-0.5 * (coords / s) ** 2)
    kern = kern / kern.sum()
    c = int(x_nchw.shape[1])
    kx = kern.view(1, 1, 1, ks).expand(c, 1, 1, ks)
    ky = kern.view(1, 1, ks, 1).expand(c, 1, ks, 1)
    y = _pad_reflect(x_nchw, (half, half, half, half))
    y = F.conv2d(y, kx, groups=c)
    y = F.conv2d(y, ky, groups=c)
    return y


def _laplacian_pyramid_blend(
    base_hwc: torch.Tensor,
    fg_hwc: torch.Tensor,
    alpha_hw: torch.Tensor,
    levels: int = 6,
) -> torch.Tensor:
    """32-bit float Burt-Adelson multi-band Laplacian pyramid blend (zero halo across skin/beard seams)."""
    h, w = int(base_hwc.shape[0]), int(base_hwc.shape[1])
    max_lvl = max(1, min(int(levels), int(math.floor(math.log2(max(4, min(h, w))))) - 2))
    b_cur = base_hwc.float().movedim(-1, 0).unsqueeze(0)  # [1, 3, H, W]
    f_cur = fg_hwc.float().movedim(-1, 0).unsqueeze(0)
    m_cur = alpha_hw.float().unsqueeze(0).unsqueeze(0).clamp(0.0, 1.0)

    lap_b: List[torch.Tensor] = []
    lap_f: List[torch.Tensor] = []
    g_m: List[torch.Tensor] = []

    for _ in range(max_lvl):
        g_m.append(m_cur)
        b_blur = _gaussian_blur_rgb(b_cur, 1.2)
        f_blur = _gaussian_blur_rgb(f_cur, 1.2)
        nh, nw = max(2, b_cur.shape[-2] // 2), max(2, b_cur.shape[-1] // 2)
        b_dn = F.interpolate(b_blur, size=(nh, nw), mode="bilinear", align_corners=False)
        f_dn = F.interpolate(f_blur, size=(nh, nw), mode="bilinear", align_corners=False)
        b_up = F.interpolate(b_dn, size=b_cur.shape[-2:], mode="bilinear", align_corners=False)
        f_up = F.interpolate(f_dn, size=f_cur.shape[-2:], mode="bilinear", align_corners=False)
        lap_b.append(b_cur - b_up)
        lap_f.append(f_cur - f_up)
        m_blur = _gaussian_blur_rgb(m_cur, 1.4)
        m_cur = F.interpolate(m_blur, size=(nh, nw), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        b_cur, f_cur = b_dn, f_dn

    # Blend coarsest residual
    out = b_cur * (1.0 - m_cur) + f_cur * m_cur
    for lvl in range(max_lvl - 1, -1, -1):
        out = F.interpolate(out, size=lap_b[lvl].shape[-2:], mode="bilinear", align_corners=False)
        ml = g_m[lvl]
        out = out + (lap_b[lvl] * (1.0 - ml) + lap_f[lvl] * ml)
    return out[0].movedim(0, -1)


def _neighbour_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum of the 4 neighbours of [C,H,W]; a neighbour outside the picture counts 0."""
    out = torch.zeros_like(x)
    out[:, 1:] += x[:, :-1]
    out[:, :-1] += x[:, 1:]
    out[:, :, 1:] += x[:, :, :-1]
    out[:, :, :-1] += x[:, :, 1:]
    return out


def _harmonic_fill(rhs: np.ndarray, inside: np.ndarray, tol: float = 1e-5, max_iter: int = 200) -> Tuple[np.ndarray, bool]:
    """Solve sum over the 4 neighbours (h_i - h_j) = rhs_i for the pixels ``inside``, h = 0 on the other pixels, no
    condition at the picture border. Conjugate gradient on all channels at once; one multigrid V-cycle per step makes
    the number of steps nearly independent of the mask's size (plain CG took minutes on a 700 px mask).
    ``tol`` is the largest correction a step still wants to make. Returns (h, converged)."""
    r = torch.from_numpy(np.ascontiguousarray(rhs, dtype=np.float64)).movedim(-1, 0).contiguous()
    levels = []
    m = torch.from_numpy(np.ascontiguousarray(inside)).to(torch.float64)[None]
    while True:
        deg = _neighbour_sum(torch.ones_like(m))
        levels.append((m, deg))
        h, w = int(m.shape[-2]), int(m.shape[-1])
        if min(h, w) < 8:
            break
        m = F.avg_pool2d(F.pad(m, (0, w % 2, 0, h % 2)), 2).floor()     # all four pixels inside
        if not bool(m.any()):
            break

    def cycle(res, k):
        mk, dg = levels[k]
        step = 0.8 * mk / dg
        last = k == len(levels) - 1
        x = res * step
        for _ in range(30 if last else 1):
            x = x + step * (res - dg * x + _neighbour_sum(x))
        if last:
            return x
        d = (res - dg * x + _neighbour_sum(x)) * mk
        h, w = int(d.shape[-2]), int(d.shape[-1])
        c = 4.0 * F.avg_pool2d(F.pad(d, (0, w % 2, 0, h % 2)), 2) * levels[k + 1][0]
        c = cycle(c, k + 1).repeat_interleave(2, -1).repeat_interleave(2, -2)[:, :h, :w]
        x = x + c * mk
        for _ in range(2):
            x = x + step * (res - dg * x + _neighbour_sum(x))
        return x

    m, deg = levels[0]
    r = r * m
    x = torch.zeros_like(r)
    d, rz, ok = None, None, False
    for _ in range(max_iter):
        _ic_check()
        z = cycle(r, 0)
        if float(z.abs().max()) <= tol:
            ok = True
            break
        new = (r * z).sum(dim=(1, 2), keepdim=True)
        d = z if d is None else z + torch.where(rz > 0, new / rz.clamp_min(1e-300), torch.zeros_like(rz)) * d
        rz = new
        q = (deg * d - _neighbour_sum(d)) * m
        dq = (d * q).sum(dim=(1, 2), keepdim=True)
        a = torch.where(dq > 0, rz / dq.clamp_min(1e-300), torch.zeros_like(rz))
        x += a * d
        r -= a * q
    return x.movedim(0, -1).contiguous().numpy(), ok


def _poisson_clone_float(src: np.ndarray, plate: np.ndarray, mask: np.ndarray, tol: float = 1e-5
                         ) -> Tuple[np.ndarray, bool]:
    """Poisson cloning in float (L9.700). cv2.seamlessClone does this in 256 steps, which would be visible bands on
    log-coded light. Same recipe: the gradients of ``src`` in the mask less a 3 px rim, those of ``plate`` on the rim,
    the plate's values around the mask. Returns (picture, converged); outside ``mask`` it is the plate."""
    inside = mask > 0.5
    ys, xs = np.nonzero(inside)
    out = plate.copy()
    if len(ys) == 0:
        return out, True
    box = (slice(max(0, ys.min() - 1), ys.max() + 2), slice(max(0, xs.min() - 1), xs.max() + 2))
    ins = inside[box]
    s, p = src[box].astype(np.float64), plate[box].astype(np.float64)
    core = cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3)[box] > 0
    # solved for the correction h = result - s. An edge inside the core keeps src's gradient and adds nothing; any
    # other edge takes the plate's, so it adds the difference of (plate - src) along it.
    d = p - s
    d[~ins] = 0.0           # there the result is the plate, whatever src holds
    s = np.where(ins[..., None], s, p)
    rhs = np.zeros_like(d)
    for ax in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        e = np.where((core[a] & core[b])[..., None], 0.0, d[a] - d[b])
        rhs[a] += e
        rhs[b] -= e
    corr, ok = _harmonic_fill(rhs, ins, tol)
    roi = out[box]
    roi[ins] = (s + corr)[ins].astype(np.float32)
    return out, ok


def _estimate_ring_shift_px(
    plate_hwc: np.ndarray,
    edit_hwc: np.ndarray,
    ring_hw: np.ndarray,
    max_shift: float = 8.0,
) -> Tuple[float, float]:
    """Sub-pixel translation (dx, dy) aligning edit_hwc onto plate_hwc using high-pass Sobel gradients on a smooth ring.

    Using gradient magnitude * soft-feathered ring prevents the ring's own binary silhouette from
    self-correlating and pinning phaseCorrelate to (0, 0)!
    """
    if float(ring_hw.sum()) < 256 or max_shift <= 0.0:
        return 0.0, 0.0
    p_l = (0.299 * plate_hwc[..., 0] + 0.587 * plate_hwc[..., 1] + 0.114 * plate_hwc[..., 2]).astype(np.float32)
    e_l = (0.299 * edit_hwc[..., 0] + 0.587 * edit_hwc[..., 1] + 0.114 * edit_hwc[..., 2]).astype(np.float32)
    # Soft-feathered ring eliminates hard silhouette step in FFT
    w_soft = cv2.GaussianBlur(ring_hw.astype(np.float32), (0, 0), 7.0)
    # Local high-pass texture removes DC illumination step & highlights real edges (eyes/beard/beads)
    p_hp = (p_l - cv2.GaussianBlur(p_l, (0, 0), 5.0)) * w_soft
    e_hp = (e_l - cv2.GaussianBlur(e_l, (0, 0), 5.0)) * w_soft
    try:
        (dx, dy), resp = cv2.phaseCorrelate(e_hp, p_hp)
        if resp < 0.04 or math.hypot(dx, dy) > float(max_shift):
            return 0.0, 0.0
        return float(dx), float(dy)
    except Exception:
        return 0.0, 0.0


def _estimate_ring_affine_ecc(
    plate_hwc: np.ndarray,
    edit_hwc: np.ndarray,
    ring_hw: np.ndarray,
    max_shift: float = 12.0,
    max_scale_delta: float = 0.06,
    max_rot_deg: float = 4.0,
) -> Tuple[np.ndarray, float, float, float, float]:
    """
    Zero-offset sub-pixel 2x3 Affine registration (translation + scale + rotation) fitted strictly on ring_hw.
    Uses 3-level coarse-to-fine pyramid (256 -> 512 -> 768) seeded by high-pass FFT phase correlation.
    Returns (M_edit_to_plate [2x3], dx_px, dy_px, scale_est, rot_deg).
    """
    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    if float(ring_hw.sum()) < 256 or max_shift <= 0.0:
        return ident, 0.0, 0.0, 1.0, 0.0

    # Step 1: accurate high-pass translation seed via feathered-ring FFT phase correlation
    dx0, dy0 = _estimate_ring_shift_px(plate_hwc, edit_hwc, ring_hw, max_shift=max_shift)
    M_seed = np.array([[1.0, 0.0, dx0], [0.0, 1.0, dy0]], dtype=np.float32)

    h, w = plate_hwc.shape[:2]
    p_l = (0.299 * plate_hwc[..., 0] + 0.587 * plate_hwc[..., 1] + 0.114 * plate_hwc[..., 2]).astype(np.float32)
    e_l = (0.299 * edit_hwc[..., 0] + 0.587 * edit_hwc[..., 1] + 0.114 * edit_hwc[..., 2]).astype(np.float32)

    # 3-level coarse-to-fine ECC Affine (256 -> 512 -> 768) strictly masked to ring_hw:
    # OpenCV findTransformECC(template=plate, input=edit, warp) solves warp such that
    # warpAffine(edit, warp, WARP_INVERSE_MAP) aligns edit -> plate; thus M_fwd = inv(warp)!
    warp = np.array([[1.0, 0.0, -dx0], [0.0, 1.0, -dy0]], dtype=np.float32)
    prev_s = 1.0
    try:
        for sz, iters, eps in ((256, 80, 1e-4), (512, 60, 5e-5), (768, 40, 2e-5)):
            sc = min(1.0, float(sz) / float(max(h, w)))
            ww, wh = max(64, int(round(w * sc))), max(64, int(round(h * sc)))
            warp[0, 2] *= (sc / prev_s)
            warp[1, 2] *= (sc / prev_s)
            prev_s = sc
            ps = cv2.resize(p_l, (ww, wh), interpolation=cv2.INTER_AREA)
            es = cv2.resize(e_l, (ww, wh), interpolation=cv2.INTER_AREA)
            rs = (cv2.resize(ring_hw.astype(np.float32), (ww, wh), interpolation=cv2.INTER_AREA) > 0.35).astype(np.uint8) * 255
            if int((rs > 0).sum()) < 64:
                return M_seed, dx0, dy0, 1.0, 0.0
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
            _, warp = cv2.findTransformECC(ps, es, warp, cv2.MOTION_AFFINE, crit, rs, 5)
            if sc >= 0.999:
                break
        M_inv = np.vstack([warp, [0.0, 0.0, 1.0]]).astype(np.float64)
        M_inv[0, 2] /= prev_s
        M_inv[1, 2] /= prev_s
        M_fwd = np.linalg.inv(M_inv)[:2, :].astype(np.float32)
        sx = float(math.hypot(M_fwd[0, 0], M_fwd[1, 0]))
        sy = float(math.hypot(M_fwd[0, 1], M_fwd[1, 1]))
        rot = float(math.degrees(math.atan2(M_fwd[1, 0], M_fwd[0, 0])))
        cx, cy = w * 0.5, h * 0.5
        ncx = M_fwd[0, 0] * cx + M_fwd[0, 1] * cy + M_fwd[0, 2]
        ncy = M_fwd[1, 0] * cx + M_fwd[1, 1] * cy + M_fwd[1, 2]
        cdx, cdy = ncx - cx, ncy - cy
        if (
            abs(sx - 1.0) <= max_scale_delta
            and abs(sy - 1.0) <= max_scale_delta
            and abs(rot) <= max_rot_deg
            and math.hypot(cdx, cdy) <= max_shift
        ):
            e_aff = cv2.warpAffine(e_l, M_fwd, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            e_tr = cv2.warpAffine(e_l, M_seed, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            rb = ring_hw > 0.5
            if float(np.abs(e_aff[rb] - p_l[rb]).mean()) <= float(np.abs(e_tr[rb] - p_l[rb]).mean()) + 1e-4:
                return M_fwd, float(cdx), float(cdy), float(0.5 * (sx + sy)), rot
    except Exception:
        pass
    return M_seed, dx0, dy0, 1.0, 0.0


def _warp_affine_hwc(img_hwc: torch.Tensor, M_fwd: np.ndarray) -> torch.Tensor:
    """Apply 2x3 forward pixel affine warp in 32-bit float via bicubic grid_sample."""
    if np.allclose(M_fwd, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32), atol=1e-4):
        return img_hwc
    h, w = int(img_hwc.shape[0]), int(img_hwc.shape[1])
    M3 = np.vstack([M_fwd.astype(np.float64), [0.0, 0.0, 1.0]])
    try:
        Minv = np.linalg.inv(M3)
    except Exception:
        return img_hwc
    # Normalized [-1, 1] coordinate transform for align_corners=False:
    # x_px = (x_n + 1) * w / 2 - 0.5  <->  x_n = (2 * (x_px + 0.5) / w) - 1
    N_to_px = np.array([[w * 0.5, 0.0, w * 0.5 - 0.5], [0.0, h * 0.5, h * 0.5 - 0.5], [0.0, 0.0, 1.0]])
    px_to_N = np.linalg.inv(N_to_px)
    theta_np = (px_to_N @ Minv @ N_to_px)[:2, :].astype(np.float32)
    x = img_hwc.float().movedim(-1, 0).unsqueeze(0)
    theta = torch.from_numpy(theta_np).unsqueeze(0).to(device=x.device, dtype=torch.float32)
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    warped = F.grid_sample(x, grid, mode="bicubic", padding_mode="border", align_corners=False)
    return warped[0].movedim(0, -1)


def _transfer_plate_lighting_shadows(
    plate_hwc: torch.Tensor,
    fg_hwc: torch.Tensor,
    mask_hw: torch.Tensor,
    lighting_strength: float = 0.65,
    chroma_strength: float = 0.75,
    ring_hw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    32-bit float Intrinsic Spatial Illumination, Shadow & Skin-Tone Transfer (universal for faces, 3D, & FX!).
    Preserves plate_hwc's EXACT spatial key-light direction, shadow falloff, white balance, and skin/surface tone,
    while keeping fg_hwc's crisp mid+high-frequency 3D sculpted anatomy / FX detail.
    OpenCV's Lab conversion only holds 0..1, so the transfer runs on that part and what fg_hwc has outside it (HDR
    highlights, negative values) is added back unchanged (L9.655; nothing to add for an SDR fg_hwc).
    """
    ls = float(max(0.0, min(1.0, lighting_strength)))
    cs = float(max(0.0, min(1.0, chroma_strength)))
    if ls <= 1e-4 and cs <= 1e-4:
        return fg_hwc
    h, w = int(plate_hwc.shape[0]), int(plate_hwc.shape[1])
    p_np = plate_hwc.detach().cpu().float().clamp(0.0, 1.0).numpy()
    f_src = fg_hwc.detach().cpu().float()
    f_np = f_src.clamp(0.0, 1.0).numpy()
    p_lab = cv2.cvtColor(p_np, cv2.COLOR_RGB2LAB)  # float32: L in [0..100], a,b in [-127..127]
    f_lab = cv2.cvtColor(f_np, cv2.COLOR_RGB2LAB)

    m_np = mask_hw.detach().cpu().float().numpy()
    nz = np.argwhere(m_np > 0.25)
    if len(nz) > 16:
        span = max(float(nz[:, 0].max() - nz[:, 0].min()), float(nz[:, 1].max() - nz[:, 1].min()))
    else:
        span = float(min(h, w)) * 0.5
    sigma_ill = max(12.0, min(float(min(h, w)) * 0.25, span * 0.22))

    p_L_low = cv2.GaussianBlur(p_lab[..., 0], (0, 0), sigma_ill)
    f_L_low = cv2.GaussianBlur(f_lab[..., 0], (0, 0), sigma_ill)
    f_L_det = f_lab[..., 0] - f_L_low

    out_lab = f_lab.copy()
    if ls > 1e-4:
        # Spatial lighting & shadow transfer from plate_hwc + crisp 3D relief from fg_hwc
        L_relit = f_L_low * (1.0 - ls) + p_L_low * ls + f_L_det
        out_lab[..., 0] = np.clip(L_relit, 0.0, 100.0)
    if cs > 1e-4:
        # Spatial chroma transfer from plate_hwc (keeps subtle local chroma details of fg like lips/bevels)
        sigma_c = max(10.0, sigma_ill * 0.85)
        for ch in (1, 2):
            p_c_low = cv2.GaussianBlur(p_lab[..., ch], (0, 0), sigma_c)
            f_c_low = cv2.GaussianBlur(f_lab[..., ch], (0, 0), sigma_c)
            f_c_det = f_lab[..., ch] - f_c_low
            # If a calibration ring is given, match global chroma offset on the ring too
            if ring_hw is not None:
                rb = ring_hw.detach().cpu().numpy() > 0.5
                if int(rb.sum()) >= 64:
                    p_bias = float(p_lab[..., ch][rb].mean() - f_lab[..., ch][rb].mean())
                    c_target = f_c_low + 0.5 * p_bias + 0.5 * (p_c_low - f_c_low)
                else:
                    c_target = p_c_low
            else:
                c_target = p_c_low
            out_lab[..., ch] = np.clip(f_c_low * (1.0 - cs) + c_target * cs + f_c_det * 0.85, -127.0, 127.0)

    out_rgb = cv2.cvtColor(out_lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    out = torch.from_numpy(out_rgb).clamp(0.0, 1.0)
    if value_range(f_src) != (0.0, 1.0):
        out = out + (f_src - torch.from_numpy(f_np))
    return out.to(device=fg_hwc.device, dtype=torch.float32)


def _tps_warp_image_hwc(
    src_hwc_f32: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    out_w: int,
    out_h: int,
    reg: float = 2.0,
) -> np.ndarray:
    """
    Smooth C2 Thin-Plate Spline (TPS) warp mapping dst_pts (plate coords) -> src_pts (ref coords).
    Eliminates mouth/jaw/nose vertical & horizontal offset while preserving smooth 3D sculpted anatomy.
    """
    # Add 8 border anchors so the warp stays rock-solid outside the face
    bx = np.array([0, out_w * 0.5, out_w - 1, out_w - 1, out_w - 1, out_w * 0.5, 0, 0], dtype=np.float64)
    by = np.array([0, 0, 0, out_h * 0.5, out_h - 1, out_h - 1, out_h - 1, out_h * 0.5], dtype=np.float64)
    border = np.stack([bx, by], axis=1)
    # Transform border points by global affine fit of dst->src
    M_b, _ = cv2.estimateAffinePartial2D(dst_pts.astype(np.float32), src_pts.astype(np.float32), method=cv2.LMEDS)
    if M_b is None:
        border_src = border.copy()
    else:
        border_src = (np.hstack([border, np.ones((8, 1))]) @ M_b.T)

    P = np.vstack([dst_pts.astype(np.float64), border])  # [K, 2] target coords
    Q = np.vstack([src_pts.astype(np.float64), border_src])  # [K, 2] source coords
    # Normalize to [0, 1] for numerical stability
    scale = float(max(out_w, out_h))
    Pn = P / scale
    Qn = Q / scale
    K = Pn.shape[0]
    diff = Pn[:, None, :] - Pn[None, :, :]
    r2 = (diff ** 2).sum(axis=-1)
    U = np.where(r2 > 1e-12, 0.5 * r2 * np.log(np.maximum(r2, 1e-12)), 0.0)
    L = np.zeros((K + 3, K + 3), dtype=np.float64)
    L[:K, :K] = U + np.eye(K) * (reg * 1e-4)
    L[:K, K] = 1.0
    L[:K, K + 1:] = Pn
    L[K, :K] = 1.0
    L[K + 1:, :K] = Pn.T
    Y = np.zeros((K + 3, 2), dtype=np.float64)
    Y[:K] = Qn
    try:
        W_coef = np.linalg.solve(L, Y)  # [K+3, 2]
    except Exception:
        return src_hwc_f32

    # Evaluate TPS smoothly on a 96x96 control grid then bicubic-upsample the displacement map (super fast <15 ms!)
    gw, gh = 96, 96
    gx = np.linspace(0.0, (out_w - 1) / scale, gw)
    gy = np.linspace(0.0, (out_h - 1) / scale, gh)
    xx, yy = np.meshgrid(gx, gy)
    G = np.stack([xx.ravel(), yy.ravel()], axis=1)  # [M, 2]
    gd = G[:, None, :] - Pn[None, :, :]
    gr2 = (gd ** 2).sum(axis=-1)
    gU = np.where(gr2 > 1e-12, 0.5 * gr2 * np.log(np.maximum(gr2, 1e-12)), 0.0)
    map_n = gU @ W_coef[:K] + W_coef[K] + G @ W_coef[K + 1:]
    map_x_s = (map_n[:, 0].reshape(gh, gw) * scale).astype(np.float32)
    map_y_s = (map_n[:, 1].reshape(gh, gw) * scale).astype(np.float32)
    map_x = cv2.resize(map_x_s, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    map_y = cv2.resize(map_y_s, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    return cv2.remap(src_hwc_f32, map_x, map_y, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)


def _extract_ref_element_mask(ref_u8: np.ndarray, ref_mask: Optional[torch.Tensor], h: int, w: int) -> np.ndarray:
    """Extract element mask for ANY 3D render / FX element / prop when ref_mask isn't wired."""
    if ref_mask is not None:
        rm = ref_mask[0] if ref_mask.ndim == 3 else ref_mask
        rm_rs = F.interpolate(rm[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        arr = rm_rs.detach().cpu().numpy().clip(0.0, 1.0)
        if float(arr.max()) > 0.1:
            return arr
    # Automatic foreground cutout from border background color distance (handles 3D renders & isolated FX props!)
    rf = ref_u8.astype(np.float32)
    border = np.concatenate([rf[0, :], rf[-1, :], rf[:, 0], rf[:, -1]], axis=0)
    bg_col = np.median(border, axis=0)
    dist = np.linalg.norm(rf - bg_col[None, None, :], axis=-1)
    thr = max(18.0, float(np.percentile(dist, 40)))
    m = (dist > thr).astype(np.float32)
    # Keep central region if border distance was noisy
    if float(m.mean()) < 0.03 or float(m.mean()) > 0.92:
        yy, xx = np.mgrid[0:h, 0:w]
        ell = (((xx - w * 0.5) / (w * 0.40)) ** 2 + ((yy - h * 0.5) / (h * 0.40)) ** 2) <= 1.0
        return ell.astype(np.float32)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return cv2.GaussianBlur(m, (0, 0), 3.0).clip(0.0, 1.0)


def _warp_subpixel_hwc(img_hwc: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return img_hwc
    h, w = int(img_hwc.shape[0]), int(img_hwc.shape[1])
    x = img_hwc.float().movedim(-1, 0).unsqueeze(0)  # [1, 3, H, W]
    # Affine grid shifts image by (+dx, +dy) pixels -> inverse sample at (-dx, -dy)
    tx = -2.0 * float(dx) / max(1.0, float(w))
    ty = -2.0 * float(dy) / max(1.0, float(h))
    theta = torch.tensor([[[1.0, 0.0, tx], [0.0, 1.0, ty]]], device=x.device, dtype=torch.float32)
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    warped = F.grid_sample(x, grid, mode="bicubic", padding_mode="border", align_corners=False)
    return warped[0].movedim(0, -1)


def _match_color_on_ring(
    plate_hwc: torch.Tensor,
    edit_hwc: torch.Tensor,
    ring_hw: torch.Tensor,
    mode: str = "affine",
    strength: float = 1.0,
) -> torch.Tensor:
    """Calibrate edit_hwc color/exposure strictly against untouched ring_hw pixels of plate_hwc (32-bit float)."""
    s = float(max(0.0, min(1.0, strength)))
    if mode == "off" or s <= 1e-4:
        return edit_hwc
    mask_idx = ring_hw > 0.5
    n_pix = int(mask_idx.sum().item())
    if n_pix < 64:
        return edit_hwc

    p_pix = plate_hwc[mask_idx].double()  # [N, 3]
    e_pix = edit_hwc[mask_idx].double()   # [N, 3]
    out = edit_hwc.double()

    if mode == "mean_offset":
        delta = (p_pix.mean(dim=0) - e_pix.mean(dim=0)).view(1, 1, 3)
        matched = out + delta
    elif mode == "mean_std":
        p_mu, p_sd = p_pix.mean(dim=0), p_pix.std(dim=0).clamp(min=1e-4)
        e_mu, e_sd = e_pix.mean(dim=0), e_pix.std(dim=0).clamp(min=1e-4)
        gain = (p_sd / e_sd).clamp(0.5, 2.0)
        matched = (out - e_mu.view(1, 1, 3)) * gain.view(1, 1, 3) + p_mu.view(1, 1, 3)
    else:
        # Regularized 3x4 color affine fit in linear-ish float space (ridge prevents channel blowup)
        ones = torch.ones((n_pix, 1), device=e_pix.device, dtype=torch.float64)
        X = torch.cat([e_pix, ones], dim=1)  # [N, 4]
        XtX = X.t() @ X
        # Ridge toward identity [I | 0]
        lam = max(1e-2, 0.02 * float(n_pix))
        I4 = torch.zeros((4, 3), device=e_pix.device, dtype=torch.float64)
        I4[0, 0] = I4[1, 1] = I4[2, 2] = 1.0
        reg = torch.eye(4, device=e_pix.device, dtype=torch.float64) * lam
        reg[3, 3] = lam * 0.25
        try:
            W = torch.linalg.solve(XtX + reg, X.t() @ p_pix + lam * I4)  # [4, 3]
            h, w = int(out.shape[0]), int(out.shape[1])
            flat = out.reshape(-1, 3)
            matched = (flat @ W[:3, :] + W[3:4, :]).reshape(h, w, 3)
        except Exception:
            delta = (p_pix.mean(dim=0) - e_pix.mean(dim=0)).view(1, 1, 3)
            matched = out + delta

    res = out * (1.0 - s) + matched * s
    # Keep HDR headroom if plate had HDR, otherwise guard negatives
    lo = min(0.0, float(plate_hwc.min().item()))
    hi = max(1.0, float(plate_hwc.max().item()))
    return res.clamp(lo, hi).float()


def _match_sensor_grain(
    plate_hwc: torch.Tensor,
    edit_hwc: torch.Tensor,
    ring_hw: torch.Tensor,
    edit_alpha_hw: torch.Tensor,
    grain_strength: float = 0.85,
    seed: int = 0,
) -> torch.Tensor:
    """Measure real camera sensor/film grain on the untouched ring and synthesize matching grain in the edit zone."""
    gs = float(max(0.0, min(2.0, grain_strength)))
    if gs <= 1e-4:
        return edit_hwc
    mask_idx = ring_hw > 0.5
    if int(mask_idx.sum().item()) < 128:
        return edit_hwc

    p_nchw = plate_hwc.float().movedim(-1, 0).unsqueeze(0)
    e_nchw = edit_hwc.float().movedim(-1, 0).unsqueeze(0)
    # Fine high-pass residual (1.0px Gaussian) separates real camera grain/micro-texture from shading
    p_hi = (p_nchw - _gaussian_blur_rgb(p_nchw, 1.0))[0].movedim(0, -1)  # [H, W, 3]
    e_hi = (e_nchw - _gaussian_blur_rgb(e_nchw, 1.0))[0].movedim(0, -1)

    p_sigma = p_hi[mask_idx].std(dim=0).clamp(0.0, 0.06)
    e_sigma = e_hi[mask_idx].std(dim=0).clamp(0.0, 0.06)
    # Only add the MISSING grain deficit (never double-grain an already sharp edit!)
    deficit = (p_sigma - e_sigma * 0.75).clamp(min=0.0) * gs
    if float(deficit.max().item()) < 1e-4:
        return edit_hwc

    h, w = int(edit_hwc.shape[0]), int(edit_hwc.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
    # Slightly correlated cinema grain (70% luma + 30% chroma, softened by 0.55px for realistic optical MTF)
    luma_n = torch.randn((1, 1, h, w), generator=gen, dtype=torch.float32)
    chroma_n = torch.randn((1, 3, h, w), generator=gen, dtype=torch.float32)
    raw_n = (0.72 * luma_n + 0.28 * chroma_n).to(edit_hwc.device)
    grain = _gaussian_blur_rgb(raw_n, 0.55)[0].movedim(0, -1)
    # Re-normalize grain std to 1.0 per channel
    grain = grain / grain.std(dim=(0, 1), keepdim=True).clamp(min=1e-4)
    # Midtone-weighted film response (slightly less grain in pure blacks/clipped highlights)
    luma_e = (0.299 * edit_hwc[..., 0] + 0.587 * edit_hwc[..., 1] + 0.114 * edit_hwc[..., 2]).clamp(0.0, 1.0)
    tone_w = (1.0 - 0.45 * (2.0 * luma_e - 1.0).pow(2)).unsqueeze(-1)
    delta = grain * deficit.view(1, 1, 3) * tone_w * edit_alpha_hw.clamp(0.0, 1.0).unsqueeze(-1)
    return (edit_hwc + delta).clamp(min(0.0, float(plate_hwc.min().item())), max(1.0, float(plate_hwc.max().item())))


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class VFXElementReplacePrepC2C:
    """
    Production 32-bit float prep for pinpoint Face / Mouth / Element Replacement.

    Crops plate + edit_mask tightly around the edit zone with full surrounding context,
    auto-crops reference image to its matching face/element so the diffusion model gets
    3x-5x higher micro-detail resolution, and emits a zero-conflict ControlNet guide.
    """

    CATEGORY = "C2C/VFX"
    DESCRIPTION = (
        "Crops the plate and the reference around the part to replace, so the model works on it at a "
        "higher resolution. The element composite node puts the result back."
    )
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("plate_crop", "mask_crop", "ref_crop", "control_guide", "stitch_data")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plate_image": ("IMAGE", {"tooltip": "Original full-resolution 2K/4K plate [B, H, W, 3]."}),
                "edit_mask": ("MASK", {"tooltip": "Mask of the exact region to replace (e.g. simian mouth / nose / element)."}),
                "target_size": ("INT", {
                    "default": 1280, "min": 512, "max": 2048, "step": 32,
                    "tooltip": "Crop output resolution (multiple of 32). 1024-1280 gives maximum detail on Qwen 2.1 / H3 Image / Flux.",
                }),
                "context_scale": ("FLOAT", {
                    "default": 2.6, "min": 1.3, "max": 6.0, "step": 0.1,
                    "tooltip": "How much surrounding context to include around the edit_mask (2.4-3.0 includes eyes/forehead/beard for lighting & head-pose lock).",
                }),
                "aspect_mode": (["square_1_1", "match_mask_aspect", "match_plate_aspect"], {
                    "default": "square_1_1",
                    "tooltip": "square_1_1 works best with Qwen Image 2.1 / Flux / H3 Image for tight face/element detail.",
                }),
                "mask_expand_px": ("INT", {
                    "default": 8, "min": -64, "max": 128, "step": 1,
                    "tooltip": "Expand/contract edit_mask in plate pixels before cropping (positive gives clean transition margin).",
                }),
                "control_mask_dilate_px": ("INT", {
                    "default": 24, "min": 0, "max": 128, "step": 2,
                    "tooltip": "In control_guide, neutralize pixels inside dilated edit_mask so Canny/Depth ControlNet NEVER fights the new geometry.",
                }),
                "ref_crop_mode": (["auto_face", "use_ref_mask", "full_image"], {
                    "default": "auto_face",
                    "tooltip": "auto_face crops a full-body reference tightly to its face at matching framing so 100% of ref tokens carry crisp anatomy/pores.",
                }),
                "ref_fill_ratio": ("FLOAT", {
                    "default": 0.56, "min": 0.25, "max": 0.85, "step": 0.02,
                    "tooltip": "When ref_crop_mode=auto_face, fraction of ref_crop height filled by the reference face.",
                }),
            },
            "optional": {
                "ref_image": ("IMAGE", {"tooltip": "Reference anatomy / creature / 3D / FX element image (<image2>)."}),
                "ref_mask": ("MASK", {"tooltip": "Optional mask on ref_image (used when ref_crop_mode=use_ref_mask)."}),
                "control_guide_mode": (["preserve_outside_neutral_inside", "plate_outside_guide_inside", "inpaint_black_hole"], {
                    "default": "preserve_outside_neutral_inside",
                    "tooltip": "Always locks 100% of image1 pose/background/lighting outside edit_mask. Use plate_outside_guide_inside with optional guide_image to lock BOTH plate outside AND aligned 3D/anatomy guide inside for ControlNet!",
                }),
                "guide_image": ("IMAGE", {
                    "tooltip": "Optional full-res or crop-sized aligned guide (from VFXAnatomyAlignGuideC2C) composited inside edit_mask when control_guide_mode = plate_outside_guide_inside.",
                }),
            },
        }

    def execute(
        self,
        plate_image: torch.Tensor,
        edit_mask: torch.Tensor,
        target_size: int = 1280,
        context_scale: float = 2.6,
        aspect_mode: str = "square_1_1",
        mask_expand_px: int = 8,
        control_mask_dilate_px: int = 24,
        ref_crop_mode: str = "auto_face",
        ref_fill_ratio: float = 0.56,
        ref_image: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
        control_guide_mode: str = "preserve_outside_neutral_inside",
        guide_image: Optional[torch.Tensor] = None,
    ):
        b, h, w = int(plate_image.shape[0]), int(plate_image.shape[1]), int(plate_image.shape[2])
        m = edit_mask.float()
        if m.ndim == 2:
            m = m.unsqueeze(0)
        if m.shape[0] == 1 and b > 1:
            m = m.expand(b, -1, -1).clone()
        if tuple(m.shape[-2:]) != (h, w):
            m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
        m = m.clamp(0.0, 1.0)
        if int(mask_expand_px) > 0:
            m = _dilate_mask_bhw(m, int(mask_expand_px))
        elif int(mask_expand_px) < 0:
            m = _erode_mask_bhw(m, -int(mask_expand_px))

        # Compute union or per-frame bbox of edit_mask
        boxes: List[Tuple[float, float, float, float]] = []
        for i in range(b):
            bx = _box_from_mask_frame(m[i])
            if bx is None:
                bx = (w * 0.25, h * 0.25, w * 0.75, h * 0.75)
            boxes.append(bx)

        # Target output dimensions (multiple of 32)
        ts = _snap(int(target_size), "multiple_of_32")
        if aspect_mode == "match_plate_aspect":
            ar = w / float(h)
        elif aspect_mode == "match_mask_aspect":
            bw0 = max(16.0, boxes[0][2] - boxes[0][0])
            bh0 = max(16.0, boxes[0][3] - boxes[0][1])
            ar = max(0.5, min(2.0, bw0 / bh0))
        else:
            ar = 1.0
        if ar >= 1.0:
            out_w = ts
            out_h = _snap(ts / ar, "multiple_of_32")
        else:
            out_h = ts
            out_w = _snap(ts * ar, "multiple_of_32")
        ar = out_w / float(out_h)

        rects: List[Tuple[int, int, int, int]] = []
        plate_crops: List[torch.Tensor] = []
        mask_crops: List[torch.Tensor] = []
        ctrl_guides: List[torch.Tensor] = []

        for i, (mx0, my0, mx1, my1) in enumerate(boxes):
            _ic_check()  # L9.525: Stop button
            mcx, mcy = 0.5 * (mx0 + mx1), 0.5 * (my0 + my1)
            mw, mh = max(32.0, mx1 - mx0), max(32.0, my1 - my0)
            # Bias slightly upward so eyes + forehead sit inside context when masking mouth/muzzle
            crop_h = max(mh * float(context_scale), (mw * float(context_scale)) / ar)
            crop_w = crop_h * ar
            if crop_w > w:
                crop_w = float(w)
                crop_h = crop_w / ar
            if crop_h > h:
                crop_h = float(h)
                crop_w = crop_h * ar
            cw_i = max(32, int(round(crop_w)))
            ch_i = max(32, int(round(crop_h)))
            x0 = int(round(mcx - cw_i * 0.5))
            y0 = int(round(mcy - ch_i * 0.52))
            x0 = max(0, min(w - cw_i, x0))
            y0 = max(0, min(h - ch_i, y0))
            x1, y1 = x0 + cw_i, y0 + ch_i
            rects.append((x0, y0, x1, y1))

            p_patch = plate_image[i:i + 1, y0:y1, x0:x1, :3].float().movedim(-1, 1)
            p_rs = _lanczos_resize_nchw(p_patch, out_w, out_h).movedim(1, -1)
            plate_crops.append(p_rs)

            m_patch = m[i:i + 1, y0:y1, x0:x1].unsqueeze(1)
            m_rs = _lanczos_resize_nchw(m_patch, out_w, out_h).squeeze(1).clamp(0.0, 1.0)
            mask_crops.append(m_rs)

            # Build zero-offset ControlNet guide: 100% image1 pose/background/lighting outside mask!
            dil_scaled = max(1, int(round(float(control_mask_dilate_px) * (out_w / max(1.0, float(cw_i))))))
            hole = _dilate_mask_bhw(m_rs, dil_scaled)
            hole = _gaussian_blur_2d(hole, max(2.0, dil_scaled * 0.25)).unsqueeze(-1)
            if control_guide_mode == "plate_outside_guide_inside" and guide_image is not None:
                gi = guide_image[min(i, guide_image.shape[0] - 1):min(i, guide_image.shape[0] - 1) + 1, ..., :3].float()
                if tuple(gi.shape[1:3]) == (h, w):
                    gi = gi[:, y0:y1, x0:x1, :]
                gi_rs = _lanczos_resize_nchw(gi.movedim(-1, 1), out_w, out_h).movedim(1, -1).to(p_rs.device)
                guide = p_rs * (1.0 - hole) + gi_rs * hole
            elif control_guide_mode == "inpaint_black_hole":
                guide = p_rs * (1.0 - (hole > 0.5).float())
            else:
                mean_col = p_rs.mean(dim=(1, 2), keepdim=True)
                guide = p_rs * (1.0 - hole) + mean_col * hole
            ctrl_guides.append(guide.clamp(0.0, 1.0))

        # Auto-crop reference image to matching face/element framing!
        if ref_image is not None:
            r0 = ref_image[:1, ..., :3].float()
            rh, rw = int(r0.shape[1]), int(r0.shape[2])
            rbx = None
            if ref_crop_mode == "use_ref_mask" and ref_mask is not None:
                rm0 = ref_mask[0] if ref_mask.ndim == 3 else ref_mask
                if tuple(rm0.shape[-2:]) != (rh, rw):
                    rm0 = F.interpolate(rm0[None, None].float(), size=(rh, rw), mode="bilinear", align_corners=False)[0, 0]
                rbx = _box_from_mask_frame(rm0)
            elif ref_crop_mode == "auto_face":
                r_u8 = (r0[0].detach().cpu().numpy().clip(0.0, 1.0) * 255.0).round().astype(np.uint8)
                rbx = _detect_face_box_robust(r_u8, 0)
            if rbx is not None:
                rx0, ry0, rx1, ry1 = rbx
                rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
                rfw, rfh = max(32.0, rx1 - rx0), max(32.0, ry1 - ry0)
                fill = max(0.20, min(0.90, float(ref_fill_ratio)))
                rc_h = max(rfh / fill, (rfw / fill) / ar)
                rc_w = rc_h * ar
                if rc_w > rw:
                    rc_w = float(rw)
                    rc_h = rc_w / ar
                if rc_h > rh:
                    rc_h = float(rh)
                    rc_w = rc_h * ar
                rcw_i, rch_i = max(32, int(round(rc_w))), max(32, int(round(rc_h)))
                rx = max(0, min(rw - rcw_i, int(round(rcx - rcw_i * 0.5))))
                ry = max(0, min(rh - rch_i, int(round(rcy - rch_i * 0.5))))
                r_patch = r0[:, ry:ry + rch_i, rx:rx + rcw_i, :].movedim(-1, 1)
                ref_crop = _lanczos_resize_nchw(r_patch, out_w, out_h).movedim(1, -1)
            else:
                # Cover-fit ref_image without distortion; use upper-portrait head bias on tall portraits (never crops chest/torso!)
                s_cov = max(out_w / float(rw), out_h / float(rh))
                sw, sh = max(out_w, int(round(rw * s_cov))), max(out_h, int(round(rh * s_cov)))
                r_rs = _lanczos_resize_nchw(r0.movedim(-1, 1), sw, sh).movedim(1, -1)
                lx = (sw - out_w) // 2
                ly = int(round((sh - out_h) * 0.08)) if (ref_crop_mode == "auto_face" and rh > rw * 1.2) else (sh - out_h) // 2
                ref_crop = r_rs[:, ly:ly + out_h, lx:lx + out_w, :]
        else:
            ref_crop = plate_crops[0].clone()

        stitch = json.dumps({
            "version": 1,
            "orig_w": w, "orig_h": h,
            "out_w": out_w, "out_h": out_h,
            "frames": b,
            "rects": rects,
        })
        return (
            torch.cat(plate_crops, dim=0),
            torch.cat(mask_crops, dim=0),
            ref_crop,
            torch.cat(ctrl_guides, dim=0),
            stitch,
        )


# ---------------------------------------------------------------------------------------------------------------------
# L9.607 X11: feather_mode == "outward_classic" reproduces VFXElementCompositeProC2C exactly as it was before
# feather_mode existed (file as of CNP 33a22ed = 9cdca2c^). 9cdca2c changed the ring construction (tight
# dilate(mask) - mask ring + separate registration ring), the two registration helpers, the protect_mask order and
# dropped the crop-edge fade. The code below is the 33a22ed code, copied verbatim (only the helper names are prefixed
# with _legacy_), so saves made before feather_mode render bit-identically (tests/test_l9607_x11_outward_classic.py).
# ---------------------------------------------------------------------------------------------------------------------
LEGACY_FEATHER_MODE = "outward_classic"


def _legacy_estimate_ring_shift_px(
    plate_hwc: np.ndarray,
    edit_hwc: np.ndarray,
    ring_hw: np.ndarray,
    max_shift: float = 8.0,
) -> Tuple[float, float]:
    """Sub-pixel translation (dx, dy) aligning edit_hwc onto plate_hwc using ONLY ring_hw pixels."""
    if float(ring_hw.sum()) < 256 or max_shift <= 0.0:
        return 0.0, 0.0
    p_l = (0.299 * plate_hwc[..., 0] + 0.587 * plate_hwc[..., 1] + 0.114 * plate_hwc[..., 2]).astype(np.float32)
    e_l = (0.299 * edit_hwc[..., 0] + 0.587 * edit_hwc[..., 1] + 0.114 * edit_hwc[..., 2]).astype(np.float32)
    # Subtract ring mean so zeroed interior doesn't dominate FFT phase
    w = ring_hw.astype(np.float32)
    w_sum = float(w.sum()) + 1e-6
    p_m = float((p_l * w).sum()) / w_sum
    e_m = float((e_l * w).sum()) / w_sum
    p_w = (p_l - p_m) * w
    e_w = (e_l - e_m) * w
    try:
        (dx, dy), resp = cv2.phaseCorrelate(e_w, p_w)
        if resp < 0.05 or math.hypot(dx, dy) > float(max_shift):
            return 0.0, 0.0
        return float(dx), float(dy)
    except Exception:
        return 0.0, 0.0


def _legacy_estimate_ring_affine_ecc(
    plate_hwc: np.ndarray,
    edit_hwc: np.ndarray,
    ring_hw: np.ndarray,
    max_shift: float = 12.0,
    max_scale_delta: float = 0.06,
    max_rot_deg: float = 4.0,
) -> Tuple[np.ndarray, float, float, float, float]:
    """
    Zero-offset sub-pixel 2x3 Affine registration (translation + scale + rotation) fitted strictly on ring_hw.
    Returns (M_edit_to_plate [2x3], dx_px, dy_px, scale_est, rot_deg).
    """
    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    if float(ring_hw.sum()) < 256 or max_shift <= 0.0:
        return ident, 0.0, 0.0, 1.0, 0.0

    # Step 1: fast translation seed via FFT phase correlation
    dx0, dy0 = _legacy_estimate_ring_shift_px(plate_hwc, edit_hwc, ring_hw, max_shift=max_shift)
    M_seed = np.array([[1.0, 0.0, dx0], [0.0, 1.0, dy0]], dtype=np.float32)

    h, w = plate_hwc.shape[:2]
    p_l = (0.299 * plate_hwc[..., 0] + 0.587 * plate_hwc[..., 1] + 0.114 * plate_hwc[..., 2]).astype(np.float32)
    e_l = (0.299 * edit_hwc[..., 0] + 0.587 * edit_hwc[..., 1] + 0.114 * edit_hwc[..., 2]).astype(np.float32)

    # 2-level coarse-to-fine ECC Affine (256px -> 512px) strictly masked to ring_hw (in plate/template coords):
    # OpenCV findTransformECC(template=plate, input=edit, warp) solves warp such that
    # warpAffine(edit, warp, WARP_INVERSE_MAP) aligns edit -> plate; thus M_fwd = inv(warp)!
    warp = np.array([[1.0, 0.0, -dx0], [0.0, 1.0, -dy0]], dtype=np.float32)
    prev_s = 1.0
    try:
        for sz, iters in ((256, 80), (512, 60)):
            sc = min(1.0, float(sz) / float(max(h, w)))
            ww, wh = max(64, int(round(w * sc))), max(64, int(round(h * sc)))
            warp[0, 2] *= (sc / prev_s)
            warp[1, 2] *= (sc / prev_s)
            prev_s = sc
            ps = cv2.resize(p_l, (ww, wh), interpolation=cv2.INTER_AREA)
            es = cv2.resize(e_l, (ww, wh), interpolation=cv2.INTER_AREA)
            rs = (cv2.resize(ring_hw.astype(np.float32), (ww, wh), interpolation=cv2.INTER_AREA) > 0.35).astype(np.uint8) * 255
            if int((rs > 0).sum()) < 64:
                return M_seed, dx0, dy0, 1.0, 0.0
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-4)
            _, warp = cv2.findTransformECC(ps, es, warp, cv2.MOTION_AFFINE, crit, rs, 5)
        M_inv = np.vstack([warp, [0.0, 0.0, 1.0]]).astype(np.float64)
        M_inv[0, 2] /= prev_s
        M_inv[1, 2] /= prev_s
        M_fwd = np.linalg.inv(M_inv)[:2, :].astype(np.float32)
        sx = float(math.hypot(M_fwd[0, 0], M_fwd[1, 0]))
        sy = float(math.hypot(M_fwd[0, 1], M_fwd[1, 1]))
        rot = float(math.degrees(math.atan2(M_fwd[1, 0], M_fwd[0, 0])))
        cx, cy = w * 0.5, h * 0.5
        ncx = M_fwd[0, 0] * cx + M_fwd[0, 1] * cy + M_fwd[0, 2]
        ncy = M_fwd[1, 0] * cx + M_fwd[1, 1] * cy + M_fwd[1, 2]
        cdx, cdy = ncx - cx, ncy - cy
        if (
            abs(sx - 1.0) <= max_scale_delta
            and abs(sy - 1.0) <= max_scale_delta
            and abs(rot) <= max_rot_deg
            and math.hypot(cdx, cdy) <= max_shift
        ):
            e_aff = cv2.warpAffine(e_l, M_fwd, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            e_tr = cv2.warpAffine(e_l, M_seed, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            rb = ring_hw > 0.5
            if float(np.abs(e_aff[rb] - p_l[rb]).mean()) <= float(np.abs(e_tr[rb] - p_l[rb]).mean()) + 1e-4:
                return M_fwd, float(cdx), float(cdy), float(0.5 * (sx + sy)), rot
    except Exception:
        pass
    return M_seed, dx0, dy0, 1.0, 0.0


def _composite_outward_classic_legacy(
    original_plate: torch.Tensor,
    edited_crop: torch.Tensor,
    mask_crop: torch.Tensor,
    stitch_data: str,
    blend_mode: str,
    pyramid_levels: int,
    mask_grow_px: int,
    feather_px: float,
    color_match: str,
    color_match_strength: float,
    register_shift: bool,
    max_shift_px: float,
    grain_match: float,
    micro_detail_boost: float,
    protect_mask: Optional[torch.Tensor],
    register_mode: str,
    lighting_preserve: float,
    seed0: int = 1009,
    split_highlights: bool = False,
):
    """VFXElementCompositeProC2C.execute as of 33a22ed (before feather_mode). Verbatim; do not "improve" it. (seed0 is
    the old constant 1009: preserve_hdr runs the clip frame by frame and passes the frame's own seed, L9.700;
    split_highlights: only then, see _split_highlights.)"""
    meta = json.loads(stitch_data)
    rects = meta["rects"]
    b, h, w = int(original_plate.shape[0]), int(original_plate.shape[1]), int(original_plate.shape[2])
    out = original_plate[..., :3].detach().clone().float()
    full_alpha = torch.zeros((b, h, w), dtype=torch.float32)
    shifts: List[List[float]] = []

    for i in range(b):
        _ic_check()  # L9.525: Stop button
        x0, y0, x1, y1 = [int(v) for v in rects[min(i, len(rects) - 1)]]
        cw, ch = max(2, x1 - x0), max(2, y1 - y0)

        ef = edited_crop[min(i, edited_crop.shape[0] - 1):min(i, edited_crop.shape[0] - 1) + 1, ..., :3].float().movedim(-1, 1)
        ef_rs = _lanczos_resize_nchw(ef, cw, ch).movedim(1, -1)[0]  # [ch, cw, 3]

        mc = mask_crop[min(i, mask_crop.shape[0] - 1)] if mask_crop.ndim == 3 else mask_crop
        mc_rs = _lanczos_resize_nchw(mc.float().unsqueeze(0).unsqueeze(0), cw, ch)[0, 0].clamp(0.0, 1.0)

        # Restrict to valid plate bounds
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x1), min(h, y1)
        px0, py0 = sx0 - x0, sy0 - y0
        px1, py1 = px0 + (sx1 - sx0), py0 + (sy1 - sy0)
        if sx1 <= sx0 or sy1 <= sy0:
            continue

        plate_roi = out[i, sy0:sy1, sx0:sx1]
        edit_roi = ef_rs[py0:py1, px0:px1]
        m_roi = mc_rs[py0:py1, px0:px1]

        if int(mask_grow_px) > 0:
            m_roi = _dilate_mask_bhw(m_roi.unsqueeze(0), int(mask_grow_px))[0]
        elif int(mask_grow_px) < 0:
            m_roi = _erode_mask_bhw(m_roi.unsqueeze(0), -int(mask_grow_px))[0]

        # Build untouched border ring around edit_mask (stays well inside crop border!)
        ring_pad = max(8, int(round(max(float(feather_px), 16.0) * 0.8)))
        dil_inner = _dilate_mask_bhw((m_roi > 0.25).float().unsqueeze(0), max(4, ring_pad // 2))[0]
        dil_outer = _dilate_mask_bhw((m_roi > 0.25).float().unsqueeze(0), max(16, ring_pad * 3))[0]
        ring = ((dil_outer - dil_inner) > 0.5).float()
        # Fallback to whole complement of edit_mask if ring is sparse
        if float(ring.sum().item()) < 256:
            ring = (1.0 - dil_inner).clamp(0.0, 1.0)

        # 1. Zero-offset sub-pixel registration on the untouched ring (ECC Affine cancels shift + scale + rotation!)
        dx, dy, sc_est, rot_est = 0.0, 0.0, 1.0, 0.0
        if bool(register_shift) and float(max_shift_px) > 0.0 and str(register_mode) != "off":
            if str(register_mode).startswith("affine_ecc"):
                M_fwd, dx, dy, sc_est, rot_est = _legacy_estimate_ring_affine_ecc(
                    plate_roi.detach().cpu().numpy(),
                    edit_roi.detach().cpu().numpy(),
                    ring.detach().cpu().numpy(),
                    max_shift=float(max_shift_px),
                )
                edit_roi = _warp_affine_hwc(edit_roi, M_fwd)
            else:
                dx, dy = _legacy_estimate_ring_shift_px(
                    plate_roi.detach().cpu().numpy(),
                    edit_roi.detach().cpu().numpy(),
                    ring.detach().cpu().numpy(),
                    max_shift=float(max_shift_px),
                )
                if abs(dx) > 1e-3 or abs(dy) > 1e-3:
                    edit_roi = _warp_subpixel_hwc(edit_roi, dx, dy)
        shifts.append([round(dx, 3), round(dy, 3), round(sc_est, 4), round(rot_est, 2)])

        above = None
        if split_highlights:
            edit_roi, above = _split_highlights(edit_roi, ring, color_match, color_match_strength)

        # 2. Ring-calibrated color & exposure match in 32-bit float
        edit_roi = _match_color_on_ring(
            plate_roi, edit_roi, ring, mode=str(color_match), strength=float(color_match_strength),
        )
        # 2.5. Spatial illumination & shadow lock from original_plate (preserves plate's lighting & shadow gradient!)
        if float(lighting_preserve) > 1e-4:
            edit_roi = _transfer_plate_lighting_shadows(
                plate_roi, edit_roi, m_roi,
                lighting_strength=float(lighting_preserve),
                chroma_strength=float(lighting_preserve) * 0.5,
                ring_hw=ring,
            )

        # 3. Subtle micro-detail recovery inside edited zone (counters VAE slight softness)
        if float(micro_detail_boost) > 1e-4:
            e_nchw = edit_roi.movedim(-1, 0).unsqueeze(0)
            e_blur = _gaussian_blur_rgb(e_nchw, 1.2)
            e_sharp = e_nchw + float(micro_detail_boost) * (e_nchw - e_blur)
            edit_roi = e_sharp[0].movedim(0, -1).clamp(
                min(0.0, float(plate_roi.min().item())), max(1.0, float(plate_roi.max().item()))
            )

        # 4. Build feathered composite alpha (inset crop edges so crop border never shows)
        alpha = _gaussian_blur_2d(m_roi.unsqueeze(0), float(feather_px))[0] if float(feather_px) > 0.5 else m_roi
        # Keep soft fade inside crop boundary if mask touches crop edge
        edge_fade = max(4, min(16, (sy1 - sy0) // 16, (sx1 - sx0) // 16))
        if edge_fade > 0:
            ey = torch.ones((sy1 - sy0,), device=alpha.device)
            ex = torch.ones((sx1 - sx0,), device=alpha.device)
            ramp = torch.linspace(0.0, 1.0, edge_fade, device=alpha.device)
            ey[:edge_fade] = ramp
            ey[-edge_fade:] = ramp.flip(0)
            ex[:edge_fade] = ramp
            ex[-edge_fade:] = ramp.flip(0)
            alpha = alpha * (ey[:, None] * ex[None, :])

        if protect_mask is not None:
            pm = protect_mask[min(i, protect_mask.shape[0] - 1)] if protect_mask.ndim == 3 else protect_mask
            if tuple(pm.shape[-2:]) != (h, w):
                pm = F.interpolate(pm[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            alpha = alpha * (1.0 - pm[sy0:sy1, sx0:sx1].float().clamp(0.0, 1.0))

        alpha = alpha.clamp(0.0, 1.0)

        # 5. Synthesize real plate camera grain inside edit zone
        edit_roi = _match_sensor_grain(
            plate_roi, edit_roi, ring, alpha, grain_strength=float(grain_match), seed=seed0 + i,
        )

        # 6. Multi-band Laplacian pyramid seamless blend OR classic alpha blend
        if str(blend_mode).startswith("laplacian"):
            blended = _laplacian_pyramid_blend(plate_roi, edit_roi, alpha, levels=int(pyramid_levels))
            # Hard-preserve untouched pixels where alpha < 0.002 so pyramid rounding never touches plate
            hard_keep = (alpha > 0.002).float().unsqueeze(-1)
            final_roi = plate_roi * (1.0 - hard_keep) + blended * hard_keep
        else:
            a3 = alpha.unsqueeze(-1)
            final_roi = plate_roi * (1.0 - a3) + edit_roi * a3

        if above is not None:
            final_roi = final_roi + above.to(final_roi) * alpha.to(final_roi).unsqueeze(-1)
        out[i, sy0:sy1, sx0:sx1] = final_roi
        full_alpha[i, sy0:sy1, sx0:sx1] = alpha

    report = json.dumps({
        "node": "VFXElementCompositeProC2C",
        "frames": b,
        "plate": [w, h],
        "blend_mode": blend_mode,
        "color_match": color_match,
        "grain_match": grain_match,
        "shifts_px": shifts,
    }, indent=2)
    return (out, full_alpha, report)


def _split_highlights(edit_hwc: torch.Tensor, ring_hw: torch.Tensor, color_match: str,
                      strength: float) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(edit up to the knee, the rest above it or None) in log codes. A match learned on the ring says nothing about
    light the ring never shows; stretched up to a lamp it took half of it. Matching the first part and adding the second
    afterwards gives everything above the knee the gain AT the knee (in log codes an offset is a gain). Knee: the
    bright end (99 %) of the edit's own ring, so material like the ring's is matched as before."""
    px = edit_hwc[ring_hw > 0.5]
    if str(color_match) == "off" or float(strength) <= 1e-4 or px.shape[0] < 64:
        return edit_hwc, None
    peak = px.amax(dim=-1).sort().values
    knee = float(peak[int(0.99 * (peak.numel() - 1))])
    base = edit_hwc.clamp(max=knee)
    above = edit_hwc - base
    return base, (above if bool((above > 0).any()) else None)


def _count_cut_pixels(plate: torch.Tensor, edit: torch.Tensor, alpha: torch.Tensor, rects, inward: bool,
                      clamps: bool) -> int:
    """How many pixels lost light because preserve_hdr is off. The inward path cuts the edited area to 0..1; the classic
    path cuts the edit to the plate's range inside the crop (only when one of its matching steps runs)."""
    if value_range(plate) == (0.0, 1.0) and value_range(edit) == (0.0, 1.0):
        return 0
    if not inward and not clamps:
        return 0
    n, (h, w) = 0, alpha.shape[1:]
    for i in range(int(plate.shape[0])):
        x0, y0, x1, y1 = (int(v) for v in rects[min(i, len(rects) - 1)])
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        p = plate[i, sy0:sy1, sx0:sx1, :3].cpu()
        # nearest neighbour: a filter would overshoot and count pixels that were never outside
        e = F.interpolate(edit[min(i, int(edit.shape[0]) - 1)][None, ..., :3].float().cpu().movedim(-1, 1),
                          size=(max(2, y1 - y0), max(2, x1 - x0)), mode="nearest-exact").movedim(1, -1)[0]
        e = e[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        a = alpha[i, sy0:sy1, sx0:sx1]
        if inward:          # where alpha is 1 nothing of the plate is left to cut
            lost = outside_sdr(e) | (outside_sdr(p) & (a < 1.0))
        else:
            lo, hi = value_range(p)
            lost = ((e < lo) | (e > hi)).any(dim=-1)
        n += int((lost & (a > 0)).sum())
    return n


def _peak_light(ecode: torch.Tensor, ocode: torch.Tensor, alpha: torch.Tensor, rect, rng: HdrRange) -> Tuple[float, float]:
    """The brightest light where one frame shows only the edit: (in the edit at the plate's size, in the result)."""
    h, w = alpha.shape[1:]
    x0, y0, x1, y1 = (int(v) for v in rect)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 <= sx0 or sy1 <= sy0:
        return 0.0, 0.0
    core = alpha[0, sy0:sy1, sx0:sx1] > 0.999
    if not bool(core.any()):
        return 0.0, 0.0
    # averaged, like the composite's own resize: otherwise a highlight of one pixel would look dimmed by it
    e = F.interpolate(ecode.cpu().movedim(-1, 1), size=(max(2, y1 - y0), max(2, x1 - x0)), mode="area").movedim(1, -1)[0]
    e = e[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    o = ocode[0, sy0:sy1, sx0:sx1].cpu()
    before, after = rng.decode(torch.stack([e[core].max(), o[core].max()])).tolist()
    return before, after


class VFXElementCompositeProC2C:
    """
    Production 32-bit float Multi-Band Seamless Element / Face Compositor.

    Aligns edited_crop onto the untouched full-res plate via sub-pixel ring registration,
    matches color & exposure in 32-bit float on the untouched border ring, blends via a
    6-level Burt-Adelson Laplacian pyramid (zero halo on skin & beard seams), and injects
    plate-matched cinema sensor grain into the generated area.
    """

    CATEGORY = "C2C/VFX"
    DESCRIPTION = (
        "Puts an edited crop back into the full plate: corrects a small shift, matches colour and "
        "grain, and blends the seam."
    )
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("composited_image", "composite_alpha", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_plate": ("IMAGE", {"tooltip": "Untouched full-resolution plate [B, H, W, 3]."}),
                "edited_crop": ("IMAGE", {"tooltip": "AI-edited crop from Qwen 2.1 / H3 Image / Flux / Fibo."}),
                "mask_crop": ("MASK", {"tooltip": "Edit mask in crop space (from VFXElementReplacePrepC2C)."}),
                "stitch_data": ("STRING", {"forceInput": True,
                    "tooltip": "The stitch_data output of the element prep node."}),
                "blend_mode": (["laplacian_pyramid (VFX seamless)", "hybrid_poisson_laplacian (relight + pores)", "poisson_normal_clone", "alpha_feather (classic)"], {
                    "default": "laplacian_pyramid (VFX seamless)",
                    "tooltip": "Laplacian pyramid (Rust 32-bit zero-bleed) blends lighting over a wide gradient while keeping hair/pores crisp with zero seam halo.",
                }),
                "pyramid_levels": ("INT", {"default": 6, "min": 2, "max": 8, "step": 1,
                    "tooltip": "How many detail sizes are blended separately. More gives a wider, smoother "
                               "change in light; fewer keeps the blend near the edge. Small crops use fewer. "
                               "Used by the laplacian blend modes."}),
                "mask_grow_px": ("INT", {
                    "default": 4, "min": -64, "max": 128, "step": 1,
                    "tooltip": "Expand/contract edit mask in plate pixels before feathering.",
                }),
                "feather_px": ("FLOAT", {
                    "default": 18.0, "min": 0.0, "max": 160.0, "step": 1.0,
                    "tooltip": "Strictly INWARD Euclidean distance feather radius in plate pixels (zero outward bleed outside edit_mask!).",
                }),
                "color_match": (["outer_ring_lab (VFX zero-shift)", "affine", "mean_std", "mean_offset", "off"], {
                    "default": "outer_ring_lab (VFX zero-shift)",
                    "tooltip": "outer_ring_lab samples ONLY the immediate boundary ring outside edit_mask in 32-bit CIE-Lab (zero background color pollution).",
                }),
                "color_match_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "How far the edited crop's colours move to the plate around it. 0 = off, 1 = the "
                               "full match."}),
                "register_shift": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Sub-pixel align edited_crop to the untouched plate ring (cancels VAE/DiT 1-4px shift).",
                }),
                "max_shift_px": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 32.0, "step": 0.5,
                    "tooltip": "Largest position correction in pixels. 0 = no correction."}),
                "grain_match": ("FLOAT", {
                    "default": 0.85, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Measure real plate sensor grain on the border ring and synthesize matching grain in the AI-edited zone.",
                }),
                "micro_detail_boost": ("FLOAT", {
                    "default": 0.15, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Subtle high-frequency unsharp recovery inside the edited region to match native cinema optics.",
                }),
            },
            "optional": {
                "protect_mask": ("MASK", {"tooltip": "Full-res protect mask (kept 100% bit-exact to original_plate, e.g. eyes/ornaments)."}),
                "register_mode": (["affine_ecc (zero-offset)", "translation_fft", "off"], {
                    "default": "affine_ecc (zero-offset)",
                    "tooltip": "affine_ecc cancels translation + scale + rotation drift on the untouched plate ring (zero seam offset!).",
                }),
                "lighting_preserve": ("FLOAT", {
                    "default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Spatial illumination & shadow preservation from original_plate (0 = ring color only, 0.35-0.75 locks plate's exact shadow gradient & lighting direction).",
                }),
                "feather_mode": (["inward_zero_bleed (Rust VFX)", "outward_classic"], {
                    "default": "inward_zero_bleed (Rust VFX)",
                    "tooltip": "inward_zero_bleed feathers strictly INSIDE edit_mask via Euclidean Distance Transform so mask==0 stays 100% bit-exact (zero halo/border blur!).",
                }),
                # L9.700: appended last, off = the result of every earlier save
                "preserve_hdr": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "For linear plates (EXR): keep light above 1 and values below 0 in the edited area. Matching "
                               "and blending then run on a log curve over the clip's own range, and pixels outside "
                               "the mask are the plate's, bit for bit. The edited crop must be in the same colour "
                               "space and range as the plate: an edit that ends at 1 stays darker than a bright "
                               "plate, and the report says so. Off = everything above 1 is cut, and the report "
                               "says how many pixels.",
                }),
            },
        }

    def execute(
        self,
        original_plate: torch.Tensor,
        edited_crop: torch.Tensor,
        mask_crop: torch.Tensor,
        stitch_data: str,
        blend_mode: str = "laplacian_pyramid (VFX seamless)",
        pyramid_levels: int = 6,
        mask_grow_px: int = 4,
        feather_px: float = 18.0,
        color_match: str = "outer_ring_lab (VFX zero-shift)",
        color_match_strength: float = 0.85,
        register_shift: bool = True,
        max_shift_px: float = 8.0,
        grain_match: float = 0.85,
        micro_detail_boost: float = 0.15,
        protect_mask: Optional[torch.Tensor] = None,
        register_mode: str = "affine_ecc (zero-offset)",
        lighting_preserve: float = 0.35,
        feather_mode: str = "inward_zero_bleed (Rust VFX)",
        preserve_hdr: bool = False,
    ):
        meta = _parse_stitch_data(
            stitch_data, "VFX Element/Face Seamless Composite Pro (C2C)", "VFX Element/Face Replace Prep Pro (C2C)"
        )
        args = (blend_mode, pyramid_levels, mask_grow_px, feather_px, color_match, color_match_strength,
                register_shift, max_shift_px, grain_match, micro_detail_boost)
        tail = (register_mode, lighting_preserve, feather_mode)
        if bool(preserve_hdr):
            return self._composite_hdr(original_plate, edited_crop, mask_crop, meta, args, protect_mask, tail)
        out, alpha, report = self._composite(original_plate, edited_crop, mask_crop, stitch_data, meta, *args,
                                             protect_mask, *tail)
        clamps = any(float(v) > 1e-4 for v in (color_match_strength if str(color_match) != "off" else 0.0,
                                               grain_match, micro_detail_boost))
        inward = (str(feather_mode).startswith("inward")
                  and str(blend_mode).startswith(("laplacian", "hybrid_poisson", "poisson")))
        cut = _count_cut_pixels(original_plate, edited_crop, alpha, meta["rects"], inward, clamps)
        text = ""
        if cut:
            text = (f"{cut} pixels with light above 1 or below 0 were cut in the edited area. Switch preserve_hdr on to "
                    "keep them." if inward else
                    f"{cut} pixels of the edit were cut to the plate's own range. Switch preserve_hdr on to keep them.")
            LOG.warning("Element Composite: %s", text)
            report = json.dumps({**json.loads(report), "preserve_hdr": False, "cut_pixels": cut, "warning": text},
                                indent=2)
        tell_front_end("VFXElementCompositeProC2C", False, cut, text)
        return (out, alpha, report)

    def _composite_hdr(self, plate, edit, mask_crop, meta, args, protect_mask, tail):
        """The same composite on log codes of one clip-wide range (nodes/_hdr_range.py), one frame at a time so a 4K
        clip needs one coded frame, not a coded copy of the clip."""
        rects = meta["rects"]
        b, h, w = (int(v) for v in plate.shape[:3])

        def rect(i):
            x0, y0, x1, y1 = (int(v) for v in rects[min(i, len(rects) - 1)])
            return max(0, x0), max(0, y0), min(w, x1), min(h, y1)

        def crops():
            for i in range(b):
                x0, y0, x1, y1 = rect(i)
                if x1 > x0 and y1 > y0:
                    yield plate[i, y0:y1, x0:x1, :3]
            yield edit[..., :3]

        rng = HdrRange.measure(crops(), headroom=1.05)
        out = plate[..., :3].detach().clone().float()
        alpha = torch.zeros((b, h, w), dtype=torch.float32)
        shifts, unsolved, near_max, near_px, info = [], [], 0.0, 0, {}
        dimmed = None                       # (share kept, light before, light after, frame) of the worst frame
        edit_max = max(float(torch.nan_to_num(f[..., :3], nan=0.0, posinf=0.0, neginf=0.0).max()) for f in edit)
        for i in range(b):
            _ic_check()
            j = min(i, int(edit.shape[0]) - 1)
            mk = mask_crop if mask_crop.ndim != 3 else mask_crop[min(i, int(mask_crop.shape[0]) - 1)][None]
            pm = protect_mask
            if pm is not None and pm.ndim == 3:
                pm = pm[min(i, int(pm.shape[0]) - 1)][None]
            one = {**meta, "rects": [rects[min(i, len(rects) - 1)]]}
            src = out[i:i + 1]
            code = rng.encode(src)
            ecode = rng.encode(edit[j:j + 1, ..., :3])
            o, a, rep = self._composite(code, ecode, mk, json.dumps(one), one, *args, pm, *tail, seed0=1009 + i,
                                        float_poisson=True, split_highlights=True)
            # resizing overshoots at hard edges, and past the range the log curve makes that 2 to 6 times the light
            o = o.clamp(0.0, 1.0)
            info = json.loads(rep)
            shifts += info["shifts_px"]
            unsolved += [i] * len(info.pop("poisson_unsolved", ()))
            if edit_max <= 1.0:             # is the plate brighter than that in the mask or close to it?
                near = _dilate_mask_bhw((a > 0).float(), 24)[0] > 0.5
                lit = src[0].amax(dim=-1)
                lit = lit[near.to(lit.device) & torch.isfinite(lit) & (lit > 1.0)]
                near_px += int(lit.numel())
                near_max = max(near_max, float(lit.max()) if lit.numel() else 0.0)
            # only what the composite really touched is decoded: everything else keeps the plate's bits
            changed = (a > 0).to(o.device) & (o != code).any(dim=-1)
            # a NaN is coded as black, so a black edit on top of it looks unchanged
            changed |= (a > 0.5).to(o.device) & ~torch.isfinite(src).all(dim=-1)
            out[i:i + 1] = keep_outside(rng.decode(o), src, changed)
            alpha[i:i + 1] = a
            if str(args[4]) != "off":
                before, after = _peak_light(ecode, o, a, one["rects"][0], rng)
                if before > 1.0 and after < 0.7 * before and (dimmed is None or after / before < dimmed[0]):
                    dimmed = (after / before, before, after, i)
        warnings = []
        if near_px:
            warnings.append(f"The edit's brightest value is {edit_max:.3g}, but the plate in and around the mask reaches "
                            f"{near_max:.3g} ({near_px} pixels above 1). The new part will look too dark there: the "
                            "switch keeps light, it cannot invent it. Give an edit in the plate's own space and range.")
        if dimmed:
            warnings.append(f"Colour matching took the brightest light in the edited area from {dimmed[1]:.3g} to "
                            f"{dimmed[2]:.3g} (frame {dimmed[3]}). If the edit already has the right light, set "
                            "color_match to affine or off.")
        bad = non_finite(plate), non_finite(edit)
        if any(bad):
            warnings.append(f"NaN or infinite pixels: {bad[0]} in the plate, {bad[1]} in the edit. They were left out of "
                            "the range; outside the mask the plate's are unchanged, in the mask they counted as black "
                            "(NaN) or as the end of the range.")
        if unsolved:
            warnings.append(f"The float Poisson solver did not settle on frames {unsolved[:20]}; those frames have the "
                            "laplacian blend without the Poisson step.")
        for t in warnings:
            LOG.warning("Element Composite: %s", t)
        info.update(frames=b, shifts_px=shifts, preserve_hdr=True, cut_pixels=0, hdr=rng.describe())
        if warnings:
            info["warning"] = " ".join(warnings)
        tell_front_end("VFXElementCompositeProC2C", True, 0, " ".join(warnings))
        return (out, alpha, json.dumps(info, indent=2))

    def _composite(self, original_plate, edited_crop, mask_crop, stitch_data, meta, blend_mode, pyramid_levels,
                   mask_grow_px, feather_px, color_match, color_match_strength, register_shift, max_shift_px,
                   grain_match, micro_detail_boost, protect_mask, register_mode, lighting_preserve, feather_mode,
                   seed0: int = 1009, float_poisson: bool = False, split_highlights: bool = False):
        """The composite on 0..1 pictures. float_poisson: own float solver instead of OpenCV's 8-bit one (HDR codes).
        split_highlights: HDR codes only, see _split_highlights."""
        unsolved: List[int] = []
        if str(feather_mode) == LEGACY_FEATHER_MODE:
            # L9.607 X11: the pre-feather_mode composite, bit-identical (ring, registration, protect order, edge fade)
            return _composite_outward_classic_legacy(
                original_plate, edited_crop, mask_crop, stitch_data, blend_mode, pyramid_levels, mask_grow_px,
                feather_px, color_match, color_match_strength, register_shift, max_shift_px, grain_match,
                micro_detail_boost, protect_mask, register_mode, lighting_preserve, seed0, split_highlights,
            )
        rects = meta["rects"]
        b, h, w = int(original_plate.shape[0]), int(original_plate.shape[1]), int(original_plate.shape[2])
        out = original_plate[..., :3].detach().clone().float()
        full_alpha = torch.zeros((b, h, w), dtype=torch.float32)
        shifts: List[List[float]] = []

        for i in range(b):
            _ic_check()  # L9.525: Stop button
            x0, y0, x1, y1 = [int(v) for v in rects[min(i, len(rects) - 1)]]
            cw, ch = max(2, x1 - x0), max(2, y1 - y0)

            ef = edited_crop[min(i, edited_crop.shape[0] - 1):min(i, edited_crop.shape[0] - 1) + 1, ..., :3].float().movedim(-1, 1)
            ef_rs = _lanczos_resize_nchw(ef, cw, ch).movedim(1, -1)[0]  # [ch, cw, 3]

            mc = mask_crop[min(i, mask_crop.shape[0] - 1)] if mask_crop.ndim == 3 else mask_crop
            mc_rs = _lanczos_resize_nchw(mc.float().unsqueeze(0).unsqueeze(0), cw, ch)[0, 0].clamp(0.0, 1.0)

            # Restrict to valid plate bounds
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(w, x1), min(h, y1)
            px0, py0 = sx0 - x0, sy0 - y0
            px1, py1 = px0 + (sx1 - sx0), py0 + (sy1 - sy0)
            if sx1 <= sx0 or sy1 <= sy0:
                continue

            plate_roi = out[i, sy0:sy1, sx0:sx1]
            edit_roi = ef_rs[py0:py1, px0:px1]
            m_roi = mc_rs[py0:py1, px0:px1]

            if int(mask_grow_px) > 0:
                m_roi = _dilate_mask_bhw(m_roi.unsqueeze(0), int(mask_grow_px))[0]
            elif int(mask_grow_px) < 0:
                m_roi = _erode_mask_bhw(m_roi.unsqueeze(0), -int(mask_grow_px))[0]

            # Build TWO purpose-built rings:
            # 1) reg_ring: ALL untouched surround pixels (eyes/brows/nose/background) for rock-solid sub-pixel ECC registration!
            # 2) ring: immediate tight outer boundary ring (dilate(mask, ring_px) - mask) for clean adjacent-skin color & grain match!
            ring_px = max(12, min(48, int(round(max(float(feather_px), 16.0) * 1.2))))
            bin_m_t = (m_roi > 0.5).float()
            dil_reg = _dilate_mask_bhw(bin_m_t.unsqueeze(0), 6)[0]
            reg_ring = (1.0 - dil_reg).clamp(0.0, 1.0)
            if float(reg_ring.sum().item()) < 512:
                reg_ring = (1.0 - bin_m_t).clamp(0.0, 1.0)
            dil_outer = _dilate_mask_bhw(bin_m_t.unsqueeze(0), ring_px)[0]
            ring = ((dil_outer - bin_m_t) > 0.5).float()
            if float(ring.sum().item()) < 256:
                ring = (1.0 - bin_m_t).clamp(0.0, 1.0)

            # 1. Zero-offset sub-pixel registration on the full untouched surround (3-level ECC Affine cancels shift + scale + rotation!)
            dx, dy, sc_est, rot_est = 0.0, 0.0, 1.0, 0.0
            if bool(register_shift) and float(max_shift_px) > 0.0 and str(register_mode) != "off":
                if str(register_mode).startswith("affine_ecc"):
                    M_fwd, dx, dy, sc_est, rot_est = _estimate_ring_affine_ecc(
                        plate_roi.detach().cpu().numpy(),
                        edit_roi.detach().cpu().numpy(),
                        reg_ring.detach().cpu().numpy(),
                        max_shift=float(max_shift_px),
                    )
                    edit_roi = _warp_affine_hwc(edit_roi, M_fwd)
                else:
                    dx, dy = _estimate_ring_shift_px(
                        plate_roi.detach().cpu().numpy(),
                        edit_roi.detach().cpu().numpy(),
                        reg_ring.detach().cpu().numpy(),
                        max_shift=float(max_shift_px),
                    )
                    if abs(dx) > 1e-3 or abs(dy) > 1e-3:
                        edit_roi = _warp_subpixel_hwc(edit_roi, dx, dy)
            shifts.append([round(dx, 3), round(dy, 3), round(sc_est, 4), round(rot_est, 2)])

            # Apply protect_mask BEFORE inward feather so protected eyes/ornaments stay 100% bit-exact!
            if protect_mask is not None:
                pm = protect_mask[min(i, protect_mask.shape[0] - 1)] if protect_mask.ndim == 3 else protect_mask
                if tuple(pm.shape[-2:]) != (h, w):
                    pm = F.interpolate(pm[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                m_roi = (m_roi * (1.0 - pm[sy0:sy1, sx0:sx1].float().clamp(0.0, 1.0))).clamp(0.0, 1.0)

            above = None
            if split_highlights:
                edit_roi, above = _split_highlights(edit_roi, ring, color_match, color_match_strength)

            # Fast 32-bit float Rust Zero-Border-Bleed Fusion path (inward EDT + outer-ring CIE-Lab + 6-level Laplacian + grain)
            use_inward = str(feather_mode).startswith("inward")
            if use_inward and str(blend_mode).startswith(("laplacian", "hybrid_poisson", "poisson")):
                if float(micro_detail_boost) > 1e-4:
                    e_nchw = edit_roi.movedim(-1, 0).unsqueeze(0)
                    e_blur = _gaussian_blur_rgb(e_nchw, 1.2)
                    edit_roi = (e_nchw + float(micro_detail_boost) * (e_nchw - e_blur))[0].movedim(0, -1).clamp(0.0, 1.0)
                if float(lighting_preserve) > 1e-4:
                    edit_roi = _transfer_plate_lighting_shadows(
                        plate_roi, edit_roi, m_roi,
                        lighting_strength=float(lighting_preserve) * 0.65,
                        chroma_strength=0.0 if str(color_match).startswith("outer_ring_lab") else float(lighting_preserve) * 0.45,
                        ring_hw=ring,
                    )
                if not str(color_match).startswith("outer_ring_lab") and str(color_match) != "off":
                    edit_roi = _match_color_on_ring(plate_roi, edit_roi, ring, mode=str(color_match), strength=float(color_match_strength))

                p_np = np.ascontiguousarray(plate_roi.detach().cpu().numpy(), dtype=np.float32)
                e_np = np.ascontiguousarray(edit_roi.detach().cpu().numpy(), dtype=np.float32)
                m_np = np.ascontiguousarray(m_roi.detach().cpu().numpy(), dtype=np.float32)
                lab_cstr = float(color_match_strength) if str(color_match).startswith("outer_ring_lab") else 0.0
                feath_i = max(1, int(round(float(feather_px))))

                if _HAS_RUST_VFX:
                    lap_np = _rs_vfx.seamless_palette_blend_rs(
                        p_np, e_np, m_np, int(ring_px), feath_i,
                        int(pyramid_levels), lab_cstr, float(grain_match), seed0 + i,
                    )
                    inw_np = _rs_vfx.inward_feather_mask_rs(m_np, feath_i)
                else:
                    # Exact Python/OpenCV 32-bit float inward EDT + outer-ring CIE-Lab fallback
                    bm_u8 = (m_np > 0.5).astype(np.uint8)
                    dist = cv2.distanceTransform(bm_u8, cv2.DIST_L2, 5)
                    tt = np.clip(dist / float(feath_i), 0.0, 1.0)
                    inw_np = (tt * tt * (3.0 - 2.0 * tt)).astype(np.float32)
                    if lab_cstr > 1e-4:
                        kr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_px * 2 + 1, ring_px * 2 + 1))
                        oring = (cv2.dilate(bm_u8, kr) - bm_u8).astype(bool)
                        izone = bm_u8.astype(bool)
                        if oring.any() and izone.any():
                            plab = cv2.cvtColor(np.clip(p_np, 0, 1), cv2.COLOR_RGB2Lab)
                            elab = cv2.cvtColor(np.clip(e_np, 0, 1), cv2.COLOR_RGB2Lab)
                            mlab = elab.copy()
                            for cc in range(3):
                                tm, ts = float(plab[..., cc][oring].mean()), float(plab[..., cc][oring].std()) + 1e-5
                                sm, ss = float(elab[..., cc][izone].mean()), float(elab[..., cc][izone].std()) + 1e-5
                                mlab[..., cc] = elab[..., cc] * (1.0 - lab_cstr) + ((elab[..., cc] - sm) * np.clip(ts / ss, 0.65, 1.45) + tm) * lab_cstr
                            e_np = np.clip(cv2.cvtColor(mlab, cv2.COLOR_Lab2RGB), 0.0, 1.0)
                    et = _match_sensor_grain(plate_roi, torch.from_numpy(e_np).to(plate_roi.device), ring, torch.from_numpy(inw_np).to(plate_roi.device), float(grain_match), seed0 + i)
                    lap_t = _laplacian_pyramid_blend(plate_roi, et, torch.from_numpy(inw_np).to(plate_roi.device), levels=int(pyramid_levels))
                    lap_np = np.clip(lap_t.detach().cpu().numpy(), 0.0, 1.0)
                    lap_np[m_np <= 0.5] = p_np[m_np <= 0.5]

                if str(blend_mode).startswith(("hybrid_poisson", "poisson")):
                    bm_u8 = (m_np > 0.5).astype(np.uint8)
                    nz = np.argwhere(bm_u8 > 0)
                    if len(nz) >= 16:
                        cy0, cx0 = nz.min(axis=0)
                        cy1, cx1 = nz.max(axis=0) + 1
                        ctr = (int((cx0 + cx1) // 2), int((cy0 + cy1) // 2))
                        try:
                            if float_poisson:
                                pois, solved = _poisson_clone_float(lap_np, p_np, m_np)
                                if not solved:
                                    unsolved.append(i)
                                    pois = lap_np
                            else:
                                pois = cv2.seamlessClone(
                                    np.clip(lap_np * 255, 0, 255).round().astype(np.uint8),
                                    np.clip(p_np * 255, 0, 255).round().astype(np.uint8),
                                    bm_u8 * 255, ctr, cv2.NORMAL_CLONE,
                                ).astype(np.float32) / 255.0
                            if str(blend_mode).startswith("hybrid_poisson"):
                                sig_p = max(4.0, float(feath_i) * 0.6)
                                lo_p = cv2.GaussianBlur(pois, (0, 0), sig_p)
                                lo_l = cv2.GaussianBlur(lap_np, (0, 0), sig_p)
                                lap_np = np.clip((lo_l * 0.55 + lo_p * 0.45) + (lap_np - lo_l), 0.0, 1.0)
                            else:
                                lap_np = pois
                            lap_np[m_np <= 0.5] = p_np[m_np <= 0.5]
                        except cv2.error:
                            pass

                lap_t = torch.from_numpy(lap_np).to(out.device)
                if above is not None:
                    lap_t = lap_t + above.to(lap_t) * torch.from_numpy(inw_np).to(lap_t).unsqueeze(-1)
                out[i, sy0:sy1, sx0:sx1] = lap_t
                full_alpha[i, sy0:sy1, sx0:sx1] = torch.from_numpy(inw_np)
                continue

            # Classic outward fallback path (kept for legacy workflows that set feather_mode="outward_classic")
            cm_eff = "affine" if str(color_match).startswith("outer_ring_lab") else str(color_match)
            edit_roi = _match_color_on_ring(plate_roi, edit_roi, ring, mode=cm_eff, strength=float(color_match_strength))
            if float(lighting_preserve) > 1e-4:
                edit_roi = _transfer_plate_lighting_shadows(
                    plate_roi, edit_roi, m_roi,
                    lighting_strength=float(lighting_preserve),
                    chroma_strength=float(lighting_preserve) * 0.5,
                    ring_hw=ring,
                )
            if float(micro_detail_boost) > 1e-4:
                e_nchw = edit_roi.movedim(-1, 0).unsqueeze(0)
                e_blur = _gaussian_blur_rgb(e_nchw, 1.2)
                edit_roi = (e_nchw + float(micro_detail_boost) * (e_nchw - e_blur))[0].movedim(0, -1).clamp(
                    min(0.0, float(plate_roi.min().item())), max(1.0, float(plate_roi.max().item()))
                )
            alpha = _gaussian_blur_2d(m_roi.unsqueeze(0), float(feather_px))[0] if float(feather_px) > 0.5 else m_roi
            alpha = alpha.clamp(0.0, 1.0)
            edit_roi = _match_sensor_grain(plate_roi, edit_roi, ring, alpha, grain_strength=float(grain_match), seed=seed0 + i)
            if str(blend_mode).startswith("laplacian"):
                blended = _laplacian_pyramid_blend(plate_roi, edit_roi, alpha, levels=int(pyramid_levels))
                hard_keep = (alpha > 0.002).float().unsqueeze(-1)
                final_roi = plate_roi * (1.0 - hard_keep) + blended * hard_keep
            else:
                a3 = alpha.unsqueeze(-1)
                final_roi = plate_roi * (1.0 - a3) + edit_roi * a3

            if above is not None:
                final_roi = final_roi + above.to(final_roi) * alpha.to(final_roi).unsqueeze(-1)
            out[i, sy0:sy1, sx0:sx1] = final_roi
            full_alpha[i, sy0:sy1, sx0:sx1] = alpha

        report = json.dumps({
            "node": "VFXElementCompositeProC2C",
            "backend": "rust_rayon_f32" if (_HAS_RUST_VFX and str(feather_mode).startswith("inward")) else "python_cv2_f32",
            "frames": b,
            "plate": [w, h],
            "blend_mode": blend_mode,
            "feather_mode": feather_mode,
            "color_match": color_match,
            "grain_match": grain_match,
            "shifts_px": shifts,
            **({"poisson_unsolved": unsolved} if unsolved else {}),
        }, indent=2)
        return (out, full_alpha, report)


_ANATOMY_REGIONS = [
    "simian_muzzle_nose (Hanuman / Ape / Wukong)",
    "mouth_and_jaw",
    "nose_only",
    "full_face_keep_eyes",
    "full_face",
    "custom_mask",
    "universal_element (3D / FX / Prop)",
]

_ALIGNMENT_ENGINES = [
    "auto (face68_tps -> mask_bbox)",
    "face68_tps (zero-offset pose lock)",
    "mask_bbox_fit (3D / FX / Props / Non-Human)",
    "feature_homography (ORB rigid 3D/FX)",
]

_CACHED_FP_DET = None


def _find_facepoints_dir() -> Optional[str]:
    candidates: List[str] = []
    try:
        import folder_paths  # type: ignore
        for p in folder_paths.get_folder_paths("facepoints"):
            candidates.append(p)
        candidates.append(os.path.join(folder_paths.models_dir, "facepoints"))
    except Exception:
        pass
    candidates.extend([
        "/home/alchemy/Desktop/ComfyUI/comfyui/models/facepoints",
        "/mnt/data/comfyui-models/facepoints",
    ])
    for root in candidates:
        if not root or not os.path.isdir(root):
            continue
        if os.path.isfile(os.path.join(root, "config.json")):
            return root
        for sub in sorted(os.listdir(root)):
            sp = os.path.join(root, sub)
            if os.path.isdir(sp) and os.path.isfile(os.path.join(sp, "config.json")):
                return sp
    return None


def _fp_compute_device() -> str:
    try:
        import comfy.model_management as mm  # type: ignore
        return str(mm.get_torch_device())
    except Exception:
        return "cuda" if torch.cuda.is_available() else "cpu"


def _get_fp_detector():
    global _CACHED_FP_DET
    if _CACHED_FP_DET is not None:
        dev = _fp_compute_device()
        if torch.device(_CACHED_FP_DET.device) != torch.device(dev):   # parked on CPU by _park_fp_detector
            try:
                _CACHED_FP_DET.to(dev)
            except Exception:
                pass
        return _CACHED_FP_DET
    fp_dir = _find_facepoints_dir()
    if fp_dir is None:
        return None
    try:
        from .facepoints_engine.detect import Detector
        _CACHED_FP_DET = Detector(fp_dir, device=_fp_compute_device())
        return _CACHED_FP_DET
    except Exception:
        return None


def _park_fp_detector() -> bool:
    """L9.648: move the cached Facepoints detector off the accelerator after a node ends (it stayed resident,
    +429 MB measured) and return the freed pool. The weights move unchanged, so the next run's landmarks match."""
    det = _CACHED_FP_DET
    if det is None or torch.device(det.device).type == "cpu":
        return False
    try:
        try:
            import comfy.model_management as mm  # type: ignore
            off, soft = mm.unet_offload_device(), mm.soft_empty_cache
        except Exception:
            off, soft = torch.device("cpu"), (torch.cuda.empty_cache if torch.cuda.is_available() else (lambda: None))
        det.to(off)
        soft()
        return True
    except Exception:
        return False


def _estimate_yaw_deg_from_68(pts68: np.ndarray) -> float:
    """Estimate approximate 3D head yaw (degrees) from 68 landmarks via nose-tip lateral asymmetry."""
    eye_l = pts68[36:42].mean(axis=0)
    eye_r = pts68[42:48].mean(axis=0)
    eye_mid = 0.5 * (eye_l + eye_r)
    ipd = max(1.0, float(np.linalg.norm(eye_r - eye_l)))
    # Project nose tip (30) onto horizontal eye axis
    ex = (eye_r - eye_l) / ipd
    lateral = float(np.dot(pts68[30] - eye_mid, ex)) / (ipd * 0.5)
    # Jaw contour asymmetry (0..16 vs nose tip) refines large-yaw estimates
    d_left = float(np.linalg.norm(pts68[30] - pts68[2]))
    d_right = float(np.linalg.norm(pts68[30] - pts68[14]))
    jaw_asym = (d_left - d_right) / max(1.0, d_left + d_right)
    combined = 0.5 * lateral + 0.5 * jaw_asym * 1.4
    return float(np.clip(combined * 58.0, -75.0, 75.0))


def _detect_68_on_crop(det, rgb_u8: np.ndarray) -> Optional[np.ndarray]:
    """2-pass iterative 68-landmark detector: finds true face box first, then self-refines tightly (<1.5px error)."""
    if det is None:
        return None
    from .facepoints_engine.detect import square_box
    h, w = rgb_u8.shape[:2]
    bgr = rgb_u8[:, :, ::-1].copy()

    def _pick68(out_d):
        for key in ("300w", "68", "pts68"):
            v = out_d.get(key)
            if isinstance(v, np.ndarray) and v.shape == (68, 2):
                return v.astype(np.float32)
        for v in out_d.values():
            if isinstance(v, np.ndarray) and v.shape == (68, 2):
                return v.astype(np.float32)
        return None

    # Pass 1: real face box via robust CLAHE+cascade detector (rejects tiny <22% eye-socket false positives!)
    fb = _detect_face_box_robust(rgb_u8, 0, min_frac=0.22)
    if fb is not None:
        x0, y0, x1, y1 = fb
        box1 = square_box(x0, y0, max(32.0, x1 - x0), max(32.0, y1 - y0), factor=1.22)
    else:
        box1 = square_box(w * 0.08, h * 0.06, w * 0.84, h * 0.84, factor=1.12)
    pts1 = _pick68(det.detect(bgr, box1, passes=3))
    if pts1 is None:
        return None

    # Pass 2: self-refine using tight landmark bounding box from Pass 1 (eliminates off-center crop drift!)
    lx0, ly0 = float(pts1[:, 0].min()), float(pts1[:, 1].min())
    lx1, ly1 = float(pts1[:, 0].max()), float(pts1[:, 1].max())
    lw, lh = max(32.0, lx1 - lx0), max(32.0, ly1 - ly0)
    if lw < w * 0.95 and lh < h * 0.95:
        box2 = square_box(lx0, ly0, lw, lh, factor=1.25)
        pts2 = _pick68(det.detect(bgr, box2, passes=3))
        if pts2 is not None:
            return pts2
    return pts1


class VFXAnatomyAlignGuideC2C:
    """
    Production 68-Landmark Pin-to-Pin Reference Anatomy Alignment & Laplacian Pre-Composite Guide.

    Solves the #1 failure mode of text-prompted creature/face/mouth swaps (Hanuman, Planet of the Apes,
    Black Myth Wukong, prosthetics, de-aging): aligns the reference's EXACT 3D facial/muzzle geometry
    onto the actor's eyes/brows/head pose using Facepoints 68 landmarks, pre-grades the reference into
    the plate's cinema lighting & skin tone in LAB space, and fuses via a 6-level Laplacian pyramid
    with strict eye/brow/forehead-tilak protection.

    Wire `anatomy_guide` -> MiniMax H3 Image (<Picture 1>) or Qwen Image 2.1 (<image1> + img2img denoise 0.58-0.70),
    and wire `anatomy_mask` + `eye_protect_mask` -> VFXElementCompositeProC2C for full-res seamless stitching.
    """

    CATEGORY = "C2C/VFX"
    DESCRIPTION = (
        "Fits a reference face or element onto the plate's face by its landmarks, matches its "
        "colour, and returns a guide picture for the edit model."
    )
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("anatomy_guide", "anatomy_mask", "ref_aligned", "eye_protect_mask", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plate_crop": ("IMAGE", {"tooltip": "Cropped actor plate (e.g. 1280x1280 from VFXElementReplacePrepC2C)."}),
                "ref_crop": ("IMAGE", {"tooltip": "Cropped reference face/creature image (e.g. Hanuman / Ape / Wukong ref_crop)."}),
                "region_preset": (_ANATOMY_REGIONS, {
                    "default": "simian_muzzle_nose (Hanuman / Ape / Wukong)",
                    "tooltip": "Anatomical region to transfer pin-to-pin from ref_crop onto plate_crop.",
                }),
                "align_mode": (["similarity (eyes+brow+bridge)", "affine (full 2D perspective)"], {
                    "default": "similarity (eyes+brow+bridge)",
                    "tooltip": "similarity preserves exact ref muzzle proportions without skewing; affine adapts to stronger head yaw differences.",
                }),
                "mask_expand_ipd": ("FLOAT", {
                    "default": 0.10, "min": -0.20, "max": 0.60, "step": 0.02,
                    "tooltip": "Anatomical mask dilation in units of Inter-Pupillary Distance (IPD).",
                }),
                "mask_feather_ipd": ("FLOAT", {
                    "default": 0.10, "min": 0.01, "max": 0.40, "step": 0.01,
                    "tooltip": "Pre-composite feather width in units of IPD.",
                }),
                "protect_eyes_and_tilak": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Strictly protect eyes, eyelids, eyebrows, and forehead tilak/marks from any warp bleed.",
                }),
                "color_pregrade_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Pre-grade aligned reference into plate's LAB skin tone & cinema lighting while keeping 3D muzzle shading contrast.",
                }),
                "pyramid_levels": ("INT", {"default": 6, "min": 2, "max": 8, "step": 1,
                    "tooltip": "How many detail sizes are blended separately. More gives a wider, smoother "
                               "change in light; fewer keeps the blend near the edge. Small crops use fewer."}),
            },
            "optional": {
                "custom_region_mask": ("MASK", {"tooltip": "Target region mask on plate_crop (required for 3D/FX/Prop mask_bbox_fit or custom_mask)."}),
                "ref_mask": ("MASK", {"tooltip": "Optional mask of the element/creature/prop in ref_crop (auto-detected if omitted in 3D/FX mode)."}),
                "alignment_engine": (_ALIGNMENT_ENGINES, {
                    "default": "auto (face68_tps -> mask_bbox)",
                    "tooltip": "auto uses TPS-locked 68-landmark face alignment when faces are present, and automatically falls back to mask_bbox_fit for 3D characters, non-human creatures, armor, wounds, props & FX elements!",
                }),
                "pose_lock_strength": ("FLOAT", {
                    "default": 0.60, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "TPS pose lock (0 = pure rigid ref proportions, 0.60-1.0 = locks nose/mouth/chin pin-to-pin onto image1's exact 3D pose with ZERO offset while preserving ref's sculpted anatomy).",
                }),
                "lighting_preserve": ("FLOAT", {
                    "default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Intrinsic spatial illumination & shadow transfer from image1 (preserves image1's exact lighting direction, cast shadows, and skin/surface tone).",
                }),
                "offset_x_px": ("FLOAT", {"default": 0.0, "min": -512.0, "max": 512.0, "step": 1.0, "tooltip": "Fine X shift (px) of aligned ref element (Nuke Transform control)."}),
                "offset_y_px": ("FLOAT", {"default": 0.0, "min": -512.0, "max": 512.0, "step": 1.0, "tooltip": "Fine Y shift (px) of aligned ref element."}),
                "scale_mult": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 3.0, "step": 0.02, "tooltip": "Fine scale multiplier of aligned ref element."}),
                "rotate_deg": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 0.5, "tooltip": "Fine rotation (degrees) of aligned ref element."}),
                "flip_ref_horizontal": ("BOOLEAN", {"default": False, "tooltip": "Mirror ref_crop horizontally to match opposite 3/4 head yaw or FX direction."}),
                "yaw_guard_deg": ("FLOAT", {
                    "default": 18.0, "min": 0.0, "max": 90.0, "step": 1.0,
                    "tooltip": "3D Head-Yaw Mismatch Guard: if ref head yaw differs from plate by more than this (e.g. 50-deg profile ref vs 20-deg front plate), skip destructive 2D pixel warping and pass clean plate so DiT + Differential Mask aligns in true 3D! Set 0 to force 2D warp.",
                }),
            },
        }

    def _execute_impl(
        self,
        plate_crop: torch.Tensor,
        ref_crop: torch.Tensor,
        region_preset: str = "simian_muzzle_nose (Hanuman / Ape / Wukong)",
        align_mode: str = "similarity (eyes+brow+bridge)",
        mask_expand_ipd: float = 0.10,
        mask_feather_ipd: float = 0.10,
        protect_eyes_and_tilak: bool = True,
        color_pregrade_strength: float = 1.0,
        pyramid_levels: int = 6,
        custom_region_mask: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
        alignment_engine: str = "auto (face68_tps -> mask_bbox)",
        pose_lock_strength: float = 0.60,
        lighting_preserve: float = 0.65,
        offset_x_px: float = 0.0,
        offset_y_px: float = 0.0,
        scale_mult: float = 1.0,
        rotate_deg: float = 0.0,
        flip_ref_horizontal: bool = False,
        yaw_guard_deg: float = 18.0,
    ):
        b, h, w = int(plate_crop.shape[0]), int(plate_crop.shape[1]), int(plate_crop.shape[2])
        ref0 = ref_crop[:1, ..., :3].float()
        ref_rng = value_range(ref0)                         # L9.655: (0, 1) for SDR, the picture's own range for HDR
        plate_rng = value_range(plate_crop)
        out_rng = (min(ref_rng[0], plate_rng[0]), max(ref_rng[1], plate_rng[1]))
        if bool(flip_ref_horizontal):
            ref0 = torch.flip(ref0, dims=[2])
        if tuple(ref0.shape[1:3]) != (h, w):
            ref0 = _lanczos_resize_nchw(ref0.movedim(-1, 1), w, h).movedim(1, -1)
        # L9.655: the float32 reference is what gets warped; the 8-bit copy is only for the detectors (landmarks, ORB,
        # the automatic element cut-out)
        ref_f32 = np.ascontiguousarray(ref0[0].detach().cpu().numpy().astype(np.float32).clip(*ref_rng))
        ref_u8 = (ref_f32 * 255.0).clip(0, 255).round().astype(np.uint8)
        rm_flipped = torch.flip(ref_mask, dims=[-1]) if (ref_mask is not None and bool(flip_ref_horizontal)) else ref_mask

        eng = str(alignment_engine)
        force_nonface = eng.startswith("mask_bbox") or eng.startswith("feature_homography") or region_preset.startswith("universal_element")
        det = None if force_nonface else _get_fp_detector()
        r68 = None if force_nonface else _detect_68_on_crop(det, ref_u8)

        guides: List[torch.Tensor] = []
        masks_out: List[torch.Tensor] = []
        refs_aligned: List[torch.Tensor] = []
        eye_prots_out: List[torch.Tensor] = []
        frame_stats: List[dict] = []

        anchor_idx = list(range(36, 48)) + list(range(17, 27)) + [27, 28]

        def _apply_user_nuke_xform(img_f: np.ndarray, cx: float, cy: float) -> np.ndarray:
            if (
                abs(float(offset_x_px)) < 1e-3
                and abs(float(offset_y_px)) < 1e-3
                and abs(float(scale_mult) - 1.0) < 1e-4
                and abs(float(rotate_deg)) < 1e-3
            ):
                return img_f
            M_u = cv2.getRotationMatrix2D((cx, cy), -float(rotate_deg), float(scale_mult))
            M_u[0, 2] += float(offset_x_px)
            M_u[1, 2] += float(offset_y_px)
            return cv2.warpAffine(img_f, M_u, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)

        for i in range(b):
            p_t = plate_crop[i, ..., :3].float()
            p_u8 = (p_t.detach().cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
            p68 = None if force_nonface else _detect_68_on_crop(det, p_u8)

            if p68 is not None and r68 is not None and not force_nonface:
                if str(align_mode).startswith("affine"):
                    M, _ = cv2.estimateAffine2D(r68[anchor_idx], p68[anchor_idx], method=cv2.LMEDS)
                else:
                    M, _ = cv2.estimateAffinePartial2D(r68[anchor_idx], p68[anchor_idx], method=cv2.LMEDS)
                if M is None:
                    M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
                r68_al = (np.hstack([r68, np.ones((68, 1))]) @ M.T).astype(np.float32)
                ipd = max(16.0, float(np.linalg.norm(p68[42:48].mean(0) - p68[36:42].mean(0))))
                scale_est = float(math.hypot(M[0, 0], M[0, 1]))
                rot_deg = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
                yaw_p = _estimate_yaw_deg_from_68(p68)
                yaw_r = _estimate_yaw_deg_from_68(r68)
                yaw_diff = abs(yaw_r - yaw_p)
                yaw_guarded = float(yaw_guard_deg) > 0.5 and yaw_diff > float(yaw_guard_deg)

                # Zero-offset TPS pose-lock: anchors nose/mouth/chin smoothly onto plate's exact 3D pose!
                # If 3D head-yaw mismatch exceeds yaw_guard_deg, skip 2D sideways pixel warp so we NEVER
                # twist a profile reference onto a front-3/4 actor jawline — let DiT + Differential Mask align in 3D!
                pl_s = float(max(0.0, min(1.0, pose_lock_strength)))
                if yaw_guarded:
                    ref_al_f32 = p_t.detach().cpu().numpy().copy()
                    r68_eff = p68.copy()
                elif pl_s > 0.02:
                    # Target landmarks in plate space: eyes/brows/bridge 100% locked to p68;
                    # nose/mouth/jaw smoothly blended toward p68 by pose_lock_strength so ZERO offset occurs
                    # while keeping ref's sculpted simian proportions!
                    dst_68 = r68_al.copy()
                    dst_68[anchor_idx] = p68[anchor_idx]
                    lower_idx = list(range(29, 36)) + list(range(48, 68)) + list(range(2, 15))
                    dst_68[lower_idx] = (1.0 - pl_s) * r68_al[lower_idx] + pl_s * p68[lower_idx]
                    ref_al_f32 = _tps_warp_image_hwc(ref_f32, r68, dst_68, w, h, reg=2.5)
                    r68_eff = dst_68
                else:
                    ref_al_f32 = cv2.warpAffine(
                        ref_f32, M, (w, h),
                        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT,
                    )
                    r68_eff = r68_al

                ref_al_f32 = _apply_user_nuke_xform(ref_al_f32, float(p68[30, 0]), float(p68[30, 1]))
                ref_al_u8 = (ref_al_f32 * 255.0).clip(0, 255).round().astype(np.uint8)

                # Build anatomical region polygon
                mask = np.zeros((h, w), dtype=np.float32)
                if region_preset == "custom_mask" and custom_region_mask is not None:
                    cm = custom_region_mask[min(i, custom_region_mask.shape[0] - 1)] if custom_region_mask.ndim == 3 else custom_region_mask
                    cm_rs = F.interpolate(cm[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                    mask = cm_rs.detach().cpu().numpy().clip(0.0, 1.0)
                elif region_preset == "nose_only":
                    pts = np.vstack([r68_eff[27:36], p68[27:36]])
                    cv2.fillConvexPoly(mask, cv2.convexHull(pts).astype(np.int32), 1.0)
                elif region_preset == "mouth_and_jaw":
                    pts = np.vstack([r68_eff[31:36], r68_eff[48:60], r68_eff[4:13], p68[48:60], p68[5:12]])
                    cv2.fillConvexPoly(mask, cv2.convexHull(pts).astype(np.int32), 1.0)
                elif region_preset in ("full_face_keep_eyes", "full_face"):
                    pts = np.vstack([r68_eff[0:27], p68[0:27]])
                    cv2.fillConvexPoly(mask, cv2.convexHull(pts).astype(np.int32), 1.0)
                else:
                    cheek_l = 0.5 * (p68[31] + p68[3]) + np.array([-ipd * 0.06, 0.0], dtype=np.float32)
                    cheek_r = 0.5 * (p68[35] + p68[13]) + np.array([ipd * 0.08, 0.0], dtype=np.float32)
                    pts = np.vstack([
                        r68_eff[28:36], r68_eff[48:60], r68_eff[4:13],
                        p68[28:36], p68[48:60], p68[5:12],
                        cheek_l[None], cheek_r[None],
                    ])
                    cv2.fillConvexPoly(mask, cv2.convexHull(pts).astype(np.int32), 1.0)

                eye_prot = np.zeros((h, w), dtype=np.float32)
                if bool(protect_eyes_and_tilak) and region_preset != "full_face":
                    for eids in (list(range(36, 42)) + list(range(17, 22)), list(range(42, 48)) + list(range(22, 27))):
                        cv2.fillConvexPoly(eye_prot, cv2.convexHull(p68[eids]).astype(np.int32), 1.0)
                    tilak_pts = np.vstack([p68[19:25], p68[19:25] - np.array([0.0, ipd * 0.9], dtype=np.float32)])
                    cv2.fillConvexPoly(eye_prot, cv2.convexHull(tilak_pts).astype(np.int32), 1.0)
                    ke = max(3, int(round(ipd * 0.28)) | 1)
                    eye_prot = cv2.dilate(eye_prot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke, ke)))
                eye_prot_soft = cv2.GaussianBlur(eye_prot, (0, 0), max(1.0, ipd * 0.07)) if float(eye_prot.max()) > 0 else eye_prot

                d_px = int(round(float(mask_expand_ipd) * ipd))
                if d_px > 0:
                    kd = max(3, (d_px * 2 + 1) | 1)
                    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))
                elif d_px < 0:
                    kd = max(3, ((-d_px) * 2 + 1) | 1)
                    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))

                mask = np.clip(mask * (1.0 - eye_prot_soft), 0.0, 1.0)
                f_sig = max(1.0, float(mask_feather_ipd) * ipd)
                soft_mask = np.clip(cv2.GaussianBlur(mask, (0, 0), f_sig) * (1.0 - eye_prot_soft), 0.0, 1.0)

                # Skin-ring 32-bit float CIE-Lab color match + Intrinsic spatial illumination/shadow transfer from image1!
                ref_al_t = torch.from_numpy(ref_al_f32.clip(*out_rng)).to(device=p_t.device, dtype=torch.float32)
                c_str = float(max(0.0, min(1.0, color_pregrade_strength)))
                if c_str > 1e-4:
                    p_f32 = p_t.detach().cpu().numpy().clip(0.0, 1.0).astype(np.float32)
                    p_lab = cv2.cvtColor(p_f32, cv2.COLOR_RGB2Lab)
                    r_lab = cv2.cvtColor(ref_al_f32.clip(0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
                    skin_ring = np.zeros((h, w), dtype=np.float32)
                    for c_pt, rad in [
                        (p68[27] - np.array([0.0, ipd * 0.22], dtype=np.float32), ipd * 0.25),
                        (0.5 * (p68[36] + p68[39]) + np.array([0.0, ipd * 0.32], dtype=np.float32), ipd * 0.22),
                        (0.5 * (p68[42] + p68[45]) + np.array([0.0, ipd * 0.32], dtype=np.float32), ipd * 0.22),
                    ]:
                        cv2.circle(skin_ring, (int(c_pt[0]), int(c_pt[1])), max(4, int(rad)), 1.0, -1)
                    sb = (skin_ring * (1.0 - eye_prot)) > 0.5
                    if int(sb.sum()) < 64:
                        sb = soft_mask > 0.25
                    if int(sb.sum()) >= 32:
                        r_lab_m = r_lab.copy()
                        for ch in range(3):
                            pm, ps = float(p_lab[..., ch][sb].mean()), max(float(p_lab[..., ch][sb].std()), 1.5)
                            rm, rs = float(r_lab[..., ch][sb].mean()), max(float(r_lab[..., ch][sb].std()), 1.5)
                            sc = float(np.clip(ps / rs, 0.78, 1.22)) if ch > 0 else float(np.clip(ps / rs, 0.88, 1.12))
                            r_lab_m[..., ch] = (r_lab[..., ch] - rm) * sc + pm
                        graded_f = cv2.cvtColor(r_lab_m, cv2.COLOR_Lab2RGB).clip(0.0, 1.0).astype(np.float32)
                        if out_rng != (0.0, 1.0):           # L9.655: Lab holds 0..1; the HDR part is added back
                            graded_f = graded_f + (ref_al_f32 - ref_al_f32.clip(0.0, 1.0))
                        ref_al_t = torch.from_numpy(
                            (ref_al_f32 * (1.0 - c_str) + graded_f * c_str).clip(*out_rng)
                        ).to(device=p_t.device, dtype=torch.float32)

                soft_m_t = torch.from_numpy(soft_mask).to(device=p_t.device, dtype=torch.float32)
                if float(lighting_preserve) > 1e-4:
                    ref_al_t = _transfer_plate_lighting_shadows(
                        p_t, ref_al_t, soft_m_t,
                        lighting_strength=float(lighting_preserve),
                        chroma_strength=float(lighting_preserve) * 0.65,
                    )
                if yaw_guarded:
                    guide_f = p_t.clone()
                else:
                    guide_f = _laplacian_pyramid_blend(p_t, ref_al_t, soft_m_t, levels=int(pyramid_levels)).clamp(*out_rng)

                guides.append(guide_f.unsqueeze(0))
                masks_out.append(torch.from_numpy(mask).unsqueeze(0))
                refs_aligned.append(ref_al_t.unsqueeze(0))
                eye_prots_out.append(torch.from_numpy(eye_prot_soft).unsqueeze(0))
                frame_stats.append({
                    "frame": i,
                    "engine_used": "yaw_guard_3d_pose_safe" if yaw_guarded else ("face68_tps" if pl_s > 0.02 else "face68_similarity"),
                    "aligned": True, "ipd_px": round(ipd, 1),
                    "yaw_plate_deg": round(yaw_p, 1), "yaw_ref_deg": round(yaw_r, 1), "yaw_diff_deg": round(yaw_diff, 1),
                    "yaw_guarded": yaw_guarded,
                    "pose_lock_strength": round(pl_s, 2),
                    "scale": round(scale_est, 4), "rot_deg": round(rot_deg, 2),
                    "mask_pct": round(float(mask.mean()) * 100.0, 2),
                })
            else:
                # ── UNIVERSAL 3D / FX / PROP / NON-HUMAN CREATURE ALIGNMENT ──
                # Works for ANY object: 3D renders, armor, wounds, weapons, creatures, props, FX!
                if custom_region_mask is not None:
                    cm = custom_region_mask[min(i, custom_region_mask.shape[0] - 1)] if custom_region_mask.ndim == 3 else custom_region_mask
                    pm_np = F.interpolate(cm[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy().clip(0.0, 1.0)
                else:
                    yy, xx = np.mgrid[0:h, 0:w]
                    pm_np = ((((xx - w * 0.5) / (w * 0.35)) ** 2 + ((yy - h * 0.5) / (h * 0.35)) ** 2) <= 1.0).astype(np.float32)

                used_eng = "mask_bbox_fit"
                ref_al_f32 = None
                if eng.startswith("feature_homography"):
                    try:
                        orb = cv2.ORB_create(1500)
                        kp1, des1 = orb.detectAndCompute(cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY), None)
                        kp2, des2 = orb.detectAndCompute(cv2.cvtColor(p_u8, cv2.COLOR_RGB2GRAY), None)
                        if des1 is not None and des2 is not None and len(kp1) >= 12 and len(kp2) >= 12:
                            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                            matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:80]
                            if len(matches) >= 10:
                                src_p = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                                dst_p = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                                H_mat, _ = cv2.findHomography(src_p, dst_p, cv2.RANSAC, 5.0)
                                if H_mat is not None:
                                    ref_al_f32 = cv2.warpPerspective(
                                        ref_f32, H_mat, (w, h),
                                        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT,
                                    )
                                    used_eng = "feature_homography"
                    except Exception:
                        ref_al_f32 = None

                if ref_al_f32 is None:
                    # Mask-BBox Pin-to-Pin Alignment (fits ref element's bbox/centroid directly onto plate target mask!)
                    rm_np = _extract_ref_element_mask(ref_u8, rm_flipped, h, w)
                    r_nz = np.argwhere(rm_np > 0.25)
                    p_nz = np.argwhere(pm_np > 0.25)
                    if len(r_nz) >= 16 and len(p_nz) >= 16:
                        ry0, rx0 = r_nz.min(axis=0)
                        ry1, rx1 = r_nz.max(axis=0) + 1
                        py0, px0 = p_nz.min(axis=0)
                        py1, px1 = p_nz.max(axis=0) + 1
                        rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
                        pcx, pcy = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
                        rw_b, rh_b = max(8.0, float(rx1 - rx0)), max(8.0, float(ry1 - ry0))
                        pw_b, ph_b = max(8.0, float(px1 - px0)), max(8.0, float(py1 - py0))
                        # Uniform aspect-preserving scale so 3D props/creatures never stretch!
                        sc_fit = min(pw_b / rw_b, ph_b / rh_b) * float(scale_mult)
                        rad = math.radians(-float(rotate_deg))
                        ca, sa = math.cos(rad) * sc_fit, math.sin(rad) * sc_fit
                        M_fit = np.array([
                            [ca, -sa, pcx + float(offset_x_px) - (ca * rcx - sa * rcy)],
                            [sa,  ca, pcy + float(offset_y_px) - (sa * rcx + ca * rcy)],
                        ], dtype=np.float32)
                        ref_al_f32 = cv2.warpAffine(
                            ref_f32, M_fit, (w, h),
                            flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT,
                        )
                        rm_warped = cv2.warpAffine(rm_np, M_fit, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                        # Intersect target region with warped ref element mask if ref_mask was explicitly given
                        if ref_mask is not None:
                            pm_np = np.clip(pm_np * np.clip(rm_warped, 0.0, 1.0), 0.0, 1.0)
                    else:
                        ref_al_f32 = _apply_user_nuke_xform(ref_f32, w * 0.5, h * 0.5)

                span_px = max(32.0, math.sqrt(max(1.0, float((pm_np > 0.25).sum()))))
                f_sig = max(2.0, float(mask_feather_ipd) * span_px * 0.35)
                soft_mask = cv2.GaussianBlur(pm_np, (0, 0), f_sig).clip(0.0, 1.0)
                ref_al_t = torch.from_numpy(ref_al_f32.clip(*out_rng)).to(device=p_t.device, dtype=torch.float32)
                soft_m_t = torch.from_numpy(soft_mask).to(device=p_t.device, dtype=torch.float32)
                if float(lighting_preserve) > 1e-4 or float(color_pregrade_strength) > 1e-4:
                    ref_al_t = _transfer_plate_lighting_shadows(
                        p_t, ref_al_t, soft_m_t,
                        lighting_strength=float(lighting_preserve),
                        chroma_strength=float(color_pregrade_strength) * 0.75,
                    )
                guide_f = _laplacian_pyramid_blend(p_t, ref_al_t, soft_m_t, levels=int(pyramid_levels)).clamp(*out_rng)
                guides.append(guide_f.unsqueeze(0))
                masks_out.append(torch.from_numpy(pm_np).unsqueeze(0))
                refs_aligned.append(ref_al_t.unsqueeze(0))
                eye_prots_out.append(torch.zeros((1, h, w), dtype=torch.float32))
                frame_stats.append({
                    "frame": i, "engine_used": used_eng, "aligned": True,
                    "mask_pct": round(float(pm_np.mean()) * 100.0, 2),
                })

        report = json.dumps({
            "node": "VFXAnatomyAlignGuideC2C",
            "region_preset": region_preset,
            "alignment_engine": alignment_engine,
            "pose_lock_strength": pose_lock_strength,
            "lighting_preserve": lighting_preserve,
            "recommended_denoise": {
                "MiniMax_H3_Image_edit": "1.0 (Picture 1=anatomy_guide, Picture 2=ref_crop, Picture 3=plate_crop) or 0.60 img2img",
                "Qwen_Image_2.1_img2img": "0.55 - 0.70 (cfg=1.0, image_1=anatomy_guide, image_2=ref_crop, image_3=plate_crop)",
            },
            "frames": frame_stats,
        }, indent=2)
        return (
            torch.cat(guides, dim=0),
            torch.cat(masks_out, dim=0),
            torch.cat(refs_aligned, dim=0),
            torch.cat(eye_prots_out, dim=0),
            report,
        )


def _mtf_match_edit_to_plate(
    plate_hwc: torch.Tensor,
    edit_hwc: torch.Tensor,
    ring_hw: torch.Tensor,
    mask_hw: torch.Tensor,
    strength: float = 0.65,
) -> torch.Tensor:
    """Optical MTF (Modulation Transfer Function) radial 2D-FFT lens sharpness matcher in 32-bit float.

    Compares radial spatial-frequency power spectrum of the live-action plate (on the untouched ring)
    against the generated edit region, and gently transfers the cinema lens + sensor OLPF roll-off
    so generated pores/groom sit physically IN the camera's optics (never plastic-soft or CG-crunchy).
    """
    if strength <= 1e-4:
        return edit_hwc
    h, w = int(edit_hwc.shape[0]), int(edit_hwc.shape[1])
    if min(h, w) < 32:
        return edit_hwc

    # Compute luma spectra on plate ring vs edit interior
    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=edit_hwc.device, dtype=torch.float32)
    p_l = (plate_hwc.float() * luma_w).sum(dim=-1)
    e_l = (edit_hwc.float() * luma_w).sum(dim=-1)

    r_w = ring_hw.float().clamp(0.0, 1.0)
    m_w = mask_hw.float().clamp(0.0, 1.0)
    if float(r_w.sum()) < 64 or float(m_w.sum()) < 64:
        return edit_hwc

    # Zero-mean windowed patches so DC & boundary steps don't skew radial spectrum
    p_mean = (p_l * r_w).sum() / r_w.sum().clamp_min(1.0)
    e_mean = (e_l * m_w).sum() / m_w.sum().clamp_min(1.0)
    p_win = (p_l - p_mean) * r_w
    e_win = (e_l - e_mean) * m_w

    P_fft = torch.fft.fftshift(torch.fft.fft2(p_win)).abs().pow(2) / r_w.pow(2).sum().clamp_min(1.0)
    E_fft = torch.fft.fftshift(torch.fft.fft2(e_win)).abs().pow(2) / m_w.pow(2).sum().clamp_min(1.0)

    cy, cx = h // 2, w // 2
    yy = (torch.arange(h, device=edit_hwc.device, dtype=torch.float32) - cy) / max(1.0, float(cy))
    xx = (torch.arange(w, device=edit_hwc.device, dtype=torch.float32) - cx) / max(1.0, float(cx))
    rr = torch.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2).clamp(0.0, 1.42)

    n_bins = 24
    bins = torch.linspace(0.0, 1.0, n_bins + 1, device=edit_hwc.device)
    rad_gain = torch.ones((n_bins,), device=edit_hwc.device, dtype=torch.float32)
    for b_idx in range(n_bins):
        lo, hi = float(bins[b_idx]), float(bins[b_idx + 1])
        sel = (rr >= lo) & (rr < hi)
        if int(sel.sum()) < 8:
            continue
        # Leave macro low-frequencies (<0.12) untouched at 1.0 so broad lighting/shading never changes!
        if hi <= 0.12:
            rad_gain[b_idx] = 1.0
            continue
        pe = float(P_fft[sel].mean().item())
        ee = float(E_fft[sel].mean().item())
        if ee > 1e-10 and pe > 1e-10:
            ratio = math.sqrt(pe / ee)
            # Clamp conservatively so MTF shaping never introduces noise or over-softens
            ratio = max(0.68, min(1.45, ratio))
            # Smoothly ramp in above radial freq 0.12
            freq_ramp = min(1.0, max(0.0, (lo - 0.10) / 0.18))
            rad_gain[b_idx] = 1.0 + (ratio - 1.0) * float(strength) * freq_ramp

    # Map radial gain smoothly onto 2D frequency plane
    bin_f = (rr.clamp(0.0, 0.999) * (n_bins - 1)).long()
    gain_2d = rad_gain[bin_f]

    # Apply isotropic MTF transfer per RGB channel
    out_ch = []
    for c in range(3):
        ch = edit_hwc[..., c].float()
        c_mean = ch.mean()
        F_c = torch.fft.fftshift(torch.fft.fft2(ch - c_mean))
        c_out = torch.fft.ifft2(torch.fft.ifftshift(F_c * gain_2d)).real + c_mean
        out_ch.append(c_out)
    matched = torch.stack(out_ch, dim=-1)
    m3 = m_w.unsqueeze(-1)
    return edit_hwc.float() * (1.0 - m3) + matched * m3


class VFXLookDevFinishC2C:
    """
    True VFX 3D Department / Nuke Creature Look-Dev & Photographic Integration Finisher (32-bit Float).

    Bridges the final gap between AI generation and feature-film hero creature comps:
    1. Optical MTF (Modulation Transfer Function) 2D-FFT Radial Lens Sharpness Match:
       - Matches the edited region's spatial frequency roll-off to the live-action plate's lens + OLPF.
    2. Subsurface Scattering (SSS) Shadow-Edge Warmth:
       - Injects physically motivated multi-scatter dermis warmth along shadow terminators & thin rims
         (nostrils, lip borders, nasolabial folds) so creature skin reads biological rather than waxy.
    3. Cavity Occlusion & Dual-Lobe Specular Curvature Breakup:
       - Deepens micro-crevices (pores, wrinkle valleys, hair-root cavities) while restoring subtle
         micro-specular grazing sheen on convex skin ridges.
    4. Densitometric Black-Point & Ambient Shadow-Tint Floor Match:
       - Lifts/tints creature shadow toe (p2-p10) to match the plate's real atmospheric shadow color.
    5. Interactive Edge Light-Wrap:
       - Wraps soft ambient plate bounce light across the edit mask transition seam.
    """

    CATEGORY = "C2C/VFX"
    DESCRIPTION = (
        "Final touches for a composited element: matches the plate's sharpness and shadows, and adds "
        "skin light scatter, fine surface detail and light wrap."
    )
    FUNCTION = "finish"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("finished_image", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "composited_image": ("IMAGE", {"tooltip": "Composited image [B, H, W, 3] (or edited crop) to apply Look-Dev finishing to."}),
                "original_plate": ("IMAGE", {"tooltip": "Original untouched live-action plate [B, H, W, 3] for MTF, shadow-floor, and light-wrap calibration."}),
                "edit_mask": ("MASK", {"tooltip": "Soft composite alpha / edit mask (finishing stays strictly inside this mask; outside stays bit-exact)."}),
                "mtf_match_strength": ("FLOAT", {
                    "default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Optical MTF radial 2D-FFT lens sharpness match to original_plate (0 = off, 0.45-0.70 = camera-matched pores/groom).",
                }),
                "cavity_ao_strength": ("FLOAT", {
                    "default": 0.22, "min": 0.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Micro-cavity ambient occlusion darkening inside pores, wrinkles, lip creases & hair roots.",
                }),
                "specular_breakup": ("FLOAT", {
                    "default": 0.14, "min": 0.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Dual-lobe micro-curvature highlight lift on skin ridges & epidermal grain.",
                }),
                "sss_strength": ("FLOAT", {
                    "default": 0.16, "min": 0.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Subsurface Scattering (SSS) multi-scatter warm blood/dermis glow along shadow terminators & nostril/lip edges.",
                }),
                "sss_radius_px": ("FLOAT", {
                    "default": 12.0, "min": 2.0, "max": 64.0, "step": 1.0,
                    "tooltip": "Mean Free Path (MFP) scatter radius in pixels.",
                }),
                "shadow_floor_match": ("FLOAT", {
                    "default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Densitometric black-point & ambient shadow-tint floor match to plate's shadow atmosphere.",
                }),
                "light_wrap_strength": ("FLOAT", {
                    "default": 0.12, "min": 0.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Interactive edge light-wrap bleeding ambient plate illumination across the transition seam.",
                }),
                "light_wrap_radius_px": ("FLOAT", {
                    "default": 18.0, "min": 2.0, "max": 96.0, "step": 2.0,
                    "tooltip": "Edge light-wrap blur radius in pixels.",
                }),
            },
            "optional": {
                "sss_tint_r": ("FLOAT", {"default": 1.00, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Red of the light that scatters through skin."}),
                "sss_tint_g": ("FLOAT", {"default": 0.34, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Green of the light that scatters through skin."}),
                "sss_tint_b": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Blue of the light that scatters through skin."}),
            },
        }

    def finish(
        self,
        composited_image: torch.Tensor,
        original_plate: torch.Tensor,
        edit_mask: torch.Tensor,
        mtf_match_strength: float = 0.55,
        cavity_ao_strength: float = 0.22,
        specular_breakup: float = 0.14,
        sss_strength: float = 0.16,
        sss_radius_px: float = 12.0,
        shadow_floor_match: float = 0.65,
        light_wrap_strength: float = 0.12,
        light_wrap_radius_px: float = 18.0,
        sss_tint_r: float = 1.00,
        sss_tint_g: float = 0.34,
        sss_tint_b: float = 0.18,
    ):
        b, h, w = int(composited_image.shape[0]), int(composited_image.shape[1]), int(composited_image.shape[2])
        out = composited_image[..., :3].detach().clone().float()
        luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=out.device, dtype=torch.float32)
        sss_tint = torch.tensor([float(sss_tint_r), float(sss_tint_g), float(sss_tint_b)], device=out.device, dtype=torch.float32)
        stats = []

        for i in range(b):
            _ic_check()  # L9.525: Stop button
            comp = out[i]  # [H, W, 3]
            plate = original_plate[min(i, original_plate.shape[0] - 1), ..., :3].float().to(out.device)
            if tuple(plate.shape[:2]) != (h, w):
                plate = _lanczos_resize_nchw(plate.movedim(-1, 0).unsqueeze(0), w, h)[0].movedim(0, -1)

            m = edit_mask[min(i, edit_mask.shape[0] - 1)] if edit_mask.ndim == 3 else edit_mask
            m = m.float().to(out.device)
            if tuple(m.shape[:2]) != (h, w):
                m = F.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            m = m.clamp(0.0, 1.0)

            nz = torch.nonzero(m > 0.02, as_tuple=False)
            if nz.numel() < 32:
                stats.append({"frame": i, "skipped": "empty_mask"})
                continue

            # Restrict expensive FFT/blur work to padded bounding box around edit_mask (10x faster on 4K plates!)
            pad = max(64, int(round(max(float(sss_radius_px), float(light_wrap_radius_px)) * 3.5)))
            y0 = max(0, int(nz[:, 0].min().item()) - pad)
            y1 = min(h, int(nz[:, 0].max().item()) + pad + 1)
            x0 = max(0, int(nz[:, 1].min().item()) - pad)
            x1 = min(w, int(nz[:, 1].max().item()) + pad + 1)

            c_roi = comp[y0:y1, x0:x1]
            p_roi = plate[y0:y1, x0:x1]
            m_roi = m[y0:y1, x0:x1]
            dil_in = _dilate_mask_bhw((m_roi > 0.15).float().unsqueeze(0), 6)[0]
            dil_out = _dilate_mask_bhw((m_roi > 0.15).float().unsqueeze(0), max(28, pad // 2))[0]
            ring = ((dil_out - dil_in) > 0.5).float()
            if float(ring.sum()) < 64:
                ring = (1.0 - m_roi).clamp(0.0, 1.0)

            work = c_roi.clone()

            # 1. Optical MTF radial 2D-FFT lens sharpness match
            if float(mtf_match_strength) > 1e-4:
                work = _mtf_match_edit_to_plate(p_roi, work, ring, m_roi, strength=float(mtf_match_strength))

            # 2 + 3. Micro-Cavity Occlusion + Dual-Lobe Specular Curvature Breakup + Subsurface Scattering (SSS)
            # Accelerated in 32-bit float parallel Rust when obsidian_image_rs is installed!
            if _HAS_RUST_VFX and (float(cavity_ao_strength) > 1e-4 or float(specular_breakup) > 1e-4 or float(sss_strength) > 1e-4):
                w_np = np.ascontiguousarray(work.detach().cpu().numpy(), dtype=np.float32)
                ones_m = np.ones((w_np.shape[0], w_np.shape[1]), dtype=np.float32)
                w_rs = _rs_vfx.lookdev_surface_rs(
                    w_np, ones_m,
                    float(cavity_ao_strength), float(specular_breakup),
                    float(sss_strength), max(1.0, float(sss_radius_px)),
                    float(sss_tint_r), float(sss_tint_g), float(sss_tint_b),
                )
                work = torch.from_numpy(w_rs).to(device=out.device, dtype=torch.float32)
            else:
                if float(cavity_ao_strength) > 1e-4 or float(specular_breakup) > 1e-4:
                    w_nchw = work.movedim(-1, 0).unsqueeze(0)
                    w_fine = _gaussian_blur_rgb(w_nchw, 1.2)
                    w_mid = _gaussian_blur_rgb(w_nchw, 3.6)
                    dog = (w_fine - w_mid)[0].movedim(0, -1)  # fine micro-relief (pores, creases, ridges)
                    dog_luma = (dog * luma_w).sum(dim=-1, keepdim=True)
                    # Concave micro-cavities (negative DoG) -> subtle AO darkening in crevices
                    cavity = torch.clamp(-dog_luma * 4.0, 0.0, 1.0)
                    # Convex micro-ridges (positive DoG) -> dual-lobe specular breakup in lit zones
                    curv_hi = torch.clamp(dog_luma * 3.5, 0.0, 1.0)
                    lit_gate = ((work * luma_w).sum(dim=-1, keepdim=True) / 0.35).clamp(0.0, 1.0)
                    work = work * (1.0 - float(cavity_ao_strength) * 0.45 * cavity)
                    work = work + float(specular_breakup) * 0.18 * curv_hi * lit_gate

                if float(sss_strength) > 1e-4:
                    luma = (work * luma_w).sum(dim=-1)
                    luma_blur = _gaussian_blur_2d(luma.unsqueeze(0), max(1.0, float(sss_radius_px)))[0]
                    # Shadow terminator band: where blurred light bleeds across into darker adjacent tissue
                    scatter = torch.clamp(luma_blur - luma, 0.0, 0.45) * (luma.clamp(0.02, 0.55) / 0.55)
                    work = work + scatter.unsqueeze(-1) * sss_tint[None, None, :] * (float(sss_strength) * 0.65)

            # 4. Densitometric Black-Point & Ambient Shadow-Tint Floor Match
            if float(shadow_floor_match) > 1e-4:
                r_sel = ring > 0.5
                m_sel = m_roi > 0.5
                if int(r_sel.sum()) >= 64 and int(m_sel.sum()) >= 64:
                    for ch in range(3):
                        p_toe = float(torch.quantile(p_roi[..., ch][r_sel], 0.04).item())
                        e_toe = float(torch.quantile(work[..., ch][m_sel], 0.04).item())
                        # Apply smooth toe lift/clamp only in dark shadows (weight = (1 - luma)^2)
                        delta_toe = (p_toe - e_toe) * float(shadow_floor_match)
                        sh_w = (1.0 - work[..., ch].clamp(0.0, 1.0)).pow(2.5)
                        work[..., ch] = work[..., ch] + delta_toe * sh_w

            # 5. Interactive Edge Light-Wrap from untouched plate
            if float(light_wrap_strength) > 1e-4:
                p_out_nchw = (p_roi * (1.0 - m_roi).unsqueeze(-1)).movedim(-1, 0).unsqueeze(0)
                wrap_rgb = _gaussian_blur_rgb(p_out_nchw, max(1.0, float(light_wrap_radius_px)))[0].movedim(0, -1)
                edge_band = (m_roi * (1.0 - m_roi) * 4.0).clamp(0.0, 1.0).unsqueeze(-1)
                work = work * (1.0 - edge_band * float(light_wrap_strength) * 0.35) + wrap_rgb * (edge_band * float(light_wrap_strength) * 0.45)

            # Keep outside edit_mask 100% bit-exact (0.00000000 diff) to input composited_image
            lo_v = min(0.0, float(p_roi.min().item()))
            hi_v = max(1.0, float(p_roi.max().item()))
            work = work.clamp(lo_v, hi_v)
            m3 = m_roi.unsqueeze(-1)
            out[i, y0:y1, x0:x1] = torch.where(m3 > 1e-6, c_roi * (1.0 - m3) + work * m3, c_roi)
            stats.append({"frame": i, "roi": [x0, y0, x1, y1], "mtf": mtf_match_strength, "sss": sss_strength, "cavity_ao": cavity_ao_strength})

        report = json.dumps({
            "node": "VFXLookDevFinishC2C",
            "backend": "rust_rayon_f32" if _HAS_RUST_VFX else "pytorch_f32",
            "frames": stats,
        }, indent=2)
        return (out, report)


def _install_park_after_execute(cls):
    """L9.648: run execute, then park the Facepoints detector off the GPU. functools.wraps keeps the
    real signature visible to inspect.signature (vault _declared_only, _autobatch), so undeclared keys
    are still filtered out."""
    import functools
    impl = cls._execute_impl

    @functools.wraps(impl)
    def execute(self, *args, **kwargs):
        try:
            return impl(self, *args, **kwargs)
        finally:
            _park_fp_detector()

    execute.__name__ = "execute"
    execute.__qualname__ = cls.__qualname__ + ".execute"
    cls.execute = execute
    return cls


_install_park_after_execute(VFXAnatomyAlignGuideC2C)
_c2c_prune()(VFXAnatomyAlignGuideC2C)  # L9.649: after execute exists


NODE_CLASS_MAPPINGS = {
    "VFXElementReplacePrepC2C": VFXElementReplacePrepC2C,
    "VFXAnatomyAlignGuideC2C": VFXAnatomyAlignGuideC2C,
    "VFXElementCompositeProC2C": VFXElementCompositeProC2C,
    "VFXLookDevFinishC2C": VFXLookDevFinishC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VFXElementReplacePrepC2C": "VFX Element/Face Replace Prep Pro (C2C)",
    "VFXAnatomyAlignGuideC2C": "VFX Face/Creature Anatomy Guide Pro (C2C)",
    "VFXElementCompositeProC2C": "VFX Element/Face Seamless Composite Pro (C2C)",
    "VFXLookDevFinishC2C": "VFX 3D/Look-Dev Creature Finish (C2C)",
}
