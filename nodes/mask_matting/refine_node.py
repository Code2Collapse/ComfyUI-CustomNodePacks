"""MaskRefineMEC — SINGLE training-free mask refinement node.

Consolidates all post-segmentation mask cleanup techniques into ONE node.
Zero model weights, zero fine-tuning. Every step is independently toggleable
so the same node can be used as a cheap edge-smoother, a CascadePSP-style
boundary snapper, or a full hair/fur recovery pipeline.

Pipeline (executed in this order, each step gated by its `enable_*` flag):

    1.  hole_fill          – scipy.ndimage.binary_fill_holes on a binarized
                              copy. Plugs gaps that the segmenter punched
                              through interior textures (eyes, mouths, ...).
    2.  morphology         – open / close / erode / dilate with circular SE.
                              Removes salt+pepper noise or fills slivers.
    3.  thin_recover       – skeletonize → keep branches ≥ N px → dilate.
                              Re-injects hair / wire / grass that ViT
                              segmenters routinely cut off.
    4.  joint_bilateral    – cv2.ximgproc.jointBilateralFilter (RGB guide).
                              Cheap edge-preserving denoise.
    5.  guided_filter      – He et al., PAMI 2013. Snaps alpha to color
                              gradients. The backbone of "free" matting.
    6.  dense_crf          – Krähenbühl & Koltun, NeurIPS 2011. Gold-standard
                              boundary refinement when pydensecrf is present.
    7.  edge_snap          – Multiply mask boundary band by RGB gradient
                              magnitude (with `strength` blend). Cheap
                              alternative to CRF.
    8.  cascade_passes     – Repeat steps 4-7 with a shrinking uncertainty
                              band (CascadePSP-style without the network).
    9.  feather            – Gaussian blur on the soft alpha.
   10.  gamma              – Pow curve on soft alpha.
   11.  threshold          – If > 0, hard-binarize at this value (else soft).

References (all training-free):
- Krähenbühl & Koltun, "Efficient Inference in Fully Connected CRFs", NeurIPS 2011.
- He, Sun, Tang, "Guided Image Filtering", PAMI 2013.
- Cheng et al., "CascadePSP: Toward Class-Agnostic and Very High-Resolution
  Segmentation via Global and Local Refinement", CVPR 2020 (cascade pattern only).
- Tomasi & Manduchi, "Bilateral Filtering for Gray and Color Images", ICCV 1998.
- Zhang et al., "Rolling Guidance Filter", ECCV 2014 (cascade idea).
"""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import c2c_rust_core as _c2c_rs
    _HAS_C2C_RUST = True
except Exception:
    _c2c_rs = None
    _HAS_C2C_RUST = False
try:                                                      # L9.547 perf: exact separable / GPU max pool
    from .utils import max_pool2d_exact
except Exception:                                         # standalone import (tests): same values
    def max_pool2d_exact(x, kernel_size, padding=0):
        return F.max_pool2d(x, kernel_size, 1, padding)

from .._is_changed_util import hash_args_and_kwargs

try:  # L9.547: Stop-button check (no-op without ComfyUI)
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None
from . import _anchor_scale                          # L9.429 wave 3: foot-anchored scale + occluder subtract

#: L9.429 wave 3 inputs (appended last, see APPENDED_AFTER_A28)
_ANCHOR_KEYS = ("anchor_scale", "anchor_point", "anchor_x", "anchor_y", "anchor_mode", "anchor_grow_px",
                "occluder_mask")

log = logging.getLogger("MEC.MaskRefineMEC")

# ── Optional deps (degrade gracefully) ───────────────────────────────
try:
    import cv2  # type: ignore
    _CV2 = True
    try:
        _ = cv2.ximgproc.jointBilateralFilter  # type: ignore[attr-defined]
        _HAS_XIMG = True
    except Exception:
        _HAS_XIMG = False
except Exception:
    cv2 = None  # type: ignore
    _CV2 = False
    _HAS_XIMG = False

try:
    from scipy import ndimage as _ndi  # type: ignore
    _HAS_SCIPY = True
except Exception:
    _ndi = None  # type: ignore
    _HAS_SCIPY = False

try:
    from skimage.morphology import skeletonize as _skeletonize  # type: ignore
    _HAS_SKIMAGE = True
except Exception:
    _skeletonize = None  # type: ignore
    _HAS_SKIMAGE = False

try:
    import pydensecrf.densecrf as _dcrf  # type: ignore
    from pydensecrf.utils import unary_from_softmax as _unary_from_softmax  # type: ignore
    _HAS_CRF = True
except Exception:
    _dcrf = None  # type: ignore
    _unary_from_softmax = None  # type: ignore
    _HAS_CRF = False


# ── Tensor helpers ────────────────────────────────────────────────────
def _to_mask_bhw(m: torch.Tensor) -> torch.Tensor:
    if m is None:
        raise ValueError("mask is None")
    if m.ndim == 4:
        m = m.mean(dim=1) if (m.shape[1] in (1, 3) and m.shape[-1] not in (1, 3)) else m.mean(dim=-1)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    return m.float().clamp(0.0, 1.0)


def _to_image_bhwc(img: torch.Tensor) -> torch.Tensor:
    if img.ndim == 3:
        img = img.unsqueeze(0)
    if img.shape[1] == 3 and img.shape[-1] != 3:
        img = img.permute(0, 2, 3, 1).contiguous()
    return img.float().clamp(0.0, 1.0)


def _match_batch(img: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if img.shape[0] == m.shape[0]:
        return img, m
    if img.shape[0] == 1 and m.shape[0] > 1:
        img = img.expand(m.shape[0], -1, -1, -1)
    elif m.shape[0] == 1 and img.shape[0] > 1:
        m = m.expand(img.shape[0], -1, -1)
    return img, m


# ── Core training-free primitives ────────────────────────────────────
def _morph_disk(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)


def _hole_fill(m: np.ndarray, bin_thresh: float) -> np.ndarray:
    if _HAS_C2C_RUST:
        arr = np.ascontiguousarray(m[None, ...], dtype=np.float32)
        return _c2c_rs.hole_fill_despeckle_batch_rs(arr, float(bin_thresh), True, 0)[0]
    if not _HAS_SCIPY:
        return m
    binary = (m > bin_thresh).astype(np.uint8)
    filled = _ndi.binary_fill_holes(binary).astype(np.float32)
    # Re-inject soft values where the original was already high; only fill
    # places that were < bin_thresh AND ended up filled.
    out = np.maximum(m, filled * (m <= bin_thresh).astype(np.float32))
    return out.clip(0.0, 1.0)


def _morphology(m: np.ndarray, op: str, radius: int) -> np.ndarray:
    if op == "none" or radius <= 0 or not _CV2:
        return m
    se = _morph_disk(radius)
    src = (m * 255.0).clip(0, 255).astype(np.uint8)
    if op == "close":
        dst = cv2.morphologyEx(src, cv2.MORPH_CLOSE, se)
    elif op == "open":
        dst = cv2.morphologyEx(src, cv2.MORPH_OPEN, se)
    elif op == "dilate":
        dst = cv2.dilate(src, se)
    elif op == "erode":
        dst = cv2.erode(src, se)
    else:
        return m
    return dst.astype(np.float32) / 255.0


def _thin_structure_recover(m: np.ndarray, thresh: float,
                            min_len: int, dilate: int) -> np.ndarray:
    if not (_HAS_SKIMAGE and _HAS_SCIPY):
        return m
    binary = (m > thresh).astype(np.uint8)
    if binary.sum() < 5:
        return m
    skel = _skeletonize(binary.astype(bool)).astype(np.uint8)
    interior = _ndi.binary_erosion(binary, iterations=max(1, dilate)).astype(np.uint8)
    thin = skel * (1 - interior)
    labels, n = _ndi.label(thin)
    keep = np.zeros_like(thin)
    for lbl in range(1, n + 1):
        comp = labels == lbl
        if comp.sum() >= int(min_len):
            keep[comp] = 1
    recovered = _ndi.binary_dilation(keep, iterations=int(dilate)).astype(np.float32)
    return np.maximum(m, recovered).clip(0.0, 1.0)


def _thin_parts(m_bhw: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """The parts of a mask an opening of ``radius`` removes - structures thinner than about 2 * radius px (threads,
    bead strings, strands) - as 0/1 (L9.398 M, protect_thin). Max-pool erosion + dilation, no extra dependency."""
    import torch.nn.functional as _F
    b = (m_bhw > 0.5).float().unsqueeze(1)
    k = 2 * int(radius) + 1
    eroded = -max_pool2d_exact(-b, k, radius)
    opened = max_pool2d_exact(eroded, k, radius)
    return (b - opened).clamp(0.0, 1.0).squeeze(1)


def _joint_bilateral(m: np.ndarray, rgb: np.ndarray,
                     d: int, sigma_color: float, sigma_space: float) -> np.ndarray:
    if not _CV2:
        return m
    guide = (rgb * 255.0).clip(0, 255).astype(np.uint8)
    src = (m * 255.0).clip(0, 255).astype(np.uint8)
    if _HAS_XIMG:
        dst = cv2.ximgproc.jointBilateralFilter(
            guide, src, int(d), float(sigma_color), float(sigma_space)
        )
    else:
        # Fallback: plain bilateral on mask alone.
        dst = cv2.bilateralFilter(src, int(d), float(sigma_color), float(sigma_space))
    return dst.astype(np.float32) / 255.0


def _guided_filter_torch(I: torch.Tensor, p: torch.Tensor,
                         r: int, eps: float) -> torch.Tensor:
    """He et al. guided filter. I: (B,3,H,W) or (B,1,H,W). p: (B,1,H,W)."""
    if _HAS_C2C_RUST and I.device.type == "cpu" and I.shape[1] == 3 and int(r) >= 1:
        img_bhwc = np.ascontiguousarray(I.detach().float().permute(0, 2, 3, 1).numpy(), dtype=np.float32)
        m_bhw = np.ascontiguousarray(p[:, 0].detach().float().numpy(), dtype=np.float32)
        out_rs = _c2c_rs.guided_filter_batch_rs(img_bhwc, m_bhw, int(r), float(eps))
        return torch.from_numpy(out_rs).unsqueeze(1).to(dtype=p.dtype)
    if I.shape[1] == 3:
        I = 0.2126 * I[:, 0:1] + 0.7152 * I[:, 1:2] + 0.0722 * I[:, 2:3]
    k = 2 * r + 1
    box = torch.ones((1, 1, k, k), device=I.device, dtype=I.dtype) / float(k * k)
    pad = (r, r, r, r)

    def _b(x):
        return F.conv2d(F.pad(x, pad, mode="reflect"), box)

    mI = _b(I)
    mp = _b(p)
    cI = _b(I * I)
    cIp = _b(I * p)
    vI = cI - mI * mI
    covIp = cIp - mI * mp
    a = covIp / (vI + eps)
    b = mp - a * mI
    return _b(a) * I + _b(b)


def _dense_crf(rgb: np.ndarray, soft: np.ndarray,
               iters: int, gauss_sxy: float,
               bilat_sxy: float, bilat_srgb: float) -> np.ndarray:
    if not _HAS_CRF:
        return soft
    H, W = soft.shape
    p = np.clip(soft, 1e-5, 1.0 - 1e-5)
    probs = np.stack([1.0 - p, p], axis=0).astype(np.float32)
    d = _dcrf.DenseCRF2D(W, H, 2)
    d.setUnaryEnergy(_unary_from_softmax(probs))
    d.addPairwiseGaussian(sxy=(gauss_sxy, gauss_sxy), compat=3)
    rgb_u8 = (rgb * 255.0).clip(0, 255).astype(np.uint8)
    d.addPairwiseBilateral(
        sxy=(bilat_sxy, bilat_sxy),
        srgb=(bilat_srgb, bilat_srgb, bilat_srgb),
        rgbim=np.ascontiguousarray(rgb_u8),
        compat=10,
    )
    Q = d.inference(int(iters))
    return np.array(Q).reshape(2, H, W)[1].astype(np.float32)


def _edge_snap(m: np.ndarray, rgb: np.ndarray, strength: float,
               band_radius: int = 6) -> np.ndarray:
    """Multiply mask boundary band by image gradient magnitude."""
    if strength <= 0.0:
        return m
    gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    gx = np.gradient(gray, axis=1)
    gy = np.gradient(gray, axis=0)
    g = np.sqrt(gx * gx + gy * gy)
    g = g / max(g.max(), 1e-6)
    # Boundary band of the mask.
    mgx = np.gradient(m, axis=1)
    mgy = np.gradient(m, axis=0)
    mg = np.sqrt(mgx * mgx + mgy * mgy)
    if _HAS_SCIPY:
        band = _ndi.binary_dilation(mg > 0.05, iterations=int(band_radius)).astype(np.float32)
    else:
        band = (mg > 0.05).astype(np.float32)
    # Audit 2026-11-27 + agy review: the original blend m * ((1-strength) + strength*g) only ever DARKENED the band
    # (a ~0.45x dark halo inside every mask at the auto_edge_lock defaults); the first fix pulled soft alpha toward
    # 0/1 wherever the image had gradient, which hardened hair and motion blur. Now the band is replaced by an
    # edge-aware guided filter of the mask with the image as guide (He et al.): the transition follows image edges,
    # soft values stay soft, and solid interior / exterior outside the band never moves.
    I = torch.from_numpy(np.ascontiguousarray(gray, dtype=np.float32))[None, None]
    p = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None, None]
    gf = _guided_filter_torch(I, p, max(2, int(band_radius)), 1e-3)[0, 0].numpy().clip(0.0, 1.0)
    soft = ((m > 0.0) & (m < 1.0)).astype(np.float32)          # solid 0 / 1 never moves (no halo)
    w = float(np.clip(strength, 0.0, 1.0)) * band * soft
    new = m * (1.0 - w) + gf * w
    return new.clip(0.0, 1.0)


# ── NEW power-user primitives ────────────────────────────────────────
def _domain_transform(m: np.ndarray, rgb: np.ndarray,
                       sigma_s: float, sigma_r: float) -> np.ndarray:
    """Gastal & Oliveira (2011) Domain Transform — RGB-edge-preserving
    filter. Sharper than guided filter on hair-like fine detail, much
    faster than DenseCRF. Uses cv2.ximgproc.dtFilter when available."""
    if not (_CV2 and _HAS_XIMG):
        return m
    try:
        dt = cv2.ximgproc.dtFilter  # type: ignore[attr-defined]
    except Exception:
        _domain_transform.last_error = "cv2.ximgproc.dtFilter unavailable"
        return m
    guide = (rgb * 255.0).clip(0, 255).astype(np.uint8)
    src = m.astype(np.float32)
    try:
        return np.clip(dt(guide, src, float(sigma_s), float(sigma_r),
                          mode=cv2.ximgproc.DTF_RF), 0.0, 1.0)
    except Exception as exc:  # L7.55: the caller records this as skipped, not ran
        _domain_transform.last_error = f"{type(exc).__name__}: {exc}"[:120]
        return m


_domain_transform.last_error = None


def _color_decontaminate(m: np.ndarray, rgb: np.ndarray,
                          band_radius: int = 3,
                          strength: float = 0.5, local: bool = False) -> np.ndarray:
    """Push the alpha in the thin boundary band toward 0 or 1 based on
    LAB-distance to the local fg/bg means. Boundary colour cleanup
    without modifying RGB (since this node returns mask not RGBA)."""
    if not (_CV2 and _HAS_SCIPY):
        return m
    binary = (m > 0.5).astype(np.uint8)
    if binary.sum() < 5 or (1 - binary).sum() < 5:
        return m
    # build band
    eroded = _ndi.binary_erosion(binary, iterations=band_radius).astype(np.uint8)
    dilated = _ndi.binary_dilation(binary, iterations=band_radius).astype(np.uint8)
    band = (dilated & (1 - eroded)).astype(bool)
    if not band.any():
        return m
    lab = cv2.cvtColor((rgb * 255).clip(0, 255).astype(np.uint8),
                        cv2.COLOR_RGB2LAB).astype(np.float32)
    fg_pixels = lab[eroded.astype(bool)]
    bg_pixels = lab[(1 - dilated).astype(bool)]
    if fg_pixels.size < 9 or bg_pixels.size < 9:
        return m
    fg_mu = fg_pixels.mean(axis=0)
    bg_mu = bg_pixels.mean(axis=0)
    band_pix = lab[band]
    if local:
        # L9.383: compare each band pixel with the fg / bg colours NEAR it, not the image-wide means - a red shirt
        # over blue jeans has a purple global mean that matches neither edge. Window ~8 bands; where a side has too
        # few pixels nearby, the global mean is used.
        k = max(9, 8 * int(band_radius) + 1)
        fgm, bgm = eroded.astype(np.float32), (1 - dilated).astype(np.float32)
        n_fg = cv2.boxFilter(fgm, -1, (k, k), normalize=False)
        n_bg = cv2.boxFilter(bgm, -1, (k, k), normalize=False)
        s_fg = cv2.boxFilter(lab * fgm[..., None], -1, (k, k), normalize=False)
        s_bg = cv2.boxFilter(lab * bgm[..., None], -1, (k, k), normalize=False)
        nf, nb = n_fg[band][:, None], n_bg[band][:, None]
        loc_fg = np.where(nf >= 4, s_fg[band] / np.maximum(nf, 1e-6), fg_mu[None])
        loc_bg = np.where(nb >= 4, s_bg[band] / np.maximum(nb, 1e-6), bg_mu[None])
        d_fg = np.linalg.norm(band_pix - loc_fg, axis=1)
        d_bg = np.linalg.norm(band_pix - loc_bg, axis=1)
    else:
        d_fg = np.linalg.norm(band_pix - fg_mu[None], axis=1)
        d_bg = np.linalg.norm(band_pix - bg_mu[None], axis=1)
    target = (d_bg / (d_fg + d_bg + 1e-6)).astype(np.float32)
    out = m.copy()
    out[band] = (1.0 - strength) * m[band] + strength * target
    return out.clip(0.0, 1.0)


def _unsharp_alpha(m: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    """Alpha sharpening via unsharp mask: α + amount·(α − gauss(α))."""
    if not _CV2 or sigma <= 0 or amount <= 0:
        return m
    blur = cv2.GaussianBlur(m.astype(np.float32), (0, 0), float(sigma))
    sharp = m + float(amount) * (m - blur)
    return np.clip(sharp, 0.0, 1.0)


def _anti_alias(m: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Subpixel boundary smoothing: bilinear up 2× → soft thresh → down."""
    if not _CV2 or strength <= 0:
        return m
    h, w = m.shape
    big = cv2.resize(m, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
    # soft threshold-like contrast bend that smooths the rampy region
    big = np.clip((big - 0.5) * (1.0 + strength) + 0.5, 0.0, 1.0)
    small = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32)


def _chroma_lock(m: np.ndarray, rgb: np.ndarray,
                  strength: float = 0.5, band_radius: int = 5) -> np.ndarray:
    """When the LAB-luma gradient is flat (similar fg/bg lightness) but
    LAB-chroma changes, weight the boundary by chroma gradient instead.
    Helps when fg/bg luminance is identical (e.g. red lipstick on similar
    red background)."""
    if not _CV2:
        return m
    lab = cv2.cvtColor((rgb * 255).clip(0, 255).astype(np.uint8),
                        cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    gL = np.hypot(*np.gradient(L))
    gC = np.hypot(*np.gradient(A)) + np.hypot(*np.gradient(B))
    gL_n = gL / max(gL.max(), 1e-6)
    gC_n = gC / max(gC.max(), 1e-6)
    # weight = strong where chroma > luma gradient
    chroma_dom = np.clip(gC_n - gL_n, 0.0, 1.0)
    mgx = np.gradient(m, axis=1)
    mgy = np.gradient(m, axis=0)
    mg = np.hypot(mgx, mgy)
    if _HAS_SCIPY:
        band = _ndi.binary_dilation(mg > 0.05,
                                     iterations=int(band_radius)).astype(np.float32)
    else:
        band = (mg > 0.05).astype(np.float32)
    # Audit M-08: the old blend (1-strength)+strength*chroma_dom halved alpha on every edge without a colour change,
    # including ordinary light/dark edges and the solid interior next to them. Now only SOFT alpha (0<m<1) inside the
    # band is touched, and only where neither the luma nor the chroma gradient (spread over the band) shows an image
    # edge: a fringe no real edge supports is pulled down, a real edge - luma or chroma - is left as it is.
    support = np.maximum(gL_n, gC_n).astype(np.float32)
    if _HAS_SCIPY:
        support = _ndi.grey_dilation(support, size=(2 * int(band_radius) + 1,) * 2)
    support = np.clip(support / max(float(support.max()), 1e-6) * 4.0, 0.0, 1.0)
    soft = ((m > 0.0) & (m < 1.0)).astype(np.float32)
    w = float(strength) * (1.0 - support) * band * soft
    out = m * (1.0 - w)
    return out.clip(0.0, 1.0)


def _speck_removal(m: np.ndarray, min_area: int = 32,
                    fill_holes_below: int = 32) -> np.ndarray:
    """Drop foreground specks below min_area px and fill background holes
    below fill_holes_below px (small isolated negatives inside the
    subject)."""
    if not _HAS_SCIPY:
        return m
    binary = (m > 0.5).astype(np.uint8)
    if binary.sum() < 1:
        return m
    labels, n = _ndi.label(binary)
    keep = np.zeros_like(binary, dtype=bool)
    for lbl in range(1, n + 1):
        comp = labels == lbl
        if comp.sum() >= int(min_area):
            keep |= comp
    # Audit M-07: the old code OR'd the holes into `keep` and returned m * keep - m is 0 inside a hole, so nothing was
    # ever filled; and m * keep also cut every soft edge pixel below 0.5 off the components it kept. Now: only the
    # dropped specks (with a 2 px fringe that does not reach a kept component) are removed, small enclosed holes are
    # set to 1, and every other pixel keeps its value.
    drop = binary.astype(bool) & ~keep
    if drop.any():
        drop = _ndi.binary_dilation(drop, iterations=2) & ~_ndi.binary_dilation(keep, iterations=2) | drop
    holes = np.zeros_like(keep)
    inv = ~keep
    h_labels, h_n = _ndi.label(inv)
    for lbl in range(1, h_n + 1):
        comp = h_labels == lbl
        # exclude background that touches the image border
        if (comp[0, :].any() or comp[-1, :].any()
                or comp[:, 0].any() or comp[:, -1].any()):
            continue
        if comp.sum() < int(fill_holes_below):
            holes |= comp
    out = np.where(holes, 1.0, np.where(drop, 0.0, m)).astype(np.float32)
    return out.clip(0.0, 1.0)


def _flow_warpers(images: torch.Tensor):
    """L9.377: per adjacent pair, a function that pulls a (H,W) map from frame s onto frame t, plus the per-pixel
    photometric error of that pull (occlusions / bad flow show up as large error). DIS flow on CPU (cv2) - no
    weights. Flow is computed AT t (t -> s), which is the direction a backward warp needs."""
    import cv2
    T, H, W = images.shape[:3]
    gray = (images[..., :3].float().mean(-1).clamp(0, 1) * 255).byte().cpu().numpy()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    cache = {}

    def get(t, s):
        if (t, s) not in cache:
            f = dis.calc(gray[t], gray[s], None)
            mx, my = gx + f[..., 0], gy + f[..., 1]
            pulled = cv2.remap(gray[s], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            err = np.abs(pulled.astype(np.float32) - gray[t].astype(np.float32)) / 255.0
            cache[(t, s)] = (mx, my, torch.from_numpy(err))
        return cache[(t, s)]

    def warp(m_s: torch.Tensor, t: int, s: int):
        mx, my, err = get(t, s)
        out = cv2.remap(m_s.detach().cpu().numpy().astype(np.float32), mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        return torch.from_numpy(out).to(m_s.device, m_s.dtype), err.to(m_s.device, m_s.dtype)
    return warp


def _temporal_smooth(stack: torch.Tensor, alpha_ema: float = 0.7,
                      bidirectional: bool = True, images: torch.Tensor = None) -> torch.Tensor:
    """Per-pixel EMA across the batch dimension. Use only for video.
    stack: (B,H,W). When bidirectional, runs forward then backward and
    averages — kills high-freq flicker without lagging the mask."""
    if stack.shape[0] < 2 or alpha_ema <= 0:
        return stack
    a = float(np.clip(alpha_ema, 0.0, 0.99))

    # Audit 2026-11-27 + agy review: the plain EMA had no motion compensation, so a moving limb left a ghost behind
    # it. A frame-to-frame change is FLICKER when the frames on both sides of t agree with each other (a pop that
    # comes back) and MOTION when they differ (the edge really moved on). Flicker is smoothed as before; at moving
    # pixels the blend weight is 0, so they are never trailed.
    T = stack.shape[0]
    if images is not None and tuple(images.shape[:3]) == tuple(stack.shape):
        return _temporal_smooth_flow(stack, a, bidirectional, _flow_warpers(images))
    prev = torch.cat([stack[:1], stack[:-1]], 0)
    nxt = torch.cat([stack[1:], stack[-1:]], 0)
    agree = (prev - nxt).abs()
    weight = a * ((0.3 - agree) / 0.2).clamp(0.0, 1.0)                    # neighbours differ > 0.3 -> motion, no blend

    def _gate(t0, t1):                                                    # judged at the frame being written
        return weight[t1]
    fwd = stack.clone()
    for t in range(1, stack.shape[0]):
        _ic_check()  # L9.547: Stop within one frame
        g = _gate(t - 1, t)
        fwd[t] = g * fwd[t - 1] + (1.0 - g) * stack[t]
    if not bidirectional:
        return fwd.clamp(0.0, 1.0)
    bwd = stack.clone()
    for t in range(stack.shape[0] - 2, -1, -1):
        _ic_check()  # L9.547: Stop within one frame
        g = _gate(t + 1, t)
        bwd[t] = g * bwd[t + 1] + (1.0 - g) * stack[t]
    return ((fwd + bwd) * 0.5).clamp(0.0, 1.0)


def _temporal_smooth_flow(stack, a, bidirectional, warp, occl_err: float = 0.08):
    """L9.377: the same flicker-vs-motion EMA, but each neighbour is first warped onto frame t along the optical
    flow, so a MOVING edge is smoothed too (the plain version must give up at moving pixels to avoid ghosts).
    Where the warp is unreliable (photometric error > occl_err: occlusion, new content) the blend is 0."""
    T = stack.shape[0]

    def weight_at(t):
        nb = []
        if t > 0:
            nb.append(warp(stack[t - 1], t, t - 1))
        if t < T - 1:
            nb.append(warp(stack[t + 1], t, t + 1))
        if len(nb) == 2:
            agree = (nb[0][0] - nb[1][0]).abs()
            err = torch.maximum(nb[0][1], nb[1][1])
        else:
            agree = (nb[0][0] - stack[t]).abs() * 0.0
            err = nb[0][1]
        w = a * ((0.3 - agree) / 0.2).clamp(0.0, 1.0)
        return w * (err <= occl_err).to(w.dtype)

    weights = [weight_at(t) for t in range(T)]
    fwd = stack.clone()
    for t in range(1, T):
        _ic_check()  # L9.547: Stop within one frame
        prev_w, _ = warp(fwd[t - 1], t, t - 1)
        fwd[t] = weights[t] * prev_w + (1.0 - weights[t]) * stack[t]
    if not bidirectional:
        return fwd.clamp(0.0, 1.0)
    bwd = stack.clone()
    for t in range(T - 2, -1, -1):
        _ic_check()  # L9.547: Stop within one frame
        nxt_w, _ = warp(bwd[t + 1], t, t + 1)
        bwd[t] = weights[t] * nxt_w + (1.0 - weights[t]) * stack[t]
    return ((fwd + bwd) * 0.5).clamp(0.0, 1.0)


def _feather(m: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return m
    # 1-D separable Gaussian
    radius = max(1, int(round(sigma * 3)))
    k = 2 * radius + 1
    x = torch.arange(k, dtype=m.dtype, device=m.device) - radius
    w = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    w = w / w.sum()
    wx = w.view(1, 1, 1, k)
    wy = w.view(1, 1, k, 1)
    p = m.unsqueeze(1)
    p = F.conv2d(F.pad(p, (radius, radius, 0, 0), mode="reflect"), wx)
    p = F.conv2d(F.pad(p, (0, 0, radius, radius), mode="reflect"), wy)
    return p.squeeze(1).clamp(0.0, 1.0)


# ── L9.172 (A25 spec 46.2): temporal matte QC ────────────────────────
REFINE_REGIONS = ("everywhere", "uncertain band only")


def _boundary(binary: np.ndarray) -> np.ndarray:
    """Boundary pixels of a bool HxW mask: the mask minus its 3x3 erosion (frame edge counts as inside)."""
    p = np.pad(binary, 1, mode="edge")
    er = binary.copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            er &= p[dy:dy + binary.shape[0], dx:dx + binary.shape[1]]
    return binary & ~er


def _dist_to(boundary: np.ndarray):
    """Distance of every pixel to the nearest True pixel of `boundary` (cv2, else scipy, else None)."""
    if _CV2:
        return cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 5)
    if _HAS_SCIPY:
        return _ndi.distance_transform_edt(~boundary)
    return None


def temporal_matte_qc(alpha: torch.Tensor) -> dict:
    """Per frame t >= 1: alpha_change (mean |a_t - a_t-1| where either is above 0.01), boundary_shift_px
    (symmetric mean chamfer distance between the a >= 0.5 boundaries; None when one is empty or no distance
    transform is available) and unstable_alpha (share of semi-transparent pixels, 0.05..0.95 in either frame, whose
    value changed by more than 0.1).

    L9.581 MatteQC: the same loop also measures, opacity-normalised and motion-compensated, iou_prev, hole_frac (new
    holes only), area_jump, motion, soft_unstable, soft_flicker / flip_frac (out and back against both neighbours),
    opacity and border / fade explanations per frame (see _mq_pair and the MATTEQC_* comment for the limits and the
    score formula) and adds a clip-level ``matte_qc`` score/grade plus ``matte_qc_summary``. "SeC IoU" stand-in:
    this node has no SeC / seed reference mask, so the frame-to-frame IoU of the a >= 0.5 masks (iou_prev) stands in
    for MaskOpsMEC's info.qc.seed_iou; no model is called. Frames failing the MatteQC limits are listed under NEW keys
    (failing_frames_all, failing_reasons_all, rerun_frames_mask_all, suggested_anchor_all); since calibration round 2
    the L9.380 failures are NOT merged into them (motion-uncompensated, they flag clean fast motion and the frame
    after every pop; MatteQC's out-and-back checks judge pops). Every pre-L9.581 key keeps its value."""
    a = alpha.detach().float().cpu().numpy()
    if a.ndim == 2:
        a = a[None]
    B = int(a.shape[0])
    if B < 2:
        return {"frames": B, "note": "temporal QC needs a clip (2+ frames)"}
    rows, mq_rows = [], []
    # L9.581: MatteQC works on the clip's region of interest (where any frame has alpha above MATTEQC_ROI_EPS, padded
    # by MATTEQC_ROI_PAD px and clipped to the frame); outside it every frame is empty, so the numbers do not change
    border_px = max(MATTEQC_JUMP_PX, MATTEQC_BORDER_FRAC * min(a.shape[1], a.shape[2]))
    live = (a > MATTEQC_ROI_EPS).any(0)
    if live.any():
        ry, rx = np.flatnonzero(live.any(1)), np.flatnonzero(live.any(0))
        aq = a[:, max(0, ry[0] - MATTEQC_ROI_PAD):ry[-1] + 1 + MATTEQC_ROI_PAD,
               max(0, rx[0] - MATTEQC_ROI_PAD):rx[-1] + 1 + MATTEQC_ROI_PAD]
    else:
        aq = a
    an_prev, o_prev = _mq_norm(aq[0])                    # each frame is normalised / measured once
    shape_prev = _mq_shape(an_prev >= 0.5, an_prev, o_prev)
    frame0 = {"opacity": round(shape_prev["opacity"], 5), "area": shape_prev["area"]}
    frame0["border_px"] = border_px
    pend = None                                          # (row, normalised frame, its warped previous frame)
    last_full = (0, an_prev, shape_prev) if shape_prev["area"] else None   # (t, frame, shape) last non-empty
    for t in range(1, B):
        _ic_check()  # L9.547: Stop within one frame
        p, c = a[t - 1], a[t]
        an_cur, o_cur = _mq_norm(aq[t])
        shape_cur = _mq_shape(an_cur >= 0.5, an_cur, o_cur)
        prior = mq_rows[-1]["motion_px"] if mq_rows else None
        mrow, al, wp = _mq_pair(an_prev, an_cur, shape_prev, shape_cur, prior, border_px)   # L9.581
        if not shape_prev["area"] and shape_cur["area"] and last_full is not None:
            # reappearing after a gap: also compare with the last frame that had the subject (used by
            # matte_qc_score when the gap is a dropout, so the reappearing frame is judged against that frame)
            ref = _mq_pair(last_full[1], an_cur, last_full[2], shape_cur, None, border_px)[0]
            mrow["ref"] = {"frame": last_full[0], **{k: ref[k] for k in ("iou_prev", "iou_static", "hole_frac",
                                                                          "area_jump", "soft_unstable")}}
        mrow = {"frame": t, **mrow, "area": shape_cur["area"], "opacity": round(shape_cur["opacity"], 5),
                "soft_flicker": None, "flip_frac": None, "nb_iou": None}
        mq_rows.append(mrow)
        if pend is not None and al is not None:                                 # out and back for frame t - 1
            wn = _mq_warp(an_cur, al, inverse=True)
            ob = _mq_out_and_back(pend[1], pend[2], wn) if wn is not None else None
            if ob is not None:
                pend[0]["soft_flicker"], pend[0]["flip_frac"], pend[0]["nb_iou"] = ob
        pend = (mrow, an_cur, wp) if wp is not None else None
        if shape_cur["area"]:
            last_full = (t, an_cur, shape_cur)
        an_prev, shape_prev = an_cur, shape_cur
        diff = np.abs(c - p)
        live = np.maximum(c, p) > 0.01
        change = float(diff[live].mean()) if live.any() else 0.0
        bp, bc = _boundary(p >= 0.5), _boundary(c >= 0.5)
        shift = None
        if bp.any() and bc.any():
            dp, dc = _dist_to(bp), _dist_to(bc)
            if dp is not None and dc is not None:
                shift = round(float((dp[bc].mean() + dc[bp].mean()) * 0.5), 5)
        semi = ((p > 0.05) & (p < 0.95)) | ((c > 0.05) & (c < 0.95))
        unstable = float((diff[semi] > 0.1).mean()) if semi.any() else 0.0
        rows.append({"frame": t, "alpha_change": round(change, 5), "boundary_shift_px": shift,
                     "unstable_alpha": round(unstable, 5)})
    shifts = [r["boundary_shift_px"] for r in rows if r["boundary_shift_px"] is not None]
    changes = [r["alpha_change"] for r in rows]
    worst = sorted(rows, key=lambda r: -r["alpha_change"])[:3]
    verdict = qc_verdict(rows)
    return {
        "frames": B,
        "per_frame": rows,
        "alpha_change_mean": round(float(np.mean(changes)), 5),
        "alpha_change_max": round(float(np.max(changes)), 5),
        "boundary_shift_px_mean": round(float(np.mean(shifts)), 5) if shifts else None,
        "unstable_alpha_mean": round(float(np.mean([r["unstable_alpha"] for r in rows])), 5),
        "worst_frames": [r["frame"] for r in worst],
        **verdict,
        **matte_qc_score(mq_rows, verdict, B, frame0),       # L9.581: new keys only
    }


#: L9.380: a frame FAILS when its change jumps well above the clip's own typical change (a pop, not steady motion)
#: or when many of its soft pixels flip. Relative to the clip's median so fast but smooth motion is not flagged.
QC_POP_FACTOR, QC_POP_FLOOR, QC_UNSTABLE_MAX = 3.0, 0.02, 0.20


def qc_verdict(rows: list) -> dict:
    """Turn the per-frame numbers into an actionable verdict: which frames fail and why, where to re-anchor (the
    frame just before the first failure that itself passed) and a 0/1 per-frame list to drive a re-run."""
    if not rows:
        return {"verdict": "n/a"}
    med = float(np.median([r["alpha_change"] for r in rows]))
    limit = max(QC_POP_FLOOR, QC_POP_FACTOR * med)
    failing, reasons = [], {}
    for r in rows:
        why = []
        if r["alpha_change"] > limit:
            why.append(f"pop: change {r['alpha_change']:.3f} > {limit:.3f}")
        if r["unstable_alpha"] > QC_UNSTABLE_MAX:
            why.append(f"soft edge unstable {r['unstable_alpha']:.2f}")
        if why:
            failing.append(r["frame"])
            reasons[str(r["frame"])] = "; ".join(why)
    n = len(rows) + 1
    anchor = _reanchor(failing, n)
    return {
        "verdict": "pass" if not failing else "review",
        "failing_frames": failing,
        "failing_reasons": reasons,
        "rerun_frames_mask": [1 if t in failing else 0 for t in range(n)],
        "suggested_anchor": anchor,
        "pop_limit": round(limit, 5),
    }


def _reanchor(failing: list, n: int):
    """The frame just before the first failure that itself passed (else the first passing frame, else None)."""
    if not failing:
        return None
    good = [t for t in range(n) if t not in failing]
    before = [t for t in good if t < failing[0]]
    return before[-1] if before else (good[0] if good else None)


#: L9.581 MatteQC limits (calibration rounds 1 + 2). Every comparison is MOTION-COMPENSATED and OPACITY-NORMALISED:
#: each frame is first divided by its opacity o = min(1, max alpha) (a frame with o < MATTEQC_OPACITY_FLOOR is
#: empty), so a uniform fade keeps its shape; the a >= 0.5 masks are aligned by the best integer shift (dy, dx) - the
#: best IoU of the centroid / bbox-edge deltas and (0, 0) - refined to the alpha-weighted centroid delta when that is
#: within MATTEQC_SUBPX_MAX px of it (bilinear, so sub-pixel motion is not read as flicker). When that IoU is below
#: MATTEQC_COMP_IOU and both frames have the same number (2..MATTEQC_COMP_MAX) of connected components of at least
#: MATTEQC_COMP_MIN_FRAC of the area, each component is aligned on its own (matched by nearest centroid, pixels
#: assigned to the nearest component centroid) and the better IoU wins (subjects moving in opposite directions).
#: Pixels rolled in from outside the frame are excluded. Frame t FAILS when
#:   - the motion-compensated IoU (iou_prev) is below MATTEQC_IOU_MIN,
#:   - NEW holes (holes not present, within MATTEQC_HOLE_TOL_PX, in the aligned previous frame) exceed
#:     MATTEQC_HOLE_MAX of its hole-filled region (a ring or an arm-torso gap is a stable hole and does not count),
#:   - its area changes by more than MATTEQC_AREA_JUMP_MAX of the larger area (inside the known region),
#:   - it is a POP judged locally (out and back): with s_k the shift into frame k, the forward residual
#:     r_f = s_k - v_f (v_f = s_k-1, the velocity before) and the backward residual r_b = v_b - s_k+1 (v_b = s_k+2,
#:     the velocity after; a missing side borrows the other, none = 0) point the same way (r_f . r_b > 0) and both
#:     exceed max(MATTEQC_JUMP_PX, MATTEQC_JUMP_REL * (|v_f| + |v_b|) / 2) px. A pendulum reversal, an orbit or an
#:     acceleration has one small residual; a teleport and back has two equal ones,
#:   - MATTEQC_FLICKER_MAX of its soft pixels (0.05..0.95 in this or an aligned neighbour frame) go out and back
#:     (the changes from the aligned previous frame and to the aligned next frame have opposite signs and both exceed
#:     MATTEQC_SOFT_DELTA) - an ABSOLUTE limit, so a clip that flickers on every frame cannot raise it,
#:   - MATTEQC_FLIP_MAX of its area flips out and back (a >= 0.5 differs from the aligned previous AND next frames,
#:     which agree with each other on the pixel's whole 3x3 neighbourhood: a bite, a one-frame hole, a shaky edge),
#:   - its two-frame soft-edge instability (share of soft pixels whose aligned value changed by more than
#:     MATTEQC_SOFT_DELTA) exceeds min(MATTEQC_SOFT_UNSTABLE_CEIL, max(MATTEQC_SOFT_UNSTABLE_MAX, MATTEQC_SOFT_FACTOR
#:     * clip median)) - the ceiling keeps a clip-wide flicker from hiding behind its own median,
#:   - its opacity goes out and back by more than MATTEQC_OPACITY_POP (a one-frame dim; a monotonic fade does not),
#:   - it is EMPTY inside a dropout: the subject exists before and after a run of empty frames and the run is not
#:     explained (every frame of the run fails, not only its first),
#:   (the L9.380 verdict is NOT merged: its "pop:" and "soft edge unstable" are motion-uncompensated and fire on
#:   clean fast or soft motion; the checks above replace them inside MatteQC only, the L9.380 keys are unchanged).
#: The frame right after a one-frame out-and-back failure only differs from the failed frame: when that frame's
#: aligned neighbours agree (nb_iou >= MATTEQC_IOU_CHECK) and it has no out-and-back failure itself, its two-frame
#: failures (IoU, holes, area, two-frame soft instability) are not listed. A frame reappearing after a dropout is
#: judged against the last frame before the gap. The shift search prefers motion continuity: a candidate's IoU is
#: reduced by MATTEQC_SHIFT_COST * |shift - previous shift| / bbox diagonal (one subject of two vanishing must not
#: align the other one onto it). Two-frame soft instability counts a pixel only when it leaves the 3x3 range of the
#: aligned previous frame by more than MATTEQC_SOFT_DELTA (1 px tolerance for scale / rotation). Border exits / entries
#: are also explained up to MATTEQC_BORDER_SPEED * the subject's speed deep, and the motion-pop limit is raised to
#: MATTEQC_JUMP_JITTER * the clip's median frame-to-frame motion change (a shaking camera). Cost: MatteQC runs on the
#: clip's region of interest (alpha > MATTEQC_ROI_EPS in any frame, padded by MATTEQC_ROI_PAD px); per frame at most
#: 25 candidate shifts, two bilinear warps, one 3x3 min/max and two 3x3 erosions, all O(H*W).
#: A subject entering / leaving through the frame border (one frame empty, the other touching the border no deeper
#: than max(MATTEQC_JUMP_PX, MATTEQC_BORDER_FRAC * min(H, W)) px) is border_explained, and one leaving / arriving at
#: an opacity <= MATTEQC_FADE_EXIT is fade_explained: iou_prev 1, area_jump 0. The last frame has no next frame, so
#: the out-and-back checks (pop, flicker, flip, opacity) cannot judge it; the two-frame checks still do.
MATTEQC_IOU_MIN, MATTEQC_HOLE_MAX, MATTEQC_AREA_JUMP_MAX = 0.5, 0.05, 0.5
MATTEQC_JUMP_PX, MATTEQC_JUMP_REL, MATTEQC_JUMP_JITTER = 6.0, 0.75, 2.0
MATTEQC_SOFT_DELTA, MATTEQC_SOFT_UNSTABLE_MAX, MATTEQC_SOFT_FACTOR, MATTEQC_SOFT_UNSTABLE_CEIL = 0.1, 0.20, 3.0, 0.45
MATTEQC_FLICKER_MAX, MATTEQC_FLIP_MAX, MATTEQC_MIN_SOFT_PX = 0.15, 0.04, 16
MATTEQC_OPACITY_FLOOR, MATTEQC_FADE_EXIT, MATTEQC_OPACITY_POP = 0.05, 0.25, 0.15
MATTEQC_SUBPX_MAX, MATTEQC_COMP_IOU, MATTEQC_COMP_MAX, MATTEQC_COMP_MIN_FRAC = 1.0, 0.9, 8, 0.02
MATTEQC_SHIFT_COST, MATTEQC_ROI_EPS, MATTEQC_ROI_PAD = 0.25, 0.0025, 32
MATTEQC_HOLE_TOL_PX, MATTEQC_BORDER_FRAC, MATTEQC_BORDER_SPEED = 1, 0.1, 1.5
#: L9.581 MatteQC score (0..100) = 100 * (W_IOU * s_iou + W_HOLE * s_hole + W_AREA * s_area + W_POP * s_pop) with
#:   s_iou  = (temporal_iou_mean + temporal_iou_min) / 2   (motion-compensated IoU iou_prev; on a pop frame the
#:            unaligned IoU iou_static, because a teleport is not plausible motion; 0 on a dropout frame)
#:   s_hole = 1 - min(1, hole_frac_max / (2 * MATTEQC_HOLE_MAX))        (NEW holes; 0 at twice the hole limit)
#:   s_area = 1 - min(1, area_jump_max / (2 * MATTEQC_AREA_JUMP_MAX))   (0 at twice the area-jump limit)
#:   s_pop  = 1 - pop_frames / (frames - 1)    (frames that are a motion pop, a soft flicker, a shape flip, an
#:            opacity pop or a two-frame soft instability)
#: grade: "good" when score >= MATTEQC_GOOD and no frame fails any limit; "bad" when score < MATTEQC_BAD;
#: else "check". A score below MATTEQC_GOOD always lists frames: when no limit fails, the frames with iou_prev below
#: MATTEQC_IOU_CHECK or area_jump above MATTEQC_AREA_CHECK (else the lowest-IoU frame) are listed as the cause.
MATTEQC_W_IOU, MATTEQC_W_HOLE, MATTEQC_W_AREA, MATTEQC_W_POP = 0.4, 0.2, 0.2, 0.2
MATTEQC_GOOD, MATTEQC_BAD = 85.0, 60.0
MATTEQC_IOU_CHECK, MATTEQC_AREA_CHECK = 0.8, 0.25


def _mq_norm(a: np.ndarray):
    """(opacity-normalised alpha, opacity): alpha / min(1, max alpha); all zero when max alpha < the floor."""
    o = float(a.max()) if a.size else 0.0
    if o < MATTEQC_OPACITY_FLOOR:
        return np.zeros(a.shape, np.float32), o
    if o >= 1.0:
        return a, o
    return a / np.float32(o), o


def _mq_shape(b: np.ndarray, soft: np.ndarray = None, opacity: float = 1.0) -> dict:
    """Area, bbox, centroid, alpha-weighted centroid (scen), opacity, hole-filled mask and holes of a bool HxW mask
    (filled/holes None without a filler)."""
    area = int(b.sum())
    out = {"area": area, "filled": None, "holes": None, "bbox": None, "cen": None, "scen": None,
           "opacity": min(1.0, float(opacity))}
    if area == 0:
        return out
    rows, cols = b.any(1), b.any(0)
    ry, rx = np.flatnonzero(rows), np.flatnonzero(cols)
    out["bbox"] = (int(ry[0]), int(ry[-1]), int(rx[0]), int(rx[-1]))
    out["cen"] = (float((b.sum(1) * np.arange(b.shape[0])).sum()) / area,
                  float((b.sum(0) * np.arange(b.shape[1])).sum()) / area)
    if soft is not None:
        mass = float(soft.sum(dtype=np.float64))
        if mass > 0:
            out["scen"] = (float((soft.sum(1, dtype=np.float64) * np.arange(b.shape[0])).sum()) / mass,
                           float((soft.sum(0, dtype=np.float64) * np.arange(b.shape[1])).sum()) / mass)
    filled = None
    if _CV2:                                       # same result as binary_fill_holes (4-connected background)
        y0, y1, x0, x1 = out["bbox"]               # holes lie inside the bbox: flood the padded bbox crop only
        pad = np.zeros((y1 - y0 + 3, x1 - x0 + 3), np.uint8)
        pad[1:-1, 1:-1] = b[y0:y1 + 1, x0:x1 + 1]
        cv2.floodFill(pad, np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8), (0, 0), 2, flags=4)
        filled = b.copy()
        filled[y0:y1 + 1, x0:x1 + 1] = pad[1:-1, 1:-1] != 2
    elif _HAS_SCIPY:
        filled = _ndi.binary_fill_holes(b)
    elif _HAS_C2C_RUST:
        filled = (_hole_fill(b.astype(np.float32), 0.5) > 0.5) | b
    if filled is not None:
        out["filled"], out["holes"] = filled, filled & ~b
    return out


def _mq_slices(H: int, W: int, dy: int, dx: int):
    """(src, dst) slices so that rolled_prev[dst] = prev[src] for an integer shift; None when nothing overlaps."""
    if abs(dy) >= H or abs(dx) >= W:
        return None
    sy, dy_ = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    sx, dx_ = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    return (sy, sx), (dy_, dx_)


def _mq_dilate(m: np.ndarray, r: int) -> np.ndarray:
    """Binary dilation by a (2r+1)^2 square (cv2, else numpy shifts)."""
    if r <= 0 or not m.any():
        return m
    if _CV2:
        return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    H, W = m.shape
    p = np.pad(m, r)
    out = np.zeros_like(m)
    for oy in range(2 * r + 1):
        for ox in range(2 * r + 1):
            out |= p[oy:oy + H, ox:ox + W]
    return out


def _mq_touches(bbox, H: int, W: int) -> bool:
    """True when a bbox (y0, y1, x0, x1) touches the frame border."""
    return bbox is not None and (bbox[0] == 0 or bbox[2] == 0 or bbox[1] == H - 1 or bbox[3] == W - 1)


def _mq_minmax3(x: np.ndarray):
    """(3x3 minimum, 3x3 maximum) of a float32 array (edge-replicated)."""
    if _CV2:
        k = np.ones((3, 3), np.uint8)
        return (cv2.erode(x, k, borderType=cv2.BORDER_REPLICATE),
                cv2.dilate(x, k, borderType=cv2.BORDER_REPLICATE))
    H, W = x.shape
    p = np.pad(x, 1, mode="edge")
    lo, hi = x.copy(), x.copy()
    for oy in range(3):
        for ox in range(3):
            v = p[oy:oy + H, ox:ox + W]
            np.minimum(lo, v, out=lo)
            np.maximum(hi, v, out=hi)
    return lo, hi


def _mq_erode1(m: np.ndarray) -> np.ndarray:
    """3x3 binary erosion; pixels outside the array count as set."""
    if not m.any():
        return m
    return ~_mq_dilate(~m, 1)


def _mq_shift(x: np.ndarray, sy: float, sx: float):
    """x moved by a (sub-pixel, bilinear) shift: (crop, (y0, y1, x0, x1)) with crop = moved[y0:y1, x0:x1], the
    region where every tap lies inside the frame; None when nothing overlaps."""
    H, W = x.shape
    iy, ix = int(np.floor(sy)), int(np.floor(sx))
    fy, fx = float(sy) - iy, float(sx) - ix
    if fy > 1.0 - 1e-3:
        iy, fy = iy + 1, 0.0
    if fx > 1.0 - 1e-3:
        ix, fx = ix + 1, 0.0
    fy = 0.0 if fy < 1e-3 else fy
    fx = 0.0 if fx < 1e-3 else fx
    taps = [(iy + ty, ix + tx, w) for ty, tx, w in ((0, 0, (1 - fy) * (1 - fx)), (1, 0, fy * (1 - fx)),
                                                    (0, 1, (1 - fy) * fx), (1, 1, fy * fx)) if w > 0.0]
    y0, y1 = max(0, max(t[0] for t in taps)), min(H, H + min(t[0] for t in taps))
    x0, x1 = max(0, max(t[1] for t in taps)), min(W, W + min(t[1] for t in taps))
    if y1 <= y0 or x1 <= x0:
        return None
    if len(taps) == 1:
        dy, dx, _ = taps[0]
        return x[y0 - dy:y1 - dy, x0 - dx:x1 - dx].astype(np.float32), (y0, y1, x0, x1)
    out = np.zeros((y1 - y0, x1 - x0), np.float32)
    for dy, dx, w in taps:
        out += np.float32(w) * x[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out, (y0, y1, x0, x1)


def _mq_warp(x: np.ndarray, al: list, inverse: bool = False):
    """Warp frame x by an alignment (list of (src_weight_prev, src_weight_cur, sy, sx); weights None = whole frame):
    forward = previous frame into the current frame's coordinates, inverse = current into the previous. Several
    parts (per-component alignment) are combined with max. Returns (crop, rect) as _mq_shift, or None."""
    parts, rect = [], [0, x.shape[0], 0, x.shape[1]]
    for wp, wc, sy, sx in al:
        wgt = wc if inverse else wp
        src = x if wgt is None else x * wgt
        r = _mq_shift(src, -sy if inverse else sy, -sx if inverse else sx)
        if r is None:
            return None
        parts.append(r)
        (a0, a1, b0, b1) = r[1]
        rect = [max(rect[0], a0), min(rect[1], a1), max(rect[2], b0), min(rect[3], b1)]
    if rect[1] <= rect[0] or rect[3] <= rect[2]:
        return None
    if len(parts) == 1:
        return parts[0]
    out = None
    for crop, (a0, _a1, b0, _b1) in parts:
        piece = crop[rect[0] - a0:rect[1] - a0, rect[2] - b0:rect[3] - b0]
        out = piece.copy() if out is None else np.maximum(out, piece)
    return out, tuple(rect)


def _mq_components(b: np.ndarray):
    """[(area, cy, cx)] of the connected components (8-connected) holding at least MATTEQC_COMP_MIN_FRAC of the
    area, when there are 2..MATTEQC_COMP_MAX of them; else None (also without cv2 / scipy)."""
    total = int(b.sum())
    if total == 0:
        return None
    if _CV2:
        n, _lab, stats, cents = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
        comps = [(int(stats[i, cv2.CC_STAT_AREA]), float(cents[i][1]), float(cents[i][0])) for i in range(1, n)]
    elif _HAS_SCIPY:
        lab, n = _ndi.label(b, structure=np.ones((3, 3), bool))
        if n < 2 or n > 64 * MATTEQC_COMP_MAX:
            return None
        areas = np.bincount(lab.ravel(), minlength=n + 1)
        cents = _ndi.center_of_mass(b, lab, range(1, n + 1))
        comps = [(int(areas[i + 1]), float(cents[i][0]), float(cents[i][1])) for i in range(n)]
    else:
        return None
    comps = [c for c in comps if c[0] >= MATTEQC_COMP_MIN_FRAC * total]
    return comps if 2 <= len(comps) <= MATTEQC_COMP_MAX else None


def _mq_voronoi(comps: list, H: int, W: int) -> list:
    """One float32 0/1 weight map per component: the pixels nearest to its centroid."""
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    lab = np.argmin(np.stack([(yy - cy) ** 2 + (xx - cx) ** 2 for _a, cy, cx in comps]), axis=0)
    return [(lab == i).astype(np.float32) for i in range(len(comps))]


def _mq_comp_align(bp: np.ndarray, bc: np.ndarray):
    """Per-component alignment (see the MATTEQC_* comment) or None: components matched greedily by nearest centroid
    (areas within a factor 2), each moved by its centroid delta."""
    cp, cc = _mq_components(bp), _mq_components(bc)
    if cp is None or cc is None or len(cp) != len(cc):
        return None
    pairs = sorted(((cp[i][1] - cc[j][1]) ** 2 + (cp[i][2] - cc[j][2]) ** 2, i, j)
                   for i in range(len(cp)) for j in range(len(cc))
                   if 0.5 <= cp[i][0] / float(cc[j][0]) <= 2.0)
    used_p, used_c, match = set(), set(), []
    for _d, i, j in pairs:
        if i not in used_p and j not in used_c:
            used_p.add(i)
            used_c.add(j)
            match.append((i, j))
    if len(match) != len(cp):
        return None
    H, W = bp.shape
    wp, wc = _mq_voronoi(cp, H, W), _mq_voronoi(cc, H, W)
    return [(wp[i], wc[j], cc[j][1] - cp[i][1], cc[j][2] - cp[i][2]) for i, j in match]


def _mq_pair(p: np.ndarray, c: np.ndarray, sp: dict, sc: dict, prior=None, border_px: float = None):
    """L9.581 two-frame MatteQC numbers for frame c against the previous frame p (both opacity-normalised; sp / sc
    their _mq_shape; ``prior`` = the previous frame's integer shift [dy, dx] or None). Returns (row, alignment or
    None, p warped into c's coordinates or None)."""
    H, W = c.shape
    if border_px is None:
        border_px = max(MATTEQC_JUMP_PX, MATTEQC_BORDER_FRAC * min(H, W))
    bp, bc = p >= 0.5, c >= 0.5
    ap, ac = sp["area"], sc["area"]
    row = {"iou_prev": 1.0, "iou_static": 1.0, "hole_frac": 0.0, "area_jump": 0.0, "motion_px": None,
           "motion": None, "soft_unstable": 0.0, "border_explained": False, "fade_explained": False,
           "border_depth": None, "components": None}
    if sc["filled"] is None and ac:
        row["hole_frac"] = None
    if ap == 0 and ac == 0:
        return row, None, None
    if ap == 0 or ac == 0:                                           # appear / vanish
        full = sc if ac else sp
        y0, y1, x0, x1 = full["bbox"]
        depth = min(d for d in (x1 + 1 if x0 == 0 else None, W - x0 if x1 == W - 1 else None,
                                y1 + 1 if y0 == 0 else None, H - y0 if y1 == H - 1 else None, 1 << 30)
                    if d is not None)
        row["border_depth"] = None if depth == 1 << 30 else int(depth)
        if depth <= border_px:
            row["border_explained"] = True
        elif full["opacity"] <= MATTEQC_FADE_EXIT:
            row["fade_explained"] = True
        else:
            row["iou_prev"], row["iou_static"], row["area_jump"] = 0.0, 0.0, 1.0
        return row, None, None
    (py0, py1, px0, px1), (cy0, cy1, cx0, cx1) = sp["bbox"], sc["bbox"]
    pry, prx = (int(prior[0]), int(prior[1])) if prior is not None else (0, 0)
    dys = {0, pry, int(round(sc["cen"][0] - sp["cen"][0])), cy0 - py0, cy1 - py1}
    dxs = {0, prx, int(round(sc["cen"][1] - sp["cen"][1])), cx0 - px0, cx1 - px1}
    cost = MATTEQC_SHIFT_COST / max(float(np.hypot(py1 - py0 + 1, px1 - px0 + 1)), 1.0)
    best, iou_static = None, 0.0
    for dy in sorted(dys, key=abs):
        for dx in sorted(dxs, key=abs):
            sl = _mq_slices(H, W, dy, dx)
            if sl is None:
                continue
            src, dst = sl
            ps, cs = bp[src], bc[dst]
            inter = int((ps & cs).sum())
            apk, ack = int(ps.sum()), int(cs.sum())
            union = apk + ack - inter
            iou = float(inter) / float(union) if union else 0.0
            if dy == 0 and dx == 0:
                iou_static = iou
            key = (iou - cost * float(np.hypot(dy - pry, dx - prx)), -(dy * dy + dx * dx))
            if best is None or key > best[0]:
                best = (key, dy, dx, src, dst, iou, apk, ack)
    if best is None:                                                 # cannot happen for non-empty masks
        row["iou_prev"], row["iou_static"], row["area_jump"] = 0.0, 0.0, 1.0
        return row, None, None
    _, dy, dx, src, dst, iou, apk, ack = best
    row["iou_prev"] = round(iou, 5)
    row["area_jump"] = round(abs(ack - apk) / float(max(ack, apk, 1)), 5)
    row["motion_px"] = [int(dy), int(dx)]
    row["iou_static"] = round(iou_static, 5)
    sy, sx = float(dy), float(dx)
    if (sp["scen"] is not None and sc["scen"] is not None            # sub-pixel refinement (not when the
            and not _mq_touches(sp["bbox"], H, W) and not _mq_touches(sc["bbox"], H, W)):   # border clips the mass)
        ey, ex = sc["scen"][0] - sp["scen"][0], sc["scen"][1] - sp["scen"][1]
        if abs(ey - dy) <= MATTEQC_SUBPX_MAX and abs(ex - dx) <= MATTEQC_SUBPX_MAX:
            sy, sx = ey, ex
    al, motion = [(None, None, sy, sx)], (sy, sx)
    if sc["filled"] is not None and sc["holes"].any():
        new = sc["holes"][dst]
        if sp["holes"] is not None and sp["holes"].any():
            new = new & ~_mq_dilate(sp["holes"][src], MATTEQC_HOLE_TOL_PX)
        row["hole_frac"] = round(float(new.sum()) / float(max(int(sc["filled"].sum()), 1)), 5)
    if iou < MATTEQC_COMP_IOU:                                       # several subjects moving differently
        comp = _mq_comp_align(bp, bc)
        wh = _mq_warp(bp.astype(np.float32), comp) if comp is not None else None
        if wh is not None:
            crop, (y0, y1, x0, x1) = wh
            hp, hc = crop >= 0.5, bc[y0:y1, x0:x1]
            inter = int((hp & hc).sum())
            apk, ack = int(hp.sum()), int(hc.sum())
            union = apk + ack - inter
            iou2 = float(inter) / float(union) if union else 0.0
            if iou2 > iou:
                al = comp
                row["iou_prev"] = round(iou2, 5)
                row["area_jump"] = round(abs(ack - apk) / float(max(ack, apk, 1)), 5)
                row["components"] = len(comp)
                if sp["scen"] is not None and sc["scen"] is not None:
                    motion = (sc["scen"][0] - sp["scen"][0], sc["scen"][1] - sp["scen"][1])
                if sc["filled"] is not None and sc["holes"].any():
                    new = sc["holes"][y0:y1, x0:x1]
                    if sp["holes"] is not None and sp["holes"].any():
                        wh2 = _mq_warp(sp["holes"].astype(np.float32), comp)
                        if wh2 is not None:
                            new = new & ~_mq_dilate(wh2[0] >= 0.5, MATTEQC_HOLE_TOL_PX)
                    row["hole_frac"] = round(float(new.sum()) / float(max(int(sc["filled"].sum()), 1)), 5)
                elif sc["filled"] is not None:
                    row["hole_frac"] = 0.0
    row["motion"] = [round(float(motion[0]), 3), round(float(motion[1]), 3)]
    wp = _mq_warp(p, al)
    if wp is not None:
        pa, (y0, y1, x0, x1) = wp
        ca = c[y0:y1, x0:x1]
        semi = ((pa > 0.05) & (pa < 0.95)) | ((ca > 0.05) & (ca < 0.95))
        if semi.any():
            lo, hi = _mq_minmax3(pa)
            off = (ca < lo - MATTEQC_SOFT_DELTA) | (ca > hi + MATTEQC_SOFT_DELTA)
            row["soft_unstable"] = round(float(off[semi].mean()), 5)
    return row, al, wp


def _matte_frame_stats(p: np.ndarray, c: np.ndarray, sp: dict = None, sc: dict = None) -> dict:
    """L9.581 per-frame two-frame MatteQC numbers for frame c against the previous frame p (raw alpha; opacity-
    normalised here; ``sp`` / ``sc`` = cached _mq_shape of the normalised frames, computed when None). O(H*W) per
    candidate shift, at most 16 candidates (+ one per-component pass when the IoU is low), no model calls."""
    (pn, po), (cn, co) = _mq_norm(p), _mq_norm(c)
    sp = _mq_shape(pn >= 0.5, pn, po) if sp is None else sp
    sc = _mq_shape(cn >= 0.5, cn, co) if sc is None else sc
    return _mq_pair(pn, cn, sp, sc)[0]


def _mq_out_and_back(c: np.ndarray, wp, wn):
    """(soft_flicker, flip_frac, nb_iou) of frame c against its aligned previous (wp) and next (wn) frames (see the
    MATTEQC_* comment); None when the aligned frames do not overlap."""
    (P, rp), (N, rq) = wp, wn
    y0, y1, x0, x1 = max(rp[0], rq[0]), min(rp[1], rq[1]), max(rp[2], rq[2]), min(rp[3], rq[3])
    if y1 <= y0 or x1 <= x0:
        return None
    P = P[y0 - rp[0]:y1 - rp[0], x0 - rp[2]:x1 - rp[2]]
    N = N[y0 - rq[0]:y1 - rq[0], x0 - rq[2]:x1 - rq[2]]
    C = c[y0:y1, x0:x1]
    semi = (C > 0.05) & (C < 0.95)         # soft in THIS frame (interpolated neighbours err at the ramp ends)
    ns = int(semi.sum())
    flick = 0.0
    if ns >= MATTEQC_MIN_SOFT_PX:
        d1, d2 = C - P, N - C
        out = semi & ((d1 * d2) < 0) & (np.minimum(np.abs(d1), np.abs(d2)) > MATTEQC_SOFT_DELTA)
        flick = float(out.sum()) / ns
    hp, hn, hc = P >= 0.5, N >= 0.5, C >= 0.5
    flip = (_mq_erode1(hp & hn) & ~hc) | (_mq_erode1(~hp & ~hn) & hc)
    denom = max(int(hc.sum()), int(hp.sum()), int(hn.sum()), 1)
    union = int((hp | hn).sum())
    nb_iou = float((hp & hn).sum()) / union if union else 1.0
    return round(flick, 5), round(float(flip.sum()) / denom, 5), round(nb_iou, 5)


def _mq_pops(mq_rows: list, frames: int) -> dict:
    """{frame: (deviation px, limit px)} of the local out-and-back motion pops (see the MATTEQC_* comment)."""
    S = {r["frame"]: (np.asarray(r["motion"], np.float64) if r.get("motion") is not None else None) for r in mq_rows}
    acc = [float(np.hypot(*(S[k] - S[k - 1]))) for k in range(2, frames)
           if S.get(k) is not None and S.get(k - 1) is not None]
    jitter = MATTEQC_JUMP_JITTER * float(np.median(acc)) if acc else 0.0
    out = {}
    for k in range(1, frames - 1):
        sk, sk1 = S.get(k), S.get(k + 1)
        if sk is None or sk1 is None:
            continue
        before, after = S.get(k - 1), S.get(k + 2)
        vf = before if before is not None else after
        vb = after if after is not None else before
        vf = np.zeros(2) if vf is None else vf
        vb = np.zeros(2) if vb is None else vb
        rf, rb = sk - vf, vb - sk1
        dev = min(float(np.hypot(*rf)), float(np.hypot(*rb)))
        limit = max(MATTEQC_JUMP_PX, MATTEQC_JUMP_REL * 0.5 * (float(np.hypot(*vf)) + float(np.hypot(*vb))), jitter)
        if float(rf @ rb) > 0 and dev > limit:
            out[k] = (dev, limit)
    return out


def matte_qc_score(mq_rows: list, verdict: dict, frames: int, frame0: dict = None) -> dict:
    """L9.581: combine the per-frame MatteQC numbers into one 0..100 score, a grade, a one-sentence summary and the
    re-run list. Returns NEW keys only; ``verdict`` (L9.380) is accepted for compatibility and not touched.
    ``frame0`` = {"opacity", "area"} of frame 0 (it has no row). Formula and limits: see the MATTEQC_* comment."""
    if not mq_rows:
        return {}
    frame0 = frame0 or {}
    by_frame = {r["frame"]: r for r in mq_rows}
    reasons_all, temporal_bad, jumped, new_fail = {}, set(), set(), []

    def fail(t, why, temporal=False):
        reasons_all.setdefault(str(t), []).append(why)
        new_fail.append(t)
        if temporal:
            temporal_bad.add(t)

    # border entries / exits deeper than the static limit are still explained when the subject moves that fast
    for r in mq_rows:
        if r.get("border_depth") is None or r["border_explained"] or r["fade_explained"]:
            continue
        nb = by_frame.get(r["frame"] - 1 if r.get("area", 1) == 0 else r["frame"] + 1, {})
        speed = float(np.hypot(*nb["motion"])) if nb.get("motion") is not None else 0.0
        if r["border_depth"] <= max(frame0.get("border_px", MATTEQC_JUMP_PX), MATTEQC_BORDER_SPEED * speed):
            r["border_explained"] = True
            r["iou_prev"], r["iou_static"], r["area_jump"] = 1.0, 1.0, 0.0

    # dropouts: every empty frame of an unexplained gap fails, not only the first
    area = {0: frame0.get("area", 1)}
    area.update({r["frame"]: r.get("area", 1) for r in mq_rows})
    t = 1
    while t < frames:
        if area.get(t, 1) == 0:
            j = t
            while j + 1 < frames and area.get(j + 1, 1) == 0:
                j += 1
            before = any(area.get(k, 0) > 0 for k in range(t))
            after = j + 1 < frames
            enter, leave = by_frame.get(t, {}), by_frame.get(j + 1, {})
            explained = ((enter.get("border_explained") or enter.get("fade_explained"))
                         and (leave.get("border_explained") or leave.get("fade_explained")))
            if before and after and not explained:
                ref = leave.pop("ref", None)          # judge the reappearing frame against the frame before the gap
                if ref is not None:
                    leave.update({k: v for k, v in ref.items() if k != "frame"})
                    leave["ref_frame"], leave["motion"], leave["motion_px"] = ref["frame"], None, None
                for k in range(t, j + 1):
                    r = by_frame[k]
                    r["dropout"] = True
                    r["iou_prev"], r["iou_static"], r["area_jump"] = 0.0, 0.0, 1.0
                    fail(k, (f"subject missing (dropout frames {t}-{j}" if j > t else
                             "subject missing for one frame (") + "present before and after: IoU 0.00, area jump 100%)")
            t = j + 1
        else:
            t += 1

    for r in mq_rows:
        r.pop("ref", None)
    soft_med = float(np.median([r["soft_unstable"] for r in mq_rows]))
    soft_limit = min(MATTEQC_SOFT_UNSTABLE_CEIL, max(MATTEQC_SOFT_UNSTABLE_MAX, MATTEQC_SOFT_FACTOR * soft_med))
    pops = _mq_pops(mq_rows, frames)
    opac = {0: frame0.get("opacity", 1.0)}
    opac.update({r["frame"]: r.get("opacity", 1.0) for r in mq_rows})
    area_of = lambda t: area.get(t, 1)                                    # noqa: E731
    two, oab = {}, {}                  # per frame: two-frame reasons [(why, temporal)], out-and-back reasons
    for r in mq_rows:
        f = r["frame"]
        tw, ob = two.setdefault(f, []), oab.setdefault(f, [])
        if r["iou_prev"] < MATTEQC_IOU_MIN and not r.get("dropout"):
            tw.append((f"overlap with previous frame IoU {r['iou_prev']:.2f} < {MATTEQC_IOU_MIN:.2f} "
                       f"(motion-compensated)", False))
        if r["hole_frac"] is not None and r["hole_frac"] > MATTEQC_HOLE_MAX:
            tw.append((f"new holes {r['hole_frac']:.1%} of the matte > {MATTEQC_HOLE_MAX:.0%}", False))
        if r["area_jump"] > MATTEQC_AREA_JUMP_MAX and not r.get("dropout"):
            tw.append((f"area jump {r['area_jump']:.0%} > {MATTEQC_AREA_JUMP_MAX:.0%}", False))
        if r["soft_unstable"] > soft_limit:
            tw.append((f"soft edge unstable {r['soft_unstable']:.2f} > {soft_limit:.2f} (motion-compensated)", True))
        if f in pops:
            dev, lim = pops[f]
            ob.append(f"motion pop: {dev:.0f} px off both neighbours' motion > {lim:.0f} px "
                      f"(unaligned IoU {r['iou_static']:.2f})")
            jumped.add(f)
        if r.get("soft_flicker") is not None and r["soft_flicker"] > MATTEQC_FLICKER_MAX:
            ob.append(f"soft edge flicker: {r['soft_flicker']:.0%} of soft pixels go out and back > "
                      f"{MATTEQC_FLICKER_MAX:.0%}")
        if r.get("flip_frac") is not None and r["flip_frac"] > MATTEQC_FLIP_MAX:
            ob.append(f"shape pop: {r['flip_frac']:.0%} of the matte flips out and back > {MATTEQC_FLIP_MAX:.0%}")
        if (0 < f < frames - 1 and f + 1 in opac and area_of(f) and area_of(f - 1) and area_of(f + 1)):
            d1, d2 = opac[f] - opac[f - 1], opac[f + 1] - opac[f]
            if d1 * d2 < 0 and min(abs(d1), abs(d2)) > MATTEQC_OPACITY_POP:
                ob.append(f"opacity pop {opac[f - 1]:.2f} -> {opac[f]:.2f} -> {opac[f + 1]:.2f}")
    for r in mq_rows:
        f = r["frame"]
        prev = by_frame.get(f - 1)
        # the frame right after a one-frame pop only differs from the pop itself: when the pop's neighbours agree
        # (nb_iou) and this frame has no out-and-back failure of its own, its two-frame failures are not re-runs
        returning = (prev is not None and oab.get(f - 1) and not oab[f]
                     and (prev.get("nb_iou") or 0.0) >= MATTEQC_IOU_CHECK)
        if not returning:
            for why, temporal in two[f]:
                fail(f, why, temporal)
        for why in oab[f]:
            fail(f, why, True)

    def components():
        holes = [r["hole_frac"] for r in mq_rows if r["hole_frac"] is not None]
        # a motion pop is not plausible motion: its IoU component uses the unaligned IoU (iou_static)
        ious = [r["iou_static"] if r["frame"] in jumped else r["iou_prev"] for r in mq_rows]
        comp = {
            "temporal_iou_mean": round(float(np.mean(ious)), 5),
            "temporal_iou_min": round(float(np.min(ious)), 5),
            "hole_frac_max": round(float(np.max(holes)), 5) if holes else None,
            "area_jump_max": round(float(np.max([r["area_jump"] for r in mq_rows])), 5),
            "pop_frames": len(temporal_bad),
        }
        s_iou = 0.5 * (comp["temporal_iou_mean"] + comp["temporal_iou_min"])
        s_hole = 1.0 - min(1.0, (comp["hole_frac_max"] or 0.0) / (2.0 * MATTEQC_HOLE_MAX))
        s_area = 1.0 - min(1.0, comp["area_jump_max"] / (2.0 * MATTEQC_AREA_JUMP_MAX))
        s_pop = 1.0 - min(1.0, comp["pop_frames"] / float(max(frames - 1, 1)))
        sc = 100.0 * (MATTEQC_W_IOU * s_iou + MATTEQC_W_HOLE * s_hole + MATTEQC_W_AREA * s_area
                      + MATTEQC_W_POP * s_pop)
        return comp, round(max(0.0, min(100.0, sc)), 1)

    comp, score = components()
    if score < MATTEQC_GOOD and not new_fail:
        # the score is low but no single limit failed: list the frames that pull it down
        low = [r for r in mq_rows if r["iou_prev"] < MATTEQC_IOU_CHECK or r["area_jump"] > MATTEQC_AREA_CHECK]
        for r in (low or [min(mq_rows, key=lambda q: q["iou_prev"])]):
            fail(r["frame"], f"lowers the score: IoU {r['iou_prev']:.2f}, area change {r['area_jump']:.0%}")

    failing_all = sorted(set(new_fail))
    if score >= MATTEQC_GOOD and not failing_all:
        grade = "good"
    elif score < MATTEQC_BAD:
        grade = "bad"
    else:
        grade = "check"
    anchor_all = _reanchor(failing_all, frames)

    if failing_all:
        def badness(t):
            r = by_frame[t]
            return ((1.0 - r["iou_prev"]) + (r["hole_frac"] or 0.0) + r["area_jump"]
                    + (1.0 if t in temporal_bad else 0.0))
        worst = max(failing_all, key=badness)
        summary = (f"MatteQC {score:.0f}/100 ({grade}): worst frame {worst} - {'; '.join(reasons_all[str(worst)])}; "
                   f"re-run frame{'s' if len(failing_all) > 1 else ''} "
                   f"{', '.join(str(t) for t in failing_all)}"
                   + (f" from anchor frame {anchor_all}." if anchor_all is not None else "."))
    else:
        summary = (f"MatteQC {score:.0f}/100 ({grade}): all {frames} frames stable - mean motion-compensated "
                   f"frame-to-frame IoU {comp['temporal_iou_mean']:.2f}, no new holes, area jumps, pops, dropouts "
                   f"or soft-edge flicker above the limits.")

    return {
        "matte_qc": {
            "score": score,
            "grade": grade,
            "components": comp,
            "weights": {"temporal_iou": MATTEQC_W_IOU, "hole_frac": MATTEQC_W_HOLE,
                        "area_jump": MATTEQC_W_AREA, "pop_frames": MATTEQC_W_POP},
            "thresholds": {"iou_prev_min": MATTEQC_IOU_MIN, "hole_frac_max": MATTEQC_HOLE_MAX,
                           "area_jump_max": MATTEQC_AREA_JUMP_MAX, "grade_good_min": MATTEQC_GOOD,
                           "grade_bad_below": MATTEQC_BAD, "motion_pop_px": MATTEQC_JUMP_PX,
                           "motion_pop_rel": MATTEQC_JUMP_REL, "soft_flicker_max": MATTEQC_FLICKER_MAX,
                           "shape_flip_max": MATTEQC_FLIP_MAX, "opacity_pop": MATTEQC_OPACITY_POP,
                           "soft_unstable_max": round(soft_limit, 5)},
            "per_frame": mq_rows,
            "notes": ("SeC IoU stand-in: MaskRefineMEC has no SeC / seed reference mask, so temporal_iou "
                      "(frame-to-frame IoU of the a >= 0.5 masks) replaces MaskOpsMEC info.qc.seed_iou. "
                      "Every comparison is opacity-normalised (alpha / min(1, max alpha), so a uniform fade is not a "
                      "vanish) and motion-compensated: the previous mask is moved by motion [dy, dx] (best IoU of "
                      "the centroid / bbox-edge integer shifts motion_px, refined sub-pixel; per connected component "
                      "when components move apart) and pixels moved in from outside the frame are ignored. "
                      "hole_frac = NEW holes / hole-filled area (None only when neither scipy nor the c2c Rust core "
                      "is available); area_jump = |area_t - area_t-1| / max(area_t, area_t-1, 1); soft_flicker / "
                      "flip_frac = share of soft pixels / of the matte that go out and back against BOTH neighbours "
                      "(None on the last frame); border_explained / fade_explained = the subject entered or left "
                      "through the frame border / at low opacity; dropout = empty inside an unexplained gap. "
                      "pop_frames = motion pops + soft flicker + shape flips + opacity pops + two-frame soft "
                      "instability (the L9.380 verdict is reported unchanged but not merged). Frame 0 has no "
                      "row."),
        },
        "matte_qc_summary": summary,
        "failing_frames_all": failing_all,
        "failing_reasons_all": {k: "; ".join(v) for k, v in reasons_all.items() if int(k) in failing_all},
        "rerun_frames_mask_all": [1 if t in failing_all else 0 for t in range(frames)],
        "suggested_anchor_all": anchor_all,
    }


# ── The node ─────────────────────────────────────────────────────────
def _apply_overrides(text, cfg: dict, quiet: bool = False) -> list:
    """Layer advanced_overrides_json onto cfg; return the keys it does not know (they are ignored and listed in the
    info output, so an old save still runs). A22 L9.136: broken JSON used to be logged and dropped silently."""
    import json as _json
    if not text or not str(text).strip():
        return []
    try:
        user = _json.loads(text)
    except ValueError as exc:
        raise ValueError(f"MaskRefineMEC: advanced_overrides_json is not valid JSON ({exc}). Write an object such "
                         'as {"gf_radius": 12}, or leave it empty.') from exc
    if not isinstance(user, dict):
        raise ValueError("MaskRefineMEC: advanced_overrides_json must be a JSON object such as {\"gf_radius\": 12}, "
                         f"not a {type(user).__name__}.")
    ignored = sorted(k for k in user if k not in cfg)
    cfg.update({k: v for k, v in user.items() if k in cfg})
    if ignored and not quiet:
        log.warning("[MaskRefineMEC] advanced_overrides_json: unknown keys ignored: %s", ", ".join(ignored))
    return ignored


class MaskRefineMEC:
    """Single training-free mask refinement node — all SOTA primitives."""

    DESCRIPTION = (
        "Unified, training-free mask refinement. Toggle each stage on or "
        "off and chain them in fixed order: hole-fill → morphology → "
        "thin-structure recover → joint bilateral → guided filter → "
        "DenseCRF → edge-snap → optional CascadePSP-style multi-pass → "
        "feather → gamma → threshold. No model weights. Optional deps: "
        "opencv-contrib-python (ximgproc joint bilateral), scikit-image "
        "(thin recovery), scipy (hole fill / morphology helpers), "
        "pydensecrf (DenseCRF). Each missing dep silently disables only "
        "its stage; the rest still run."
    )
    CATEGORY = "C2C/Pipeline"
    FUNCTION = "execute"
    RETURN_TYPES = ("MASK", "MASK", "IMAGE", "STRING", "IMAGE")
    RETURN_NAMES = ("mask", "alpha", "preview", "info", "foreground")
    OUTPUT_TOOLTIPS = (
        "Refined mask, same (B,H,W) as input.",
        "Soft alpha (same as mask before threshold).",
        "RGB×alpha preview for quick visual diff.",
        "JSON describing which stages ran / were skipped.",
        # L9.398 M (appended last: saved links keep their slots)
        "With estimate_foreground on: the clean foreground COLOUR of the edge pixels (hair, beads, motion blur), "
        "for compositing over a new background with the alpha - no old-background fringe. Off: the input image.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        # Compact UI: stage toggles + one "preset" combo that fills in the
        # numerics. Power users can override any default by wiring a JSON
        # blob into `advanced_overrides_json` (optional, defaults to "").
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "RGB guide. Required for all edge-aware stages."}),
                "mask":  ("MASK",  {"tooltip": "Mask to refine (soft or hard)."}),
                "preset": (
                    ["balanced", "fast", "hair", "aggressive", "crf_heavy"],
                    {"default": "balanced",
                     "tooltip": "Picks sensible numeric defaults for every enabled stage. "
                                "Override with `advanced_overrides_json` if needed."},
                ),
                "auto_edge_lock": ("BOOLEAN", {
                    "default": True,
                    "tooltip": (
                        "Pin the mask to real image edges to stop bleeding into "
                        "the background. Force-enables guided_filter + edge_snap "
                        "with parameters tuned by `subject_class`. Recommended "
                        "for any face / garment / product / hair workflow."
                    ),
                }),
                "subject_class": (
                    ["general", "face", "hair", "garment", "object", "hard_surface"],
                    {"default": "general",
                     "tooltip": (
                        "Tunes auto_edge_lock for the dominant subject:\n"
                        "  general     — balanced edge protection\n"
                        "  face        — tight 2-3 px band, high snap, no morph dilate\n"
                        "  hair        — thin-recover ON, soft band, low snap\n"
                        "  garment     — medium band, medium snap, close holes\n"
                        "  object      — medium band, high snap, fill holes\n"
                        "  hard_surface— thin band, max snap, threshold > 0.5"),
                    },
                ),

                # 11 stage toggles (one widget each — these are the only knobs
                # most users touch).
                "enable_hole_fill":       ("BOOLEAN",                                      {"default": False, "tooltip": "Stage 1: fill holes inside the mask (eyes, mouths, textures the segmenter punched through)."}),
                "morph_op":               (["none", "close", "open", "dilate", "erode"],   {"default": "none", "tooltip": "Stage 2: morphology with a round brush. open removes specks, close fills slivers, dilate / erode grow / shrink."}),
                "enable_thin_recover":    ("BOOLEAN",                                      {"default": False, "tooltip": "Stage 3: bring back thin strands (hair, wire, grass) the segmenter cut off."}),
                "enable_joint_bilateral": ("BOOLEAN",                                      {"default": False, "tooltip": "Stage 4: edge-preserving smoothing guided by the image. Needs opencv-contrib-python; skipped without it."}),
                "enable_guided_filter":   ("BOOLEAN",                                      {"default": True, "tooltip": "Stage 5: guided filter - snaps the soft edge to colour edges in the image (fast, no model)."}),
                "enable_dense_crf":       ("BOOLEAN",                                      {"default": False, "tooltip": "Stage 6: DenseCRF boundary refinement (sharpest edges, slower). Needs pydensecrf; skipped without it."}),
                "enable_edge_snap":       ("BOOLEAN",                                      {"default": False, "tooltip": "Stage 7: pull the edge band toward image gradients - a cheap alternative to DenseCRF."}),
                "cascade_passes":         ("INT",   {"default": 0, "min": 0, "max": 5, "tooltip": "Extra refinement passes after stage 7: guided filter (plus joint bilateral / edge snap when on) again, radii halved each pass. 0 = none."}),
                "feather_sigma":          ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": "Blur the final soft edge (Gaussian sigma, pixels). 0 = off."}),
                "gamma":                  ("FLOAT", {"default": 1.0, "min": 0.1, "max": 5.0,  "step": 0.05, "tooltip": "Power curve on the soft alpha: above 1 thins semi-transparent edges, below 1 thickens them."}),
                "threshold":              ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0,  "step": 0.01, "tooltip": "Above 0: cut the result to a hard 0 / 1 mask at this value. 0 = keep it soft."}),

                # ── NEW power-user stages ──────────────────────────────
                "enable_domain_transform": ("BOOLEAN", {"default": False, "tooltip":
                    "Gastal & Oliveira (2011) Domain Transform RGB-edge "
                    "filter. Often sharper than guided filter on hair / "
                    "fine detail; much faster than DenseCRF. Requires "
                    "opencv-contrib-python (ximgproc)."}),
                "enable_color_decontaminate": ("BOOLEAN", {"default": False, "tooltip":
                    "Push alpha in the boundary band toward 0/1 using "
                    "local LAB-distance to fg/bg means. Fixes 'halo' "
                    "alpha bleed when bg has similar luminance."}),
                "enable_unsharp_alpha": ("BOOLEAN", {"default": False, "tooltip":
                    "Sharpen the soft alpha (α + amount·(α − gauss(α)))."}),
                "enable_anti_alias": ("BOOLEAN", {"default": False, "tooltip":
                    "Sub-pixel boundary smoothing (bilinear up 2× → soft "
                    "contrast → down)."}),
                "enable_chroma_lock": ("BOOLEAN", {"default": False, "tooltip":
                    "When fg/bg luminance is similar but chroma differs, "
                    "weight the boundary by LAB chroma gradient instead "
                    "of luma. Helps red-on-red, green-on-green, etc."}),
                "enable_speck_removal": ("BOOLEAN", {"default": False, "tooltip":
                    "Drop foreground components below `speck_min_area` "
                    "and fill background holes inside the subject."}),
                "enable_temporal_smooth": ("BOOLEAN", {"default": False, "tooltip":
                    "Bidirectional alpha EMA across the batch dim (for "
                    "VIDEO masks only). Removes flicker without lag."}),
            },
            "optional": {
                "advanced_overrides_json": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": (
                        "Optional JSON overriding any preset numeric. "
                        'Example: {"gf_radius":12, "jb_sigma_color":40, "crf_iterations":8}. '
                        "Recognised keys: hole_fill_threshold, morph_radius, "
                        "thin_threshold, thin_min_branch_len, thin_branch_dilate, "
                        "jb_diameter, jb_sigma_color, jb_sigma_space, gf_radius, "
                        "gf_epsilon, crf_iterations, crf_gauss_sxy, crf_bilateral_sxy, "
                        "crf_bilateral_srgb, edge_snap_strength, edge_snap_band, "
                        "dt_sigma_s, dt_sigma_r, decontam_band, decontam_strength, "
                        "unsharp_sigma, unsharp_amount, anti_alias_strength, "
                        "chroma_lock_strength, chroma_lock_band, speck_min_area, "
                        "speck_fill_holes_below, temporal_alpha, temporal_bidi, decontam_local, "
                        "temporal_flow (experimental: follow motion with optical flow)."
                    ),
                }),
                "enable_integrity_check": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Compute per-frame integrity stats on the refined mask "
                        "(coverage, abrupt drops, frame-to-frame jumps) and "
                        "append them to the `info` JSON. Adds negligible cost "
                        "for single frames; cheap for short clips."
                    ),
                }),
                "integrity_drop_threshold": ("FLOAT", {
                    "default": 0.40, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Relative coverage drop that flags a frame."}),
                "integrity_jump_threshold": ("FLOAT", {
                    "default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Relative frame-to-frame coverage jump that flags a frame."}),
                # L9.172 (A25 spec 46): appended LAST so saved widget values keep their slots
                "refine_region": (list(REFINE_REGIONS), {
                    "default": REFINE_REGIONS[0],
                    "tooltip": "everywhere: every stage works on the whole frame (as before). uncertain band only: "
                               "the per-frame stages (hole fill ... anti-alias) run on a crop around the band where "
                               "the INPUT mask is neither surely subject nor surely background, and only that band "
                               "may change; frames with no uncertain pixel are skipped (faster on clean mattes). "
                               "The finish stages (temporal smooth, feather, gamma, threshold) still apply to the "
                               "whole matte. info reports the band's share and the skipped frames."}),
                "uncertainty_band_px": ("INT", {
                    "default": 6, "min": 1, "max": 128, "step": 1,
                    "tooltip": "uncertain band only: half-width of the band around the mask edge, in pixels (the "
                               "edge is shrunk / grown by this much); a soft (feathered) edge widens it."}),
                "temporal_qc": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Add a temporal matte QC to info (clips): per frame the alpha change, how far the "
                               "boundary moved (px) and the share of semi-transparent pixels that changed by more "
                               "than 0.1, plus the 3 worst frames. Measured on the final soft alpha."}),
                # L9.398 M (appended last)
                "estimate_foreground": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Fill the foreground output with the estimated true colour of the subject in the "
                               "edge (blur fusion, Forte & Pitie 2021): a hair or motion-blur pixel is a mix of "
                               "subject and old background; this removes the old background from it. A few box "
                               "blurs per frame (CPU)."}),
                # L9.398 M (appended last)
                "protect_thin": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Never let a stage erase a thin structure the input mask has: threads, bead strings, "
                               "hair strands under about 4 px wide are put back after every other stage (guided "
                               "filter, opening, feather, threshold). The wide parts are refined as usual."}),
                # L9.429 wave 3 (owner 2026-12-04, Varanasi): foot-anchored scale + occluder subtract. APPENDED last;
                # at the defaults (scale 1, grow 0, no occluder) nothing runs and the outputs are byte-identical.
                "anchor_scale": ("FLOAT", {
                    "default": 1.0, "min": 0.25, "max": 4.0, "step": 0.01,
                    "tooltip": "Scale the finished mask about an anchor point - e.g. 1.15 for a character regenerated "
                               "15 % taller. The anchor (feet by default) stays put, so the feet do not slide. 1.0 = "
                               "off. Runs after every refine stage, on mask and alpha."}),
                "anchor_point": (list(_anchor_scale.ANCHOR_POINTS), {
                    "default": _anchor_scale.ANCHOR_POINTS[0],
                    "tooltip": "Where the scale is anchored, per frame: the bottom centre of that frame's mask (the "
                               "planted feet), the mask's centre, or a fixed point of the frame (anchor_x / "
                               "anchor_y). Only read when anchor_scale is not 1."}),
                "anchor_x": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.001,
                    "tooltip": "Custom anchor across the frame (0 = left edge, 1 = right edge). Read only with "
                               "anchor_point = custom."}),
                "anchor_y": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001,
                    "tooltip": "Custom anchor down the frame (0 = top, 1 = bottom). Read only with anchor_point = "
                               "custom."}),
                "anchor_mode": (list(_anchor_scale.ANCHOR_MODES), {
                    "default": _anchor_scale.ANCHOR_MODES[0],
                    "tooltip": "union = the original mask plus the scaled one (a regeneration region that covers both "
                               "the old and the new silhouette); scaled only = just the scaled mask (a shrink really "
                               "shrinks)."}),
                "anchor_grow_px": ("INT", {
                    "default": 0, "min": 0, "max": 256, "step": 1,
                    "tooltip": "Grow the (scaled / union) mask by this many pixels before the occluder is taken out - "
                               "headroom for the regeneration. 0 = no grow."}),
                "occluder_mask": ("MASK", {
                    "tooltip": "Optional: what stands in FRONT of the subject (another person, a prop). Subtracted "
                               "last, softly (mask x (1 - occluder)), so the scaled region never paints over it. One "
                               "frame or one per frame."}),
            },
        }

    # ── Preset table (used to populate stage numerics) ────────────────
    # Defaults for the new power-user stages — same for every preset
    # unless a preset overrides them below.
    _NEW_STAGE_DEFAULTS = {
        "dt_sigma_s": 30.0, "dt_sigma_r": 0.10,
        "decontam_band": 3, "decontam_strength": 0.5,
        "decontam_local": False,       # L9.383: local fg/bg colour means instead of image-wide ones
        "unsharp_sigma": 1.0, "unsharp_amount": 0.5,
        "anti_alias_strength": 0.5,
        "chroma_lock_strength": 0.5, "chroma_lock_band": 5,
        "speck_min_area": 32, "speck_fill_holes_below": 32,
        "temporal_alpha": 0.7, "temporal_bidi": True,
        "temporal_flow": False,        # L9.377 experimental: motion-compensate the EMA with optical flow
    }
    _PRESETS = {
        "balanced": {
            "hole_fill_threshold": 0.5,
            "morph_radius": 3,
            "thin_threshold": 0.5, "thin_min_branch_len": 8, "thin_branch_dilate": 2,
            "jb_diameter": 9, "jb_sigma_color": 25.0, "jb_sigma_space": 7.0,
            "gf_radius": 8, "gf_epsilon": 1e-4,
            "crf_iterations": 5, "crf_gauss_sxy": 3.0,
            "crf_bilateral_sxy": 50.0, "crf_bilateral_srgb": 13.0,
            "edge_snap_strength": 0.5, "edge_snap_band": 6,
        },
        "fast": {
            "hole_fill_threshold": 0.5,
            "morph_radius": 2,
            "thin_threshold": 0.5, "thin_min_branch_len": 12, "thin_branch_dilate": 1,
            "jb_diameter": 5, "jb_sigma_color": 15.0, "jb_sigma_space": 5.0,
            "gf_radius": 4, "gf_epsilon": 1e-3,
            "crf_iterations": 3, "crf_gauss_sxy": 2.0,
            "crf_bilateral_sxy": 30.0, "crf_bilateral_srgb": 10.0,
            "edge_snap_strength": 0.35, "edge_snap_band": 4,
        },
        "hair": {
            "hole_fill_threshold": 0.4,
            "morph_radius": 2,
            "thin_threshold": 0.35, "thin_min_branch_len": 4, "thin_branch_dilate": 1,
            "jb_diameter": 7, "jb_sigma_color": 20.0, "jb_sigma_space": 4.0,
            "gf_radius": 4, "gf_epsilon": 1e-5,
            "crf_iterations": 5, "crf_gauss_sxy": 2.0,
            "crf_bilateral_sxy": 40.0, "crf_bilateral_srgb": 8.0,
            "edge_snap_strength": 0.65, "edge_snap_band": 4,
        },
        "aggressive": {
            "hole_fill_threshold": 0.5,
            "morph_radius": 5,
            "thin_threshold": 0.5, "thin_min_branch_len": 6, "thin_branch_dilate": 3,
            "jb_diameter": 13, "jb_sigma_color": 40.0, "jb_sigma_space": 10.0,
            "gf_radius": 16, "gf_epsilon": 1e-4,
            "crf_iterations": 10, "crf_gauss_sxy": 4.0,
            "crf_bilateral_sxy": 70.0, "crf_bilateral_srgb": 15.0,
            "edge_snap_strength": 0.8, "edge_snap_band": 10,
        },
        "crf_heavy": {
            "hole_fill_threshold": 0.5,
            "morph_radius": 3,
            "thin_threshold": 0.5, "thin_min_branch_len": 8, "thin_branch_dilate": 2,
            "jb_diameter": 9, "jb_sigma_color": 25.0, "jb_sigma_space": 7.0,
            "gf_radius": 8, "gf_epsilon": 1e-4,
            "crf_iterations": 15, "crf_gauss_sxy": 3.0,
            "crf_bilateral_sxy": 60.0, "crf_bilateral_srgb": 13.0,
            "edge_snap_strength": 0.5, "edge_snap_band": 6,
        },
    }

    # -----------------------------------------------------------------
    # Subject-aware edge-lock overlays (only applied when auto_edge_lock=True)
    # Each entry layers ON TOP of the numeric preset and ALSO force-enables
    # the stages needed to physically pin the boundary to the image gradient.
    _SUBJECT_PROFILES = {
        "general": {
            "force": {"enable_guided_filter": True, "enable_edge_snap": True},
            "cfg":   {"gf_radius": 8,  "gf_epsilon": 1e-4,
                      "edge_snap_strength": 0.55, "edge_snap_band": 6},
            "morph": "keep",
        },
        "face": {
            "force": {"enable_guided_filter": True, "enable_edge_snap": True,
                      "enable_joint_bilateral": True},
            "cfg":   {"gf_radius": 6,  "gf_epsilon": 1e-5,
                      "jb_diameter": 7, "jb_sigma_color": 18.0, "jb_sigma_space": 5.0,
                      "edge_snap_strength": 0.75, "edge_snap_band": 3,
                      "feather_sigma_override": 0.6},
            "morph": "none",   # never dilate a face mask
        },
        "hair": {
            "force": {"enable_guided_filter": True, "enable_edge_snap": True,
                      "enable_thin_recover": True},
            "cfg":   {"gf_radius": 4,  "gf_epsilon": 1e-5,
                      "thin_threshold": 0.35, "thin_min_branch_len": 4,
                      "thin_branch_dilate": 1,
                      "edge_snap_strength": 0.5, "edge_snap_band": 5},
            "morph": "none",   # preserve thin strands
        },
        "garment": {
            "force": {"enable_guided_filter": True, "enable_edge_snap": True,
                      "enable_hole_fill": True},
            "cfg":   {"gf_radius": 10, "gf_epsilon": 1e-4,
                      "hole_fill_threshold": 0.5,
                      "edge_snap_strength": 0.6, "edge_snap_band": 5},
            "morph": "keep",
        },
        "object": {
            "force": {"enable_guided_filter": True, "enable_edge_snap": True,
                      "enable_hole_fill": True},
            "cfg":   {"gf_radius": 12, "gf_epsilon": 1e-4,
                      "hole_fill_threshold": 0.5,
                      "edge_snap_strength": 0.7, "edge_snap_band": 5},
            "morph": "close_if_none",
        },
        "hard_surface": {
            "force": {"enable_guided_filter": True, "enable_edge_snap": True},
            "cfg":   {"gf_radius": 6,  "gf_epsilon": 1e-5,
                      "edge_snap_strength": 0.9, "edge_snap_band": 2,
                      "threshold_override": 0.5},
            "morph": "none",
        },
    }

    # -----------------------------------------------------------------
    @classmethod
    def IS_CHANGED(cls, image, mask, preset, auto_edge_lock, subject_class,
                   enable_hole_fill, morph_op, enable_thin_recover,
                   enable_joint_bilateral, enable_guided_filter, enable_dense_crf,
                   enable_edge_snap, cascade_passes, feather_sigma, gamma,
                   threshold, enable_domain_transform=False,
                   enable_color_decontaminate=False, enable_unsharp_alpha=False,
                   enable_anti_alias=False, enable_chroma_lock=False,
                   enable_speck_removal=False, enable_temporal_smooth=False,
                   advanced_overrides_json="", enable_integrity_check=False,
                   integrity_drop_threshold=0.40, integrity_jump_threshold=0.15,
                   refine_region="everywhere", uncertainty_band_px=6, temporal_qc=False,
                   estimate_foreground=False, protect_thin=False, **kwargs):
        anchor_kw = {k: kwargs.pop(k) for k in _ANCHOR_KEYS if k in kwargs}  # hashed at the end, only when acting
        return hash_args_and_kwargs(
            image, mask, preset, auto_edge_lock, subject_class,
            enable_hole_fill, morph_op, enable_thin_recover,
            enable_joint_bilateral, enable_guided_filter, enable_dense_crf,
            enable_edge_snap, cascade_passes, feather_sigma, gamma, threshold,
            enable_domain_transform, enable_color_decontaminate,
            enable_unsharp_alpha, enable_anti_alias, enable_chroma_lock,
            enable_speck_removal, enable_temporal_smooth,
            advanced_overrides_json, enable_integrity_check,
            integrity_drop_threshold, integrity_jump_threshold, **kwargs,
            # L9.172: hashed only when not at their defaults, so an old save keeps its fingerprint
            **({"refine_region": refine_region, "uncertainty_band_px": uncertainty_band_px, "temporal_qc": temporal_qc}
               if (refine_region, int(uncertainty_band_px), bool(temporal_qc)) != ("everywhere", 6, False) else {}),
            # L9.398 M: hashed only when on, so an old save keeps its fingerprint
            **({"estimate_foreground": True} if bool(estimate_foreground) else {}),
            **({"protect_thin": True} if bool(protect_thin) else {}),
            # L9.429 wave 3: hashed only when they act, so an old save keeps its fingerprint
            **(anchor_kw if _anchor_scale.is_active(float(anchor_kw.get("anchor_scale", 1.0)),
                                                    int(anchor_kw.get("anchor_grow_px", 0)),
                                                    anchor_kw.get("occluder_mask")) else {}),
        )

    def execute(
        self,
        image, mask,
        preset,
        auto_edge_lock,
        subject_class,
        enable_hole_fill,
        morph_op,
        enable_thin_recover,
        enable_joint_bilateral,
        enable_guided_filter,
        enable_dense_crf,
        enable_edge_snap,
        cascade_passes,
        feather_sigma, gamma, threshold,
        enable_domain_transform=False,
        enable_color_decontaminate=False,
        enable_unsharp_alpha=False,
        enable_anti_alias=False,
        enable_chroma_lock=False,
        enable_speck_removal=False,
        enable_temporal_smooth=False,
        advanced_overrides_json="",
        enable_integrity_check: bool = False,
        integrity_drop_threshold: float = 0.40,
        integrity_jump_threshold: float = 0.15,
        refine_region: str = "everywhere",
        uncertainty_band_px: int = 6,
        temporal_qc: bool = False,
        estimate_foreground: bool = False,
        protect_thin: bool = False,
        anchor_scale: float = 1.0,
        anchor_point: str = _anchor_scale.ANCHOR_POINTS[0],
        anchor_x: float = 0.5,
        anchor_y: float = 1.0,
        anchor_mode: str = _anchor_scale.ANCHOR_MODES[0],
        anchor_grow_px: int = 0,
        occluder_mask=None,
    ):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("MaskRefineMEC expects IMAGE tensor [B,H,W,C]")
        if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
            raise ValueError("MaskRefineMEC expects MASK tensor [H,W] or [B,H,W]")
        with torch.no_grad():
            res = self._execute_impl(
                image, mask, preset, auto_edge_lock, subject_class,
                enable_hole_fill, morph_op, enable_thin_recover,
                enable_joint_bilateral, enable_guided_filter, enable_dense_crf,
                enable_edge_snap, cascade_passes, feather_sigma, gamma, threshold,
                enable_domain_transform, enable_color_decontaminate,
                enable_unsharp_alpha, enable_anti_alias, enable_chroma_lock,
                enable_speck_removal, enable_temporal_smooth,
                advanced_overrides_json, enable_integrity_check,
                integrity_drop_threshold, integrity_jump_threshold,
                refine_region, uncertainty_band_px, temporal_qc, protect_thin=bool(protect_thin),
            )
            if _anchor_scale.is_active(anchor_scale, anchor_grow_px, occluder_mask):
                res = self._anchor_scaled(res, image, anchor_scale, anchor_point, anchor_x, anchor_y, anchor_mode,
                                          anchor_grow_px, occluder_mask)
            res = tuple(res) + (self._foreground(image, res[1], bool(estimate_foreground)),)
        # L7.124: the Matte viewer in QC mode (plate + refined alpha + QC chips) - ui payload only, outputs unchanged
        try:
            from ..c2c_viewer.result import with_node_viewer
        except Exception:  # noqa: BLE001 - the viewer must never take the refiner down
            return res
        return with_node_viewer(res, image, res[1], mask, source="refine")

    @staticmethod
    def _anchor_scaled(res, image, scale, point, ax, ay, mode, grow_px, occluder):
        """L9.429 wave 3: the foot-anchored scale / union / grow / occluder subtract on mask and alpha; the preview
        re-made from the new alpha (image x alpha, as the refiner makes it) and the report added to info."""
        import json as _json
        out_t, alpha, preview, info = res
        kw = dict(scale=float(scale), point=str(point), ax=float(ax), ay=float(ay), mode=str(mode),
                  grow_px=int(grow_px), occluder=occluder)
        m2, rep = _anchor_scale.apply(_to_mask_bhw(out_t), **kw)
        a2, _ = _anchor_scale.apply(_to_mask_bhw(alpha), **kw)
        img_t = _to_image_bhwc(image)
        if img_t.shape[0] != a2.shape[0]:
            img_t = img_t[:1].expand(a2.shape[0], *img_t.shape[1:]) if img_t.shape[0] == 1 else img_t
        preview2 = (img_t.to(a2.device, a2.dtype) * a2.unsqueeze(-1)).clamp(0.0, 1.0) \
            if tuple(img_t.shape[:3]) == tuple(a2.shape) else preview
        try:
            payload = _json.loads(info)
            payload["anchor_scale"] = rep
            info = _json.dumps(payload, indent=2)
        except Exception:  # noqa: BLE001 - not JSON: leave it
            pass
        return (m2.to(out_t.dtype), a2.to(alpha.dtype), preview2, info)

    @staticmethod
    def _foreground(image, alpha, on: bool):
        """The appended foreground output (L9.398 M): the estimated edge colour when on, else the input image."""
        if not on:
            return image
        from ._foreground import estimate_foreground as _est
        a = alpha if alpha.dim() == 3 else alpha.unsqueeze(0)
        n = image.shape[0]
        out = []
        for i in range(n):
            _ic_check()  # L9.547: Stop within one frame
            ai = a[min(i, a.shape[0] - 1)].detach().float().cpu().numpy()
            out.append(torch.from_numpy(_est(image[i, ..., :3].detach().float().cpu().numpy(), ai)))
        fg = torch.stack(out).to(image.dtype)
        return fg if image.shape[-1] == 3 else torch.cat([fg, image[..., 3:]], -1)

    def _execute_impl(
        self,
        image, mask,
        preset,
        auto_edge_lock,
        subject_class,
        enable_hole_fill,
        morph_op,
        enable_thin_recover,
        enable_joint_bilateral,
        enable_guided_filter,
        enable_dense_crf,
        enable_edge_snap,
        cascade_passes,
        feather_sigma, gamma, threshold,
        enable_domain_transform=False,
        enable_color_decontaminate=False,
        enable_unsharp_alpha=False,
        enable_anti_alias=False,
        enable_chroma_lock=False,
        enable_speck_removal=False,
        enable_temporal_smooth=False,
        advanced_overrides_json="",
        enable_integrity_check: bool = False,
        integrity_drop_threshold: float = 0.40,
        integrity_jump_threshold: float = 0.15,
        refine_region: str = "everywhere",
        uncertainty_band_px: int = 6,
        temporal_qc: bool = False,
        protect_thin: bool = False,
    ):
        # Resolve preset → numerics, then layer JSON overrides on top.
        cfg = dict(self._PRESETS.get(preset, self._PRESETS["balanced"]))
        # New power-user stage defaults (presets can override per-key below)
        for _k, _v in self._NEW_STAGE_DEFAULTS.items():
            cfg.setdefault(_k, _v)
        overrides_ignored = _apply_overrides(advanced_overrides_json, cfg)

        # Subject-aware edge-lock: force-enable edge-pinning stages and
        # overlay subject-specific numerics on top of the preset.
        edge_lock_applied = None
        if auto_edge_lock:
            prof = self._SUBJECT_PROFILES.get(subject_class,
                                              self._SUBJECT_PROFILES["general"])
            cfg.update(prof["cfg"])
            # L9.261 (CNP-NODES-1 audit P1): the profile used to overwrite the chosen preset AND the user's JSON, so
            # 'preset' did nothing at the defaults. The profile still sits on the balanced base (balanced output is
            # unchanged); a preset's own differing values win over it, and the user's JSON wins over everything.
            _bal = self._PRESETS["balanced"]
            cfg.update({k: v for k, v in self._PRESETS.get(preset, _bal).items() if _bal.get(k) != v})
            _apply_overrides(advanced_overrides_json, cfg, quiet=True)
            for flag, val in prof["force"].items():
                # force-enable stages
                if flag == "enable_hole_fill":
                    enable_hole_fill = bool(val) or enable_hole_fill
                elif flag == "enable_thin_recover":
                    enable_thin_recover = bool(val) or enable_thin_recover
                elif flag == "enable_joint_bilateral":
                    enable_joint_bilateral = bool(val) or enable_joint_bilateral
                elif flag == "enable_guided_filter":
                    enable_guided_filter = bool(val) or enable_guided_filter
                elif flag == "enable_edge_snap":
                    enable_edge_snap = bool(val) or enable_edge_snap
            # Morphology override policy
            if prof["morph"] == "none":
                morph_op = "none"
            elif prof["morph"] == "close_if_none" and morph_op == "none":
                morph_op = "close"
            # Optional auto-overrides for feather / threshold
            if "feather_sigma_override" in cfg and feather_sigma == 0.0:
                feather_sigma = float(cfg["feather_sigma_override"])
            if "threshold_override" in cfg and threshold == 0.0:
                threshold = float(cfg["threshold_override"])
            edge_lock_applied = subject_class

        # Bind locals so the original pipeline body works unchanged.
        hole_fill_threshold = float(cfg["hole_fill_threshold"])
        morph_radius        = int(cfg["morph_radius"])
        thin_threshold      = float(cfg["thin_threshold"])
        thin_min_branch_len = int(cfg["thin_min_branch_len"])
        thin_branch_dilate  = int(cfg["thin_branch_dilate"])
        jb_diameter         = int(cfg["jb_diameter"])
        jb_sigma_color      = float(cfg["jb_sigma_color"])
        jb_sigma_space      = float(cfg["jb_sigma_space"])
        gf_radius           = int(cfg["gf_radius"])
        gf_epsilon          = float(cfg["gf_epsilon"])
        crf_iterations      = int(cfg["crf_iterations"])
        crf_gauss_sxy       = float(cfg["crf_gauss_sxy"])
        crf_bilateral_sxy   = float(cfg["crf_bilateral_sxy"])
        crf_bilateral_srgb  = float(cfg["crf_bilateral_srgb"])
        edge_snap_strength  = float(cfg["edge_snap_strength"])
        edge_snap_band      = int(cfg["edge_snap_band"])

        img_t = _to_image_bhwc(image)
        m_t = _to_mask_bhw(mask)
        img_t, m_t = _match_batch(img_t, m_t)

        ran: list[str] = []
        skipped: list[str] = []

        B = img_t.shape[0]
        out_np = np.zeros_like(m_t.cpu().numpy())

        def _stages(rgb, m, img_slice, rec):
            # the per-frame stage chain 1..8f, unchanged (L9.172: a closure so the uncertain-band mode runs the SAME
            # code on a crop); `rec` = record ran / skipped from this frame (frame 0 as before)
            # 1. hole fill
            if enable_hole_fill:
                if _HAS_SCIPY:
                    m = _hole_fill(m, float(hole_fill_threshold))
                    if rec:
                        ran.append("hole_fill")
                elif rec:
                    skipped.append("hole_fill(missing:scipy)")

            # 2. morphology
            if morph_op != "none":
                if _CV2:
                    m = _morphology(m, morph_op, int(morph_radius))
                    if rec:
                        ran.append(f"morph_{morph_op}_r{int(morph_radius)}")
                elif rec:
                    skipped.append("morphology(missing:cv2)")

            # 3. thin recover
            if enable_thin_recover:
                if _HAS_SKIMAGE and _HAS_SCIPY:
                    m = _thin_structure_recover(m, float(thin_threshold),
                                                int(thin_min_branch_len),
                                                int(thin_branch_dilate))
                    if rec:
                        ran.append("thin_recover")
                elif rec:
                    skipped.append("thin_recover(missing:skimage/scipy)")

            # 4. joint bilateral
            if enable_joint_bilateral:
                if _CV2:
                    m = _joint_bilateral(m, rgb, int(jb_diameter),
                                         float(jb_sigma_color), float(jb_sigma_space))
                    if rec:
                        ran.append("joint_bilateral" + ("(ximg)" if _HAS_XIMG else "(fallback)"))
                elif rec:
                    skipped.append("joint_bilateral(missing:cv2)")

            # 5. guided filter (torch — always available)
            if enable_guided_filter:
                It = img_slice.permute(0, 3, 1, 2).contiguous()
                mt = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(It.device, dtype=It.dtype)
                gf = _guided_filter_torch(It, mt, int(gf_radius), float(gf_epsilon))
                m = gf.squeeze().cpu().numpy().clip(0.0, 1.0)
                if rec:
                    ran.append("guided_filter")

            # 6. dense CRF
            if enable_dense_crf:
                if _HAS_CRF:
                    m = _dense_crf(rgb, m, int(crf_iterations),
                                   float(crf_gauss_sxy),
                                   float(crf_bilateral_sxy),
                                   float(crf_bilateral_srgb))
                    if rec:
                        ran.append("dense_crf")
                elif rec:
                    skipped.append("dense_crf(missing:pydensecrf)")

            # 7. edge snap
            if enable_edge_snap:
                m = _edge_snap(m, rgb, float(edge_snap_strength), int(edge_snap_band))
                if rec:
                    ran.append("edge_snap")

            # 8. cascade passes (shrinking radii)
            for cp in range(int(cascade_passes)):
                # Radii shrink each pass; eps and band scale similarly.
                shrink = 0.5 ** cp
                r_g = max(2, int(round(int(gf_radius) * shrink)))
                if enable_joint_bilateral and _CV2:
                    m = _joint_bilateral(m, rgb,
                                         max(3, int(jb_diameter * shrink) | 1),
                                         float(jb_sigma_color),
                                         float(jb_sigma_space) * shrink)
                It = img_slice.permute(0, 3, 1, 2).contiguous()
                mt = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(It.device, dtype=It.dtype)
                gf = _guided_filter_torch(It, mt, r_g, float(gf_epsilon))
                m = gf.squeeze().cpu().numpy().clip(0.0, 1.0)
                if enable_edge_snap:
                    m = _edge_snap(m, rgb,
                                   float(edge_snap_strength) * shrink,
                                   max(2, int(edge_snap_band * shrink)))
                if rec and cp == 0:
                    ran.append(f"cascade_x{int(cascade_passes)}")

            # 8a. NEW: Domain Transform (sharper than guided on hair)
            if enable_domain_transform:
                if _CV2 and _HAS_XIMG:
                    _domain_transform.last_error = None
                    m = _domain_transform(m, rgb,
                                           float(cfg["dt_sigma_s"]),
                                           float(cfg["dt_sigma_r"]))
                    if rec:
                        if _domain_transform.last_error:
                            skipped.append(f"domain_transform(error: {_domain_transform.last_error})")
                        else:
                            ran.append("domain_transform")
                elif rec:
                    skipped.append("domain_transform(missing:cv2.ximgproc)")

            # 8b. NEW: colour decontamination at boundary
            if enable_color_decontaminate:
                if _CV2 and _HAS_SCIPY:
                    m = _color_decontaminate(m, rgb,
                                              int(cfg["decontam_band"]),
                                              float(cfg["decontam_strength"]),
                                              local=bool(cfg.get("decontam_local", False)))
                    if rec:
                        ran.append("color_decontaminate" + ("(local)" if cfg.get("decontam_local") else ""))
                elif rec:
                    skipped.append("color_decontaminate(missing:cv2/scipy)")

            # 8c. NEW: speck / hole cleanup
            if enable_speck_removal:
                if _HAS_SCIPY:
                    m = _speck_removal(m,
                                        int(cfg["speck_min_area"]),
                                        int(cfg["speck_fill_holes_below"]))
                    if rec:
                        ran.append("speck_removal")
                elif rec:
                    skipped.append("speck_removal(missing:scipy)")

            # 8d. NEW: chroma-gradient edge lock
            if enable_chroma_lock:
                if _CV2:
                    m = _chroma_lock(m, rgb,
                                      float(cfg["chroma_lock_strength"]),
                                      int(cfg["chroma_lock_band"]))
                    if rec:
                        ran.append("chroma_lock")
                elif rec:
                    skipped.append("chroma_lock(missing:cv2)")

            # 8e. NEW: alpha unsharp
            if enable_unsharp_alpha:
                if _CV2:
                    m = _unsharp_alpha(m,
                                        float(cfg["unsharp_sigma"]),
                                        float(cfg["unsharp_amount"]))
                    if rec:
                        ran.append("unsharp_alpha")
                elif rec:
                    skipped.append("unsharp_alpha(missing:cv2)")

            # 8f. NEW: subpixel anti-alias
            if enable_anti_alias:
                if _CV2:
                    m = _anti_alias(m, float(cfg["anti_alias_strength"]))
                    if rec:
                        ran.append("anti_alias")
                elif rec:
                    skipped.append("anti_alias(missing:cv2)")
            return m

        # L9.172 (A25 spec 46.1): "uncertain band only" refines a crop around the band where the INPUT matte is
        # neither definite subject nor definite background (ported AusBoss trimap rule, _uncertainty.py) and changes
        # only the band; frames with no uncertain pixel are skipped
        if str(refine_region) not in REFINE_REGIONS:
            raise ValueError(f"MaskRefineMEC: refine_region must be one of {', '.join(REFINE_REGIONS)}, "
                             f"not {refine_region!r}.")
        band_mode = str(refine_region) == REFINE_REGIONS[1]
        unc_np, unc_frac, crop_fracs, frames_certain = None, 0.0, [], 0
        if band_mode:
            from ._uncertainty import uncertain_band
            unc_t = uncertain_band(m_t, int(uncertainty_band_px))
            unc_frac = float(unc_t.float().mean().item())
            unc_np = unc_t.cpu().numpy()
            margin = 3 * max(int(gf_radius), int(jb_diameter), int(edge_snap_band), int(cfg["decontam_band"]),
                             int(cfg["chroma_lock_band"]), int(uncertainty_band_px), 8)
        recorded = False
        for b in range(B):
            _ic_check()  # L9.547: Stop within one frame
            rgb = img_t[b].cpu().numpy()
            m = m_t[b].cpu().numpy()
            if not band_mode:
                out_np[b] = _stages(rgb, m, img_t[b:b + 1], b == 0)
                continue
            u = unc_np[b]
            if not u.any():
                out_np[b] = m
                frames_certain += 1
                continue
            Hf, Wf = u.shape
            ys, xs = np.nonzero(u)
            y0, y1 = max(0, int(ys.min()) - margin), min(Hf, int(ys.max()) + 1 + margin)
            x0, x1 = max(0, int(xs.min()) - margin), min(Wf, int(xs.max()) + 1 + margin)
            crop_fracs.append(((y1 - y0) * (x1 - x0)) / float(Hf * Wf))
            sub = _stages(np.ascontiguousarray(rgb[y0:y1, x0:x1]), np.ascontiguousarray(m[y0:y1, x0:x1]),
                          img_t[b:b + 1, y0:y1, x0:x1], not recorded)
            recorded = True
            res = m.copy()
            res[y0:y1, x0:x1] = np.where(u[y0:y1, x0:x1], sub, m[y0:y1, x0:x1])
            out_np[b] = res

        out_t = torch.from_numpy(out_np).to(m_t.device, dtype=torch.float32)

        # 8g. NEW: temporal EMA across batch (video flicker)
        if enable_temporal_smooth and out_t.shape[0] > 1:
            _flow_on = bool(cfg.get("temporal_flow", False))
            try:
                out_t = _temporal_smooth(out_t,
                                          float(cfg["temporal_alpha"]),
                                          bool(cfg["temporal_bidi"]),
                                          images=img_t if _flow_on else None)
            except ImportError:                                   # no cv2: say so, smooth without flow
                _flow_on = False
                out_t = _temporal_smooth(out_t, float(cfg["temporal_alpha"]), bool(cfg["temporal_bidi"]))
            ran.append(f"temporal_smooth(a={float(cfg['temporal_alpha']):.2f}"
                       f"{', flow' if _flow_on else ''})")

        # 9. feather (torch, batched)
        if feather_sigma > 0:
            out_t = _feather(out_t, float(feather_sigma))
            ran.append(f"feather_s{float(feather_sigma):.2f}")

        # 10. gamma
        if abs(float(gamma) - 1.0) > 1e-6:
            out_t = out_t.clamp(0.0, 1.0).pow(float(gamma))
            ran.append(f"gamma_{float(gamma):.2f}")

        # 10b. L9.398 M: put back the input's thin structures that a stage erased
        if protect_thin:
            thin = _thin_parts(m_t.to(out_t.device, out_t.dtype))
            if thin.shape == out_t.shape:
                out_t = torch.maximum(out_t, thin)
                ran.append("protect_thin")

        alpha = out_t.clone()

        # 11. threshold
        if threshold > 0:
            out_t = (out_t >= float(threshold)).float()
            ran.append(f"threshold@{float(threshold):.2f}")

        # Preview = image * alpha (B,H,W,3).
        preview = (img_t * alpha.unsqueeze(-1)).clamp(0.0, 1.0)

        import json as _json
        info_payload = {
            "ran": ran,
            "skipped": skipped,
            "auto_edge_lock": edge_lock_applied,
            "deps": {
                "cv2": _CV2,
                "cv2.ximgproc": _HAS_XIMG,
                "scipy": _HAS_SCIPY,
                "skimage": _HAS_SKIMAGE,
                "pydensecrf": _HAS_CRF,
            },
            "input_shape": list(m_t.shape),
            "output_shape": list(out_t.shape),
            "input_sum": float(m_t.sum().item()),
            "output_sum": float(out_t.sum().item()),
        }

        if enable_integrity_check:
            try:
                from .temporal_node import compute_integrity
                _mask_for_integrity = out_t if out_t.dim() == 3 else out_t.unsqueeze(0)
                integ = compute_integrity(
                    _mask_for_integrity,
                    drop_threshold=float(integrity_drop_threshold),
                    jump_threshold=float(integrity_jump_threshold),
                )
                info_payload["integrity"] = integ
                try:
                    from .integrity_bridge import publish as _integrity_publish
                    extra = {}
                    frames_arr = integ.get("frames", [])
                    if isinstance(frames_arr, list) and frames_arr:
                        extra["area"] = [float(f.get("area", 0.0)) for f in frames_arr]
                        extra["centroid_dx"] = [float(f.get("centroid_delta", 0.0)) for f in frames_arr]
                        extra["iou_prev"] = [float(f.get("iou_prev", 1.0)) for f in frames_arr]
                    _integrity_publish("MaskRefineMEC", integ, extra)
                except Exception:
                    pass
            except Exception as _e:  # pragma: no cover - defensive
                info_payload["integrity_error"] = str(_e)

        if band_mode:                                    # L9.172: only when the band mode ran
            info_payload["uncertainty"] = {
                "band_px": int(uncertainty_band_px),
                "uncertain_fraction": round(unc_frac, 5),
                "frames_skipped": int(frames_certain),
                "crop_fraction": round(float(np.mean(crop_fracs)), 5) if crop_fracs else 0.0,
                "note": "finish stages (temporal smooth, feather, gamma, threshold) apply to the whole matte",
            }
        if temporal_qc:                                  # L9.172 (A25 spec 46.2)
            info_payload["temporal_qc"] = temporal_matte_qc(alpha)

        if overrides_ignored:
            info_payload["overrides_ignored"] = overrides_ignored
        info = _json.dumps(info_payload, indent=2)

        return (out_t, alpha, preview, info)


NODE_CLASS_MAPPINGS = {"MaskRefineMEC": MaskRefineMEC}
# L9.172 (A25): inputs appended after the A28 pin (read by tests/test_a28_cnp_a_layout.py)
APPENDED_AFTER_A28 = ("refine_region", "uncertainty_band_px", "temporal_qc", "estimate_foreground",
                      "protect_thin") + _ANCHOR_KEYS          # L9.429 wave 3
NODE_DISPLAY_NAME_MAPPINGS = {"MaskRefineMEC": "Mask Refiner"}


# A28 (ORDERS 29, docs/audit/A28/PARAM_CNP_A.md "MaskRefineMEC"): which controls show when, read by js/_c2c_node_layout.js.
# Display only: every input keeps its name, order, type and default, is saved and reaches the node's function as before.
try:
    from .._layout_decl import declare_layout, merge, sections
except ImportError:  # pragma: no cover - loaded outside the pack
    declare_layout = None
if declare_layout is not None:
    declare_layout(MaskRefineMEC, merge(
        sections(Stages=["enable_hole_fill", "morph_op", "enable_thin_recover", "enable_joint_bilateral",
                         "enable_guided_filter", "enable_dense_crf", "enable_edge_snap"],
                 Finish=["cascade_passes", "feather_sigma", "gamma", "threshold"],
                 Power_stages=["enable_domain_transform", "enable_color_decontaminate", "enable_unsharp_alpha",
                               "enable_anti_alias", "enable_chroma_lock", "enable_speck_removal",
                               "enable_temporal_smooth", "advanced_overrides_json"],
                 Integrity=["enable_integrity_check", "integrity_drop_threshold", "integrity_jump_threshold"],
                 Uncertainty_QC=["refine_region", "uncertainty_band_px", "temporal_qc"],
                 Foreground=["estimate_foreground"],
                 Thin=["protect_thin"],
                 Anchor_scale=["anchor_scale", "anchor_point", "anchor_x", "anchor_y", "anchor_mode",
                               "anchor_grow_px"]),
        {"subject_class": {"c2c_show_if": {"auto_edge_lock": [True]}},          # read only with the lock (:822-823)
         "integrity_drop_threshold": {"c2c_show_if": {"enable_integrity_check": [True]}},
         "integrity_jump_threshold": {"c2c_show_if": {"enable_integrity_check": [True]}},
         "uncertainty_band_px": {"c2c_show_if": {"refine_region": ["uncertain band only"]}},
         # L9.429 wave 3: the custom anchor only with anchor_point = custom
         "anchor_x": {"c2c_show_if": {"anchor_point": [_anchor_scale.ANCHOR_POINTS[2]]}},
         "anchor_y": {"c2c_show_if": {"anchor_point": [_anchor_scale.ANCHOR_POINTS[2]]}}},
    ))
