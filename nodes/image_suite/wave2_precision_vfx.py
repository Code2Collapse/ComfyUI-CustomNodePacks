"""
L9.589 Wave 2: VFX Precision Image Pack (C2C/Image).

Nodes:
- RealignToSourceC2C ("Realign to Source (C2C)")
- KeepDetailC2C      ("Keep Detail (C2C)")
- ColorMatchC2C      ("Color Match (C2C)")
- ImageToolboxC2C    ("Image Toolbox (C2C)")

# PORTED FROM / inspired by ComfyUI-AusBoss (MIT) — upgraded for HDR float32,
# [B,H,W,C] video batches, masked context estimation, and per-frame interrupts.
"""

from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import logging
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from ._common import check_interrupt

_LOG = logging.getLogger(__name__)


def _match_batch(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n = max(a.shape[0], b.shape[0])
    if a.shape[0] < n:
        a = a.expand(n, -1, -1, -1) if a.shape[0] == 1 else torch.cat([a, a[-1:].expand(n - a.shape[0], -1, -1, -1)], dim=0)
    if b.shape[0] < n:
        b = b.expand(n, -1, -1, -1) if b.shape[0] == 1 else torch.cat([b, b[-1:].expand(n - b.shape[0], -1, -1, -1)], dim=0)
    return a, b


def _prep_mask(mask: Optional[torch.Tensor], b: int, h: int, w: int, device: torch.device) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    m = mask.to(device=device, dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.shape[0] == 1 and b > 1:
        m = m.expand(b, -1, -1)
    elif m.shape[0] < b:
        m = torch.cat([m, m[-1:].expand(b - m.shape[0], -1, -1)], dim=0)
    elif b > 1:
        m = m[:b]                          # L9.657: extra masks crashed. (b == 1 still broadcasts over many masks.)
    if m.shape[1:] != (h, w):
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
    return m.clamp(0.0, 1.0)


def _to_luma_f32(hwc: np.ndarray) -> np.ndarray:
    """Pure 32-bit float Rec.709 luminance (zero 8-bit quantization; HDR-safe log-compressed for ECC)."""
    rgb = np.maximum(hwc[:, :, :3].astype(np.float32, copy=False), 0.0)
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    return np.log1p(luma).astype(np.float32, copy=False)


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


def _gaussian_blur_bchw(x: torch.Tensor, radius: float) -> torch.Tensor:
    r = max(0.5, float(radius))
    k = max(3, int(round(r * 3.0)) * 2 + 1)
    sigma = max(0.5, r)
    coords = torch.arange(k, dtype=torch.float32, device=x.device) - (k - 1) / 2.0
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d = g1d / g1d.sum()
    c = x.shape[1]
    pad = k // 2
    kx = g1d.view(1, 1, 1, k).expand(c, 1, 1, k)
    ky = g1d.view(1, 1, k, 1).expand(c, 1, k, 1)
    out = F.conv2d(_pad_reflect(x, (pad, pad, 0, 0)), kx, groups=c)
    out = F.conv2d(_pad_reflect(out, (0, 0, pad, pad)), ky, groups=c)
    return out


# =====================================================================================================================
# L9.627 shared machinery (ColorMatchC2C / KeepDetailC2C upgrade). Design: docs/design/L9.627/README.md (workspace).
# Everything below is pure torch, device-agnostic and HDR-safe (no [0, 1] clamp unless the node's clamp option is on).
# The legacy code paths above/below are untouched: new code runs only for new methods/modes or non-default new inputs.
# =====================================================================================================================

_LUMA_W = (0.2126, 0.7152, 0.0722)
_CM_LEGACY_METHODS = ("mkl", "reinhard_lab", "hm", "linear_gain_offset")
_CM_METHODS = _CM_LEGACY_METHODS + ("kept_edit_drift", "hm_oklab_hdr", "zones_smh", "guided_relight", "uv_correspondence")
_KD_LEGACY_MODES = ("gaussian_highpass", "luma_highpass", "wavelet_2band")
_KD_MODES = _KD_LEGACY_MODES + ("linear_ratio_luma", "linear_ratio_color", "skin_texture_match")


def _srgb_to_linear_ext(x: torch.Tensor) -> torch.Tensor:
    """IEC 61966-2-1 decode, sign-preserving below 0 and the power branch continued above 1 (no clamp)."""
    a = x.abs()
    lin = torch.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return torch.copysign(lin, x)


def _linear_to_srgb_ext(x: torch.Tensor) -> torch.Tensor:
    a = x.abs()
    enc = torch.where(a <= 0.0031308, a * 12.92, 1.055 * a.clamp_min(1e-12) ** (1.0 / 2.4) - 0.055)
    return torch.copysign(enc, x)


# OKLab: Bjorn Ottosson 2020, "A perceptual color space for image processing" (bottosson.github.io/posts/oklab).
# Signed cube root, so negative (out-of-gamut) and > 1 (HDR) values round-trip.
_OK_M1 = torch.tensor([[0.4122214708, 0.5363325363, 0.0514459929],
                       [0.2119034982, 0.6806995451, 0.1073969566],
                       [0.0883024619, 0.2817188376, 0.6299787005]], dtype=torch.float64)
_OK_M2 = torch.tensor([[0.2104542553, 0.7936177850, -0.0040720468],
                       [1.9779984951, -2.4285922050, 0.4505937099],
                       [0.0259040371, 0.7827717662, -0.8086757660]], dtype=torch.float64)
_OK_M1_INV = torch.linalg.inv(_OK_M1)
_OK_M2_INV = torch.linalg.inv(_OK_M2)
# CIELAB (D65) for the reinhard_lab HDR residual and its torch port; same constants as sRGB/IEC + CIE 15.
_XYZ_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=torch.float64)
_XYZ_M_INV = torch.linalg.inv(_XYZ_M)
_D65_WHITE = (0.95047, 1.0, 1.08883)
_LAB_DELTA = 6.0 / 29.0


def _mat(m: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return m.to(device=like.device, dtype=like.dtype)


def _apply3(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """x[..., 3] @ m.T as elementwise multiply-adds: exact float32 on every device (a CUDA matmul may run in TF32,
    ~1e-3 relative error, which would break HDR round trips)."""
    m = m.tolist()
    x0, x1, x2 = x[..., 0], x[..., 1], x[..., 2]
    return torch.stack([x0 * r[0] + x1 * r[1] + x2 * r[2] for r in m], dim=-1)


def _cbrt(x: torch.Tensor) -> torch.Tensor:
    return torch.copysign(x.abs().pow(1.0 / 3.0), x)


def _lin_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    return _apply3(_cbrt(_apply3(rgb, _OK_M1)), _OK_M2)


def _oklab_to_lin(lab: torch.Tensor) -> torch.Tensor:
    return _apply3(_apply3(lab, _OK_M2_INV) ** 3, _OK_M1_INV)


def _ok(x_disp: torch.Tensor) -> torch.Tensor:
    return _lin_to_oklab(_srgb_to_linear_ext(x_disp))


def _from_ok(lab: torch.Tensor) -> torch.Tensor:
    return _linear_to_srgb_ext(_oklab_to_lin(lab))


def _lab_ext(x_disp: torch.Tensor) -> torch.Tensor:
    """Display RGB -> CIELAB (L 0..100 at white) without any clip: extended sRGB curve, linear CIE branch below
    delta^3 (also for negatives), signed cube root above."""
    xyz = _apply3(_srgb_to_linear_ext(x_disp), _XYZ_M)
    xyz = xyz / x_disp.new_tensor(_D65_WHITE)
    f = torch.where(xyz > _LAB_DELTA ** 3, _cbrt(xyz), xyz / (3.0 * _LAB_DELTA ** 2) + 4.0 / 29.0)
    fx, fy, fz = f.unbind(-1)
    return torch.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=-1)


def _lab_ext_inv(lab: torch.Tensor) -> torch.Tensor:
    L, a, b = lab.unbind(-1)
    fy = (L + 16.0) / 116.0
    f = torch.stack([fy + a / 500.0, fy, fy - b / 200.0], dim=-1)
    xyz = torch.where(f > _LAB_DELTA, f ** 3, 3.0 * _LAB_DELTA ** 2 * (f - 4.0 / 29.0)) * lab.new_tensor(_D65_WHITE)
    return _linear_to_srgb_ext(_apply3(xyz, _XYZ_M_INV))


# PORTED FROM: https://github.com/ausboss/ComfyUI-AusBoss (MIT) — nodes/_detail_helpers.py `_box`, `_gaussian`,
# `_box_radius`, `_guided` (self-guided filter after He, Sun, Tang, "Guided Image Filtering", ECCV 2010) and
# EDGE_STEP. Generalised here to a separate guide I and input p (the HDR-capped guide, R9) and a fast subsampled
# variant (He & Sun 2015, "Fast Guided Filter", arXiv:1505.00996).
_EDGE_STEP = 0.15
_LIGHT_FLOOR = 2e-3
_HUE_KEEP = 1e-6
_GUIDE_CAP = 5.91  # display-space value of linear 64 (R9): brighter edges behave like 64 in the edge-safe guide


def _box(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return x
    size = 2 * radius + 1
    x = F.avg_pool2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), (1, size), stride=1)
    return F.avg_pool2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), (size, 1), stride=1)


def _gauss_rep(x: torch.Tensor, sigma: float) -> torch.Tensor:
    sigma = max(float(sigma), 0.5)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    radius = min(radius, max(1, min(x.shape[-2:]) - 1))
    taps = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-(taps ** 2) / (2.0 * sigma * sigma))
    k = k / k.sum()
    c = int(x.shape[1])
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def _gauss_fast(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian; for sigma > 12 it runs on an area-downsampled copy (keeps 4K x large sigma tractable)."""
    if sigma <= 12.0:
        return _gauss_rep(x, sigma)
    f = max(2, int(sigma // 6))
    h, w = x.shape[-2:]
    small = F.interpolate(x, size=(max(1, -(-h // f)), max(1, -(-w // f))), mode="area")
    small = _gauss_rep(small, sigma / f)
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)


def _box_radius(sigma: float) -> int:
    return max(1, round(math.sqrt(3.0 * float(sigma) ** 2 + 0.25) - 0.5))


def _guided(guide: torch.Tensor, p: torch.Tensor, radius: int, eps: float) -> torch.Tensor:
    m_i = _box(guide, radius)
    m_p = _box(p, radius)
    cov = _box(guide * p, radius) - m_i * m_p
    var = (_box(guide * guide, radius) - m_i * m_i).clamp_min(0.0)
    a = cov / (var + eps)
    b = m_p - a * m_i
    return _box(a, radius) * guide + _box(b, radius)


def _fast_guided(guide: torch.Tensor, p: torch.Tensor, radius: float, eps: float) -> torch.Tensor:
    r = max(1, int(round(radius)))
    s = max(1, r // 8)
    if s <= 1:
        return _guided(guide, p, r, eps)
    h, w = guide.shape[-2:]
    hs, ws = max(1, -(-h // s)), max(1, -(-w // s))
    gs = F.interpolate(guide, size=(hs, ws), mode="area")
    ps = F.interpolate(p, size=(hs, ws), mode="area")
    rs = max(1, int(round(r / s)))
    m_i, m_p = _box(gs, rs), _box(ps, rs)
    cov = _box(gs * ps, rs) - m_i * m_p
    var = (_box(gs * gs, rs) - m_i * m_i).clamp_min(0.0)
    a = cov / (var + eps)
    b = m_p - a * m_i
    a_up = F.interpolate(_box(a, rs), size=(h, w), mode="bilinear", align_corners=False)
    b_up = F.interpolate(_box(b, rs), size=(h, w), mode="bilinear", align_corners=False)
    return a_up * guide + b_up


def _edge_safe_smooth(curved: torch.Tensor, sigma: float) -> torch.Tensor:
    """Self-guided base on display-curved values (AusBoss base_light edge_safe), HDR guide capped (R9)."""
    return _guided(curved.clamp(max=_GUIDE_CAP), curved, _box_radius(sigma), _EDGE_STEP ** 2)


_Q_MAX = 1 << 20


def _subsample(v: torch.Tensor, limit: int = _Q_MAX) -> torch.Tensor:
    v = v.reshape(-1)
    n = v.numel()
    if n > limit:
        v = v[:: -(-n // limit)]
    return v


def _quantiles(v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    v = _subsample(v).float()
    return torch.quantile(v, q.to(device=v.device, dtype=v.dtype))


def _strictly_increasing(xp: torch.Tensor) -> torch.Tensor:
    xp = torch.cummax(xp, dim=0).values
    span = (xp[-1] - xp[0]).abs().clamp_min(1e-6)
    return xp + torch.arange(xp.numel(), device=xp.device, dtype=xp.dtype) * (span * 1e-7)


def _interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor, slope_lo=None, slope_hi=None) -> torch.Tensor:
    """np.interp in torch (clamping ends) or with linear tails when slopes are given."""
    shape = x.shape
    xf = x.reshape(-1).contiguous()
    xp = xp.contiguous()
    k = xp.numel()
    idx = torch.searchsorted(xp, xf).clamp(1, k - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    y0, y1 = fp[idx - 1], fp[idx]
    t = ((xf - x0) / (x1 - x0).clamp_min(1e-12)).clamp(0.0, 1.0)
    y = y0 + t * (y1 - y0)
    if slope_lo is None:
        y = torch.where(xf < xp[0], fp[0], y)
        y = torch.where(xf > xp[-1], fp[-1], y)
    else:
        y = torch.where(xf < xp[0], fp[0] + (xf - xp[0]) * slope_lo, y)
        y = torch.where(xf > xp[-1], fp[-1] + (xf - xp[-1]) * slope_hi, y)
    return y.reshape(shape)


def _tail_slope(dy: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
    return torch.where(dx.abs() > 1e-9, dy / dx.abs().clamp_min(1e-9) * torch.sign(dx), torch.ones_like(dy)).clamp(0.25, 4.0)


def _chunk_frames(h: int, w: int) -> int:
    env = os.environ.get("C2C_IMAGE_CHUNK", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    mp = (h * w) / 1e6
    return 8 if mp <= 1.0 else (4 if mp <= 4.2 else 2)


def _compute_device(t: torch.Tensor) -> torch.device:
    """Input device if it is already a GPU; else ComfyUI's torch device when ComfyUI is running (GPU when present).
    comfy.model_management is only consulted when ComfyUI already loaded it (never imported from here)."""
    if t.device.type != "cpu":
        return t.device
    mm = sys.modules.get("comfy.model_management")
    if mm is not None and hasattr(mm, "get_torch_device"):
        try:
            dev = mm.get_torch_device()
            return dev if isinstance(dev, torch.device) else torch.device(dev)
        except Exception:
            return t.device
    return t.device


def _take(x: Optional[torch.Tensor], start: int, end: int, dev) -> Optional[torch.Tensor]:
    """Frames start..end-1 by index; frame k uses min(k, B-1) (B=1 broadcasts, shorter batches repeat their last
    frame — the same rule as _match_batch / _prep_mask). Never materialises the whole expanded batch."""
    if x is None:
        return None
    idx = torch.arange(start, end).clamp_max(x.shape[0] - 1).to(x.device)
    return x.index_select(0, idx).to(device=dev, dtype=torch.float32)


def _resize_bhwc(x: torch.Tensor, h: int, w: int, mode: str = "bilinear") -> torch.Tensor:
    if x.shape[1:3] == (h, w):
        return x
    kw = {} if mode == "area" else {"align_corners": False}
    return F.interpolate(x.permute(0, 3, 1, 2), size=(h, w), mode=mode, **kw).permute(0, 2, 3, 1)


def _mask_chunk(mask: Optional[torch.Tensor], start: int, end: int, h: int, w: int, dev) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    m = mask if mask.ndim == 3 else mask.unsqueeze(0)
    m = _take(m, start, end, dev)
    if m.shape[1:] != (h, w):
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
    return m.clamp(0.0, 1.0)


def _ema(state: Dict[str, torch.Tensor], key: str, value: torch.Tensor, alpha: float) -> torch.Tensor:
    """Bias-corrected EMA, carried across chunks in frame order: m_k = a*m_{k-1} + (1-a)*x_k (m_-1 = 0),
    s_k = m_k / (1 - a^(k+1)). s_0 = x_0 as with a plain EMA, but early frames are averaged evenly instead of the
    first frame dominating the start of a clip (Kingma & Ba 2015, Adam bias correction)."""
    if alpha <= 0.0:
        return value
    prev = state.get(key)
    k = state.get(key + "#k", 0)
    m = (1.0 - alpha) * value if prev is None else alpha * prev + (1.0 - alpha) * value
    state[key] = m
    state[key + "#k"] = k + 1
    return m / (1.0 - alpha ** (k + 1))


def _sample(x: torch.Tensor, sel: Optional[torch.Tensor]) -> torch.Tensor:
    return x[sel] if sel is not None else x.reshape(-1, x.shape[-1])


def _sample_ref(r: torch.Tensor, sel: Optional[torch.Tensor]) -> torch.Tensor:
    if sel is not None and r.shape[:2] == sel.shape:
        return r[sel]
    return r.reshape(-1, r.shape[-1])


def _luma_disp(x: torch.Tensor) -> torch.Tensor:
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def _luminance(lin: torch.Tensor) -> torch.Tensor:
    return (lin[..., :3] * lin.new_tensor(_LUMA_W)).sum(-1)


# ------------------------------------------------------------------------------------------- ColorMatch method kernels
# Each kernel gets one frame: t (H,W,3) display RGB, r (Hr,Wr,3) display RGB, sel (H,W) bool or None; returns the
# fully matched frame (display RGB). `a` = temporal_smooth: the per-frame correction (both sides' statistics or the
# fitted parameters) is EMA'd in frame order via `state`.

def _gain_offset(ts, rs):
    mu_t, sd_t = ts.mean(0), ts.std(0, unbiased=False) + 1e-5
    mu_r, sd_r = rs.mean(0), rs.std(0, unbiased=False) + 1e-5
    gain = sd_r / sd_t
    return gain, mu_r - mu_t * gain


def _cm_linear(t, r, sel, a, state):
    gain, off = _gain_offset(_sample(t, sel), _sample_ref(r, sel))
    # temporal_smooth EMAs the correction itself (gain, offset): a fixed pixel's output is linear in it
    return t * _ema(state, "gain", gain, a) + _ema(state, "off", off, a)


def _mkl_T(cov_s: torch.Tensor, cov_r: torch.Tensor) -> torch.Tensor:
    es, vs = torch.linalg.eigh(cov_s)
    es = es.clamp_min(1e-6)
    sqrt_s = vs @ torch.diag(es.sqrt()) @ vs.T
    inv_sqrt_s = vs @ torch.diag(1.0 / es.sqrt()) @ vs.T
    em, vm = torch.linalg.eigh(sqrt_s @ cov_r @ sqrt_s)
    # mid = S^1/2 C_r S^1/2 has eigenvalues ~ lambda_s * lambda_r (~1e-9 on dark plates): a 1e-6 floor inflated its
    # root up to ~25x and blew dark plates green/magenta (Neon live 2026-12-23). Floor only rounding negatives.
    sqrt_mid = vm @ torch.diag(em.clamp_min(1e-14).sqrt()) @ vm.T
    return inv_sqrt_s @ sqrt_mid @ inv_sqrt_s


def _safe_cov(x: torch.Tensor) -> torch.Tensor:
    """3x3 covariance that is finite for any sample count (a 1-pixel frame has none: zeros)."""
    if x.shape[0] < 2:
        return x.new_zeros(3, 3)
    return torch.nan_to_num(torch.cov(x.T), nan=0.0, posinf=0.0, neginf=0.0)


def _cm_mkl(t, r, sel, a, state):
    ts, rs = _sample(t, sel).double(), _sample_ref(r, sel).double()
    eye = torch.eye(3, dtype=torch.float64, device=t.device) * 1e-5
    T = _mkl_T(_safe_cov(ts) + eye, _safe_cov(rs) + eye)
    off = rs.mean(0) - ts.mean(0) @ T
    # temporal_smooth EMAs the affine correction (T, offset), not the statistics: no Jensen gap through the matrix
    # square roots, so a fixed pixel's output is smoothed exactly like the EMA
    T, off = _ema(state, "T", T, a), _ema(state, "off", off, a)
    return (t.reshape(-1, 3).double() @ T + off).float().reshape(t.shape)


def _cm_reinhard(t, r, sel, a, state):
    lt, lr = _lab_ext(t), _lab_ext(r)
    gain, off = _gain_offset(_sample(lt, sel), _sample_ref(lr, sel))
    return _lab_ext_inv(lt * _ema(state, "gain", gain, a) + _ema(state, "off", off, a))


_HM_Q = 1024


def _binomial5(v: torch.Tensor) -> torch.Tensor:
    k = v.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    p = F.pad(v.view(1, 1, -1), (2, 2), mode="replicate")
    return F.conv1d(p, k.view(1, 1, -1)).view(-1)


def _cm_hm(t, r, sel, a, state):
    """Torch port of legacy hm (per display-RGB channel, 1024 quantiles, ends clamped like np.interp)."""
    ts, rs = _sample(t, sel), _sample_ref(r, sel)
    q = torch.linspace(0.0, 1.0, _HM_Q, device=t.device)
    out = []
    for ch in range(3):
        s_q = _ema(state, f"sq{ch}", _quantiles(ts[:, ch], q), a)
        r_q = _ema(state, f"rq{ch}", _quantiles(rs[:, ch], q), a)
        out.append(_interp(t[..., ch], torch.cummax(s_q, 0).values, r_q))
    return torch.stack(out, dim=-1)


def _cm_hm_oklab_hdr(t, r, sel, a, state):
    """Smooth-CDF quantile match per OKLab channel, linear tails (no clamp at the reference's range)."""
    T, R = _ok(t), _ok(r)
    ts, rs = _sample(T, sel), _sample_ref(R, sel)
    q = torch.linspace(0.0, 1.0, _HM_Q, device=t.device)
    j = max(1, int(round(0.02 * (_HM_Q - 1))))
    out = []
    for ch in range(3):
        s_q = _ema(state, f"sq{ch}", _quantiles(ts[:, ch], q), a)
        r_q = _ema(state, f"rq{ch}", _quantiles(rs[:, ch], q), a)
        s_q = _strictly_increasing(_binomial5(s_q))
        r_q = _strictly_increasing(_binomial5(r_q))  # same tie-break ramp on both sides: identity stays exact
        lo = _tail_slope(r_q[j] - r_q[0], s_q[j] - s_q[0])
        hi = _tail_slope(r_q[-1] - r_q[-1 - j], s_q[-1] - s_q[-1 - j])
        out.append(_interp(T[..., ch], s_q, r_q, lo, hi))
    return _from_ok(torch.stack(out, dim=-1))


def _zone_weights(L: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Shadow / mid / highlight partition of unity: Hermite smoothstep transitions centred at p25 and p75,
    width (p75 - p25) / 2 each."""
    wd = ((p[2] - p[1]) * 0.5).clamp_min(1e-4)

    def _ss(c):
        u = ((L - (c - wd * 0.5)) / wd).clamp(0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    s1, s2 = _ss(p[1]), _ss(p[2])
    return torch.stack([1.0 - s1, (s1 - s2).clamp_min(0.0), s2], dim=-1)


def _zone_stats(samples: torch.Tensor, p: torch.Tensor):
    wz = _zone_weights(samples[:, 0], p)                       # N,3
    ab = samples[:, 1:]
    g_mean = ab.mean(0)
    g_rad = (ab - g_mean).norm(dim=-1).mean().clamp_min(1e-6)
    means, rads = [], []
    for z in range(3):
        w = wz[:, z]
        ws = w.sum()
        if float(ws) < 16.0:
            means.append(g_mean)
            rads.append(g_rad)
            continue
        m = (w[:, None] * ab).sum(0) / ws
        means.append(m)
        rads.append(((w * (ab - m).norm(dim=-1)).sum() / ws).clamp_min(1e-6))
    return torch.stack(means), torch.stack(rads)


def _cm_zones_smh(t, r, sel, a, state):
    T, R = _ok(t), _ok(r)
    ts, rs = _sample(T, sel), _sample_ref(R, sel)
    qs = torch.tensor([0.02, 0.25, 0.75, 0.98], device=t.device)
    pt = _ema(state, "pt", _quantiles(ts[:, 0], qs), a)
    pr = _ema(state, "pr", _quantiles(rs[:, 0], qs), a)
    mt, rt = _zone_stats(ts, pt)
    mr, rr = _zone_stats(rs, pr)
    mt, rt = _ema(state, "mt", mt, a), _ema(state, "rt", rt, a)
    mr, rr = _ema(state, "mr", mr, a), _ema(state, "rr", rr, a)
    pts = _strictly_increasing(pt)
    prs = _strictly_increasing(pr)
    lo = _tail_slope(prs[1] - prs[0], pts[1] - pts[0])
    hi = _tail_slope(prs[3] - prs[2], pts[3] - pts[2])
    L = T[..., 0]
    L_new = _interp(L, pts, prs, lo, hi)
    wz = _zone_weights(L, pts)                                  # H,W,3
    gain = (rr / rt).clamp(0.5, 2.0)
    ab = T[..., 1:]
    ab_new = torch.zeros_like(ab)
    for z in range(3):
        ab_new = ab_new + wz[..., z:z + 1] * ((ab - mt[z]) * gain[z] + mr[z])
    return _from_ok(torch.cat([L_new.unsqueeze(-1), ab_new], dim=-1))


# PORTED FROM: https://github.com/ausboss/ComfyUI-AusBoss (MIT) — nodes/_color_helpers.py `_kept_fit`, `_kept_apply`,
# `_kept_matched` (lightness gain/offset, one chroma gain about the source mean colour, a/b tint, 4 rounds, best 60 %
# kept in round 1, gain limits, 200k strided samples). Ours: OKLab of extended linear light (HDR-safe, no clamp),
# rounds 2-4 are a Tukey-biweight IRLS refit (Holland & Welsch 1977) in closed form, all torch (GPU), float64.
_KEPT_GAIN_L = (0.7, 1.3)
_KEPT_GAIN_C = (0.6, 1.3)
_KEPT_SAMPLES = 200_000


def _kept_wfit(s: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    ws = w / w.sum().clamp_min(1e-12)
    sl, tl = s[:, 0], t[:, 0]
    msl, mtl = (ws * sl).sum(), (ws * tl).sum()
    var = (ws * (sl - msl) ** 2).sum()
    one = torch.ones((), dtype=s.dtype, device=s.device)
    gl = torch.where(var > 1e-12, (ws * (sl - msl) * (tl - mtl)).sum() / var.clamp_min(1e-12), one)
    gl = gl.clamp(*_KEPT_GAIN_L)
    ol = mtl - gl * msl
    centre = (ws[:, None] * s[:, 1:]).sum(0)
    tmean = (ws[:, None] * t[:, 1:]).sum(0)
    sc, tc = s[:, 1:] - centre, t[:, 1:] - tmean
    cvar = (ws[:, None] * sc * sc).sum()
    gc = torch.where(cvar > 1e-12, (ws[:, None] * sc * tc).sum() / cvar.clamp_min(1e-12), one).clamp(*_KEPT_GAIN_C)
    tint = tmean - centre
    return torch.stack([gl, ol, gc, tint[0], tint[1], centre[0], centre[1]])


def _kept_apply(lab: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    p = p.to(lab.dtype)
    L = lab[..., :1] * p[0] + p[1]
    centre = p[5:7]
    ab = (lab[..., 1:] - centre) * p[2] + centre + p[3:5]
    return torch.cat([L, ab], dim=-1)


def _kept_fit_irls(s: torch.Tensor, t: torch.Tensor, keep: float = 0.6, rounds: int = 4) -> torch.Tensor:
    w = torch.ones(s.shape[0], dtype=s.dtype, device=s.device)
    p = _kept_wfit(s, t, w)
    res = (_kept_apply(s, p) - t).norm(dim=-1)
    w = (res <= torch.quantile(_subsample(res, 1 << 22), keep)).to(s.dtype)       # round 1: AusBoss trimming
    p = _kept_wfit(s, t, w)
    for _ in range(rounds - 1):                                                     # rounds 2..: Tukey IRLS
        res = (_kept_apply(s, p) - t).norm(dim=-1)
        inl = res[w > 0]
        scale = inl.median() if inl.numel() else res.median()
        c = (4.685 * 1.4826 * scale).clamp_min(1e-4)
        u = res / c
        w = torch.where(u < 1.0, (1.0 - u * u) ** 2, torch.zeros_like(u))
        if float(w.sum()) < 16.0:
            break
        p = _kept_wfit(s, t, w)
    return p


def _aligned_ref(r: torch.Tensor, h: int, w: int, method: str) -> torch.Tensor:
    hr, wr = r.shape[:2]
    if (hr, wr) == (h, w):
        return r
    if abs(hr / max(1, wr) - h / max(1, w)) > 0.01 * (h / max(1, w)):
        raise ValueError(
            f"Color Match {method} needs a pixel-aligned reference (the same picture before the edit): the target is "
            f"{w}x{h}, the reference {wr}x{hr} (different aspect). Resize or crop the reference to the target first."
        )
    return _resize_bhwc(r.unsqueeze(0), h, w)[0]


def _cm_kept(t, r, sel, a, state):
    h, w = t.shape[:2]
    r = _aligned_ref(r, h, w, "kept_edit_drift")
    T, R = _ok(t), _ok(r)
    s, g = _sample(T, sel), _sample(R, sel)
    if s.shape[0] < 64:
        return t
    if s.shape[0] > _KEPT_SAMPLES:
        step = s.shape[0] // _KEPT_SAMPLES + 1
        s, g = s[::step], g[::step]
    p = _ema(state, "kept", _kept_fit_irls(s.double(), g.double()), a)
    return _from_ok(_kept_apply(T, p))


_FIELD_TAU = 0.05   # normalised-convolution weight below which the next coarser pyramid level fills in (push-pull)


def _norm_field(x: torch.Tensor, wsel: Optional[torch.Tensor], sigma: float) -> torch.Tensor:
    """Smooth weighted-mean field of x (1,C,H,W) over the pixels with weight wsel (1,1,H,W), defined on the WHOLE frame.

    Round 3 (L9.627 verifier): a single normalised convolution G(x w) / G(w) has no support farther than the kernel
    reach (3 sigma) from the region, so its denominator hits 0 and the field dropped to 0 there (seam). Here it is a
    push-pull pyramid (Gortler et al. 1996, "The Lumigraph", pull-push hole filling; normalised convolution after
    Knutsson & Westin 1993): level k blurs the area-downsampled x*w and w with the same sigma in level pixels; going
    back up, where the local weight G(w) is below _FIELD_TAU the bilinearly upsampled coarser value fills the deficit
    (val = (G(xw) + (tau - G(w))_+ * coarse) / max(G(w), tau)), down to the global weighted mean. Every level is
    smooth and the fill is continuous at G(w) = tau, so the field extrapolates smoothly over the frame.
    wsel None = the whole frame (plain Gaussian, as before)."""
    if wsel is None:
        return _gauss_fast(x, sigma)
    h, w = x.shape[-2:]
    levels = []
    num, den = x * wsel, wsel
    while True:
        n_b, d_b = _gauss_fast(num, sigma), _gauss_fast(den, sigma)
        levels.append((n_b, d_b))
        hh, ww = num.shape[-2:]
        if hh <= 2 and ww <= 2:
            break
        if float(d_b.min()) >= _FIELD_TAU:
            break
        nh, nw = max(1, -(-hh // 2)), max(1, -(-ww // 2))
        num = F.interpolate(num, size=(nh, nw), mode="area")
        den = F.interpolate(den, size=(nh, nw), mode="area")
    tot = wsel.sum()
    g_mean = (x * wsel).sum(dim=(-2, -1), keepdim=True) / tot.clamp_min(1e-12)
    val = None
    for n_b, d_b in reversed(levels):
        coarse = g_mean.expand_as(n_b) if val is None else F.interpolate(val, size=n_b.shape[-2:], mode="bilinear",
                                                                          align_corners=False)
        fill = (_FIELD_TAU - d_b).clamp_min(0.0)
        val = (n_b + fill * coarse) / (d_b + fill).clamp_min(1e-12)
    return val


def _cm_guided_relight(t, r, sel, a, state, radius, ls, cs):
    """Low-frequency illumination-field transfer in linear light (reference roughly pixel-aligned).

    Round 2 (L9.627 verifier): both illumination bases are built with the SAME linear low-pass - a Gaussian of
    sigma = spatial_radius_px / 2 - so the transferred field is G(l_ref - l_tgt). Round 1 built the target base
    self-guided (eps below the texture variance: it kept the texture) and the reference base guided by the target
    (it lost it), so their difference carried minus the target texture (0.47-0.82x kept, inverted with an opposite
    key light). A linear filter applied to both cannot do that: texture survives exactly (log out = log tgt + smooth
    field). Trade-off: the light change is smoothed over ~spatial_radius_px, so it bleeds that far across silhouettes
    (no edge-aware guide).

    Round 3: (1) with a statistics region the fields come from _norm_field (push-pull; smooth over the whole frame,
    no zero-pull seam). (2) The colour field is a CHROMATICITY field: local mean OKLab a/b divided by local mean OKLab
    L, applied times the output L. OKLab a, b and L all scale with the cube root of an exposure change, so an
    exposure-only difference gives a zero colour field (round 2 added the a/b scaling on top of the luma gain that
    already carries it: saturation x1.25 for a 4x brighter reference); a real tint/saturation difference still
    transfers."""
    h, w = t.shape[:2]
    r = _resize_bhwc(r.unsqueeze(0), h, w)[0]
    lt, lr = _srgb_to_linear_ext(t), _srgb_to_linear_ext(r)
    g_t = torch.log(_luminance(lt).clamp_min(0.0) + 1e-3)
    g_r = torch.log(_luminance(lr).clamp_min(0.0) + 1e-3)
    ok_t, ok_r = _lin_to_oklab(lt), _lin_to_oklab(lr)
    stack = torch.cat([(g_r - g_t)[..., None], ok_r, ok_t], dim=-1).permute(2, 0, 1)[None]   # 1,7,H,W
    sigma = max(0.5, float(radius) * 0.5)
    wsel = None if sel is None else sel[None, None].to(stack.dtype)
    f = _norm_field(stack, wsel, sigma)
    d_l = f[:, 0:1]
    l_floor = 1e-3
    c_r = f[:, 2:4] / f[:, 1:2].clamp_min(l_floor)
    c_t = f[:, 5:7] / f[:, 4:5].clamp_min(l_floor)
    d_c = c_r - c_t
    d_l = _ema(state, "d_l", d_l, a)
    d_c = _ema(state, "d_c", d_c, a)
    out_lin = lt * torch.exp(ls * d_l)[0, 0][..., None]
    ok = _lin_to_oklab(out_lin)
    L = ok[..., :1]
    ok = torch.cat([L, ok[..., 1:] + cs * d_c[0].permute(1, 2, 0) * L.clamp_min(0.0)], dim=-1)
    return _from_ok(ok)


def _cell_stats(x: torch.Tensor, wgt: torch.Tensor, cell: int):
    """Per-cell weighted mean/var (cells of `cell` px) + count, and the global ones. x (H,W,3), wgt (H,W)."""
    h, w = wgt.shape
    ph, pw = (-h) % cell, (-w) % cell
    xb = F.pad(x.permute(2, 0, 1)[None], (0, pw, 0, ph))
    wb = F.pad(wgt[None, None], (0, pw, 0, ph))
    area = float(cell * cell)
    n = F.avg_pool2d(wb, cell, stride=cell) * area
    s1 = F.avg_pool2d(xb * wb, cell, stride=cell) * area
    s2 = F.avg_pool2d(xb * xb * wb, cell, stride=cell) * area
    mean = s1 / n.clamp_min(1e-6)
    var = (s2 / n.clamp_min(1e-6) - mean * mean).clamp_min(0.0)
    nt = wgt.sum().clamp_min(1e-6)
    gm = (x * wgt[..., None]).sum((0, 1)) / nt
    gv = ((x * x * wgt[..., None]).sum((0, 1)) / nt - gm * gm).clamp_min(0.0)
    k = (n / (area * 0.25)).clamp(max=1.0)                       # cells under 1/4 valid shrink to the global stats
    mean = k * mean + (1.0 - k) * gm.view(1, 3, 1, 1)
    var = k * var + (1.0 - k) * gv.view(1, 3, 1, 1)
    return mean, var


def _cm_uv(t, r, sel, a, state, radius, uv):
    """Local per-cell statistics through a Nuke-style ST map (target pixel -> reference position, V up)."""
    h, w = t.shape[:2]
    r_lin = _srgb_to_linear_ext(r)
    if uv is not None:
        uvr = _resize_bhwc(uv.unsqueeze(0), h, w)[0]
        gx = uvr[..., 0] * 2.0 - 1.0
        gy = (1.0 - uvr[..., 1]) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1)[None]
        warped = F.grid_sample(r_lin.permute(2, 0, 1)[None], grid, mode="bilinear", padding_mode="border",
                               align_corners=True)[0].permute(1, 2, 0)
        valid = (uvr[..., 2] > 0.5).float() if (uvr.shape[-1] >= 3 and float(uvr[..., 2].max()) > 1e-6) else torch.ones_like(gx)
    else:
        warped = _resize_bhwc(r_lin.unsqueeze(0), h, w)[0]
        valid = torch.ones(h, w, device=t.device)
    wgt = valid * (sel.float() if sel is not None else 1.0)
    if float(wgt.sum()) < 16.0:
        wgt = valid
    T = _ok(t)
    Rw = _lin_to_oklab(warped)
    cell = max(2, int(round(radius)))
    mt, vt = _cell_stats(T, wgt, cell)
    mr, vr = _cell_stats(Rw, wgt, cell)
    mt, vt = _ema(state, "mt", mt, a), _ema(state, "vt", vt, a)
    mr, vr = _ema(state, "mr", mr, a), _ema(state, "vr", vr, a)
    gain = ((vr + 1e-8) / (vt + 1e-8)).sqrt()
    gain = torch.cat([gain[:, :1].clamp(0.25, 4.0), gain[:, 1:].clamp(0.5, 2.0)], dim=1)
    gh, gw = mt.shape[-2:]

    def _up(p):
        return F.interpolate(p, size=(gh * cell, gw * cell), mode="bilinear", align_corners=False)[0, :, :h, :w].permute(1, 2, 0)

    out = (T - _up(mt)) * _up(gain) + _up(mr)
    return _from_ok(out)


def _finite_fill(x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Statistics-only copy of a frame (H,W,3): NaN/Inf pixels replaced by the mean of the finite ones (0.5 if none).
    Returns (clean, finite_mask) - finite_mask is None when every pixel is finite (the common case: no copy)."""
    fin = torch.isfinite(x).all(-1)
    if bool(fin.all()):
        return x, None
    good = x[fin]
    fill = good.mean(0) if good.shape[0] else x.new_full((x.shape[-1],), 0.5)
    return torch.where(fin[..., None], x, fill), fin


def _finite_fill_frames(x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """_finite_fill per frame of (n,H,W,3); returns (clean, finite_mask (n,H,W)) or (x, None) when all finite."""
    fin = torch.isfinite(x).all(-1)
    if bool(fin.all()):
        return x, None
    return torch.stack([_finite_fill(x[k])[0] for k in range(x.shape[0])]), fin


def _cm_luma_chroma(t: torch.Tensor, matched: torch.Tensor, ls: float, cs: float) -> torch.Tensor:
    ok_t = _ok(t)
    d = _ok(matched) - ok_t
    return _from_ok(ok_t + d * t.new_tensor([ls, cs, cs]))


# ------------------------------------------------------------------------------------------- KeepDetail mode kernels

# PORTED FROM: https://github.com/ausboss/ComfyUI-AusBoss (MIT) — nodes/_detail_helpers.py `base_light`, `_light`,
# `keep_detail` (multiplicative linear-light detail ratio, hue-keeping floor share). Ours: extended sRGB curve with no
# [0,1] clamp (HDR), detail_threshold as a soft threshold on |log ratio|, chunked on the compute device.
def _kd_base_light(light: torch.Tensor, radius: float, edge_safe: bool) -> torch.Tensor:
    curved = _linear_to_srgb_ext(light)
    smooth = _edge_safe_smooth(curved, radius) if edge_safe else _gauss_rep(curved, max(float(radius), 0.5))
    return _srgb_to_linear_ext(smooth)


def _kd_linear_ratio(e_rgb, s_rgb, radius, strength, thr, color, edge_safe):
    """Returns the display-space change for the edited frames (n,H,W,3)."""
    lin_e = _srgb_to_linear_ext(e_rgb)
    lin_s = _srgb_to_linear_ext(s_rgb)
    if color:
        le, ls = lin_e.movedim(-1, 1), lin_s.movedim(-1, 1)
    else:
        le, ls = _luminance(lin_e)[:, None], _luminance(lin_s)[:, None]
    le, ls = le.clamp_min(0.0), ls.clamp_min(0.0)
    base_e = _kd_base_light(le, radius, edge_safe).clamp_min(0.0) + _LIGHT_FLOOR
    base_s = _kd_base_light(ls, radius, edge_safe).clamp_min(0.0) + _LIGHT_FLOOR
    d_s = (ls + _LIGHT_FLOOR) / base_s
    if thr > 0.0:
        ld = torch.log(d_s)
        d_s = torch.exp(torch.sign(ld) * (ld.abs() - thr).clamp_min(0.0))
    d_e = (le + _LIGHT_FLOOR) / base_e
    own = max(0.0, 1.0 - strength)
    target = base_e * d_s.pow(strength) * d_e.pow(own)
    factor = (target / (le + _LIGHT_FLOOR)).movedim(1, -1)
    lin_p = lin_e.clamp_min(0.0)
    share = 1.0 if color else (lin_p + _HUE_KEEP) / ((lin_p * lin_p.new_tensor(_LUMA_W)).sum(-1, keepdim=True) + _HUE_KEEP)
    lit = lin_e * factor + _LIGHT_FLOOR * (factor - 1.0) * share
    return torch.nan_to_num(_linear_to_srgb_ext(lit) - _linear_to_srgb_ext(lin_e))


def _kd_bands(l: torch.Tensor, radius: float, edge_safe: bool) -> List[torch.Tensor]:
    """3 octave bands (difference of Gaussians at sigma r, 2r, 4r) of log luminance (n,1,H,W)."""
    bands, prev = [], l
    for k in range(3):
        sig = float(radius) * (2 ** k)
        low = _guided(l, l, _box_radius(sig), _EDGE_STEP ** 2) if edge_safe else _gauss_fast(l, sig)
        bands.append(prev - low)
        prev = low
    return bands


def _robust_sigma(band: torch.Tensor, region: Optional[torch.Tensor], thr: float) -> torch.Tensor:
    v = band[region] if region is not None else band.reshape(-1)
    if thr > 0.0:
        big = v[v.abs() >= thr]
        if big.numel() >= 16:
            v = big
    v = _subsample(v)
    if v.numel() == 0:
        return band.new_tensor(0.0)
    med = v.median()
    return 1.4826 * (v - med).abs().median()


_SKIN_EMA = 0.8      # EMA of the SOURCE band statistic over a video batch (~5-frame time constant)
_SKIN_CUT = math.log(2.0)  # a band statistic more than 2x away from its running EMA = scene change: restart the EMA
_SKIN_ITERS = 3
_SKIN_THUMB = 8            # low-frequency source thumbnail (8x8 area means) for the round-3 scene-change test
_SKIN_THUMB_CHANGE = 0.12  # relative mean colour change of the thumbnail between consecutive frames = new shot
_SKIN_THUMB_CORR = 0.5     # correlation of the thumbnails' luminance layout below this = new shot


def _skin_thumb(s_rgb: torch.Tensor) -> torch.Tensor:
    """(n,H,W,3) display RGB -> (n,3,t,t) area-mean thumbnail of linear light (texture averages out)."""
    x = _srgb_to_linear_ext(s_rgb).clamp_min(0.0).movedim(-1, 1)
    th, tw = min(_SKIN_THUMB, x.shape[-2]), min(_SKIN_THUMB, x.shape[-1])
    return F.interpolate(x, size=(th, tw), mode="area")


def _thumb_changed(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when two source thumbnails (3,t,t) are not consecutive frames of one shot: the mean colour changes by
    more than _SKIN_THUMB_CHANGE (relative, per channel, linear light) or the luminance layout decorrelates."""
    ma, mb = a.mean((-2, -1)), b.mean((-2, -1))
    rel = ((ma - mb).abs() / (0.5 * (ma + mb)).clamp_min(1e-3)).max()
    if float(rel) > _SKIN_THUMB_CHANGE:
        return True
    la = (a * a.new_tensor(_LUMA_W).view(3, 1, 1)).sum(0).reshape(-1)
    lb = (b * b.new_tensor(_LUMA_W).view(3, 1, 1)).sum(0).reshape(-1)
    la, lb = la - la.mean(), lb - lb.mean()
    sa, sb = la.norm(), lb.norm()
    scale = 0.5 * float(ma.mean() + mb.mean()) * math.sqrt(la.numel())
    if float(sa) < 0.02 * scale or float(sb) < 0.02 * scale:
        return False  # flat frames: no layout to compare
    return float((la * lb).sum() / (sa * sb)) < _SKIN_THUMB_CORR


def _skin_source_sigma(ss: torch.Tensor, state: Dict[str, torch.Tensor], temporal: bool,
                       thumb: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Round 2 (L9.627 verifier): smooth the SOURCE per-band statistic, not the gain. The gain is then computed per
    frame against the edit's own per-frame statistic, so edit-side jitter is normalised away every frame (round 1
    smoothed the gain and made edit jitter 14x worse). A jump of more than 2x in any band against the running EMA
    restarts it. Round 3: the EMA also restarts when the source's low-frequency content changes between consecutive
    frames (_thumb_changed: mean colour or luminance layout), so unrelated batch items with texture levels within 2x
    stay independent. Known limit: unrelated stills with the same colour and layout look like one shot - switch
    skin_temporal_smooth off for such batches."""
    if not temporal:
        return ss
    prev = state.get("skin_src")
    cut = False
    if prev is not None:
        smoothed_prev = prev / (1.0 - _SKIN_EMA ** state["skin_src#k"])
        jump = (torch.log(ss.clamp_min(1e-6)) - torch.log(smoothed_prev.clamp_min(1e-6))).abs().max()
        cut = float(jump) > _SKIN_CUT
        prev_thumb = state.get("skin_thumb")
        if not cut and thumb is not None and prev_thumb is not None:
            cut = _thumb_changed(thumb, prev_thumb)
    if thumb is not None:
        state["skin_thumb"] = thumb
    if cut:
        state.pop("skin_src", None)
        state.pop("skin_src#k", None)
    return _ema(state, "skin_src", ss, _SKIN_EMA)


def _kd_skin_gains(le, ls, m, radius, strength, thr, edge_safe, state, temporal, thumbs=None):
    be, bs = _kd_bands(le, radius, edge_safe), _kd_bands(ls, radius, edge_safe)
    gains = []
    for j in range(le.shape[0]):
        _ic_check()  # L9.525: Stop button
        region = None
        if m is not None:
            rg = m[j] >= 0.5
            if int(rg.sum()) >= 16:
                region = rg
        ss = torch.stack([_robust_sigma(bs[k][j, 0], region, thr) for k in range(3)])
        ss = _skin_source_sigma(ss, state, temporal, None if thumbs is None else thumbs[j])
        cur = [be[k][j:j + 1] for k in range(3)]
        g = torch.ones(3, dtype=le.dtype, device=le.device)
        # DoG bands are not orthogonal (re-blurring a band leaks into its neighbours), so the per-band gain is refined
        # by a short fixed-point loop on the re-decomposed result: g <- g * sigma_src / sigma_out.
        for it in range(_SKIN_ITERS):
            if it > 0:
                l_out = le[j:j + 1] + sum((g[k] - 1.0) * be[k][j:j + 1] for k in range(3))
                cur = _kd_bands(l_out, radius, edge_safe)
            so = torch.stack([_robust_sigma(cur[k][0, 0], region, thr) for k in range(3)])
            ratio = torch.where(so > 1e-6, ss / so.clamp_min(1e-6), torch.full_like(so, 4.0))
            g = (g * ratio).clamp(0.25, 4.0)
        gains.append(g ** strength)
    return torch.stack(gains), be


def _kd_skin(e_rgb, s_rgb, m, radius, strength, thr, edge_safe, state, temporal):
    lin_e = _srgb_to_linear_ext(e_rgb)
    lin_s = _srgb_to_linear_ext(s_rgb)
    le = torch.log(_luminance(lin_e).clamp_min(0.0) + _LIGHT_FLOOR)[:, None]
    ls = torch.log(_luminance(lin_s).clamp_min(0.0) + _LIGHT_FLOOR)[:, None]
    thumbs = _skin_thumb(s_rgb) if temporal else None
    gains, be = _kd_skin_gains(le, ls, m, radius, strength, thr, edge_safe, state, temporal, thumbs)
    dl = sum((gains[:, k] - 1.0).view(-1, 1, 1, 1) * be[k] for k in range(3))
    out_lin = lin_e * torch.exp(dl).movedim(1, -1)
    return torch.nan_to_num(_linear_to_srgb_ext(out_lin) - _linear_to_srgb_ext(lin_e))


class RealignToSourceC2C:
    """Sub-pixel alignment of AI-edited frames back onto the original source plate
    (eliminates diffusion zoom/shift pixel offset in MiniMax H3 / Flux / Qwen workflows).
    """

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Moves an edited picture or video back onto its source when the model shifted, zoomed or "
        "turned it slightly."
    )
    FUNCTION = "realign"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "empty_mask", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "edited": ("IMAGE", {"tooltip": "AI-edited image or video batch that drifted from source."}),
                "source": ("IMAGE", {"tooltip": "Original plate to align back onto."}),
                "method": (["ecc_affine", "ecc_euclidean", "ecc_translation", "phase_correlation", "ecc_homography"], {
                    "default": "ecc_affine",
                    "tooltip": "Sub-pixel registration solver. ecc_affine handles shift + zoom + rotation cleanly.",
                }),
                "max_shift_px": ("FLOAT", {"default": 32.0, "min": 1.0, "max": 256.0, "step": 1.0, "tooltip": "Reject outlier warps shifting further than this many pixels."}),
                "border_mode": (["source_fill", "edge_extend", "black"], {
                    "default": "source_fill",
                    "tooltip": "Fill pixels exposed at frame borders after alignment.",
                }),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves HDR > 1.0)."}),
            },
            "optional": {
                "edit_mask": ("MASK", {"tooltip": "Optional mask of the edited subject (excluded from alignment so untouched background anchors the warp)."}),
                "downscale_width": ("INT", {"default": 640, "min": 128, "max": 4096, "step": 64, "c2c_section": "Advanced", "tooltip": "Estimation width for fast registration on 2K/4K plates (warp always runs at full resolution)."}),
                "ecc_iterations": ("INT", {"default": 80, "min": 10, "max": 500, "step": 10, "c2c_section": "Advanced",
                    "tooltip": "Most refinement steps per frame. More can align a hard frame better and takes "
                               "longer. Not used by phase_correlation."}),
            },
        }

    def realign(
        self,
        edited: torch.Tensor,
        source: torch.Tensor,
        method: str = "ecc_affine",
        max_shift_px: float = 32.0,
        border_mode: str = "source_fill",
        clamp: bool = False,
        edit_mask: Optional[torch.Tensor] = None,
        downscale_width: int = 640,
        ecc_iterations: int = 80,
    ):
        if cv2 is None:
            raise RuntimeError("RealignToSourceC2C requires OpenCV (cv2).")

        ed_b, src_b = _match_batch(edited.float(), source.float())
        b, h, w, c = src_b.shape
        if ed_b.shape[1:3] != (h, w):
            ed_b = F.interpolate(ed_b.permute(0, 3, 1, 2), size=(h, w), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)

        m_b = _prep_mask(edit_mask, b, h, w, src_b.device)
        out_frames: List[np.ndarray] = []
        empty_masks: List[np.ndarray] = []
        lines: List[str] = []

        scale_est = min(1.0, float(downscale_width) / float(max(1, w)))
        est_w = max(32, int(round(w * scale_est)))
        est_h = max(32, int(round(h * scale_est)))
        inv_sx = float(w) / float(est_w)
        inv_sy = float(h) / float(est_h)

        ecc_map = {
            "ecc_translation": cv2.MOTION_TRANSLATION,
            "ecc_euclidean": cv2.MOTION_EUCLIDEAN,
            "ecc_affine": cv2.MOTION_AFFINE,
            "ecc_homography": cv2.MOTION_HOMOGRAPHY,
        }
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(ecc_iterations), 1e-5)

        for i in range(b):
            check_interrupt()
            ed_np = ed_b[i].detach().cpu().numpy().astype(np.float32)
            src_np = src_b[i].detach().cpu().numpy().astype(np.float32)

            src_g = _to_luma_f32(src_np)
            ed_g = _to_luma_f32(ed_np)
            if scale_est < 0.999:
                src_g_s = cv2.resize(src_g, (est_w, est_h), interpolation=cv2.INTER_AREA)
                ed_g_s = cv2.resize(ed_g, (est_w, est_h), interpolation=cv2.INTER_AREA)
            else:
                src_g_s, ed_g_s = src_g, ed_g

            input_mask = None
            if m_b is not None:
                # 255 where untouched background (edit_mask < 0.5)
                bg = (m_b[i].detach().cpu().numpy() < 0.5).astype(np.uint8) * 255
                if scale_est < 0.999:
                    bg = cv2.resize(bg, (est_w, est_h), interpolation=cv2.INTER_NEAREST)
                if bg.mean() > 10.0:
                    input_mask = bg

            dx = dy = rot_deg = 0.0
            scl = 1.0
            aligned = ed_np
            empty = np.zeros((h, w), dtype=np.float32)
            status = "ok"

            try:
                if method == "phase_correlation":
                    shift, _ = cv2.phaseCorrelate(ed_g_s.astype(np.float32), src_g_s.astype(np.float32))
                    dx, dy = float(shift[0]) * inv_sx, float(shift[1]) * inv_sy
                    if math.hypot(dx, dy) > max_shift_px:
                        status = f"clamped(>{max_shift_px}px)"
                        dx = dy = 0.0
                    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                    bmode = cv2.BORDER_REPLICATE if border_mode == "edge_extend" else cv2.BORDER_CONSTANT
                    aligned = cv2.warpAffine(ed_np, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=bmode)
                    valid = cv2.warpAffine(np.ones((h, w), dtype=np.float32), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                    empty = (valid < 0.99).astype(np.float32)
                else:
                    motion = ecc_map[method]
                    warp = np.eye(3, 3, dtype=np.float32) if motion == cv2.MOTION_HOMOGRAPHY else np.eye(2, 3, dtype=np.float32)
                    # findTransformECC finds warp mapping template (src) -> input (ed); with WARP_INVERSE_MAP we warp ed -> src
                    cv2.findTransformECC(src_g_s, ed_g_s, warp, motion, criteria, input_mask, 5)
                    if motion == cv2.MOTION_HOMOGRAPHY:
                        S = np.diag([1.0 / inv_sx, 1.0 / inv_sy, 1.0]).astype(np.float32)
                        S_inv = np.diag([inv_sx, inv_sy, 1.0]).astype(np.float32)
                        W_full = S_inv @ warp @ S
                        dx, dy = float(-W_full[0, 2]), float(-W_full[1, 2])
                        if math.hypot(dx, dy) <= max_shift_px:
                            bmode = cv2.BORDER_REPLICATE if border_mode == "edge_extend" else cv2.BORDER_CONSTANT
                            aligned = cv2.warpPerspective(ed_np, W_full, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=bmode)
                            valid = cv2.warpPerspective(np.ones((h, w), dtype=np.float32), W_full, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
                            empty = (valid < 0.99).astype(np.float32)
                        else:
                            status = f"rejected(>{max_shift_px}px)"
                    else:
                        W_full = warp.copy()
                        W_full[0, 2] *= inv_sx
                        W_full[1, 2] *= inv_sy
                        W_full[0, 1] *= inv_sx / inv_sy
                        W_full[1, 0] *= inv_sy / inv_sx
                        dx, dy = float(-W_full[0, 2]), float(-W_full[1, 2])
                        scl = float(math.hypot(W_full[0, 0], W_full[1, 0]))
                        rot_deg = float(math.degrees(math.atan2(W_full[1, 0], W_full[0, 0])))
                        if math.hypot(dx, dy) <= max_shift_px:
                            bmode = cv2.BORDER_REPLICATE if border_mode == "edge_extend" else cv2.BORDER_CONSTANT
                            aligned = cv2.warpAffine(ed_np, W_full, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=bmode)
                            valid = cv2.warpAffine(np.ones((h, w), dtype=np.float32), W_full, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
                            empty = (valid < 0.99).astype(np.float32)
                        else:
                            status = f"rejected(>{max_shift_px}px)"
            except Exception as exc:
                status = f"fallback({exc.__class__.__name__})"

            if border_mode == "source_fill" and empty.any():
                aligned = np.where(empty[:, :, None] > 0.5, src_np, aligned)
            if clamp:
                aligned = np.clip(aligned, 0.0, 1.0)
            out_frames.append(aligned.astype(np.float32, copy=False))
            empty_masks.append(empty)
            lines.append(f"f{i:04d}: dx={dx:+.2f}px dy={dy:+.2f}px scale={scl:.4f} rot={rot_deg:+.2f}deg [{status}]")

        out_t = torch.from_numpy(np.stack(out_frames, axis=0)).to(device=edited.device, dtype=torch.float32)
        mask_t = torch.from_numpy(np.stack(empty_masks, axis=0)).to(device=edited.device, dtype=torch.float32)
        return (out_t, mask_t, "\n".join(lines))


class KeepDetailC2C:
    """Frequency-separation / high-pass detail transfer from original plate onto AI-edited output
    (preserves skin pores, fabric weave, hair, and film grain without reintroducing color cast).
    """

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Puts fine detail such as pores, weave, hair and grain from the original back onto an edited "
        "picture, without its colours."
    )
    FUNCTION = "keep_detail"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "edited": ("IMAGE", {"tooltip": "AI-edited image or video batch."}),
                "source": ("IMAGE", {"tooltip": "Original plate providing high-frequency detail."}),
                "mode": (list(_KD_MODES), {
                    "default": "luma_highpass",
                    "tooltip": (
                        "gaussian_highpass / luma_highpass / wavelet_2band: additive high-pass transfer (legacy). "
                        "linear_ratio_luma / linear_ratio_color: multiplicative detail ratio in linear light, so pores "
                        "stay proportional on a relit face (luma keeps hue; color also carries freckle colour); HDR-safe. "
                        "skin_texture_match (experimental): no pixel alignment needed - rescales the EDITED picture's own "
                        "texture per octave band (sigma radius, 2x, 4x) to the source's strength inside the mask; never "
                        "copies source pixels (no ghosting). Video batches (skin_temporal_smooth on): the SOURCE texture "
                        "level is EMA-smoothed (0.8) and restarts on a shot change (texture level jumps more than 2x, "
                        "or the source's low-frequency colour/layout changes); the gain is computed per frame. The EMA "
                        "lags a slow texture change by a few frames."
                    ),
                }),
                "radius": ("FLOAT", {"default": 4.0, "min": 0.5, "max": 64.0, "step": 0.5, "tooltip": "Spatial detail cutoff radius in pixels (2-5 px for skin pores/grain, 8-16 px for fabric)."}),
                "strength": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "How much of the source's detail is put back. 0 = none, 1 = as in the source, "
                               "above 1 = stronger."}),
                "detail_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.25, "step": 0.005, "tooltip": "Soft-threshold tiny noise below this amplitude so flat skies stay clean."}),
                "linear_light": ("BOOLEAN", {"default": False, "tooltip": "Extract & add high-pass detail in linear light (sRGB^2.2) instead of display space."}),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves HDR > 1.0)."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional mask restricting detail transfer (white = transfer detail)."}),
                "edge_safe": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Use a self-guided filter base instead of the Gaussian blur: steps stronger than ~0.15 stay in "
                        "the base, so jawlines/hairlines get no light or dark halo. Off = the original behaviour."
                    ),
                }),
                "skin_temporal_smooth": ("BOOLEAN", {
                    "default": True,
                    "tooltip": (
                        "skin_texture_match on a batch: smooth the source texture level over consecutive frames "
                        "(EMA 0.8, restarts on a shot change). On = video. Off = every frame on its own (use it for a "
                        "batch of unrelated stills). Other modes ignore it."
                    ),
                }),
            },
        }

    def keep_detail(
        self,
        edited: torch.Tensor,
        source: torch.Tensor,
        mode: str = "luma_highpass",
        radius: float = 4.0,
        strength: float = 0.65,
        detail_threshold: float = 0.0,
        linear_light: bool = False,
        clamp: bool = False,
        mask: Optional[torch.Tensor] = None,
        edge_safe: bool = False,
        skin_temporal_smooth: bool = True,
    ):
        if mode not in _KD_MODES:
            raise ValueError(f"Keep Detail mode must be one of {list(_KD_MODES)}, not '{mode}'.")
        if mode in _KD_LEGACY_MODES and not edge_safe:
            # L9.657: a long clip runs a few frames at a time (a 4K batch needed ~10x its own size in RAM). Measured
            # bit-identical to the whole batch in all three modes - except with linear_light, whose multithreaded pow
            # depends on the tensor's size (up to 2e-6; L9.627 round 3), so that one keeps the whole batch here and
            # _keep_detail_legacy chunks only its blurs.
            n = max(edited.shape[0], source.shape[0])
            _, h, w, c = edited.shape
            step = _chunk_frames(h, w)
            if n > step and not linear_light and min(edited.shape[0], source.shape[0]) > 0:
                dev = edited.device
                out = torch.empty((n, h, w, c), dtype=torch.float32, device=dev)
                for s in range(0, n, step):
                    check_interrupt()
                    e = min(n, s + step)
                    out[s:e] = self._keep_detail_legacy(_take(edited, s, e, dev), _take(source, s, e, dev), mode, radius,
                                                        strength, detail_threshold, False, clamp,
                                                        _mask_chunk(mask, s, e, h, w, dev))[0]
                return (out,)
            return self._keep_detail_legacy(edited, source, mode, radius, strength, detail_threshold, linear_light,
                                            clamp, mask)
        return self._keep_detail_v2(edited, source, mode, radius, strength, detail_threshold, linear_light, clamp,
                                    mask, edge_safe, bool(skin_temporal_smooth))

    def _keep_detail_v2(self, edited, source, mode, radius, strength, detail_threshold, linear_light, clamp, mask,
                        edge_safe, skin_temporal=True):
        ed = edited.float()
        src = source.float()
        if ed.shape[0] == 0 or src.shape[0] == 0:
            return (ed[:0].clone(),)
        n = max(ed.shape[0], src.shape[0])
        _, h, w, c = ed.shape
        dev = _compute_device(ed)
        out = torch.empty((n, h, w, c), dtype=torch.float32, device=edited.device)
        step = _chunk_frames(h, w)
        state: Dict[str, torch.Tensor] = {}
        st = max(0.0, float(strength))
        thr = float(detail_threshold)
        for s in range(0, n, step):
            check_interrupt()
            e = min(n, s + step)
            e_c = _take(ed, s, e, dev)
            s_c = _take(src, s, e, dev)
            if s_c.shape[1:3] != (h, w):
                s_c = _resize_bhwc(s_c, h, w, "bicubic")
            m_c = _mask_chunk(mask, s, e, h, w, dev)
            if mode in _KD_LEGACY_MODES:
                # old arithmetic, only the base changes to the edge-safe self-guided filter
                def _es_blur(x, r, _lin=bool(linear_light)):
                    curved = torch.sign(x) * (x.abs().clamp_min(1e-7) ** (1.0 / 2.2)) if _lin else x
                    sm = _edge_safe_smooth(curved, r)
                    return torch.sign(sm) * (sm.abs().clamp_min(1e-7) ** 2.2) if _lin else sm

                res = self._keep_detail_legacy(e_c, s_c, mode, radius, strength, detail_threshold, linear_light,
                                               clamp, m_c, blur=_es_blur)[0]
                out[s:e] = res.to(out.device)
                continue
            rgb_in = e_c[..., :3]
            # Round 3: NaN/Inf pixels (edited or source) - the filters see a finite copy (frame mean), the non-finite
            # edited pixels pass through untouched; a NaN mask value counts as 0 (no transfer)
            rgb, fin_e = _finite_fill_frames(rgb_in)
            src_rgb, _ = _finite_fill_frames(s_c[..., :3])
            if m_c is not None:
                m_c = torch.nan_to_num(m_c, nan=0.0)
            if st == 0.0:
                change = torch.zeros_like(rgb)
            elif mode == "skin_texture_match":
                change = _kd_skin(rgb, src_rgb, m_c, float(radius), st, thr, edge_safe, state,
                                  n > 1 and skin_temporal)
            else:
                change = _kd_linear_ratio(rgb, src_rgb, float(radius), st, thr, mode == "linear_ratio_color", edge_safe)
            if m_c is not None:
                change = change * m_c.unsqueeze(-1)
            res = rgb + change
            if fin_e is not None:
                res = torch.where(fin_e[..., None], res, rgb_in)
            if clamp:
                res = res.clamp(0.0, 1.0)
            if c > 3:
                res = torch.cat([res, e_c[..., 3:]], dim=-1)
            out[s:e] = res.to(out.device)
        return (out,)

    def _keep_detail_legacy(self, edited, source, mode, radius, strength, detail_threshold, linear_light, clamp,
                            mask, blur=_gaussian_blur_bchw):
        # Original b81ed10 body (lines 280-331); only the blur is a parameter (edge_safe passes a guided base).
        ed_b, src_b = _match_batch(edited.float(), source.float())
        b, h, w, c = ed_b.shape
        if src_b.shape[1:3] != (h, w):
            src_b = F.interpolate(src_b.permute(0, 3, 1, 2), size=(h, w), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)

        ed_x = ed_b.permute(0, 3, 1, 2).contiguous()
        src_x = src_b.permute(0, 3, 1, 2).contiguous()

        if linear_light:
            ed_work = torch.sign(ed_x) * (ed_x.abs().clamp_min(1e-7) ** 2.2)
            src_work = torch.sign(src_x) * (src_x.abs().clamp_min(1e-7) ** 2.2)
        else:
            ed_work, src_work = ed_x, src_x

        step = _chunk_frames(h, w) if linear_light else b
        if b <= step:
            out_work = ed_work + float(strength) * self._legacy_delta(ed_work, src_work, mode, radius,
                                                                      detail_threshold, blur)
        else:                              # L9.657: blurs a few frames at a time; the pows below / above stay whole
            out_work = torch.empty_like(ed_work)
            for s in range(0, b, step):
                check_interrupt()
                part = ed_work[s:s + step]
                out_work[s:s + step] = part + float(strength) * self._legacy_delta(part, src_work[s:s + step], mode,
                                                                                   radius, detail_threshold, blur)
        if linear_light:
            out_x = torch.sign(out_work) * (out_work.abs().clamp_min(1e-7) ** (1.0 / 2.2))
        else:
            out_x = out_work

        m_b = _prep_mask(mask, b, h, w, ed_x.device)
        if m_b is not None:
            m4 = m_b.unsqueeze(1)
            out_x = ed_x * (1.0 - m4) + out_x * m4

        out = out_x.permute(0, 2, 3, 1).contiguous()
        if clamp:
            out = out.clamp(0.0, 1.0)
        return (out,)

    @staticmethod
    def _legacy_delta(ed_work, src_work, mode, radius, detail_threshold, blur):
        c = ed_work.shape[1]
        src_low = blur(src_work, radius)
        ed_low = blur(ed_work, radius)
        src_hi = src_work - src_low
        ed_hi = ed_work - ed_low

        if mode == "wavelet_2band":
            src_mid = blur(src_low, radius * 2.0)
            ed_mid = blur(ed_low, radius * 2.0)
            delta = (src_hi - ed_hi) + 0.5 * ((src_low - src_mid) - (ed_low - ed_mid))
        elif mode == "luma_highpass" and c >= 3:
            w_rgb = torch.tensor([0.2126, 0.7152, 0.0722], device=ed_work.device, dtype=torch.float32).view(1, 3, 1, 1)
            src_l = (src_hi[:, :3] * w_rgb).sum(dim=1, keepdim=True)
            ed_l = (ed_hi[:, :3] * w_rgb).sum(dim=1, keepdim=True)
            delta = (src_l - ed_l).expand_as(ed_work[:, :3])
            if c > 3:
                delta = torch.cat([delta, torch.zeros_like(ed_work[:, 3:])], dim=1)
        else:
            delta = src_hi - ed_hi

        if detail_threshold > 0.0:
            mag = delta.abs()
            delta = torch.sign(delta) * (mag - detail_threshold).clamp_min(0.0)
        return delta


def _out_of_unit(*frames: np.ndarray) -> bool:
    return any(bool(((f < 0.0) | (f > 1.0)).any()) for f in frames)


_RH_EXCESS_FULL = 0.01  # mean distance outside [0, 1] at which reinhard_lab is fully the unclipped torch path


def _rh_excess(x: np.ndarray) -> float:
    fin = np.isfinite(x)
    if not fin.any():
        return 0.0
    xf = x[fin]
    return float(np.abs(xf - np.clip(xf, 0.0, 1.0)).mean())


def _reinhard_hdr_frame(t_rgb: np.ndarray, r_rgb: np.ndarray, sel: Optional[np.ndarray]) -> np.ndarray:
    """reinhard_lab for a frame with values outside [0, 1] (legacy-call path, cv2 present). Continuous in the input:
    A = the old cv2 Reinhard of the clipped frame (old statistics) + T(p) - T(clip p) on out-of-range target pixels,
    T = the same Lab transform in exact unclipped CIELAB (zero at the [0, 1] boundary); B = the torch Reinhard with
    statistics of the unclipped frame. out = A + blend * (B - A), blend = smoothstep(excess / _RH_EXCESS_FULL)."""
    t_c = np.clip(t_rgb, 0.0, 1.0)
    t_lab = cv2.cvtColor(t_c, cv2.COLOR_RGB2LAB)
    r_lab = cv2.cvtColor(np.clip(r_rgb, 0.0, 1.0), cv2.COLOR_RGB2LAB)
    ts_lab = t_lab[sel].reshape(-1, 3) if sel is not None else t_lab.reshape(-1, 3)
    rs_lab = r_lab[sel].reshape(-1, 3) if (sel is not None and r_lab.shape[:2] == sel.shape) else r_lab.reshape(-1, 3)
    mu_t, sd_t = ts_lab.mean(axis=0), ts_lab.std(axis=0) + 1e-5
    mu_r, sd_r = rs_lab.mean(axis=0), rs_lab.std(axis=0) + 1e-5
    a_out = cv2.cvtColor(((t_lab - mu_t) * (sd_r / sd_t) + mu_r).astype(np.float32), cv2.COLOR_LAB2RGB)
    oor = ((t_rgb < 0.0) | (t_rgb > 1.0)).any(axis=-1)
    if oor.any():
        gain = torch.from_numpy((sd_r / sd_t).astype(np.float64))
        off = torch.from_numpy((mu_r - mu_t * (sd_r / sd_t)).astype(np.float64))
        p = torch.from_numpy(t_rgb[oor].astype(np.float64))
        pc = torch.from_numpy(t_c[oor].astype(np.float64))
        resid = _lab_ext_inv(_lab_ext(p) * gain + off) - _lab_ext_inv(_lab_ext(pc) * gain + off)
        a_out = a_out.copy()
        a_out[oor] = (a_out[oor].astype(np.float64) + np.nan_to_num(resid.numpy())).astype(np.float32)
    u = min(1.0, max(_rh_excess(t_rgb), _rh_excess(r_rgb)) / _RH_EXCESS_FULL)
    blend = u * u * (3.0 - 2.0 * u)
    if blend <= 0.0:
        return a_out
    sel_t = None if sel is None else torch.from_numpy(np.ascontiguousarray(sel))
    b_out = _cm_reinhard(torch.from_numpy(t_rgb.copy()), torch.from_numpy(r_rgb.copy()), sel_t, 0.0, {}).numpy()
    if blend >= 1.0:
        return b_out
    return (a_out + np.float32(blend) * (b_out - a_out)).astype(np.float32)


def _mkl_transfer_np(src_flat: np.ndarray, ref_flat: np.ndarray, apply_flat: np.ndarray) -> np.ndarray:
    """Monge-Kantorovich Linear (MKL) 3x3 optimal-transport color transfer (Pitie & Kokaram)."""
    mu_s = src_flat.mean(axis=0, keepdims=True)
    mu_r = ref_flat.mean(axis=0, keepdims=True)
    cov_s = np.cov((src_flat - mu_s).T) + np.eye(3, dtype=np.float64) * 1e-5
    cov_r = np.cov((ref_flat - mu_r).T) + np.eye(3, dtype=np.float64) * 1e-5

    evals_s, evecs_s = np.linalg.eigh(cov_s)
    evals_s = np.maximum(evals_s, 1e-6)
    sqrt_s = evecs_s @ np.diag(np.sqrt(evals_s)) @ evecs_s.T
    inv_sqrt_s = evecs_s @ np.diag(1.0 / np.sqrt(evals_s)) @ evecs_s.T

    mid = sqrt_s @ cov_r @ sqrt_s
    evals_m, evecs_m = np.linalg.eigh(mid)
    evals_m = np.maximum(evals_m, 1e-14)   # see _mkl_T: eigenvalues of mid are products of covariances
    sqrt_mid = evecs_m @ np.diag(np.sqrt(evals_m)) @ evecs_m.T

    T = inv_sqrt_s @ sqrt_mid @ inv_sqrt_s
    return ((apply_flat - mu_s) @ T + mu_r).astype(np.float32)


def _hm_channel(src_ch: np.ndarray, ref_ch: np.ndarray, apply_ch: np.ndarray) -> np.ndarray:
    """Exact per-channel histogram matching via empirical CDF interpolation."""
    s_vals = np.sort(src_ch.ravel())
    r_vals = np.sort(ref_ch.ravel())
    q = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    s_q = np.quantile(s_vals, q)
    r_q = np.quantile(r_vals, q)
    return np.interp(apply_ch, s_q, r_q).astype(np.float32)


class ColorMatchC2C:
    """Production color transfer: Reinhard LAB, MKL optimal transport, Histogram Matching,
    and HDR-safe linear gain/offset with optional masked statistics and highlight protection.
    """

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Gives a picture or video the colours of a reference, with several methods, an optional mask "
        "and steadier colour over time."
    )
    FUNCTION = "match_color"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target": ("IMAGE", {"tooltip": "Image/video to recolor."}),
                "reference": ("IMAGE", {"tooltip": "Reference plate providing the target color grade."}),
                "method": (list(_CM_METHODS), {
                    "default": "mkl",
                    "tooltip": (
                        "mkl: optimal 3x3 transport; reinhard_lab: LAB mean/std (values outside 0..1 now survive); "
                        "hm: histogram match; linear_gain_offset: HDR >1.0 safe. "
                        "kept_edit_drift: undo an edit's exposure/contrast/tint drift learned from the pixels the edit "
                        "kept (reference = the same picture before the edit, pixel-aligned; mask_region picks the kept "
                        "pixels). Measured on synthetic drifts: on SDR it ties AusBoss's kept match for a linear-RGB drift and "
                        "loses for a drift in AusBoss's CIELAB; new-object colour can be better or worse. It clearly "
                        "wins only on HDR (values > 1 survive, AusBoss clips them). For a plain per-channel exposure/"
                        "white-balance drift, mkl or linear_gain_offset fit better. "
                        "hm_oklab_hdr: smooth histogram match in OKLab, HDR tails extended, not clamped. "
                        "zones_smh (experimental): shadow/mid/highlight grade transfer. guided_relight (experimental): "
                        "transfer the reference's low-frequency light field (reference roughly aligned); the target's "
                        "texture is kept, the light change is smoothed over ~spatial_radius_px (also across "
                        "silhouettes); with a mask_region the field is learned there and extended smoothly over the "
                        "frame; an exposure-only difference leaves saturation unchanged. uv_correspondence (experimental): local per-cell match through uv_map (ST "
                        "map); without a uv_map the target passes through unchanged. "
                        "Note: preserve_highlights (on by default) leaves pixels with luma >= 1.2 unchanged; switch it "
                        "off to grade HDR highlights."
                    ),
                }),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "How far the colours move to the reference. 0 = unchanged, 1 = the full match."}),
                "mask_region": (["all", "inside_mask", "outside_mask"], {
                    "default": "all",
                    "tooltip": "Which pixels to sample for color statistics when mask is connected.",
                }),
                "preserve_highlights": ("BOOLEAN", {"default": True, "tooltip": "Soft-rolloff color shift on specular highlights above 0.85."}),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves HDR > 1.0)."}),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional mask for mask_region and apply_to_mask_only."}),
                "reference_mode": (["reference", "first_frame"], {
                    "default": "reference",
                    "tooltip": (
                        "reference: match to the connected reference (B=1 broadcasts, B=N pairs frame k with k). "
                        "first_frame: match every frame to the target batch's own first frame (video anti-drift); the "
                        "wired reference is then ignored (it still has to be connected)."
                    ),
                }),
                "apply_to_mask_only": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "With a mask connected: pixels where the mask is 0 pass through bit-identical (the "
                               "correction is blended by the mask). Statistics still follow mask_region.",
                }),
                "luma_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05,
                    "tooltip": "Weight of the lightness/exposure part of the match (OKLab L).",
                }),
                "chroma_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05,
                    "tooltip": "Weight of the colour/hue/saturation part of the match (OKLab a/b).",
                }),
                "temporal_smooth": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 0.98, "step": 0.02,
                    "tooltip": "Video: EMA of the per-frame correction (statistics / fitted parameters) in frame order, "
                               "so content entering the shot does not make the grade flicker. 0 = per frame.",
                }),
                "spatial_radius_px": ("FLOAT", {
                    "default": 48.0, "min": 8.0, "max": 256.0, "step": 4.0,
                    "tooltip": "Scale of the light field (guided_relight) and the cell size (uv_correspondence).",
                }),
                "uv_map": ("IMAGE", {
                    "tooltip": "uv_correspondence: ST map, per TARGET pixel R=U, G=V (0..1, V up as in Nuke) = where "
                               "that pixel is in the REFERENCE; B = validity if not all 0. Not connected: "
                               "uv_correspondence passes the target through unchanged (and logs why). B=1 or B=N.",
                }),
            },
        }

    def match_color(
        self,
        target: torch.Tensor,
        reference: torch.Tensor,
        method: str = "mkl",
        strength: float = 1.0,
        mask_region: str = "all",
        preserve_highlights: bool = True,
        clamp: bool = False,
        mask: Optional[torch.Tensor] = None,
        reference_mode: str = "reference",
        apply_to_mask_only: bool = False,
        luma_strength: float = 1.0,
        chroma_strength: float = 1.0,
        temporal_smooth: float = 0.0,
        spatial_radius_px: float = 48.0,
        uv_map: Optional[torch.Tensor] = None,
    ):
        if method not in _CM_METHODS:
            raise ValueError(f"Color Match method must be one of {list(_CM_METHODS)}, not '{method}'.")
        legacy = (
            method in _CM_LEGACY_METHODS
            and reference_mode == "reference"
            and not (apply_to_mask_only and mask is not None)
            and float(luma_strength) == 1.0
            and float(chroma_strength) == 1.0
            and float(temporal_smooth) == 0.0
        )
        if legacy:
            return self._match_color_legacy(target, reference, method, strength, mask_region, preserve_highlights,
                                            clamp, mask)
        return self._match_color_v2(target, reference, method, strength, mask_region, preserve_highlights, clamp,
                                    mask, reference_mode, apply_to_mask_only, luma_strength, chroma_strength,
                                    temporal_smooth, spatial_radius_px, uv_map)

    def _match_color_v2(self, target, reference, method, strength, mask_region, preserve_highlights, clamp, mask,
                        reference_mode, apply_to_mask_only, luma_strength, chroma_strength, temporal_smooth,
                        spatial_radius_px, uv_map):
        tgt = target.float()
        no_uv = method == "uv_correspondence" and uv_map is None
        if no_uv:
            # Round 2 (L9.627 verifier): without an ST map there is no correspondence; the round-1 identity fallback
            # (reference resized onto the target) can be worse than no match at all. The target passes through
            # unchanged and the log says why (no optical-flow fallback: it would need a model load). Round 3: the
            # pass-through runs the normal frame loop, so it returns the same batch size as every other method
            # (reference B=N broadcasts the target like them) and honours clamp / Stop.
            _LOG.warning("[C2C] Color Match uv_correspondence needs a uv_map (ST map) input: none is connected, so the "
                         "target passes through unchanged. Connect a uv_map, or pick a global method (hm_oklab_hdr, "
                         "mkl) or guided_relight for an aligned reference.")
        if tgt.shape[0] == 0:
            return (tgt.clone(),)
        if reference_mode == "first_frame":
            ref = tgt[0:1]
            n = tgt.shape[0]
        else:
            ref = reference.float()
            n = max(tgt.shape[0], ref.shape[0])
        _, h, w, c = tgt.shape
        dev = _compute_device(tgt)
        out = torch.empty((n, h, w, c), dtype=torch.float32, device=target.device)
        step = _chunk_frames(h, w)
        alpha = min(max(float(temporal_smooth), 0.0), 0.98)
        ls, cs = float(luma_strength), float(chroma_strength)
        radius = float(spatial_radius_px)
        state: Dict[str, torch.Tensor] = {}
        uv = None if uv_map is None else uv_map.float()
        for s in range(0, n, step):
            check_interrupt()
            e = min(n, s + step)
            t_c = _take(tgt, s, e, dev)
            r_c = _take(ref, s, e, dev)
            m_c = _mask_chunk(mask, s, e, h, w, dev)
            uv_c = _take(uv, s, e, dev)
            for j in range(e - s):
                t_in = t_c[j][..., :3]
                # NaN/Inf: statistics see a finite copy; those pixels pass through untouched at the end
                t_rgb, fin_t = _finite_fill(t_in)
                r_rgb, _ = _finite_fill(r_c[j][..., :3])
                m = None if m_c is None else m_c[j]
                sel = None
                if m is not None and mask_region != "all":
                    sel = (m >= 0.5) if mask_region == "inside_mask" else (m < 0.5)
                    if int(sel.sum()) < 16:
                        sel = None
                if no_uv:
                    matched = None
                elif method == "linear_gain_offset":
                    matched = _cm_linear(t_rgb, r_rgb, sel, alpha, state)
                elif method == "mkl":
                    matched = _cm_mkl(t_rgb, r_rgb, sel, alpha, state)
                elif method == "reinhard_lab":
                    matched = _cm_reinhard(t_rgb, r_rgb, sel, alpha, state)
                elif method == "hm":
                    matched = _cm_hm(t_rgb, r_rgb, sel, alpha, state)
                elif method == "hm_oklab_hdr":
                    matched = _cm_hm_oklab_hdr(t_rgb, r_rgb, sel, alpha, state)
                elif method == "zones_smh":
                    matched = _cm_zones_smh(t_rgb, r_rgb, sel, alpha, state)
                elif method == "kept_edit_drift":
                    matched = _cm_kept(t_rgb, r_rgb, sel, alpha, state)
                elif method == "guided_relight":
                    matched = _cm_guided_relight(t_rgb, r_rgb, sel, alpha, state, radius, ls, cs)
                else:
                    matched = _cm_uv(t_rgb, r_rgb, sel, alpha, state, radius,
                                     None if uv_c is None else uv_c[j])
                if no_uv:
                    res = t_rgb.clone()
                else:
                    if method != "guided_relight" and (ls != 1.0 or cs != 1.0):
                        matched = _cm_luma_chroma(t_rgb, matched, ls, cs)
                    matched = torch.nan_to_num(matched)
                    if preserve_highlights:
                        y_hi = _luma_disp(t_rgb)
                        if method == "guided_relight":
                            # Round 3: the highlight weight follows the LOW-PASS luma (the field's own blur), so it is a
                            # smooth factor and the target texture passes through (per-pixel weights followed the
                            # textured luma: texture x1.11). Other methods keep the per-pixel rule.
                            y_hi = _gauss_fast(y_hi[None, None], max(0.5, radius * 0.5))[0, 0]
                        hi_w = 1.0 - ((y_hi - 0.85) / 0.35).clamp(0.0, 1.0)
                        w_map = (float(strength) * hi_w)[..., None]
                    else:
                        w_map = float(strength)
                    res = t_rgb * (1.0 - w_map) + matched * w_map
                if clamp:
                    res = res.clamp(0.0, 1.0)
                if apply_to_mask_only and m is not None:
                    m3 = m[..., None]
                    res = torch.where(m3 > 0, t_rgb + m3 * (res - t_rgb), t_rgb)
                if fin_t is not None:
                    res = torch.where(fin_t[..., None], res, t_in)
                if c > 3:
                    res = torch.cat([res, t_c[j][..., 3:]], dim=-1)
                out[s + j] = res.to(out.device)
        return (out,)

    def _match_color_legacy(self, target, reference, method, strength, mask_region, preserve_highlights, clamp,
                            mask):
        # Original b81ed10 body (lines 409-478) + the reinhard_lab HDR residual for out-of-range pixels only.
        tgt_b, ref_b = _match_batch(target.float(), reference.float())
        b, h, w, c = tgt_b.shape
        m_b = _prep_mask(mask, b, h, w, tgt_b.device)
        out_frames: List[np.ndarray] = []

        for i in range(b):
            check_interrupt()
            t_np = tgt_b[i].detach().cpu().numpy().astype(np.float32)
            r_np = ref_b[i].detach().cpu().numpy().astype(np.float32)
            t_rgb = t_np[:, :, :3]
            r_rgb = r_np[:, :, :3]

            sel = None
            if m_b is not None and mask_region != "all":
                m_np = m_b[i].detach().cpu().numpy()
                sel = (m_np >= 0.5) if mask_region == "inside_mask" else (m_np < 0.5)
                if sel.sum() < 16:
                    sel = None

            t_sample = t_rgb[sel].reshape(-1, 3) if sel is not None else t_rgb.reshape(-1, 3)
            if sel is not None and r_rgb.shape[:2] == sel.shape:
                r_sample = r_rgb[sel].reshape(-1, 3)
            else:
                r_sample = r_rgb.reshape(-1, 3)

            if method == "linear_gain_offset":
                mu_t = t_sample.mean(axis=0, keepdims=True)
                sd_t = t_sample.std(axis=0, keepdims=True) + 1e-5
                mu_r = r_sample.mean(axis=0, keepdims=True)
                sd_r = r_sample.std(axis=0, keepdims=True) + 1e-5
                matched = ((t_rgb.reshape(-1, 3) - mu_t) * (sd_r / sd_t) + mu_r).reshape(h, w, 3)
            elif method == "mkl":
                matched = _mkl_transfer_np(t_sample.astype(np.float64), r_sample.astype(np.float64), t_rgb.reshape(-1, 3).astype(np.float64)).reshape(h, w, 3)
            elif method == "reinhard_lab" and cv2 is not None and _out_of_unit(t_rgb, r_rgb):
                # L9.627: a frame with any target/reference value outside [0, 1]. Round 2 switched such a frame to
                # the HDR-correct torch Reinhard (statistics of the UNCLIPPED extended CIELAB); one pixel at 1.0001
                # then moved every in-range pixel (up to 0.0031: cv2's Lab is not the exact formula). Round 3 makes
                # the switch continuous: blend = smoothstep(excess / _RH_EXCESS_FULL), excess = mean distance
                # outside [0, 1] (target or reference, whichever is larger). blend 0 -> the old cv2 result with the
                # out-of-range pixels carried by the exact residual (continuous in each pixel); blend 1 -> the torch
                # Reinhard. In-range frames below keep the old cv2 arithmetic bit-identical.
                matched = _reinhard_hdr_frame(t_rgb, r_rgb, sel)
            elif method == "reinhard_lab" and cv2 is not None:
                t_lab = cv2.cvtColor(np.clip(t_rgb, 0.0, 1.0), cv2.COLOR_RGB2LAB)
                r_lab = cv2.cvtColor(np.clip(r_rgb, 0.0, 1.0), cv2.COLOR_RGB2LAB)
                ts_lab = t_lab[sel].reshape(-1, 3) if sel is not None else t_lab.reshape(-1, 3)
                rs_lab = r_lab[sel].reshape(-1, 3) if (sel is not None and r_lab.shape[:2] == sel.shape) else r_lab.reshape(-1, 3)
                mu_t, sd_t = ts_lab.mean(axis=0), ts_lab.std(axis=0) + 1e-5
                mu_r, sd_r = rs_lab.mean(axis=0), rs_lab.std(axis=0) + 1e-5
                out_lab = (t_lab - mu_t) * (sd_r / sd_t) + mu_r
                matched = cv2.cvtColor(out_lab.astype(np.float32), cv2.COLOR_LAB2RGB)
            elif method == "hm":
                matched = np.stack([
                    _hm_channel(t_sample[:, ch], r_sample[:, ch], t_rgb[:, :, ch]) for ch in range(3)
                ], axis=2)
            else:
                mu_t, sd_t = t_sample.mean(axis=0), t_sample.std(axis=0) + 1e-5
                mu_r, sd_r = r_sample.mean(axis=0), r_sample.std(axis=0) + 1e-5
                matched = (t_rgb - mu_t) * (sd_r / sd_t) + mu_r

            eff_strength = float(strength)
            if preserve_highlights:
                luma = 0.2126 * t_rgb[:, :, 0] + 0.7152 * t_rgb[:, :, 1] + 0.0722 * t_rgb[:, :, 2]
                hi_weight = 1.0 - np.clip((luma - 0.85) / 0.35, 0.0, 1.0)
                w_map = (eff_strength * hi_weight)[:, :, None]
            else:
                w_map = eff_strength

            res_rgb = t_rgb * (1.0 - w_map) + matched * w_map
            if clamp:
                res_rgb = np.clip(res_rgb, 0.0, 1.0)
            if c > 3:
                res_full = np.concatenate([res_rgb, t_np[:, :, 3:]], axis=2)
            else:
                res_full = res_rgb
            out_frames.append(res_full.astype(np.float32, copy=False))

        out_t = torch.from_numpy(np.stack(out_frames, axis=0)).to(device=target.device, dtype=torch.float32)
        return (out_t,)


class ImageToolboxC2C:
    """Compact HDR-safe multi-op image utility (exposure EV, lift/gamma/gain, contrast,
    saturation, sharpen, denoise, flip/rotate-90, and batch split).
    """

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Basic corrections in one node: exposure, lift, gamma, gain, contrast, saturation, sharpen, "
        "denoise, flip, rotate and batch split."
    )
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "rest")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "exposure_ev": ("FLOAT", {"default": 0.0, "min": -8.0, "max": 8.0, "step": 0.1,
                    "tooltip": "Exposure in stops. +1 doubles the brightness, -1 halves it."}),
                "lift": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Added to every value, so it moves the blacks most visibly."}),
                "gamma": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.02,
                    "tooltip": "Midtone brightness. Above 1 is brighter, below 1 darker."}),
                "gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.02,
                    "tooltip": "Multiplies every value."}),
                "contrast": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.02,
                    "tooltip": "Contrast around mid grey (0.5). 1 = unchanged."}),
                "saturation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.02,
                    "tooltip": "Colour strength. 0 = grey, 1 = unchanged."}),
                "sharpen": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Sharpening strength. 0 = off."}),
                "denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Softens fine noise by mixing in a slight blur. Fine detail softens too. 0 = off."}),
                "flip": (["none", "horizontal", "vertical", "both"], {"default": "none",
                    "tooltip": "Mirrors the picture: horizontal swaps left and right, vertical swaps top and "
                               "bottom."}),
                "rotate_90": (["0", "90", "180", "270"], {"default": "0",
                    "tooltip": "Turns the picture counter-clockwise by this many degrees, after the flip."}),
                "batch_split_at": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1, "tooltip": "0 = no split. >0 outputs first N frames on 'images' and remaining frames on 'rest'."}),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves HDR > 1.0)."}),
            },
        }

    def process(
        self,
        images: torch.Tensor,
        exposure_ev: float = 0.0,
        lift: float = 0.0,
        gamma: float = 1.0,
        gain: float = 1.0,
        contrast: float = 1.0,
        saturation: float = 1.0,
        sharpen: float = 0.0,
        denoise: float = 0.0,
        flip: str = "none",
        rotate_90: str = "0",
        batch_split_at: int = 0,
        clamp: bool = False,
    ):
        x = images.float()
        rgb = x[:, :, :, :3]

        if abs(exposure_ev) > 1e-6:
            rgb = rgb * (2.0 ** float(exposure_ev))
        if abs(gain - 1.0) > 1e-6 or abs(lift) > 1e-6:
            rgb = rgb * float(gain) + float(lift)
        if abs(gamma - 1.0) > 1e-6:
            inv_g = 1.0 / max(1e-4, float(gamma))
            rgb = torch.sign(rgb) * (rgb.abs().clamp_min(1e-7) ** inv_g)
        if abs(contrast - 1.0) > 1e-6:
            rgb = (rgb - 0.5) * float(contrast) + 0.5
        if abs(saturation - 1.0) > 1e-6:
            luma = 0.2126 * rgb[:, :, :, 0:1] + 0.7152 * rgb[:, :, :, 1:2] + 0.0722 * rgb[:, :, :, 2:3]
            rgb = luma + (rgb - luma) * float(saturation)

        if sharpen > 1e-5 or denoise > 1e-5:
            bchw = rgb.permute(0, 3, 1, 2).contiguous()
            if denoise > 1e-5:
                blurred = _gaussian_blur_bchw(bchw, 1.0 + 2.0 * float(denoise))
                bchw = bchw * (1.0 - float(denoise) * 0.65) + blurred * (float(denoise) * 0.65)
            if sharpen > 1e-5:
                low = _gaussian_blur_bchw(bchw, 1.5)
                bchw = bchw + float(sharpen) * (bchw - low)
            rgb = bchw.permute(0, 2, 3, 1).contiguous()

        out = torch.cat([rgb, x[:, :, :, 3:]], dim=-1) if x.shape[-1] > 3 else rgb

        if flip == "horizontal":
            out = torch.flip(out, dims=[2])
        elif flip == "vertical":
            out = torch.flip(out, dims=[1])
        elif flip == "both":
            out = torch.flip(out, dims=[1, 2])

        k_rot = {"0": 0, "90": 1, "180": 2, "270": 3}.get(str(rotate_90), 0)
        if k_rot:
            out = torch.rot90(out, k=k_rot, dims=[1, 2]).contiguous()

        if clamp:
            out = out.clamp(0.0, 1.0)

        split = int(batch_split_at or 0)
        if split > 0 and split < out.shape[0]:
            return (out[:split].contiguous(), out[split:].contiguous())
        return (out.contiguous(), out[:0].contiguous() if out.shape[0] == 0 else out[-1:].contiguous())


NODE_CLASS_MAPPINGS = {
    "RealignToSourceC2C": RealignToSourceC2C,
    "KeepDetailC2C": KeepDetailC2C,
    "ColorMatchC2C": ColorMatchC2C,
    "ImageToolboxC2C": ImageToolboxC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RealignToSourceC2C": "Realign to Source (C2C)",
    "KeepDetailC2C": "Keep Detail (C2C)",
    "ColorMatchC2C": "Color Match (C2C)",
    "ImageToolboxC2C": "Image Toolbox (C2C)",
}
