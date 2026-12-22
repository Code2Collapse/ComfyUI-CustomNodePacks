"""L9.605 S5 - float replacement of core ``comfy.utils.lanczos`` (design section 2.4, owner decision D1: opt-in,
default off, EXPERIMENTAL).

Core's lanczos casts to uint8 (truncating), resizes with PIL and divides by 255: every caller (``ImageScale`` lanczos,
``FluxKontextImageScale``, ``ImageStitch`` ...) snaps to 256 levels and clips HDR, even at an unchanged size. This
module resizes in float with the Lanczos-3 kernel of Pillow, reimplemented in torch from the algorithm of Pillow's
``Resample.c`` (``precompute_coeffs``; Pillow is HPND). No ComfyUI core code is copied.

Rules (design 2.4):
* the shape rules of the core function are kept: ``[B,1,H,W]`` -> ``[B,h,w]``, ``[B,H,W]`` -> ``[B,h,w]``,
  ``[B,C,H,W]`` -> ``[B,C,h,w]``; 2 / 4 channels are resized premultiplied by the last channel, as PIL does for
  LA / RGBA;
* each axis is a banded matmul (blocks of outputs x one contiguous input window, BLAS); on CUDA with TF32 matmul an
  elementwise tap loop keeps full fp32 precision;
* SDR input (every value of a batch ITEM in [-SDR_TOL, 1 + SDR_TOL], i.e. float noise of upstream nodes allowed)
  -> that item clamped to [0, 1]; HDR items are kept unclamped; fp16 / bf16 output saturates at the dtype maximum
  (lanczos overshoot never becomes inf);
* LA / RGBA: resized alpha clamped to [0, 1] (or the input alpha range), colour taken from the straight resize where
  alpha <= ALPHA_EPS and bounded by the straight resize's range (no blow-up by a near-zero alpha). This deliberately
  differs from a per-channel PIL "F" resize when alpha is not opaque; 1 / 3 channels and opaque alpha match PIL F;
* inf is resampled as a limit (finite part + M * sign, M -> inf): +-inf where the weighted sign is non-zero, never
  inf - inf = NaN; NaN reaches only outputs that give it a non-zero weight; every item takes the same path, so an
  item's output does not depend on the other items of the batch;
* the flag is read from the per-prompt snapshot (``ACTIVE``, set by H1) AND the executing node must be a registry
  lanczos caller (``NODE_ALLOW``, set by H2; exactly the nodes H5 salts). Otherwise the ORIGINAL function is called
  with the same arguments (bit-identical), so an unsalted node's cached output never depends on the flag;
* anything the float path does not handle (other ranks, > 4 channels, empty batch, size < 1 or not an int, integer dtype) and any
  exception falls back to the original.
"""
from __future__ import annotations

import contextvars
import functools
import logging
import math
import operator
from collections import OrderedDict
from typing import Optional, Tuple

import torch

log = logging.getLogger("C2C.PrecisionGuard")

VERSION = 3                       # part of the H5 cache-key salt; bump when the float output changes (3 = round 3)
SUPPORT = 3.0                     # Lanczos-3
ACTIVE: "contextvars.ContextVar[bool]" = contextvars.ContextVar("c2c_precision_lanczos", default=False)
# set by H2 per executing node: True only for a registry lanczos caller (the nodes H5 salts). The float path needs
# ACTIVE and NODE_ALLOW, so a node whose cache key is not salted never sees float output and never goes stale.
NODE_ALLOW: "contextvars.ContextVar[bool]" = contextvars.ContextVar("c2c_precision_lanczos_node", default=False)
ALPHA_EPS = 0.5 / 255.0           # resized alpha at or below this: colour = straight (non-premultiplied) resize
BAND_WINDOW = 96                  # banded matmul: about this many input samples per block of outputs
BAND_MIN, BAND_MAX = 16, 128      # outputs per block (measured best 64..128 at 4K / 8K, round 3)
INF_TOL = 1e-6                    # |resize(sign of inf)| above this -> the output is +-inf (limit rule)
SDR_TOL = 2.0 ** -16              # an item is SDR if every value is in [-tol, 1 + tol] (float noise of upstream nodes)

_CACHE: "OrderedDict[tuple, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
_CACHE_MAX = 32
_LOGGED: set = set()
STATS = {"float": 0, "fallback": 0}


def _lanczos(t: torch.Tensor) -> torch.Tensor:
    """sinc(t) * sinc(t / 3) on -3 <= t < 3, else 0 (float64)."""
    def sinc(v):
        pv = v * math.pi
        return torch.where(v == 0, torch.ones_like(v), torch.sin(pv) / torch.where(v == 0, torch.ones_like(pv), pv))
    inside = (t >= -SUPPORT) & (t < SUPPORT)
    return torch.where(inside, sinc(t) * sinc(t / SUPPORT), torch.zeros_like(t))


def coeffs(in_size: int, out_size: int, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """(index [out, k] int64, weight [out, k] float64) of one resampling axis, after Pillow's precompute_coeffs:
    the filter is stretched by the reduction factor, taps are cut at the image edge and renormalised."""
    key = (int(in_size), int(out_size), str(device))
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        return hit
    scale = in_size / out_size
    fs = max(scale, 1.0)
    support = SUPPORT * fs
    ksize = int(math.ceil(support)) * 2 + 1
    center = (torch.arange(out_size, dtype=torch.float64) + 0.5) * scale
    xmin = torch.trunc(center - support + 0.5).clamp(min=0).to(torch.int64)
    xmax = torch.trunc(center + support + 0.5).clamp(max=in_size).to(torch.int64)
    count = (xmax - xmin).clamp(min=0)
    taps = torch.arange(ksize, dtype=torch.int64)
    pos = xmin[:, None] + taps[None, :]                          # [out, k]
    valid = taps[None, :] < count[:, None]
    w = _lanczos((pos.to(torch.float64) - center[:, None] + 0.5) / fs)
    w = torch.where(valid, w, torch.zeros_like(w))
    ww = w.sum(dim=1, keepdim=True)
    w = torch.where(ww != 0, w / torch.where(ww != 0, ww, torch.ones_like(ww)), w)
    idx = pos.clamp(0, in_size - 1)
    out = (idx.to(device), w.to(device))
    _CACHE[key] = out
    if len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out


def _bands(in_size: int, out_size: int, device, dtype, absw: bool = False):
    """The axis as a list of dense blocks ``(o0, o1, i0, i1, M[o1-o0, i1-i0])``: each run of output samples reads
    one contiguous input window, so the axis is a few dozen small BLAS matmuls (banded; a full dense matrix wastes
    in*out work and was 2-3x core at 8K, round 3). ``absw`` = |weight| (NaN-support mask)."""
    key = ("bands", int(in_size), int(out_size), str(device), dtype, bool(absw))
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        return hit
    idx, w = coeffs(in_size, out_size)
    if absw:
        w = w.abs()
    scale = in_size / out_size
    bo = int(min(BAND_MAX, max(BAND_MIN, round(BAND_WINDOW / max(scale, 1e-9)))))
    out = []
    for o0 in range(0, out_size, bo):
        o1 = min(out_size, o0 + bo)
        ii, ww = idx[o0:o1], w[o0:o1]
        nz = ww != 0
        if bool(nz.any()):
            i0, i1 = int(ii[nz].min()), int(ii[nz].max()) + 1
        else:
            i0, i1 = 0, 1
        m = torch.zeros(o1 - o0, i1 - i0, dtype=torch.float64)
        m.scatter_add_(1, (ii - i0).clamp(0, i1 - i0 - 1), torch.where(nz, ww, torch.zeros_like(ww)))
        out.append((o0, o1, i0, i1, m.to(device=device, dtype=dtype)))
    _CACHE[key] = out
    if len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out


def _tf32(x: torch.Tensor) -> bool:
    """True when a CUDA fp32 matmul would run in TF32 (10-bit mantissa): the elementwise tap loop is used instead."""
    if not x.is_cuda or x.dtype != torch.float32:
        return False
    try:
        return bool(torch.backends.cuda.matmul.allow_tf32) or torch.get_float32_matmul_precision() != "highest"
    except Exception:  # noqa: BLE001
        return True


def _rows(x: torch.Tensor, out_size: int, absw: bool = False) -> torch.Tensor:
    """Resample dim -2 of a contiguous ``x`` [..., N, M] to ``out_size`` rows."""
    if _tf32(x):
        idx, w = coeffs(x.shape[-2], out_size, x.device)
        w = (w.abs() if absw else w).to(x.dtype)
        acc = None
        for k in range(idx.shape[1]):
            term = x.index_select(-2, idx[:, k]) * w[:, k, None]
            acc = term if acc is None else acc.add_(term)
        return acc
    out = torch.empty(*x.shape[:-2], out_size, x.shape[-1], dtype=x.dtype, device=x.device)
    for o0, o1, i0, i1, m in _bands(x.shape[-2], out_size, x.device, x.dtype, absw):
        out[..., o0:o1, :] = torch.matmul(m, x[..., i0:i1, :])
    return out


def _linear(x: torch.Tensor, width: int, height: int, absw: bool = False) -> torch.Tensor:
    """Separable resample of finite ``x``: horizontal pass first, then vertical (Pillow's order); an unchanged axis
    is not resampled (Pillow copies it)."""
    if x.shape[-1] != width:
        x = _rows(x.transpose(-1, -2).contiguous(), width, absw).transpose(-1, -2)
    if x.shape[-2] != height:
        x = _rows(x.contiguous(), height, absw)
    return x


def resize_float(x: torch.Tensor, width: int, height: int, finite: Optional[bool] = None) -> torch.Tensor:
    """``x`` = [..., H, W] float. Non-finite input is resampled as a limit, never as inf - inf (round 3):
    ``x = f + M * s`` with f the finite part and s = sign of the infinities; the output is ``resize(f) + M *
    resize(s)`` for M -> inf, i.e. +-inf where resize(s) is clearly non-zero, else resize(f). NaN reaches exactly
    the outputs whose taps give it a non-zero weight. ``finite`` = known finiteness (None = test it)."""
    if finite is None:
        finite = bool(torch.isfinite(x).all())
    if finite:
        return _linear(x, width, height)
    inf, nan = torch.isinf(x), torch.isnan(x)
    y = _linear(torch.where(inf | nan, torch.zeros_like(x), x), width, height)
    if bool(inf.any()):
        s = _linear(torch.where(inf, torch.sign(x), torch.zeros_like(x)), width, height)
        y = torch.where(s > INF_TOL, torch.full_like(y, math.inf),
                        torch.where(s < -INF_TOL, torch.full_like(y, -math.inf), y))
    if bool(nan.any()):
        n = _linear(nan.to(x.dtype), width, height, absw=True)
        y = torch.where(n > 0, torch.full_like(y, math.nan), y)
    return y


def _item_bounds(t: torch.Tensor, keep: int):
    """Per-item amin/amax over every dim after the first ``keep`` dims, shaped for broadcasting (NaN propagates)."""
    flat = t.reshape(*t.shape[:keep], -1)
    shape = list(t.shape[:keep]) + [1] * (t.ndim - keep)
    lo, hi = torch.aminmax(flat, dim=-1)
    return lo.reshape(shape), hi.reshape(shape)


def lanczos_float(samples: torch.Tensor, width: int, height: int) -> Optional[torch.Tensor]:
    """Float lanczos with the core function's shape rules, or None when the original must handle the call."""
    if not isinstance(samples, torch.Tensor) or not samples.is_floating_point():
        return None
    try:
        width, height = operator.index(width), operator.index(height)   # 12.7 -> core runs (and raises, as core does)
    except TypeError:
        return None
    if width < 1 or height < 1 or samples.ndim not in (3, 4) or samples.shape[0] == 0:
        return None
    if samples.ndim == 4 and samples.shape[1] > 4:
        return None
    if samples.shape[-1] < 1 or samples.shape[-2] < 1:
        return None
    cdt = torch.float64 if samples.dtype == torch.float64 else torch.float32
    x = samples.to(cdt)
    if x.ndim == 4 and x.shape[1] == 1:
        x = x[:, 0]                                    # core squeezes a mask-shaped input: [B,1,H,W] -> [B,h,w]
    lo, hi = _item_bounds(x, 1)
    finite = bool(torch.isfinite(lo).all()) and bool(torch.isfinite(hi).all())
    sdr = (lo >= -SDR_TOL) & (hi <= 1 + SDR_TOL)       # PER ITEM; NaN -> False for that item only
    if x.ndim == 4 and x.shape[1] in (2, 4):           # PIL resizes LA / RGBA premultiplied
        a, c = x[:, -1:], x[:, :-1]
        ca = c * a if finite else torch.where(a == 0, torch.zeros_like(c), c * a)    # inf * 0 alpha -> 0, as PIL
        y = resize_float(torch.cat([ca, a], dim=1), width, height, True if finite else None)
        alo, ahi = _item_bounds(a, 1)
        ya = torch.minimum(torch.maximum(y[:, -1:], torch.fmin(alo, torch.zeros_like(alo))),
                           torch.fmax(ahi, torch.ones_like(ahi)))       # coverage: rings back into [0, 1]
        straight = resize_float(c, width, height, True if finite else None)
        ok = ya > ALPHA_EPS
        col = torch.where(ok, y[:, :-1] / torch.where(ok, ya, torch.ones_like(ya)), straight)
        # unpremultiplying by a small resized alpha amplifies ringing without limit (HDR has no clamp): keep the
        # colour inside the range of the straight (non-premultiplied) resize = input range + normal overshoot
        blo, bhi = _item_bounds(straight, 2)
        blo = torch.nan_to_num(blo, nan=-math.inf)
        bhi = torch.nan_to_num(bhi, nan=math.inf)
        col = torch.minimum(torch.maximum(col, blo), bhi)
        y = torch.cat([col, ya], dim=1)
    else:
        y = resize_float(x, width, height, True if finite else None)
    if y.untyped_storage().data_ptr() == samples.untyped_storage().data_ptr():
        y = y.clone()                                  # unchanged size: never clamp the caller's tensor in place
    if bool(sdr.all()):
        y.clamp_(0.0, 1.0)
    elif bool(sdr.any()):
        for i in torch.nonzero(sdr.reshape(-1)).reshape(-1).tolist():
            y[i].clamp_(0.0, 1.0)
    if samples.dtype in (torch.float16, torch.bfloat16):
        big = torch.finfo(samples.dtype).max           # lanczos overshoot past the fp16 maximum saturates, not inf
        y = torch.where(torch.isfinite(y), y.clamp(-big, big), y)
    return y.to(samples.device, samples.dtype)


def make_wrapper(orig, mark: str):
    @functools.wraps(orig)
    def lanczos(samples, width, height):
        if not (ACTIVE.get() and NODE_ALLOW.get()):
            return orig(samples, width, height)
        try:
            out = lanczos_float(samples, width, height)
        except Exception as exc:  # noqa: BLE001 - never raise into core: the original runs instead
            key = type(exc).__name__
            if key not in _LOGGED:
                _LOGGED.add(key)
                log.warning("[precision] float lanczos failed (%s), core lanczos used", exc)
            out = None
        if out is None:
            STATS["fallback"] += 1
            return orig(samples, width, height)
        STATS["float"] += 1
        return out
    setattr(lanczos, mark, True)
    return lanczos
