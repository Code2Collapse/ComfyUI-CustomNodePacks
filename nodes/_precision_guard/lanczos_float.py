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
* SDR input (every value of a batch ITEM in [0, 1]) -> that item clamped to [0, 1]; HDR items are kept unclamped;
* LA / RGBA: resized alpha clamped to [0, 1] (or the input alpha range), colour taken from the straight resize where
  alpha <= ALPHA_EPS and bounded by the straight resize's range (no blow-up by a near-zero alpha); inf / NaN never
  spread through zero-weight taps;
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

VERSION = 2                       # part of the H5 cache-key salt; bump when the float output changes (2 = round 2)
SUPPORT = 3.0                     # Lanczos-3
ACTIVE: "contextvars.ContextVar[bool]" = contextvars.ContextVar("c2c_precision_lanczos", default=False)
# set by H2 per executing node: True only for a registry lanczos caller (the nodes H5 salts). The float path needs
# ACTIVE and NODE_ALLOW, so a node whose cache key is not salted never sees float output and never goes stale.
NODE_ALLOW: "contextvars.ContextVar[bool]" = contextvars.ContextVar("c2c_precision_lanczos_node", default=False)
ALPHA_EPS = 0.5 / 255.0           # resized alpha at or below this: colour = straight (non-premultiplied) resize
DENSE_MIN_TAPS = 8                # taps from which one axis is a dense matmul: every downscale (Lanczos-3 upscale = 7)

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


def _dense(in_size: int, out_size: int, device, dtype) -> torch.Tensor:
    """Dense [out, in] weight matrix of one axis (wide kernels = downscales). Built per call, not cached: one can
    be tens of MB."""
    idx, w = coeffs(in_size, out_size, device)
    return torch.zeros(out_size, in_size, dtype=torch.float64, device=w.device).scatter_add_(1, idx, w).to(dtype)


def _axis(x: torch.Tensor, dim: int, out_size: int, finite: bool = True) -> torch.Tensor:
    idx, w = coeffs(x.shape[dim], out_size, x.device)
    nd = x.ndim
    if finite and idx.shape[1] >= DENSE_MIN_TAPS and dim in (nd - 1, nd - 2) \
            and not (x.is_cuda and torch.backends.cuda.matmul.allow_tf32):
        # a downscale is one BLAS matmul instead of ksize gathers (measured faster at 1.2x..60x, cost round 2)
        m = _dense(x.shape[dim], out_size, x.device, x.dtype)
        return torch.matmul(x, m.t()) if dim == nd - 1 else torch.matmul(m, x)
    w = w.to(x.dtype)
    shape = [1] * nd
    shape[dim] = out_size
    acc = None
    for k in range(idx.shape[1]):
        wk = w[:, k].reshape(shape)
        term = x.index_select(dim, idx[:, k]) * wk
        if not finite:                                 # inf * 0 (zero / edge-clamped tap) must not become NaN
            term = torch.where(wk == 0, torch.zeros_like(term), term)
        acc = term if acc is None else acc.add_(term)
    return acc


def resize_float(x: torch.Tensor, width: int, height: int, finite: bool = True) -> torch.Tensor:
    """``x`` = [..., H, W] float. Horizontal pass first, then vertical (Pillow's order); an unchanged axis is not
    resampled (Pillow copies it). ``finite=False`` (inf / NaN in the input) masks zero-weight taps."""
    if x.shape[-1] != width:
        x = _axis(x, x.ndim - 1, width, finite)
    if x.shape[-2] != height:
        x = _axis(x, x.ndim - 2, height, finite)
    return x


def _item_bounds(t: torch.Tensor, keep: int):
    """Per-item amin/amax over every dim after the first ``keep`` dims, shaped for broadcasting (NaN propagates)."""
    flat = t.reshape(*t.shape[:keep], -1)
    shape = list(t.shape[:keep]) + [1] * (t.ndim - keep)
    return flat.amin(-1).reshape(shape), flat.amax(-1).reshape(shape)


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
    sdr = (lo >= 0) & (hi <= 1)                        # PER ITEM; NaN -> False for that item only
    if x.ndim == 4 and x.shape[1] in (2, 4):           # PIL resizes LA / RGBA premultiplied
        a, c = x[:, -1:], x[:, :-1]
        y = resize_float(torch.cat([c * a, a], dim=1), width, height, finite)
        alo, ahi = _item_bounds(a, 1)
        ya = torch.minimum(torch.maximum(y[:, -1:], torch.fmin(alo, torch.zeros_like(alo))),
                           torch.fmax(ahi, torch.ones_like(ahi)))       # coverage: rings back into [0, 1]
        straight = resize_float(c, width, height, finite)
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
        y = resize_float(x, width, height, finite)
    if bool(sdr.any()):
        y = torch.where(sdr, y.clamp(0.0, 1.0), y)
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
