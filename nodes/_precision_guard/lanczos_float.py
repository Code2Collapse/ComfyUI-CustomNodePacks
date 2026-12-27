"""L9.605 S5 - float replacement of core ``comfy.utils.lanczos`` (design section 2.4, owner decision D1; default
ON since L9.635, owner 2026-12-22; a saved false / C2C_PRECISION_LANCZOS=0 keeps it off).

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
* small / thin items (per-item work of an axis <= SMALL_MAX, round 4): one dense (tiny matrix) or sparse-CSR matmul
  per axis and item, the whole call on ONE intra-op thread (restored after). Measured cost, 24-thread CPU, warm,
  IMAGE layout: RGB 8x8 .. 300x400 and 1 x 3840 -> 1 x 7680 / 3840 x 1 -> 7680 x 1 at 0.2-1.2x core. MEASURED
  EXCEPTION: a tiny LA / RGBA item (8x8 .. 64x64, and the thin 7 x 1000 / 1000 x 7 items) is 1.2-2.3x core
  (0.25-0.7 ms against 0.11-0.53 ms): the alpha path is ~20 torch ops of ~5-10 us each, a fixed cost PIL does not
  pay. Design 2.4 records this exception;
* finite LA / RGBA (round 5): one buffer (straight colour, alpha, premultiplied colour) filled by ONE copy of the
  channels-last input and resized once; the result is written back over the straight / alpha planes (no ``cat``, no
  strided elementwise op). Round 4 measured medium RGBA / LA downscales (448 .. 768 px, x0.25 .. x0.75) at
  1.4-2.2x core; round 5 measured (warm, IMAGE layout, interleaved, median) 128 .. 2048 px RGBA / LA downscales and
  upscales at 0.5-1.25x and 8K RGBA below core (``docs/evidence/L9.605/S5/round5/``). Output = round 4 within
  2.4e-7 (float rounding of the matmul layout; VERSION 5);
* SDR input (every value of a batch ITEM in [-SDR_TOL, 1 + SDR_TOL], i.e. float noise of upstream nodes allowed;
  NaN pixels are ignored for this test) -> that item clamped to [0, 1] (NaN stays NaN); HDR items are kept
  unclamped; fp16 / bf16 output saturates at the dtype maximum (lanczos overshoot never becomes inf);
* LA / RGBA: resized alpha clamped to [0, 1] (or the input alpha range), colour taken from the straight resize where
  alpha <= ALPHA_EPS and bounded by the straight resize's range (no blow-up by a near-zero alpha; an inf bound stays
  inf, so inf colour stays inf). This deliberately differs from a per-channel PIL "F" resize when alpha is not
  opaque; 1 / 3 channels and opaque alpha match PIL F. An inf ALPHA divides the colour as alpha 1 (+inf) / 0 (-inf)
  and the alpha output is its limit resize (+-inf kept): inf alpha never makes NaN;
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

import contextlib
import contextvars
import functools
import logging
import math
import operator
import warnings
from collections import OrderedDict
from typing import Optional, Tuple

import torch

log = logging.getLogger("C2C.PrecisionGuard")

VERSION = 5                       # part of the H5 cache-key salt; bump when the float output changes (5 = round 5)
SUPPORT = 3.0                     # Lanczos-3
ACTIVE: "contextvars.ContextVar[bool]" = contextvars.ContextVar("c2c_precision_lanczos", default=False)
# set by H2 per executing node: True only for a registry lanczos caller (the nodes H5 salts). The float path needs
# ACTIVE and NODE_ALLOW, so a node whose cache key is not salted never sees float output and never goes stale.
NODE_ALLOW: "contextvars.ContextVar[bool]" = contextvars.ContextVar("c2c_precision_lanczos_node", default=False)
ALPHA_EPS = 0.5 / 255.0           # resized alpha at or below this: colour = straight (non-premultiplied) resize
BAND_WINDOW = 96                  # banded matmul: about this many input samples per block of outputs
BAND_MIN, BAND_MAX = 16, 128      # outputs per block (measured best 64..128 at 4K / 8K, round 3)
INF_TOL = 1e-6                    # |resize(sign of inf)| above this -> the output is +-inf (limit rule)
SMALL_MAX = 1 << 23               # one-thread dense / sparse path: per-ITEM work of an axis at most this (round 4)
SDR_TOL = 2.0 ** -16              # an item is SDR if every value is in [-tol, 1 + tol] (float noise of upstream nodes)

CHUNK_MIN_BYTES = 256 * 2**20      # L9.654: working memory below this is never checked against the free memory

_CACHE: "OrderedDict[tuple, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
_CACHE_MAX = 32
_LOGGED: set = set()
STATS = {"float": 0, "fallback": 0, "chunked": 0}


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


def _sparse(in_size: int, out_size: int, device, dtype, absw: bool = False) -> torch.Tensor:
    """The axis as a sparse CSR matrix [out, in] (only the non-zero taps), cached per size / device / dtype."""
    key = ("csr", int(in_size), int(out_size), str(device), dtype, bool(absw))
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        return hit
    idx, w = coeffs(in_size, out_size)
    m = torch.zeros(out_size, in_size, dtype=torch.float64)
    m.scatter_add_(1, idx, w.abs() if absw else w)                # clamped edge taps carry weight 0
    with warnings.catch_warnings():                              # "sparse CSR is in beta": CSR @ dense is stable
        warnings.simplefilter("ignore", UserWarning)
        out = m.to(dtype).to_sparse_csr().to(device)
    _CACHE[key] = out
    if len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out


def _dense(in_size: int, out_size: int, device, dtype, absw: bool, right: bool) -> torch.Tensor:
    """The axis as a dense matrix [out, in] (``right`` = transposed [in, out], for ``x @ m``), cached."""
    key = ("dense", int(in_size), int(out_size), str(device), dtype, bool(absw), bool(right))
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        return hit
    m = _sparse(in_size, out_size, device, dtype, absw).to_dense()
    out = m.t().contiguous() if right else m
    _CACHE[key] = out
    if len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out


@contextlib.contextmanager
def _one_thread():
    """Run the block on ONE intra-op thread (restored in ``finally``). Measured on the 24-thread CPU (round 4):
    every multi-threaded op on a small tensor costs ~0.05-0.15 ms of thread wake-up and the banded path ~0.1 ms
    per block whatever its size, which made 32x32 -> 64x64 6.8x core and 3840x1 -> 7680x1 6.7x. The setting is
    process-wide for MKL: another thread running torch at the same moment also runs on one thread for that
    window (a small item: well under a millisecond)."""
    nt = torch.get_num_threads()
    if nt > 1:
        torch.set_num_threads(1)
    try:
        yield
    finally:
        if nt > 1:
            torch.set_num_threads(nt)


def _small_kind(rest: int, n: int, out_size: int) -> int:
    """0 = banded path, 1 = dense matmul, 2 = sparse-CSR matmul, from the per-ITEM work of one axis."""
    if rest * out_size * n <= SMALL_MAX:
        return 1
    k = int(math.ceil(SUPPORT * max(n / out_size, 1.0))) * 2 + 1
    return 2 if rest * out_size * k <= SMALL_MAX else 0


def _small(x: torch.Tensor, out_size: int, axis: int, absw: bool, dense: bool) -> torch.Tensor:
    """Small / thin fast path (round 4), on one thread: a dense matmul when the whole matrix is tiny, else one
    sparse-CSR matmul over the axis moved to the front (only the non-zero taps). ONE ITEM per matmul: a GEMM / bmm
    over several items measured item-variant (BLAS picks the kernel by the folded size, e.g. 300 -> 1 px)."""
    if x.shape[0] > 1:
        return torch.cat([_small(x[i:i + 1], out_size, axis, absw, dense) for i in range(x.shape[0])])
    with _one_thread():
        if dense:
            if axis == -1:
                return torch.matmul(x.contiguous(), _dense(x.shape[-1], out_size, x.device, x.dtype, absw, True))
            return torch.matmul(_dense(x.shape[-2], out_size, x.device, x.dtype, absw, False), x)
        m = _sparse(x.shape[axis], out_size, x.device, x.dtype, absw)
        xm = x.movedim(axis, 0)
        y = torch.matmul(m, xm.reshape(xm.shape[0], -1))
        return y.reshape(out_size, *xm.shape[1:]).movedim(0, axis)


def _axis(x: torch.Tensor, out_size: int, axis: int, absw: bool) -> torch.Tensor:
    """Resample one axis (-1 = width, -2 = height). The path depends on the per-ITEM size only (rest = elements of
    one batch item per axis sample), so an item's output never depends on the batch size."""
    n = x.shape[axis]
    kind = 0 if _tf32(x) else _small_kind(x[:1].numel() // n, n, out_size)   # TF32 matmul: keep the fp32 tap loop
    if kind:
        return _small(x, out_size, axis, absw, kind == 1)
    if axis == -1:
        return _rows(x.transpose(-1, -2).contiguous(), out_size, absw).transpose(-1, -2)
    return _rows(x.contiguous(), out_size, absw)


def _linear(x: torch.Tensor, width: int, height: int, absw: bool = False) -> torch.Tensor:
    """Separable resample of finite ``x``: horizontal pass first, then vertical (Pillow's order); an unchanged axis
    is not resampled (Pillow copies it)."""
    if x.shape[-1] != width:
        x = _axis(x, width, -1, absw)
    if x.shape[-2] != height:
        x = _axis(x, height, -2, absw)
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


def _bounds(t: torch.Tensor):
    """Host lists ``[item]`` of amin / amax (NaN propagates). The item is flattened in MEMORY order (dims sorted by
    stride: a view, no copy, for the channels-last IMAGE of common_upscale) and reduced by amin + amax: aminmax
    over several small rows and amin over strided dims both measured 0.17-3 ms (round 4)."""
    order = sorted(range(1, t.ndim), key=lambda d: -t.stride(d))
    flat = t.permute(0, *order).reshape(t.shape[0], -1)
    return flat.amin(dim=-1).tolist(), flat.amax(dim=-1).tolist()


def _clamp_items(t: torch.Tensor, lo, hi) -> torch.Tensor:
    """Clamp item i of ``t`` to [min(lo[i], 0), max(hi[i], 1)] (host lists; NaN bounds count as 0 / 1, the round 2
    fmin / fmax rule). One scalar clamp when every item has the same bounds (the usual [0, 1] alpha)."""
    los = [min(v, 0.0) if v == v else 0.0 for v in lo]
    his = [max(v, 1.0) if v == v else 1.0 for v in hi]
    if all(v == los[0] for v in los) and all(v == his[0] for v in his):
        return t.clamp(los[0], his[0])
    shape = (len(los),) + (1,) * (t.ndim - 1)
    return torch.clamp(t, torch.tensor(los, dtype=t.dtype, device=t.device).view(shape),
                       torch.tensor(his, dtype=t.dtype, device=t.device).view(shape))


def _free_bytes(device: torch.device) -> Optional[float]:
    try:
        import comfy.model_management as mm  # type: ignore
        return float(mm.get_free_memory(device))
    except Exception:  # noqa: BLE001 - outside ComfyUI
        if device.type != "cpu":
            return None
        try:
            import psutil  # type: ignore
            return float(psutil.virtual_memory().available)
        except Exception:  # noqa: BLE001
            return None


def _peak_bytes(samples: torch.Tensor, width: int, height: int) -> int:
    """Working memory of ``_lanczos_whole``: the compute-dtype copy, the LA / RGBA buffer and the larger of the two
    axis passes (input copy + result)."""
    B = int(samples.shape[0])
    ch = int(samples.shape[1]) if samples.ndim == 4 else 1
    H, W = (int(v) for v in samples.shape[-2:])
    size = 8 if samples.dtype == torch.float64 else 4
    n = 2 * ch - 1 if ch in (2, 4) else ch
    a, m, o = B * n * H * W * size, B * n * H * width * size, B * n * height * width * size
    held = (0 if samples.dtype in (torch.float32, torch.float64) else B * ch * H * W * size) + (a if n != ch else 0)
    return held + max(a + m if W != width else 0, 2 * m + o if H != height else 0)


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError)):
        return True
    s = str(exc).lower()
    return isinstance(exc, RuntimeError) and ("not enough memory" in s or "out of memory" in s
                                              or "allocate memory" in s)


def _whole_or_none(samples: torch.Tensor, width: int, height: int):
    """(done, result) of the whole-batch path; (False, None) when it ran out of memory. Returning (instead of retrying in
    the handler) releases the failed attempt's tensors with its traceback."""
    try:
        return True, _lanczos_whole(samples, width, height)
    except Exception as exc:  # noqa: BLE001
        if not _is_oom(exc):
            raise
        return False, None


def lanczos_float(samples: torch.Tensor, width: int, height: int) -> Optional[torch.Tensor]:
    """Float lanczos with the core function's shape rules, or None when the original must handle the call.

    L9.654: a batch whose working memory does not fit (a long 4K clip) is resized in chunks of images instead of failing
    into core's 8-bit lanczos. A batch that fits takes the whole-batch path, unchanged: MKL splits a batched matmul over
    the threads by batch size, so chunks differ from it by float rounding (measured 6.1e-6 RGBA, at worst 7.2e-6 over 60
    random sizes; <= 3.6e-7 RGB /
    mask) and are used only where the alternative is 8 bits."""
    B = int(samples.shape[0]) if isinstance(samples, torch.Tensor) and samples.ndim in (3, 4) else 0
    if B < 2 or not samples.is_floating_point() or type(width) is not int or type(height) is not int \
            or width < 1 or height < 1 or (samples.ndim == 4 and not 1 <= samples.shape[1] <= 4):
        return _lanczos_whole(samples, width, height)
    step = B
    need = _peak_bytes(samples, width, height)
    if need > CHUNK_MIN_BYTES:                         # smaller calls never pay the memory query
        free = _free_bytes(samples.device)
        if free is not None and need > free:
            out_bytes = B * (samples.shape[1] if samples.ndim == 4 else 1) * width * height * samples.element_size()
            step = max(1, min(B - 1, int(B * 0.5 * max(0.0, free - out_bytes) / need)))
    if step == B:
        done, out = _whole_or_none(samples, width, height)
        if done:
            return out
        step = max(1, B // 4)
    shape = (B, height, width) if samples.ndim == 3 or samples.shape[1] == 1 else (B, samples.shape[1], height, width)
    res = torch.empty(shape, dtype=samples.dtype, device=samples.device)
    i = 0
    while i < B:
        done, part = _whole_or_none(samples[i:i + step], width, height)
        if not done:
            if step == 1:
                raise MemoryError("float lanczos: not enough memory for one image")
            step = max(1, step // 2)
            continue
        if part is None:
            return None
        res[i:i + step] = part
        i += step
        del part
    STATS["chunked"] += 1
    return res


def _lanczos_whole(samples: torch.Tensor, width: int, height: int) -> Optional[torch.Tensor]:
    """``lanczos_float`` on the whole batch at once."""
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
    # a small ITEM (every resized axis on the small path) runs the whole call on one thread: the cost of a small
    # image is the number of ops, and each multi-threaded op pays the thread wake-up (round 4). Decided per item,
    # so the batch size never changes an item's arithmetic.
    ch = x.shape[1] if x.ndim == 4 else 1
    ch = 2 * ch - 1 if ch in (2, 4) else ch            # LA / RGBA resize premultiplied + alpha + straight together
    H, W = x.shape[-2:]
    small = ((W == width or _small_kind(ch * H, W, width)) and
             (H == height or _small_kind(ch * width, H, height)))
    if not small:
        return _run(samples, x, width, height)
    with _one_thread():
        # channels-last IMAGE (common_upscale's movedim): strided elementwise ops measured 50-70 us each on a 64x64
        # RGBA, a contiguous copy of a small item costs a few us
        return _run(samples, x.contiguous(), width, height)


def _alpha_finite(x: torch.Tensor, width: int, height: int):
    """Finite LA / RGBA fast path (round 5): the same arithmetic as the general alpha path, laid out so a medium
    image pays no strided elementwise op, no ``cat`` and no output copy. ``x`` = [B, nc + 1, H, W] (colour, alpha)
    in any memory layout; returns None when it is not finite. ONE buffer [B, 2 nc + 1, H, W] = (straight colour, alpha, premultiplied colour): the
    channels-last IMAGE is copied into its first nc + 1 planes (the only copy of the input), the premultiplied colour
    is written into the last nc planes, the buffer is resized once, and the unpremultiplied colour and clamped alpha
    are written back over the straight colour / alpha planes after the straight range was read. Round 4 measured
    1.4-2.2x core at 448..768 px RGBA / LA downscales; ~2/3 of it was strided copies, ``cat`` and reductions over a
    strided slice, the resize itself ~1.6 ms. Returns (y [B, nc + 1, h, w], lo, hi) with the per-item host bounds of
    ``x``."""
    B, nc = x.shape[0], x.shape[1] - 1
    buf = torch.empty(B, 2 * nc + 1, *x.shape[-2:], dtype=x.dtype, device=x.device)
    buf[:, :nc + 1].copy_(x)
    lol, hil = _bounds(buf[:, :nc + 1])
    if not (all(math.isfinite(v) for v in lol) and all(math.isfinite(v) for v in hil)):
        return None
    alo, ahi = _bounds(buf[:, nc:nc + 1])
    torch.mul(buf[:, :nc], buf[:, nc:nc + 1], out=buf[:, nc + 1:])
    y = resize_float(buf, width, height, True)
    straight, ya = y[:, :nc], y[:, nc:nc + 1]
    ya.copy_(_clamp_items(ya, alo, ahi))               # coverage: rings back into [0, 1] (or the input alpha range)
    sf = straight.reshape(B, nc, -1) if straight.is_contiguous() else straight.contiguous().view(B, nc, -1)
    blo, bhi = sf.amin(dim=-1)[..., None, None], sf.amax(dim=-1)[..., None, None]
    ok = ya > ALPHA_EPS
    col = y[:, nc + 1:] / torch.where(ok, ya, 1.0)
    if not bool(ok.all()):
        col = torch.where(ok, col, straight)
    torch.clamp(col, blo, bhi, out=straight)          # bounded by the straight resize's range, as round 4
    out = y[:, :nc + 1]
    if B > 1:
        out = out.contiguous()                         # a batch: the colour + alpha planes are not adjacent
    elif y.numel() >= (1 << 22):
        out = out.clone()                              # a big view would keep the premultiplied planes alive
    return out, lol, hil


def _run(samples: torch.Tensor, x: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """The float path proper (``x`` = ``samples`` in the compute dtype, mask squeezed)."""
    if x.ndim == 4 and x.shape[1] in (2, 4):
        fast = _alpha_finite(x, width, height)        # None: not finite, the general path below handles it
        if fast is not None:
            y, lol, hil = fast
            return _finish(samples, y, [lv >= -SDR_TOL and hv <= 1 + SDR_TOL for lv, hv in zip(lol, hil)])
    # per-item bounds: one amin + one amax, read on the host once (round 4: the small-image cost is the NUMBER of
    # ops, ~5-10 us each); NaN-free bounds when the input is not finite (one NaN pixel keeps the SDR clamp)
    lol, hil = _bounds(x)
    finite = all(math.isfinite(v) for v in lol) and all(math.isfinite(v) for v in hil)
    if not finite:
        nan = torch.isnan(x)
        if bool(nan.any()):
            lol = _bounds(torch.where(nan, torch.full_like(x, math.inf), x))[0]
            hil = _bounds(torch.where(nan, torch.full_like(x, -math.inf), x))[1]
    sdr = [lv >= -SDR_TOL and hv <= 1 + SDR_TOL for lv, hv in zip(lol, hil)]     # PER ITEM
    if x.ndim == 4 and x.shape[1] in (2, 4):           # PIL resizes LA / RGBA premultiplied
        a, c = x[:, -1:], x[:, :-1]
        nc = c.shape[1]
        ainf = not finite and bool(torch.isinf(a).any())
        # inf alpha (round 4): the colour is divided by alpha counted as 1 (+inf) / 0 (-inf), so inf / inf never
        # makes NaN; the alpha OUTPUT is the limit resize of the real alpha (inf stays inf)
        ac = torch.where(torch.isposinf(a), torch.ones_like(a), torch.where(torch.isneginf(a), torch.zeros_like(a),
                                                                             a)) if ainf else a
        ca = c * ac if finite else torch.where(ac == 0, torch.zeros_like(c), c * ac)  # inf * 0 alpha -> 0, as PIL
        # premultiplied colour, alpha and the straight colour in ONE resize (round 4: half the small-image ops)
        y = resize_float(torch.cat([ca, ac, c], dim=1), width, height, True if finite else None)
        ya = _clamp_items(y[:, nc:nc + 1], *_bounds(ac))   # coverage: rings back into [0, 1] (or the input alpha range)
        straight = y[:, nc + 1:]
        ok = ya > ALPHA_EPS
        col = torch.where(ok, y[:, :nc] / torch.where(ok, ya, 1.0), straight)
        # unpremultiplying by a small resized alpha amplifies ringing without limit (HDR has no clamp): keep the
        # colour inside the range of the straight (non-premultiplied) resize = input range + normal overshoot.
        # +-inf bounds stay +-inf (round 4: nan_to_num's default turned them into +-FLT_MAX and cut inf colour)
        sf = straight.reshape(*straight.shape[:2], -1)
        blo, bhi = sf.amin(dim=-1)[..., None, None], sf.amax(dim=-1)[..., None, None]
        if not finite:
            blo = torch.nan_to_num(blo, nan=-math.inf, posinf=math.inf, neginf=-math.inf)
            bhi = torch.nan_to_num(bhi, nan=math.inf, posinf=math.inf, neginf=-math.inf)
        col = torch.clamp(col, blo, bhi)
        if ainf:
            ya = _clamp_items(resize_float(a, width, height, None),
                              *_bounds(torch.where(torch.isnan(a), torch.zeros_like(a), a)))
        y = torch.cat([col, ya], dim=1)
    else:
        y = resize_float(x, width, height, True if finite else None)
    return _finish(samples, y, sdr)


def _finish(samples: torch.Tensor, y: torch.Tensor, sdr) -> torch.Tensor:
    """Per-item SDR clamp, fp16 / bf16 saturation and the cast back to the caller's dtype / device."""
    if y.untyped_storage().data_ptr() == samples.untyped_storage().data_ptr():
        y = y.clone()                                  # unchanged size: never clamp the caller's tensor in place
    if all(sdr):
        y.clamp_(0.0, 1.0)
    elif any(sdr):
        for i, keep in enumerate(sdr):
            if keep:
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
