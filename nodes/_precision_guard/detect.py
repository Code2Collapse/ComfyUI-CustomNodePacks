"""L9.605 S1 - L1 Precision Lens detectors (docs/design/L9.605/README.md section 2.1). Detect only: never changes data.

* Slots by DECLARED type (``RETURN_TYPES`` / ``INPUT_TYPES``; V3 classes expose both as class properties), compared
  with ``str.__str__(t) == "IMAGE"`` so wildcard type objects are never hashed (2.1.1).
* Grid test on 4096 sampled values. Indices come from a module-private CPU ``torch.Generator`` seeded with
  ``zlib.crc32(f"{class_type}|{slot}")`` - the global RNG is never touched; the tensor is gathered, never reshaped
  (2.1.2). dtype-aware: fp32/fp64 ``|t*255 - round(t*255)| < 1e-3``; fp16 exact compare against the fp16-cast grid;
  bf16 is always ``carrier``.
* Range test: ``torch.aminmax`` on the strided view ``t[::max(1,B//16), ::16, ::16, :]`` (no copy, no full-tensor
  statistic).
"""
from __future__ import annotations

import threading
import zlib
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

N_SAMPLES = 4096
MIN_INTERIOR = 64
ON_GRID_FRACTION = 0.98
FP32_TOL = 1e-3

_IDX_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_IDX_CACHE_MAX = 256
_IDX_LOCK = threading.Lock()
_SLOT_CACHE: Dict[type, Tuple[Tuple[int, ...], Tuple[str, ...], Tuple[str, ...]]] = {}


def _type_name(t: Any) -> str:
    try:
        return str.__str__(t) if isinstance(t, str) else ""
    except Exception:  # noqa: BLE001
        return ""


MATCHTYPE = "COMFY_MATCHTYPE_V3"


def _allows(tn: str, opts: Any, want: str) -> bool:
    """Does a declared input/output type admit ``want`` ("IMAGE" / "VIDEO")? ``"IMAGE"`` itself; a V3 MultiType
    (``"IMAGE,MASK"``, comma-joined by ``MultiType.Input.get_io_type``); a V3 MatchType (``"COMFY_MATCHTYPE_V3"``
    whose ``template.allowed_types`` lists ``want``) - core 0.47 ImageSharpen / ImageBlur take "image or mask"
    this way (L9.618, READ: comfy_extras/nodes_post_processing.py and comfy_api/latest/_io.py on core 0.47.0)."""
    if tn == want:
        return True
    if "," in tn:
        return want in (x.strip() for x in tn.split(","))
    if tn == MATCHTYPE and isinstance(opts, dict):
        tpl = opts.get("template")
        allowed = tpl.get("allowed_types") if isinstance(tpl, dict) else None
        return isinstance(allowed, str) and want in (x.strip() for x in allowed.split(","))
    return False


def slots(cls: type) -> Tuple[Tuple[int, ...], Tuple[str, ...], Tuple[str, ...]]:
    """(IMAGE output indices, IMAGE input names, VIDEO input names) of a node class, from its declared types.
    Cached per class. Wildcard / custom type objects compare as ``""`` (never hashed). MultiType / MatchType inputs
    that admit IMAGE count as IMAGE inputs; a MatchType OUTPUT counts as IMAGE when one of the class's MatchType
    inputs admits IMAGE (a MASK flowing through it is 3-D at run time and is never measured: ``stats`` -> None)."""
    hit = _SLOT_CACHE.get(cls)
    if hit is not None:
        return hit
    outs: List[int] = []
    img_in: List[str] = []
    vid_in: List[str] = []
    match_image = False
    try:
        it = cls.INPUT_TYPES() if hasattr(cls, "INPUT_TYPES") else {}
        for section in ("required", "optional"):
            for name, spec in (it.get(section) or {}).items():
                t = spec[0] if isinstance(spec, (tuple, list)) and spec else spec
                opts = spec[1] if isinstance(spec, (tuple, list)) and len(spec) > 1 else None
                tn = _type_name(t)
                if _allows(tn, opts, "IMAGE"):
                    img_in.append(name)
                    match_image = match_image or tn == MATCHTYPE
                elif _allows(tn, opts, "VIDEO"):
                    vid_in.append(name)
    except Exception:  # noqa: BLE001
        pass
    try:
        rt = getattr(cls, "RETURN_TYPES", ()) or ()
        for i, t in enumerate(rt):
            tn = _type_name(t)
            if tn == "IMAGE" or ("," in tn and _allows(tn, None, "IMAGE")) or (tn == MATCHTYPE and match_image):
                outs.append(i)
    except Exception:  # noqa: BLE001
        pass
    res = (tuple(outs), tuple(img_in), tuple(vid_in))
    _SLOT_CACHE[cls] = res
    return res


def _indices(seed_key: str, shape: Tuple[int, ...]) -> Tuple[torch.Tensor, ...]:
    """4096 CPU indices per dimension from a private generator (cached per key and shape, LRU 256)."""
    key = (seed_key, shape)
    with _IDX_LOCK:
        hit = _IDX_CACHE.get(key)
        if hit is not None:
            _IDX_CACHE.move_to_end(key)
            return hit
    g = torch.Generator(device="cpu")
    g.manual_seed(zlib.crc32(seed_key.encode("utf-8", "replace")))
    idx = tuple(torch.randint(0, max(1, int(n)), (N_SAMPLES,), generator=g) for n in shape)
    with _IDX_LOCK:
        _IDX_CACHE[key] = idx
        while len(_IDX_CACHE) > _IDX_CACHE_MAX:
            _IDX_CACHE.popitem(last=False)
    return idx


# L9.643 (design 14.10, MEASURED docs/evidence/L9.643/overhead_primitives.json): on CPU float32 / float64 the same
# gather and grid test through numpy cost 15 / 47 us instead of torch's 159 / 552 us at 1080p (torch pays per-op
# dispatch on 4096-element tensors). Same indices, same float arithmetic, round-half-even on both sides; anything
# else (CUDA, fp16, bf16, a tensor numpy cannot view) keeps the torch path.
_NP_DTYPES = (torch.float32, torch.float64)
_NP_RANGE_MAX = 200_000           # strided-range elements up to which numpy beats torch (4K = 97k; 16 x 1080p = 391k)


def _np_view(t: torch.Tensor):
    """A zero-copy numpy view of a CPU float32 / float64 tensor, or None."""
    if t.device.type != "cpu" or t.dtype not in _NP_DTYPES or t.requires_grad:
        return None
    try:
        return t.numpy()
    except Exception:  # noqa: BLE001 - conj / neg bit / exotic layouts: torch path
        return None


def sample(t: torch.Tensor, seed_key: str) -> torch.Tensor:
    """4096 gathered values (same dtype). Works on expanded / non-contiguous tensors without reshaping."""
    idx = _indices(seed_key, tuple(t.shape))
    if t.device.type != "cpu":
        idx = tuple(i.to(t.device) for i in idx)
        return t[idx]
    a = _np_view(t)
    if a is not None:
        try:
            return torch.from_numpy(np.ascontiguousarray(a[tuple(i.numpy() for i in idx)]))
        except Exception:  # noqa: BLE001
            pass
    return t[idx]


def grid_of(samples: torch.Tensor) -> str:
    """'8bit' | 'fine' | 'carrier' | 'undetermined' for gathered samples."""
    dt = samples.dtype
    if dt == torch.bfloat16:
        return "carrier"
    a = _np_view(samples)
    if a is not None:
        ft = np.float64 if dt == torch.float64 else np.float32
        inside_np = (a > 0) & (a < 1)
        n_np = int(inside_np.sum())
        if n_np < MIN_INTERIOR:
            return "undetermined"
        xv = a[inside_np].astype(ft, copy=False) * ft(255.0)
        on_np = np.abs(xv - np.rint(xv)) < ft(FP32_TOL)
        return "8bit" if float(on_np.sum()) / n_np >= ON_GRID_FRACTION else "fine"
    inside = (samples > 0) & (samples < 1)
    n_in = int(inside.sum())
    if n_in < MIN_INTERIOR:
        return "undetermined"
    v = samples[inside]
    if dt == torch.float16:
        on = v == (torch.round(v.float() * 255.0) / 255.0).to(torch.float16)
    else:
        s = v.double() if dt == torch.float64 else v.float()
        x = s * 255.0
        on = (x - torch.round(x)).abs() < FP32_TOL
    frac = float(on.sum()) / n_in
    return "8bit" if frac >= ON_GRID_FRACTION else "fine"


def strided_range(t: torch.Tensor) -> Optional[Tuple[float, float]]:
    """(min, max) over the strided 1/16 x 1/16 (x batch/16) view; None when the tensor is not [B,H,W,C]."""
    if t.ndim != 4 or t.numel() == 0:
        return None
    sb = max(1, int(t.shape[0]) // 16)
    a = _np_view(t)
    if a is not None:
        va = a[::sb, ::16, ::16, :]
        if va.size <= _NP_RANGE_MAX:      # measured: a compact copy is fastest up to ~4K; big batches: torch threads
            va = np.ascontiguousarray(va)
            return float(va.min()), float(va.max())
    v = t[::sb, ::16, ::16, :]
    lo, hi = torch.aminmax(v)
    return float(lo), float(hi)


def is_image_tensor(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and t.is_floating_point() and t.ndim == 4 and t.numel() > 0


def stats(t: Any, seed_key: str) -> Optional[Dict[str, Any]]:
    """{'grid', 'range', 'dtype'} for an IMAGE tensor, None for anything else."""
    if not is_image_tensor(t):
        return None
    g = grid_of(sample(t, seed_key))
    r = strided_range(t)
    return {"grid": g, "range": r, "dtype": str(t.dtype).replace("torch.", "")}


def pick_elements(values: Any) -> List[Any]:
    """First and last element of a per-call / list value (2.1.1: lists check first and last only)."""
    if isinstance(values, (list, tuple)):
        if not values:
            return []
        return [values[0]] if len(values) == 1 else [values[0], values[-1]]
    return [values]


def combine(items: List[Dict[str, Any]], prefer: str = "fine") -> Optional[Dict[str, Any]]:
    """Merge several tensors' stats; range = union. Inputs: ``prefer='fine'`` (any deep input counts). Outputs:
    ``prefer='8bit'`` (any snapped output counts)."""
    items = [s for s in items if s]
    if not items:
        return None
    grids = [s["grid"] for s in items]
    if prefer in grids:
        g = prefer
    elif "fine" in grids:
        g = "fine"
    elif "8bit" in grids:
        g = "8bit"
    elif "carrier" in grids:
        g = "carrier"
    else:
        g = "undetermined"
    rs = [s["range"] for s in items if s.get("range") is not None]
    r = (min(a for a, _ in rs), max(b for _, b in rs)) if rs else None
    dts = [s.get("dtype") for s in items]
    return {"grid": g, "range": r, "dtype": dts[0] if dts else None}
