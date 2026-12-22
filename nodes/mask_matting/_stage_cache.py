"""Stage cache for viewer-driven Mask + Matting runs (L7.114, owner answer 2026-10-15: "inside the node + stage cache").

A Mask + Matting run is three stages: TRACK (SAM / the segmenter finds the subject on every frame), EDGE (trimap +
matter: ViTMatte, guided filter, ...), FINISH (holdout / core, edge mode, despill, light wrap, split masks,
diagnostics). ComfyUI caches the node's outputs as a whole, so changing despill re-ran SAM. With the viewer's
selection set (`picks`), the first two stages are kept here, keyed by what they read:

    track key = (stage, plate fingerprint, selection, segmenter settings, which weights are installed)
    edge key  = (track key, matter settings, trimap settings, which weights are installed)

so a late setting reruns only the late stages (tests/test_matte_stage_cache.py counts the calls).

Bounded in BYTES, not entries: least recently used entries go first, an entry bigger than the whole budget is not
kept. Budget: env C2C_MATTE_CACHE_MB (default 1024 MB; 0 turns the cache off). Tensors are kept on the CPU (never
VRAM). The plate fingerprint is SHA-1 over every byte of the plate (1.6 GB/s measured on this machine,
2026-10-15, 30 x 1080p float32 frames): a sampled hash could miss a small upstream edit and hand back a stale matte.
Plain runs (picks empty) never touch the viewer cache above.

L9.587 S6: plain runs keep their PASS-1 (TRACK) result in a second, smaller instance of the same class
(`get_pass1_cache`): at most PASS1_MAX_ENTRIES entries and C2C_MASKOPS_CACHE_MB (default 1024 MB; 0 turns it off),
binary masks stored as bool (lossless), a fresh copy handed out on every hit, nothing kept while free RAM is below
the floor (`ram_ok`), and emptied by the C2C memory guard under RAM pressure and by utils.free_vram(unload_models=True).
Its plate key is `fast_fingerprint` (BLAKE3 over every byte when the package is installed, else the SHA-1 above).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from typing import Any, Dict, Hashable, Optional, Tuple

logger = logging.getLogger("MEC.MaskOps.StageCache")

DEFAULT_MB = 1024
ENV = "C2C_MATTE_CACHE_MB"


def budget_bytes() -> int:
    raw = os.environ.get(ENV, "").strip()
    if not raw:
        return DEFAULT_MB * 1024 * 1024
    try:
        mb = float(raw)
    except ValueError:
        logger.warning("[MaskOps] %s=%r is not a number - using %d MB", ENV, raw, DEFAULT_MB)
        return DEFAULT_MB * 1024 * 1024
    return max(0, int(mb * 1024 * 1024))


def nbytes(value: Any) -> int:
    """Bytes held by the tensors / arrays inside ``value`` (dicts, lists, tuples are walked)."""
    try:
        import torch
    except Exception:  # pragma: no cover
        torch = None  # type: ignore
    if torch is not None and isinstance(value, torch.Tensor):
        return int(value.numel()) * int(value.element_size())
    if hasattr(value, "nbytes") and not isinstance(value, (str, bytes)):
        try:
            return int(value.nbytes)
        except Exception:  # noqa: BLE001
            return 0
    if isinstance(value, dict):
        return sum(nbytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(nbytes(v) for v in value)
    return 0


def to_cpu(value: Any) -> Any:
    """The same structure with every tensor detached and on the CPU (the cache never holds VRAM)."""
    try:
        import torch
    except Exception:  # pragma: no cover
        return value
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(to_cpu(v) for v in value)
    return value


def fingerprint(t: Any) -> str:
    """Exact content fingerprint of a tensor (shape, dtype, every byte); "none" for None."""
    if t is None:
        return "none"
    try:
        import torch
    except Exception:  # pragma: no cover
        return f"obj:{id(t)}"
    if not isinstance(t, torch.Tensor):
        return f"{type(t).__name__}:{json.dumps(t, sort_keys=True, default=str)}"
    a = t.detach()
    if a.device.type != "cpu":
        a = a.cpu()
    a = a.contiguous()
    h = hashlib.sha1()
    h.update(f"{tuple(a.shape)}|{a.dtype}|".encode())
    try:
        h.update(memoryview(a.numpy()).cast("B"))
    except Exception:  # noqa: BLE001 - bf16 and friends have no numpy view
        h.update(memoryview(a.view(torch.uint8).numpy()).cast("B") if a.numel() else b"")
    return h.hexdigest()


def value_key(v: Any) -> Any:
    """One input as a key part: tensors by content, containers as JSON, objects by type and identity."""
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return fingerprint(v)
    except Exception:  # pragma: no cover
        pass
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    if isinstance(v, (list, tuple, dict)):
        try:
            return json.dumps(v, sort_keys=True)
        except (TypeError, ValueError):
            return repr(v)
    return f"{type(v).__name__}:{id(v)}"


def make_key(*parts: Any) -> Tuple[Hashable, ...]:
    """A hashable key from plain values (dicts / lists are frozen as sorted JSON)."""
    out = []
    for p in parts:
        if isinstance(p, (dict, list)):
            out.append(json.dumps(p, sort_keys=True, default=str))
        else:
            out.append(p if isinstance(p, (str, int, float, bool, type(None), tuple)) else str(p))
    return tuple(out)


class StageCache:
    """Least-recently-used cache bounded by the bytes of the tensors it holds."""

    def __init__(self, budget: int, max_entries: Optional[int] = None, pass1: bool = False):
        self.budget = int(budget)
        self._data: "OrderedDict[Hashable, Tuple[Any, int]]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        # L9.587 S6: the pass-1 instance - entry cap, lossless bool packing, a copy per hit, the free-RAM floor
        self.max_entries = None if max_entries is None else max(1, int(max_entries))
        self.pass1 = bool(pass1)

    @property
    def bytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: Hashable) -> Optional[Any]:
        if key is None:
            return None
        with self._lock:
            hit = self._data.get(key)
            if hit is None:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            value = hit[0]
        return _unpack(value) if self.pass1 else value

    def put(self, key: Hashable, value: Any) -> bool:
        """Keep ``value`` (moved to the CPU). False when it is bigger than the whole budget."""
        if key is None or self.budget <= 0:
            return False
        value = to_cpu(value)
        if self.pass1:
            value = _pack(value)
        size = nbytes(value)
        if self.pass1 and not ram_ok(size):
            logger.info("[MaskOps] pass-1 cache: free RAM is below the floor - the cache is emptied, nothing kept")
            self.clear()
            return False
        if size > self.budget:
            logger.info("[MaskOps] stage result of %.1f MB is bigger than the %.1f MB cache - not kept",
                        size / 2**20, self.budget / 2**20)
            return False
        with self._lock:
            old = self._data.pop(key, None)
            if old is not None:
                self._bytes -= old[1]
            self._data[key] = (value, size)
            self._bytes += size
            self._evict()
        return True

    def _evict(self) -> None:
        while self._data and (self._bytes > self.budget
                              or (self.max_entries is not None and len(self._data) > self.max_entries)):
            _k, (_v, s) = self._data.popitem(last=False)
            self._bytes -= s

    def set_budget(self, budget: int) -> None:
        with self._lock:
            self.budget = int(budget)
            self._evict()

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._bytes = 0

    def stats(self) -> Dict[str, Any]:
        return {"entries": len(self._data), "mb": round(self._bytes / 2**20, 1),
                "budget_mb": round(self.budget / 2**20, 1), "hits": self.hits, "misses": self.misses}


_CACHE: Optional[StageCache] = None


def get_cache() -> Optional[StageCache]:
    """The process-wide cache, or None when C2C_MATTE_CACHE_MB=0. The budget follows the env on every call."""
    global _CACHE
    b = budget_bytes()
    if b <= 0:
        if _CACHE is not None:
            _CACHE.clear()
        return None
    if _CACHE is None:
        _CACHE = StageCache(b)
    elif _CACHE.budget != b:
        _CACHE.set_budget(b)
    return _CACHE


def installed(key: str) -> Tuple[str, ...]:
    """Which weight files a backend folder holds now: part of every key, so placing a model invalidates the
    model-free result that ran without it."""
    if not key:
        return ()
    try:
        from .utils import list_backend_files
        return tuple(sorted(list_backend_files(key)))
    except Exception:  # noqa: BLE001
        return ()


# ── L9.587 S6: the pass-1 (TRACK) cache of plain runs ───────────────────────────────────────────────────────────

PASS1_ENV = "C2C_MASKOPS_CACHE_MB"
PASS1_DEFAULT_MB = 1024
PASS1_MAX_ENTRIES = 2
#: no entry is stored (and the cache is emptied) while free RAM after the store would be below this floor:
#: max(RAM_FLOOR_MB, RAM_FLOOR_FRAC x total RAM)
RAM_FLOOR_MB = 2048
RAM_FLOOR_FRAC = 0.10
_MEMGUARD_NAME = "c2c_maskops_pass1_cache"

_PASS1: Optional[StageCache] = None


def pass1_budget_bytes() -> int:
    raw = os.environ.get(PASS1_ENV, "").strip()
    if not raw:
        return PASS1_DEFAULT_MB * 1024 * 1024
    try:
        mb = float(raw)
    except ValueError:
        logger.warning("[MaskOps] %s=%r is not a number - using %d MB", PASS1_ENV, raw, PASS1_DEFAULT_MB)
        return PASS1_DEFAULT_MB * 1024 * 1024
    return max(0, int(mb * 1024 * 1024))


def _ram() -> Optional[Tuple[int, int]]:
    """(available, total) bytes of system RAM, or None without psutil."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return int(vm.available), int(vm.total)
    except Exception:  # noqa: BLE001
        return None


def ram_floor(total: int) -> int:
    return max(RAM_FLOOR_MB * 1024 * 1024, int(RAM_FLOOR_FRAC * total))


def ram_ok(extra: int = 0) -> bool:
    """True when ``extra`` more bytes still leave free RAM above the floor (True when RAM cannot be read)."""
    r = _ram()
    if r is None:
        return True
    avail, total = r
    return avail - int(extra) >= ram_floor(total)


def _guard_loaded() -> bool:
    """Memory-guard probe: the pass-1 cache holds something AND free RAM is below the floor. A VRAM-only free (a
    GPU model load with plenty of RAM) keeps the entries, so a pass-2 model load inside the same run (the Protect
    SAM, ViTMatte) does not throw pass 1 away."""
    c = _PASS1
    return c is not None and len(c) > 0 and not ram_ok(0)


def release_pass1(reason: str = "") -> None:
    c = _PASS1
    if c is not None and len(c):
        logger.info("[MaskOps] pass-1 cache emptied (%.1f MB)%s", c.bytes / 2**20, f": {reason}" if reason else "")
        c.clear()


def _register_guard() -> None:
    try:
        from .._c2c_memguard import register
        register(_MEMGUARD_NAME, lambda: release_pass1("memory guard: low RAM"), _guard_loaded)
    except Exception:  # noqa: BLE001 - outside ComfyUI there is no guard
        pass


def get_pass1_cache() -> Optional[StageCache]:
    """The process-wide pass-1 cache, or None when C2C_MASKOPS_CACHE_MB=0. The budget follows the env on every
    call; while free RAM is below the floor it is emptied first."""
    global _PASS1
    b = pass1_budget_bytes()
    if b <= 0:
        if _PASS1 is not None:
            _PASS1.clear()
        return None
    if _PASS1 is None:
        _PASS1 = StageCache(b, max_entries=PASS1_MAX_ENTRIES, pass1=True)
        _register_guard()
    elif _PASS1.budget != b:
        _PASS1.set_budget(b)
    if len(_PASS1) and not ram_ok(0):
        release_pass1("free RAM below the floor")
    return _PASS1


def fast_fingerprint(t: Any) -> str:
    """Exact content fingerprint like ``fingerprint`` (shape, dtype, every byte), with multi-threaded BLAKE3 when
    the package is installed (25 GB/s measured vs 1.7 GB/s SHA-1, comfy_env, 30 x 1080p float32)."""
    try:
        import blake3
        import torch
    except Exception:  # noqa: BLE001
        return fingerprint(t)
    if not isinstance(t, torch.Tensor):
        return fingerprint(t)
    a = t.detach()
    if a.device.type != "cpu":
        a = a.cpu()
    a = a.contiguous()
    h = blake3.blake3(max_threads=blake3.blake3.AUTO)
    h.update(f"{tuple(a.shape)}|{a.dtype}|".encode())
    if a.numel():
        h.update(memoryview(a.view(torch.uint8).reshape(-1).numpy()))
    return "b3:" + h.hexdigest(length=20)


_BIN = "__c2c_bin__"


def _pack(value: Any) -> Any:
    """Floating tensors whose every value is 0 or 1 become bool (lossless: torch.equal after _unpack)."""
    try:
        import torch
    except Exception:  # pragma: no cover
        return value
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and value.numel() and bool(((value == 0) | (value == 1)).all()):
            return {_BIN: value.bool(), "dtype": value.dtype}
        return value
    if isinstance(value, dict):
        return {k: _pack(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_pack(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_pack(v) for v in value)
    return value


def _unpack(value: Any) -> Any:
    """A fresh copy: packed masks restored to their dtype, other tensors cloned (a caller's in-place edit never
    reaches the stored entry), containers rebuilt."""
    try:
        import torch
    except Exception:  # pragma: no cover
        return value
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        if _BIN in value and len(value) == 2 and "dtype" in value:
            return value[_BIN].to(value["dtype"])
        return {k: _unpack(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unpack(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_unpack(v) for v in value)
    return value
