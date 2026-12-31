"""SAM 3 image-embedding cache (L9.576): a per-call scope, a ONE-slot identity memo on the ViTDet trunk (S1) and a
content-keyed RAM LRU across calls (S2).

Design: docs/design/L9.576/README.md (workspace), rev 3 + Review 3. Every CoreSAM3 single-frame call (detect,
segment_union, mask_from_prompts) runs core's SAM 3 image trunk again for each decoder pass: 2 passes per box with
REFINE = 2, and 1 + 2K passes for words with K matches (core's _refine_mask runs `iterations` passes on one crop).
Those repeats are always CONSECUTIVE calls on the SAME tensor object, so one slot (the last input and its output)
removes them: points 2 -> 1 trunk pass, words 1 + 2K -> 1 + K.

How it works (no core code is copied; core is GPL-3.0, this pack Apache-2.0):
- install_on(net) sets an INSTANCE attribute ``trunk.forward = CachingForward(trunk)`` on the loaded model's trunk.
  CachingForward is a plain class (not an nn.Module: state_dict / named_modules stay as they were). It holds a weakref
  to the trunk and the CLASS function type(trunk).forward, never a bound method, so unload() still frees the model at
  once (no reference cycle).
- Outside a scope the hook calls the original forward and does nothing else (forward_video, core's own nodes, any
  thread that did not open a scope).
- scope(): CoreSAM3 opens one around each single-frame entry point. Only the OUTERMOST `with` (the one that set the
  ContextVar) reads the budget, draws the int tag and clears the scope on exit; a nested `with` is a no-op and yields
  the outer scope (Review 3, R3-2). The scope ends in a `finally`: slot and frame are dropped, nothing is retained
  after the call (no device tensor outlives it).
- One slot: (x, x version, out, out version). A call whose x IS the slot's tensor, with the same version, and whose
  stored out still has its recorded version, returns that out without a trunk pass. Anything else runs the trunk and
  replaces the slot. Inference tensors (ComfyUI runs every prompt under torch.inference_mode) have no version counter:
  for them the memo is identity-only (nothing in core or CNP writes the trunk input or output in place, design
  Review 2; see L9.576 S1 evidence, deviation D1).
- env C2C_SAM_EMBED_CACHE_MB=0 = scope.cache False: the hook is a plain passthrough and the trunk runs exactly as
  without this module. The setting at 0 (the default) turns off only S2 below: the in-call memo stays on. A model that is not CoreSAM3's own unpatched patcher (check_model) is a passthrough
  too. Any error inside the cache bookkeeping is a passthrough, never a node failure.

S2, across calls (off by default, owner 2026-12-31; it needs a budget above 0): on a slot miss inside a scope, the key is (schema, model fingerprint, dtype, device type, device
name, shape, SHA-256 of the exact bytes the trunk receives), so all preprocessing is in the key and nothing can go
stale. A hit is a fresh copy of a CPU tensor (never the stored object); a miss stores a CPU copy. Entries carry the int
tag of the scope that last touched them: a put never evicts what the running call itself used, it is refused instead
(one crowd image must not push out its own frame). Not registered with _c2c_memguard: that releases on EVERY SAM call,
and only CPU RAM is held here. RAM floor on put: max(2 GiB, 10 % of RAM) stays free. No single-flight and no reads of
the Stop flag. The trunk, the hash and the copies never run under the lock.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import itertools
import logging
import os
import threading
import weakref
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterator, Optional

import torch

logger = logging.getLogger("C2C.SAMEmbedCache")

ENV = "C2C_SAM_EMBED_CACHE_MB"
SETTING = "c2c.matte.samEmbedCacheMB"
SCHEMA_VER = 1                           # bump only when the meaning of a stored value changes
DEFAULT_MB = 0                           # S2 is opt-in
MAX_MB = 8192

_SCOPE: "contextvars.ContextVar[Optional[Scope]]" = contextvars.ContextVar("c2c_sam_embed_scope", default=None)
_SCOPE_IDS = itertools.count(1)          # process-wide; next() is one C call, atomic under the GIL (R2-2)
_logged: set = set()


def _info_once(key: str, msg: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(msg, *args)


def budget_bytes() -> int:
    """The RAM budget of the cache across calls (S2) in bytes: env C2C_SAM_EMBED_CACHE_MB, else the saved setting,
    else 0 = nothing is kept between calls; at most 8192 MB. The in-call memo: memo_on()."""
    raw = os.environ.get(ENV, "").strip()
    if not raw:
        try:
            from .. import _c2c_settings as _S
            return int(float(_S.get(SETTING)) * 1024 * 1024)
        except Exception:  # noqa: BLE001 - loaded by file path, or no registry: the default
            return DEFAULT_MB * 1024 * 1024
    try:
        mb = float(raw)
    except ValueError:
        if ("env", raw) not in _logged:
            _logged.add(("env", raw))
            logger.warning("%s=%r is not a number - using %d MB", ENV, raw, DEFAULT_MB)
        return DEFAULT_MB * 1024 * 1024
    if mb != mb:                          # NaN
        return DEFAULT_MB * 1024 * 1024
    return int(max(0.0, min(float(MAX_MB), mb)) * 1024 * 1024)


def memo_on() -> bool:
    """The in-call memo (S1): on, unless env C2C_SAM_EMBED_CACHE_MB is set to 0 or less (then nothing is cached)."""
    try:
        return not float(os.environ.get(ENV, "").strip() or "nan") <= 0
    except ValueError:
        return True


def _ram() -> Optional[tuple]:
    """(available, total) bytes, or None without psutil."""
    try:
        import psutil
        v = psutil.virtual_memory()
        return int(v.available), int(v.total)
    except Exception:  # noqa: BLE001
        return None


class EmbedLRU:
    """Bytes-bounded LRU of CPU tensors. One lock, held for bookkeeping only."""

    def __init__(self):
        self._lock = threading.Lock()
        self._d: "OrderedDict[tuple, list]" = OrderedDict()          # key -> [tensor, bytes, scope tag, kind]
        self._bytes = 0
        self._n = {"hits": 0, "misses": 0, "puts": 0, "refused": 0, "evicted": 0}

    def get(self, key: tuple, tag: int):
        with self._lock:
            e = self._d.get(key)
            if e is None:
                self._n["misses"] += 1
                return None
            self._d.move_to_end(key)
            e[2] = tag
            self._n["hits"] += 1
            return e[0]

    def _evict_one(self, tag: Optional[int]) -> bool:
        """Drop the least recently used entry that scope ``tag`` did not touch. False: there is none."""
        for k, e in self._d.items():
            if tag is None or e[2] != tag:
                del self._d[k]
                self._bytes -= e[1]
                self._n["evicted"] += 1
                return True
        return False

    def put(self, key: tuple, tensor, tag: int, kind: str, budget: int) -> bool:
        """Keep ``tensor`` (already a private CPU copy). False = refused; the caller loses only the caching."""
        nb = int(tensor.nelement() * tensor.element_size())
        with self._lock:
            old = self._d.get(key)
            if old is not None:                      # another thread computed the same key: same value, keep it
                self._d.move_to_end(key)
                old[2] = tag
                return True
            left = len(self._d)                      # both loops together stop after this many evictions
            ok = nb <= budget
            while ok and self._bytes + nb > budget:
                ok = left > 0 and self._evict_one(tag)
                left -= 1
            while ok:
                ram = _ram()
                if ram is None or ram[0] - nb >= max(2 << 30, ram[1] // 10):
                    break
                ok = left > 0 and self._evict_one(tag)
                left -= 1
            if not ok:
                self._n["refused"] += 1
                return False
            self._d[key] = [tensor, nb, tag, kind]
            self._bytes += nb
            self._n["puts"] += 1
            return True

    def trim(self, budget: int) -> None:
        """A lowered budget takes effect when the next call opens; 0 empties the cache."""
        with self._lock:
            while self._d and (budget <= 0 or self._bytes > budget):
                self._evict_one(None)

    def clear(self) -> None:
        self.trim(0)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {**self._n, "entries": len(self._d), "bytes": self._bytes}


_LRU = EmbedLRU()


def stats() -> Dict[str, int]:
    return _LRU.stats()


def clear() -> None:
    _LRU.clear()


def model_fingerprint(path: str, net: Any, base_model: Any = None) -> Optional[str]:
    """What the weights and the numeric set-up are, from the FILE (a reload of the same file keeps its entries).
    None = unknown: nothing is kept across calls, the in-call memo still works."""
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
        with open(real, "rb") as fh:
            head = fh.read(8)
            n = int.from_bytes(head, "little")
            head += fh.read(n if 0 < n <= 100_000_000 and n < st.st_size else 65536)
        bb = net.detector.backbone["vision_backbone"]
        p = next(iter(bb.trunk.parameters()), None)
        try:
            from comfy.ldm.modules import attention as _att
            att = getattr(_att.optimized_attention, "__name__", "?")
        except Exception:  # noqa: BLE001
            att = "?"
        try:
            from comfyui_version import __version__ as core
        except Exception:  # noqa: BLE001
            core = "?"
        parts = (SCHEMA_VER, os.path.normcase(real), st.st_size, st.st_mtime_ns, hashlib.sha256(head).hexdigest(),
                 getattr(bb, "multiplex", None), getattr(p, "dtype", None),
                 getattr(base_model, "manual_cast_dtype", None), att, core)
        return hashlib.sha256(repr(parts).encode()).hexdigest()
    except Exception as exc:  # noqa: BLE001 - never fail a load for the cache
        _info_once("fingerprint", "SAM embeddings are not kept between calls (model file not readable: %s)", exc)
        return None


def content_key(x, model_fp: str) -> tuple:
    """The exact trunk input. The uint8 view is needed: numpy has no bfloat16."""
    a = x.detach().cpu().contiguous()
    h = hashlib.sha256(f"{tuple(a.shape)}|{a.dtype}|".encode())
    h.update(memoryview(a.view(torch.uint8).numpy()).cast("B"))
    dev = x.device
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else ""
    return SCHEMA_VER, model_fp, str(x.dtype), dev.type, name, tuple(x.shape), h.hexdigest()


class Scope:
    """One CoreSAM3 call. Holds at most one trunk input and its output (the slot) while the call runs."""

    __slots__ = ("tag", "cache", "checked", "slot", "_frame", "trunk_calls", "s1_hits", "s2_hits", "budget",
                 "__weakref__")

    def __init__(self, tag: int, budget: int, memo: bool = True):
        self.tag, self.cache, self.checked = tag, bool(memo), False
        self.budget = int(budget)
        self.slot = None                  # (x, x version, out, out version) or None
        self._frame = None                # weakref to _prepare's full-frame tensor (stats only; never keeps it alive)
        self.trunk_calls = 0
        self.s1_hits = 0
        self.s2_hits = 0

    @property
    def frame(self):
        ref = self._frame
        return ref() if ref is not None else None


def current() -> Optional[Scope]:
    return _SCOPE.get()


@contextlib.contextmanager
def scope() -> Iterator[Scope]:
    """Open the per-call scope; nested scopes reuse the outer one and do nothing on exit (R3-2)."""
    outer = _SCOPE.get()
    if outer is not None:
        yield outer
        return
    s = Scope(next(_SCOPE_IDS), budget_bytes(), memo_on())
    _LRU.trim(s.budget)
    token = _SCOPE.set(s)
    try:
        yield s
    finally:
        s.slot = None
        s._frame = None
        _SCOPE.reset(token)


def check_model(ok: Callable[[], bool]) -> None:
    """Once per scope: ok() False (a patched model, or not the handle's own patcher) turns caching off for the call.
    Called by CoreSAM3._prepare, where the patcher is in hand (L9.620: the handle may be released at scope open)."""
    s = _SCOPE.get()
    if s is None or s.checked:
        return
    s.checked = True
    if not s.cache:
        return
    try:
        good = bool(ok())
    except Exception as exc:  # noqa: BLE001 - a failed check = passthrough
        _info_once("check-error", "SAM embedding cache off for this model (check failed: %s)", exc)
        good = False
    if not good:
        s.cache = False


def record_frame(frame: Any) -> None:
    """_prepare's full-frame tensor, by weakref (tells a frame from a crop in the stats; no rule reads it)."""
    s = _SCOPE.get()
    if s is None or not s.cache:
        return
    try:
        s._frame = weakref.ref(frame)
    except TypeError:
        s._frame = None


def _version(t) -> Optional[int]:
    """The tensor's in-place version counter; None for inference tensors, which have none."""
    try:
        return t._version
    except (RuntimeError, AttributeError):
        return None


class CachingForward:
    """The trunk's instance-level forward while installed. Plain object: weakref to the trunk + the class function."""

    __slots__ = ("_trunk", "_fn", "fp", "__weakref__")

    def __init__(self, trunk, fp: Optional[str] = None):
        self.fp = fp                      # model_fingerprint(); None = nothing kept across calls
        self._trunk = weakref.ref(trunk)
        self._fn = type(trunk).forward

    def __call__(self, x, *args, **kwargs):
        trunk = self._trunk()
        if trunk is None:
            raise ReferenceError("the SAM 3 trunk this forward belongs to was freed")
        s = _SCOPE.get()
        if s is None or not s.cache or not s.checked or args or kwargs:   # unchecked model = passthrough
            return self._fn(trunk, x, *args, **kwargs)
        slot = s.slot
        if slot is not None and slot[0] is x:
            if _version(x) == slot[1] and _version(slot[2]) == slot[3]:
                s.s1_hits += 1
                return slot[2]
        s.slot = None                     # drop the old pair before the pass: peak stays at one pair
        key = None
        if self.fp is not None and s.budget > 0:      # S2 off: no hash, no copy
            try:
                key = content_key(x, self.fp)
                kept = _LRU.get(key, s.tag)
                if kept is not None:
                    out = kept.to(x.device, copy=True)               # always a new tensor, strides kept
                    s.s2_hits += 1
                    s.slot = (x, _version(x), out, _version(out))
                    return out
            except Exception as exc:  # noqa: BLE001 - passthrough
                _info_once("lookup-error", "SAM embedding cache: lookup failed, computing instead (%s)", exc)
                key = None
        out = self._fn(trunk, x)
        s.trunk_calls += 1
        if key is not None and isinstance(out, torch.Tensor):
            try:
                _LRU.put(key, out.detach().to("cpu", copy=True), s.tag, "frame" if x is s.frame else "crop", s.budget)
            except Exception as exc:  # noqa: BLE001
                _info_once("store-error", "SAM embedding cache: could not keep a result (%s)", exc)
        s.slot = (x, _version(x), out, _version(out))
        return out


def installed(trunk) -> bool:
    return isinstance(getattr(trunk, "__dict__", {}).get("forward"), CachingForward)


def install(trunk, fp: Optional[str] = None) -> bool:
    """Put CachingForward on ``trunk`` (idempotent). False, with one INFO log, when the trunk already has another
    instance-level forward or no class forward: the cache stays off and nothing changes."""
    if installed(trunk):
        trunk.__dict__["forward"].fp = fp
        return True
    if "forward" in getattr(trunk, "__dict__", {}) or not callable(getattr(type(trunk), "forward", None)):
        _info_once("no-forward", "SAM embedding cache off: the trunk's forward is not the plain class method")
        return False
    trunk.forward = CachingForward(trunk, fp)      # nn.Module.__setattr__ stores a plain attribute for this value
    return True


def install_on(net, fp: Optional[str] = None) -> bool:
    """Install on core SAM 3's image trunk: net.detector.backbone['vision_backbone'].trunk (core 0.46.3). Any other
    shape = off, one INFO log, outputs unchanged."""
    try:
        bb = net.detector.backbone["vision_backbone"]
        trunk = getattr(bb, "trunk", None)
    except Exception:  # noqa: BLE001
        trunk = None
    if trunk is None or not callable(getattr(trunk, "forward", None)):
        _info_once("no-trunk", "SAM embedding cache off: this SAM 3 model has no vision_backbone.trunk")
        return False
    try:
        return install(trunk, fp)
    except Exception as exc:  # noqa: BLE001 - never fail a load for the cache
        _info_once("install-error", "SAM embedding cache off: install failed (%s)", exc)
        return False
