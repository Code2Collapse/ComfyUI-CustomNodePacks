"""SAM 3 image-embedding cache (L9.576), slice S1: a per-call scope and a ONE-slot identity memo on the ViTDet trunk.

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
- Budget 0 (env C2C_SAM_EMBED_CACHE_MB=0) = scope.cache False: the hook is a plain passthrough and the trunk runs
  exactly as without this module. A model that is not CoreSAM3's own unpatched patcher (check_model) is a passthrough
  too. Any error inside the cache bookkeeping is a passthrough, never a node failure.

S2 (content-keyed RAM LRU), the settings-registry entry and S3 stats are NOT in this slice.
"""
from __future__ import annotations

import contextlib
import contextvars
import itertools
import logging
import os
import weakref
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger("C2C.SAMEmbedCache")

ENV = "C2C_SAM_EMBED_CACHE_MB"
DEFAULT_MB = 256
MAX_MB = 8192

_SCOPE: "contextvars.ContextVar[Optional[Scope]]" = contextvars.ContextVar("c2c_sam_embed_scope", default=None)
_SCOPE_IDS = itertools.count(1)          # process-wide; next() is one C call, atomic under the GIL (R2-2)
_logged: set = set()


def _info_once(key: str, msg: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(msg, *args)


def budget_bytes() -> int:
    """The embedding-cache budget in bytes: env C2C_SAM_EMBED_CACHE_MB (default 256, 0 = off, at most 8192).
    S1 only uses it as the on / off switch (0 turns S1 off too, design R2-8)."""
    raw = os.environ.get(ENV, "").strip()
    if not raw:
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


class Scope:
    """One CoreSAM3 call. Holds at most one trunk input and its output (the slot) while the call runs."""

    __slots__ = ("tag", "cache", "checked", "slot", "_frame", "trunk_calls", "s1_hits", "__weakref__")

    def __init__(self, tag: int, cache: bool):
        self.tag, self.cache, self.checked = tag, bool(cache), False
        self.slot = None                  # (x, x version, out, out version) or None
        self._frame = None                # weakref to _prepare's full-frame tensor (stats only; never keeps it alive)
        self.trunk_calls = 0
        self.s1_hits = 0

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
    s = Scope(next(_SCOPE_IDS), budget_bytes() > 0)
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
    """_prepare's full-frame tensor, by weakref (S3 stats tell a frame from a crop; S1 does not read it)."""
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

    __slots__ = ("_trunk", "_fn", "__weakref__")

    def __init__(self, trunk):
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
        out = self._fn(trunk, x)
        s.trunk_calls += 1
        s.slot = (x, _version(x), out, _version(out))
        return out


def installed(trunk) -> bool:
    return isinstance(getattr(trunk, "__dict__", {}).get("forward"), CachingForward)


def install(trunk) -> bool:
    """Put CachingForward on ``trunk`` (idempotent). False, with one INFO log, when the trunk already has another
    instance-level forward or no class forward: the cache stays off and nothing changes."""
    if installed(trunk):
        return True
    if "forward" in getattr(trunk, "__dict__", {}) or not callable(getattr(type(trunk), "forward", None)):
        _info_once("no-forward", "SAM embedding cache off: the trunk's forward is not the plain class method")
        return False
    trunk.forward = CachingForward(trunk)          # nn.Module.__setattr__ stores a plain attribute for this value
    return True


def install_on(net) -> bool:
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
        return install(trunk)
    except Exception as exc:  # noqa: BLE001 - never fail a load for the cache
        _info_once("install-error", "SAM embedding cache off: install failed (%s)", exc)
        return False
