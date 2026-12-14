"""SAM 2 / 2.1 click, box and mask tracking on the SAM 2 code this pack already ships (sec_engine/sam2, Apache-2.0).

Not a node. Nothing is imported or loaded until get() and the first use.

One Session per subject: subjects never share memory, so a key on one cannot change another. Only the picture features
are shared. A session is a list of steps (`track`, then any number of `fix`); every step starts with fresh tracker
memory and depends only on the frames, the keys and the masks the earlier steps left. So a live correction and a
replay of the same steps (`recipe()` / `replay()`) run the same computation.

    engine = get(path)                                          # e.g. models/sam2/sam2.1_hiera_large.safetensors
    s = engine.session(frames)                                  # [N, H, W, 3] 0..1, or anything with len() and [i]
    s.preview(Key(12, points=[(0.4, 0.5, 1)]))                  # [H, W] bool, one frame
    for f, mask in s.track([Key(12, points=[(0.4, 0.5, 1)])]): ...      # forward to the end, then back to frame 0
    for f, mask in s.fix(Key(40, points=[(0.6, 0.5, 0)]), lo=36, hi=57): ...     # nothing outside 36-57 changes

All coordinates are 0..1. `cancel` is a callable; when it returns True the walk ends and the finished frames stay.
A session has one walk at a time: a newer track / fix / remove closes an unfinished one first, as a cancel would.
"""
from __future__ import annotations

import contextlib
import gc
import json
import logging
import math
import os
import struct
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger("C2C.SAM2Engine")

#: Keys the tracker looks at for one frame (the nearest before, the nearest after, then the closest others).
MAX_KEYS_IN_MEMORY = 4
#: Pictures whose features stay in memory, so several subjects on one frame cost one picture encoding.
FEATURE_FRAMES = 2
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
_OLD_NAME, _NEW_NAME = ".gamma", ".g_weight"          # memory_encoder.fuser.layers.N.*: renamed in the shipped code


# ── the weight file ──────────────────────────────────────────────────────────────────────────────────────────────

def read_header(path: str) -> Dict[str, List[int]]:
    """{weight name: shape} of a safetensors file, without reading the weights."""
    with open(path, "rb") as f:
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return {k: v["shape"] for k, v in head.items() if k != "__metadata__"}


def config_for(shapes: Dict[str, Sequence[int]], name: str = "this file") -> str:
    """The shipped config that fits the file. Read from the weights, so a renamed file still works."""
    patch = shapes.get("image_encoder.trunk.patch_embed.proj.weight")
    blocks = sum(1 for k in shapes if k.startswith("image_encoder.trunk.blocks.") and k.endswith(".attn.qkv.weight"))
    size = {(96, 12): "t", (96, 16): "s", (112, 24): "b+", (144, 48): "l"}.get((patch[0] if patch else 0, blocks))
    if size is None or "maskmem_tpos_enc" not in shapes:
        raise ValueError(f"{name} is not a SAM 2 or SAM 2.1 video checkpoint. Use one of the sam2 / sam2.1 hiera "
                         "files (tiny, small, base_plus, large) from models/sam2.")
    return f"sam2.1/sam2.1_hiera_{size}.yaml" if "no_obj_embed_spatial" in shapes else f"sam2/sam2_hiera_{size}.yaml"


def new_name(key: str) -> str:
    return key[:-len(_OLD_NAME)] + _NEW_NAME if key.endswith(_OLD_NAME) else key


def build_model(config: str) -> torch.nn.Module:
    """The network of `config` with its tracker class. Random weights until load_state_dict."""
    from .sec_engine.sam2_video_predictor import build_sam2_video_predictor
    model = build_sam2_video_predictor(config)
    model.__class__ = _tracker_class()                # the builder returns SeC's own tracker: it needs SeC's language
    model.max_cond_frames_in_attn = MAX_KEYS_IN_MEMORY          # part, and fails when a track starts inside a clip
    return model.eval().requires_grad_(False)


_cls = None


def _tracker_class():
    global _cls
    if _cls is None:
        from .sec_engine.sam2.sam2_video_predictor import SAM2VideoPredictor

        class SAM2Tracker(SAM2VideoPredictor):
            device = None                                     # read-only in SAM 2; core's ModelPatcher writes it

            def _get_image_feature(self, state, frame_idx, batch_size):
                shared, key = state["shared_features"], (state["clip"], frame_idx)
                if key in shared:
                    shared.move_to_end(key)
                    state["cached_features"] = {frame_idx: shared[key]}
                else:
                    state["cached_features"] = {}
                out = super()._get_image_feature(state, frame_idx, batch_size)
                picture, features = state["cached_features"][frame_idx]
                for _p, other in shared.values():             # the position maps (88 MB) are the same for every frame
                    features["vision_pos_enc"] = other["vision_pos_enc"]
                shared[key] = (picture, features)
                while len(shared) > FEATURE_FRAMES:
                    shared.popitem(last=False)
                state["cached_features"] = {}
                return out

            def _forward_sam_heads(self, *args, **kwargs):
                out = super()._forward_sam_heads(*args, **kwargs)
                self.candidates = (out[0], out[2])           # all masks the decoder offers for a click, their scores
                return out
        _cls = SAM2Tracker
    return _cls


def load_model(path: str) -> torch.nn.Module:
    from safetensors.torch import load_file
    name = os.path.basename(path)
    model = build_model(config_for(read_header(path), name))
    weights = {new_name(k): v.float() for k, v in load_file(path).items()}
    try:
        model.load_state_dict(weights, strict=True)           # a skipped weight = a silently worse tracker
    except RuntimeError as exc:
        raise RuntimeError(f"{name} does not fit the SAM 2 code in this pack, so it was not used: {exc}") from exc
    return model


# ── the engine: one checkpoint, under ComfyUI's model management ─────────────────────────────────────────────────

def _patcher(model, on_unload: Callable[[], None] = lambda: None):
    import comfy.model_management as mm
    from comfy.model_patcher import ModelPatcher

    class WholeModelPatcher(ModelPatcher):
        """SAM 2's plain torch layers cannot run half on the GPU: free all of it or nothing."""

        def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
            return 0                                          # "not enough": core then unloads the whole model

        def detach(self, unpatch_all=True):
            on_unload()
            return super().detach(unpatch_all)

    return WholeModelPatcher(model, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device())


#: Free memory (RAM + page file) a tracking step on the CPU must find: it was measured to need 0.8 GB, and other
#: programs take memory while it runs. See check_memory.
CPU_STEP_MB = 3000


def free_commit_mb() -> Optional[int]:
    """What Windows will still hand out to programs (RAM + page file). None elsewhere."""
    if os.name != "nt":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "free", "total_page", "free_page", "tv", "fv", "fe")]
    st = Status(size=ctypes.sizeof(Status))
    return int(st.free_page >> 20) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) else None


def weights_mb(path: str) -> int:
    """What the checkpoint takes in memory (float32), read from its header. 0 when there is no such file: loading it
    then says so."""
    try:
        return int(sum(math.prod(s) for s in read_header(path).values()) * 4 >> 20)
    except OSError:
        return 0


def check_memory(device, extra_mb: int = 0) -> None:
    """Stop with a sentence while there still is memory. When Windows has none left, torch's CPU kernels do not raise
    an error: they write to address 0 and take ComfyUI down (measured, docs/evidence/L9.519/track)."""
    free = free_commit_mb() if device.type == "cpu" else None
    need = CPU_STEP_MB + extra_mb                             # extra_mb = weights that are not loaded yet
    if free is not None and free < need:
        raise MemoryError(f"Tracking on the CPU needs about {need / 1000:.1f} GB of free memory, {free / 1000:.1f} "
                          "GB is left. Close other programs, or use the graphics card. The finished frames are kept.")


class Engine:
    def __init__(self, path: str):
        self.path = path
        self.patcher = None
        self._busy = 0
        self._lock = threading.RLock()
        self._features: "OrderedDict[Any, Any]" = OrderedDict()
        self._sessions: "weakref.WeakSet[Session]" = weakref.WeakSet()

    # memory
    @property
    def busy(self) -> bool:
        return self._busy > 0

    @property
    def loaded(self) -> bool:
        return self.patcher is not None

    @contextlib.contextmanager
    def use(self):
        """The model on its device, for one piece of work. Core may have moved it away since the last one, and our
        own memory guard fires while it is being put back: `busy` tells the guard to leave it alone."""
        import comfy.model_management as mm
        with self._lock:
            self._busy += 1
            try:
                if self.patcher is None:
                    if mm.get_torch_device().type == "cpu":
                        check_memory(mm.get_torch_device(), weights_mb(self.path))
                    self.patcher = _patcher(load_model(self.path), self._features.clear)
                patcher = self.patcher
                dev = patcher.load_device
                check_memory(dev)
                if any(p.device.type != dev.type for p in patcher.model.parameters()):
                    self._features.clear()
                    # 1 GB: measured peak of a step is below it (docs/evidence/L9.519/track)
                    mm.load_models_gpu([patcher], memory_required=1024 ** 3, force_full_load=True)
                auto = (torch.autocast("cuda", torch.bfloat16) if dev.type == "cuda" and mm.should_use_bf16(dev)
                        else contextlib.nullcontext())
                with torch.no_grad(), auto:
                    yield patcher.model
            finally:
                self._busy -= 1

    def unload(self) -> None:
        with self._lock:
            patcher, self.patcher = self.patcher, None
            self._features.clear()
        if patcher is not None:
            patcher.detach()
            del patcher
            gc.collect()
            import comfy.model_management as mm
            mm.soft_empty_cache()

    def session(self, frames) -> "Session":
        return Session(self, frames)


_current: Dict[str, Engine] = {}
_current_lock = threading.Lock()


def get(path: str) -> Engine:
    """The engine of a checkpoint. One checkpoint is kept at a time; its weights load at the first use."""
    real = os.path.normcase(os.path.realpath(path))
    with _current_lock:
        eng = _current.get(real)
        if eng is not None:
            return eng
        old = list(_current.values())
        _current.clear()
        eng = _current[real] = Engine(path)
    for e in old:                                             # a session that still holds it loads it again on use
        e.unload()
    try:
        from ._c2c_memguard import register
        register("c2c_sam2_engine", release_idle, lambda: any(e.loaded and not e.busy for e in _current.values()))
    except Exception:  # noqa: BLE001 - outside ComfyUI
        pass
    return eng


def release_idle() -> None:
    """For the memory guard: free the checkpoint unless it is the one at work."""
    for e in list(_current.values()):
        if not e.busy:
            e.unload()


# ── keys and steps ───────────────────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True, eq=False)
class Key:
    """What the user marked on one frame: points (x, y, 1 = add / 0 = cut) and / or one box (x0, y0, x1, y1), or a
    finished mask [H, W] that is taken as it is."""
    frame: int
    points: Tuple[Tuple[float, float, int], ...] = ()
    box: Optional[Tuple[float, float, float, float]] = None
    mask: Optional[np.ndarray] = None

    def __post_init__(self):
        object.__setattr__(self, "frame", int(self.frame))
        if any(v not in (0, 1) for _x, _y, v in self.points):
            raise ValueError("A point is 1 (add) or 0 (cut).")
        object.__setattr__(self, "points", tuple((float(x), float(y), int(v)) for x, y, v in self.points))
        if self.box is not None:
            object.__setattr__(self, "box", tuple(float(v) for v in self.box))
            if len(self.box) != 4:
                raise ValueError("A box is 4 numbers: left, top, right, bottom.")
        places = [v for p in self.points for v in p[:2]] + list(self.box or ())
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in places):         # the tracker would take it without a word
            raise ValueError(f"A mark on frame {self.frame} is not inside the picture. Positions go from 0 to 1.")
        if self.box is not None and not (self.box[0] < self.box[2] and self.box[1] < self.box[3]):
            raise ValueError(f"The box on frame {self.frame} has no size. Draw it again.")
        if self.mask is not None and (self.points or self.box is not None):
            raise ValueError("A key is either a finished mask or points and a box, not both.")
        if self.mask is None and not self.points and self.box is None:
            raise ValueError(f"The key on frame {self.frame} is empty. Click the subject, draw a box or paint it.")


@dataclass
class _Step:
    keys: List[Key]
    lo: int
    hi: int
    keep: frozenset = frozenset()
    first: bool = False                                       # the track; every later step is a fix with one key
    undo: Optional[Dict[int, Optional[np.ndarray]]] = None    # packed masks this step replaced
    outs: Optional[Dict[int, Any]] = None                     # tracker memory of its keys, by frame


def _never() -> bool:
    return False


class _Walk:
    """The frames of one track / fix / remove. A newer one on the same session ends it: going on would write over the
    newer masks, and ending without a word would look finished."""

    def __init__(self, body):
        self._body, self._lock, self._ended = body, threading.Lock(), False

    def __iter__(self):
        return self

    def __next__(self):
        with self._lock:
            if self._ended:
                raise RuntimeError("A newer correction or track of this subject ended this one.")
            return next(self._body)

    def close(self) -> None:
        self._body.close()

    def give_way(self) -> None:
        if not self._lock.acquire(blocking=False):            # inside a frame, here or in another thread
            raise RuntimeError("This subject is still being tracked. Cancel that first, then correct it.")
        try:
            if self._body.gi_frame is not None:               # else it is complete
                self._ended = True
                self._body.close()
        finally:
            self._lock.release()


class Session:
    """One subject in one clip."""

    def __init__(self, engine: Engine, frames):
        self.engine, self.frames, self.n = engine, frames, len(frames)
        if self.n < 1:
            raise ValueError("There are no frames to track.")
        self.h, self.w = (int(v) for v in frames[0].shape[:2])
        self._masks: List[Optional[np.ndarray]] = [None] * self.n          # 1 bit per pixel
        self._steps: List[_Step] = []
        self._walk: Callable[[], Optional[_Walk]] = lambda: None           # weak: a dropped walk ends by itself
        self._walk_lock = threading.RLock()
        # sessions on the same frames object share its picture features (id() alone could be a new clip's)
        self._clip = next((s._clip for s in engine._sessions if s.frames is frames), None) or object()
        engine._sessions.add(self)
        self.cancelled = False
        self.changed: List[int] = []                                       # frames the last step really changed

    # results
    def mask(self, frame: int) -> Optional[np.ndarray]:
        """[H, W] bool, or None when that frame was not tracked."""
        m = self._masks[frame]
        return None if m is None else self._unpack(m)

    @property
    def done(self) -> List[int]:
        return [i for i, m in enumerate(self._masks) if m is not None]

    @property
    def keys(self) -> Dict[int, Key]:
        return {k.frame: k for s in self._steps for k in s.keys}

    def recipe(self) -> Dict[str, Any]:
        """Everything replay() needs: the first keys, the span that was tracked, and the fixes in their order."""
        if not self._steps:
            return {"keys": [], "span": None, "fixes": []}
        s0 = self._steps[0]
        return {"keys": list(s0.keys), "span": (s0.lo, s0.hi),
                "fixes": [(s.keys[0], s.lo, s.hi, sorted(s.keep)) for s in self._steps[1:]]}

    # work
    def preview(self, key: Key, on: Optional[np.ndarray] = None) -> np.ndarray:
        """The mask this key gives on its own frame; exactly what track() / fix() will use there. ``on``: the [H, W]
        mask of that frame that its clicks correct, for a session that has not tracked the clip itself."""
        self._check(key)
        base = self._base(key, self._step_of(key.frame)) if on is None else np.packbits(on, axis=None)
        return self._unpack(self._key_out(key, base)[1])

    def resume(self, keys: Iterable[Key], mask_of: Callable[[int], np.ndarray]) -> None:
        """Take over a finished clip that another session tracked, so that fix() can go on from it. mask_of(frame) is its
        [H, W] bool mask; keys are the ones it came from, with a frame that a fix made as Key(frame, mask=its mask)."""
        if self._steps:
            raise ValueError("This session already has a track.")
        keys = sorted(keys, key=lambda k: k.frame)
        for k in keys:
            self._check(k)
        masks = [np.packbits(mask_of(f), axis=None) for f in range(self.n)]
        outs = {k.frame: self._key_out(k, None)[0] for k in keys}
        self._steps, self._masks = [_Step(keys, 0, self.n - 1, first=True, undo={}, outs=outs)], masks

    def track(self, keys: Iterable[Key], cancel: Callable[[], bool] = _never, span=None) -> Iterator[Tuple[int, np.ndarray]]:
        """Start over: forward from the first key to the end, then backward to frame 0."""
        keys = sorted(keys, key=lambda k: k.frame)
        if not keys:
            raise ValueError("Click the subject or draw a box first.")
        if len({k.frame for k in keys}) != len(keys):
            raise ValueError("Two keys on the same frame. Put all points of a frame in one key.")
        for k in keys:
            self._check(k)
        lo, hi = span or (0, self.n - 1)
        self._check_range(keys[0].frame, lo, hi)              # later keys may lie outside: a cancelled track has that
        return self._start(lambda: (0, _Step(keys, lo, hi, first=True), [], cancel, None))

    def fix(self, key: Key, lo: int = 0, hi: Optional[int] = None, stop: Optional[Callable[[int, Any, Any], bool]] = None,
            keep: Iterable[int] = (), cancel: Callable[[], bool] = _never) -> Iterator[Tuple[int, np.ndarray]]:
        """Correct one frame and walk outward from it, inside lo..hi. Other keys and the frames in `keep` (locks) are
        never changed. stop(frame, old mask, new mask) -> True ends that direction at that frame, which keeps its old
        mask. A key on a frame that already has one replaces it, and the steps after it are played again."""
        self._check(key)
        hi = self.n - 1 if hi is None else hi
        self._check_range(key.frame, lo, hi)
        keep = frozenset(int(f) for f in keep)

        def plan():
            if not self._steps:
                raise ValueError("Track the clip first, then correct it.")
            i = self._step_of(key.frame)
            at = len(self._steps) if i is None else i
            if i == 0:                                        # one of the first keys: the whole track depends on it
                new = _Step([key if k.frame == key.frame else k for k in self._steps[0].keys], 0, self.n - 1, first=True)
            else:
                new = _Step([key], lo, hi, keep)
            return at, new, self._steps[at + 1:], cancel, None if i == 0 else stop
        return self._start(plan)

    def remove(self, frame: int, cancel: Callable[[], bool] = _never) -> Iterator[Tuple[int, np.ndarray]]:
        """Take a key away: the clip becomes what it would be if that key had never been set."""
        def plan():
            i = self._step_of(frame)
            if i is None:
                raise ValueError(f"There is no key on frame {frame}.")
            if i > 0:
                return i, None, self._steps[i + 1:], cancel, None
            left = [k for k in self._steps[0].keys if k.frame != frame]
            if not left:
                raise ValueError("This is the key the track starts from. Set another start key first.")
            return 0, _Step(left, 0, self.n - 1, first=True), self._steps[1:], cancel, None
        return self._start(plan)

    def replay(self, recipe: Dict[str, Any], cancel: Callable[[], bool] = _never) -> Iterator[Tuple[int, np.ndarray]]:
        """The same clip from a saved recipe."""
        yield from self.track(recipe["keys"], cancel, recipe.get("span"))
        for key, lo, hi, keep in recipe["fixes"]:
            if self.cancelled:
                return
            yield from self.fix(key, lo, hi, keep=keep, cancel=cancel)

    # ── steps ──
    def _start(self, plan: Callable[[], tuple]) -> _Walk:
        """One walk at a time. The plan is made after the older walk is closed: closing changes the steps."""
        with self._walk_lock:
            old = self._walk()
            if old is not None:
                old.give_way()
            walk = _Walk(self._edit(*plan()))
            self._walk = weakref.ref(walk)
            return walk

    def _check(self, key: Key):
        if not 0 <= key.frame < self.n:
            raise ValueError(f"Frame {key.frame} is outside the clip ({self.n} frames).")

    def _check_range(self, frame: int, lo: int, hi: int):
        if not 0 <= lo <= frame <= hi < self.n:
            raise ValueError(f"Frame {frame} must lie inside the range {lo}-{hi} of a clip of {self.n} frames.")

    def _step_of(self, frame: int) -> Optional[int]:
        return next((i for i, s in enumerate(self._steps) if any(k.frame == frame for k in s.keys)), None)

    def _before(self, i: Optional[int], frame: int) -> Optional[np.ndarray]:
        """The packed mask of a frame as it was before step i."""
        for s in self._steps[i:] if i is not None else ():
            if frame in s.undo:
                return s.undo[frame]
        return self._masks[frame]

    def _base(self, key: Key, i: Optional[int]) -> Optional[np.ndarray]:
        """The mask a fix corrects: the one its frame had before the fix. None for a first key and after a loss."""
        if key.mask is not None or key.box is not None or not self._steps or i == 0:
            return None                                       # a box says where the whole subject is: start afresh
        m = self._before(i, key.frame)
        return m if m is not None and m.any() else None

    def _edit(self, at: int, new: Optional[_Step], later: List[_Step], cancel, stop):
        """Undo the steps from `at` on, run `new`, then play `later` again. All or nothing when there is a `later`:
        half a chain of steps would be a state no recipe describes."""
        self.cancelled, self.changed = False, []
        old_steps, old_masks = list(self._steps), list(self._masks)
        whole = False
        try:
            for s in reversed(self._steps[at:]):
                for f, m in s.undo.items():
                    self._masks[f] = m
            del self._steps[at:]
            chain = ([(new, stop)] if new else []) + [(_Step(s.keys, s.lo, s.hi, s.keep, s.first), None) for s in later]
            for step, st in chain:
                yield from self._run(step, cancel, st)
                if self.cancelled:
                    break
            whole = not self.cancelled
        finally:                                              # also when the caller closes us or ComfyUI interrupts
            if not whole:
                self.cancelled = True
                if later or len(self._steps) <= at:
                    self._steps, self._masks = old_steps, old_masks
            self.changed = [f for f in range(self.n) if not _same(old_masks[f], self._masks[f])]

    def _run(self, step: _Step, cancel, stop):
        own: Dict[int, Any] = {}
        for k in step.keys:
            if cancel():
                self.cancelled = True
                return
            own[k.frame] = self._key_out(k, None if step.first else self._base(k, None))
        step.outs = {f: out for f, (out, _m) in own.items()}
        conds = {f: out for s in self._steps + [step] for f, out in s.outs.items()}
        start = step.keys[0].frame
        lo, hi = step.lo, step.hi
        step.undo, step.lo, step.hi = {}, start, start
        self._steps.append(step)

        def put(f, packed):
            step.undo[f] = self._masks[f]
            self._masks[f] = packed

        for frames, reverse in ((range(start, hi + 1), False), (range(start - 1, lo - 1, -1), True)):
            memory: Dict[int, Any] = {}
            for f in frames:
                if f != start and cancel():
                    self.cancelled = True
                    return
                if f in conds:                                # a key keeps its own mask
                    packed, write = own[f][1] if f in own else None, f in own
                else:
                    packed = self._track_frame(f, reverse, conds, memory)
                    write = f not in step.keep
                    if write and stop is not None and self._masks[f] is not None \
                            and stop(f, self.mask(f), self._unpack(packed)):
                        break
                if write:
                    put(f, packed)
                step.lo, step.hi = min(step.lo, f), max(step.hi, f)
                if write:
                    yield f, self._unpack(packed)

    # ── the tracker ──
    def _state(self, model) -> Dict[str, Any]:
        dev = next(model.parameters()).device
        return {"images": _Pictures(self.frames, model.image_size, dev), "num_frames": self.n, "device": dev,
                "storage_device": dev, "video_height": self.h, "video_width": self.w, "constants": {},
                "cached_features": {}, "shared_features": self.engine._features, "clip": self._clip,
                "offload_video_to_cpu": True, "offload_state_to_cpu": False}

    def _key_out(self, key: Key, base: Optional[np.ndarray]):
        """(tracker output with its memory, packed mask) of a key, from its own frame only."""
        if key.mask is None and key.box is None and base is None and not any(v for _x, _y, v in key.points):
            raise ValueError(f"Frame {key.frame} has no mask to cut from. Click the subject with + first.")
        with self.engine.use() as model:
            state, dev = self._state(model), next(model.parameters()).device
            points = mask_in = None
            if key.mask is not None or base is not None:
                m = np.asarray(key.mask) if base is None else self._corrected(model, state, key, self._unpack(base))
                if m.shape != (self.h, self.w):
                    raise ValueError(f"The painted mask of frame {key.frame} is {m.shape[1]}x{m.shape[0]}, "
                                     f"the clip is {self.w}x{self.h}.")
                m = m > 0.5
                mask_in = (_resize(torch.from_numpy(m)[None, None].float().to(dev), model.image_size) >= 0.5).float()
            else:
                corners = [] if key.box is None else [(*key.box[:2], 2), (*key.box[2:], 3)]
                points = _points(corners + list(key.points), model.image_size, dev)
            out, logits = model._run_single_frame_inference(
                inference_state=state, output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                frame_idx=key.frame, batch_size=1, is_init_cond_frame=True, point_inputs=points, mask_inputs=mask_in,
                reverse=False, run_mem_encoder=True)
            return out, self._pack(logits) if mask_in is None else np.packbits(m, axis=None)

    def _corrected(self, model, state, key: Key, mask: np.ndarray) -> np.ndarray:
        """The mask plus the part under each + click, minus the part under each - click.

        Measured on 60 corrections of real stock clips (docs/evidence/L9.519/track): giving the old mask and the click
        back to SAM made a third of the masks worse; asking SAM for the clicked part alone made none worse."""
        dev, size = next(model.parameters()).device, int(mask.sum())
        for x, y, add in key.points:
            model._run_single_frame_inference(
                inference_state=state, output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                frame_idx=key.frame, batch_size=1, is_init_cond_frame=True,
                point_inputs=_points([(x, y, 1)], model.image_size, dev), mask_inputs=None, reverse=False,
                run_mem_encoder=False)
            logits, score = model.candidates
            parts = [self._unpack(self._pack(logits[:, j:j + 1])) for j in range(logits.shape[1])]
            against = [(min(self.h - 1, int(v * self.h)), min(self.w - 1, int(u * self.w)))
                       for u, v, a in key.points if a != add]

            def fits(p):                                      # no click of the other kind in it, and a cut that would
                return not any(p[at] for at in against) and (  # take nearly everything is not what was meant
                    add or int((mask & ~p).sum()) > 0.1 * size)
            good = [(float(s), j) for j, s in enumerate(score.flatten().tolist()) if fits(parts[j])]
            part = parts[max(good)[1]] if good else min(parts, key=lambda p: int(p.sum()))
            mask = (mask | part) if add else (mask & ~part)
        return mask

    def _track_frame(self, f: int, reverse: bool, conds: Dict[int, Any], memory: Dict[int, Any]):
        with self.engine.use() as model:
            out, logits = model._run_single_frame_inference(
                inference_state=self._state(model),
                output_dict={"cond_frame_outputs": conds, "non_cond_frame_outputs": memory},
                frame_idx=f, batch_size=1, is_init_cond_frame=False, point_inputs=None, mask_inputs=None,
                reverse=reverse, run_mem_encoder=True)
            memory[f] = out
            back = max(model.num_maskmem, model.max_obj_ptrs_in_encoder)        # no frame looks further back
            memory.pop(f + back if reverse else f - back, None)
            return self._pack(logits)

    def _pack(self, logits: torch.Tensor) -> np.ndarray:
        m = torch.nn.functional.interpolate(logits.float(), size=(self.h, self.w), mode="bilinear",
                                            align_corners=False)[0, 0] > 0
        return np.packbits(m.cpu().numpy(), axis=None)

    def _unpack(self, packed: np.ndarray) -> np.ndarray:
        return np.unpackbits(packed, count=self.h * self.w).reshape(self.h, self.w).astype(bool)


def _points(pts, side: int, device) -> Dict[str, torch.Tensor]:
    return {"point_coords": torch.tensor([[p[:2] for p in pts]], dtype=torch.float32, device=device) * side,
            "point_labels": torch.tensor([[p[2] for p in pts]], dtype=torch.int32, device=device)}


def _same(a, b) -> bool:
    return a is b or (a is not None and b is not None and np.array_equal(a, b))


def _resize(x: torch.Tensor, side: int) -> torch.Tensor:
    return torch.nn.functional.interpolate(x, size=(side, side), mode="bilinear", align_corners=False, antialias=True)


class _Pictures:
    """Frames for the tracker, made one at a time: no second copy of the clip."""

    def __init__(self, frames, side: int, device):
        self.frames, self.side, self.device = frames, side, device

    def __getitem__(self, i: int) -> torch.Tensor:
        raw = torch.as_tensor(self.frames[i])
        x = raw[..., :3].to(self.device).float() / (255.0 if raw.dtype == torch.uint8 else 1.0)
        x = _resize(x.permute(2, 0, 1)[None], self.side)[0].clamp(0, 1)
        mean, std = (torch.tensor(v, device=x.device)[:, None, None] for v in (_MEAN, _STD))
        return (x - mean) / std
