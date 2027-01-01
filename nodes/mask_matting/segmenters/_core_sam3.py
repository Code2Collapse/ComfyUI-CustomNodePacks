"""ComfyUI's own SAM 3 / 3.1 for Mask + Matting and its viewer (L7.114 Detect, L7.125 tracking).

Core 0.39+ ships the model (comfy/ldm/sam3), its text encoder (comfy/text_encoders/sam3_clip) and the SAM3 nodes
(comfy_extras/nodes_sam3.py). Everything here CALLS core at run time; none of core's code is copied (core is GPL-3.0,
this pack Apache-2.0). Design and the measurements behind the choices: docs/design/core_sam3_tracking.md.

- CoreSAM3: one loaded checkpoint (MODEL + CLIP from one Comfy-Org file):
  - detect(): words on one frame, every match;
  - segment_union(): the cascade's per-frame contract;
  - mask_from_prompts(): a seed mask from clicks / a box;
  - track(): forward video tracking from first-frame masks.
- CoreVideoTracker: the tracker protocol ONYX speaks (init_state / add_prompt / add_mask / propagate_in_video /
  reset_state), on top of track().
- get() / release(): one checkpoint in memory at a time, shared by the viewer and the matte.

Memory guard (L9.519 / L9.620): when core loads another model, _c2c_memguard empties the current handle unless it is at
work. Code outside at_work() that still holds the handle (core.clip.encode(...) then SAM3_Detect.execute(core.model))
gets the model loaded again on read (reload_on_read), not None. Cost of that, measured on CPU with a stub checkpoint
(docs/evidence/L9.620/cost/): each guard fire between such reads is a full checkpoint reload from disk, 2 per call
for that pattern, and while the caller keeps its old clip the reload briefly holds a second clip. So a handle
reloaded on read inside a running prompt is pinned for the rest of THAT prompt (core's executing context, the
prompt_id): the guard skips it, which makes it 1 reload per prompt. Outside a prompt (scripts, a viewer thread) or on
a core without comfy_execution.utils.get_executing_context nothing is pinned and every fire still releases (2 reloads
per such call). A handle that no holder re-read is never pinned: the guard's RAM release is unchanged for it.
The pin is process-wide (round 3): it holds while the guard thread's own context is that prompt OR core's prompt
queue still runs it (server.PromptServer.instance.prompt_queue.currently_running, core 0.46.3; filled by
PromptQueue.get, emptied by task_done), so a guard fire from a thread without executing context (a route, a viewer
thread) does not release it. Without a running server (scripts, tests) only the thread's own context counts.
One load at a time per handle (round 3): concurrent readers after a release wait for one load; the guard never waits
for that lock (non-blocking try), it skips a handle that is loading. The viewer's Detect registry holds this same
handle and hands it to guard_release_handle() (reload on read, busy / pin / loading respected), never to a plain
unload().

Kill switch: C2C_SAM_CORE=0 keeps Mask + Matting off this path (available(respect_kill=True)); the viewer's Detect
does not read it (L7.114 asked for core SAM 3 there).
"""
from __future__ import annotations

import contextlib
import functools
import logging
import os
import sys
import threading
import weakref
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:  # L9.547: Stop-button check (no-op without ComfyUI)
    from ..._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

logger = logging.getLogger("C2C.CoreSAM3")

try:  # L9.576 S1: the per-call image-embedding scope + one-slot trunk memo
    from .. import _embed_cache as _ec
except ImportError:  # loaded by file path (scripts): the sibling module by path, else no cache
    try:
        import importlib.util as _ilu
        _p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_embed_cache.py")
        _spec = _ilu.spec_from_file_location("c2c_sam_embed_cache", _p)
        _ec = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_ec)
    except Exception:  # noqa: BLE001
        _ec = None

# what makes a ModelPatcher's output differ from its weights alone (core 0.46.3 model_patcher.py:370-380); the
# embedding cache runs only for the handle's own _load patcher with all of them empty (design 3.2, R2-4, R3-3)
_PATCH_ATTRS = ("patches", "object_patches", "weight_wrapper_patches", "injections", "hook_patches")

SIDE = 1008                     # SAM 3's input size (core resizes every frame to it)
THRESHOLD = 0.5                 # core SAM3_Detect's default
REFINE = 2                      # core SAM3_Detect's default refine_iterations
MAX_OBJECTS = 32
RECOMMENDED = "sam3.1_multiplex_fp16.safetensors"
RECOMMENDED_URL = "https://huggingface.co/Comfy-Org/sam3.1"
KILL_ENV = "C2C_SAM_CORE"


def available(respect_kill: bool = True) -> bool:
    """ComfyUI ships SAM 3 (core 0.39+), and (for Mask + Matting) C2C_SAM_CORE is not 0."""
    if respect_kill and os.environ.get(KILL_ENV, "").strip() == "0":
        return False
    try:
        import comfy.ldm.sam3.detector  # noqa: F401
        import comfy.text_encoders.sam3_clip  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


_warned_range = False


def _unit_rgb(frame_hwc: np.ndarray) -> np.ndarray:
    """HxWx3 float32 in 0..1, the range core's SAM3 nodes feed the model (a ComfyUI IMAGE). L9.615: integer frames
    (uint8 0..255 from the image_suite nodes / routes) are divided by their dtype max, as core's LoadImage does;
    float frames pass unchanged (bit-identical). A float frame above 1.5 is not rescaled (HDR / linear frames are
    legitimately > 1, and guessing /255 would corrupt them); it is logged once instead."""
    global _warned_range
    rgb = np.asarray(frame_hwc)[..., :3]
    if np.issubdtype(rgb.dtype, np.integer):
        return np.ascontiguousarray(rgb.astype(np.float32) / float(np.iinfo(rgb.dtype).max))
    out = np.ascontiguousarray(rgb, dtype=np.float32)
    if not _warned_range and out.size and float(out.max()) > 1.5:
        _warned_range = True
        logger.warning("SAM 3 got a float frame with values up to %.1f; it expects 0..1 (an IMAGE). "
                       "Pass uint8 or divide by 255.", float(out.max()))
    return out


def _hint() -> str:
    return f"Use the Comfy-Org file {RECOMMENDED} ({RECOMMENDED_URL})."


class TrackResult:
    """What forward_video returned, read one frame at a time (masks stay bit-packed / low-res until asked for)."""

    def __init__(self, res, n_obj: int, size: Tuple[int, int]):
        self.res, self.n_obj, self.size = res, int(n_obj), size
        self.scores: List[float] = [1.0] * self.n_obj
        if isinstance(res, dict):
            sc = list(res.get("scores") or [])
            self.scores = [float(s) for s in sc[:self.n_obj]] + [1.0] * max(0, self.n_obj - len(sc))

    def frame(self, i: int) -> torch.Tensor:
        """[n_obj, H, W] float 0/1 on the CPU for the i-th tracked frame."""
        return self.frame_bool(i).float()

    def frame_bool(self, i: int) -> torch.Tensor:
        """[n_obj, H, W] bool on the CPU for the i-th tracked frame: frame() without the full-size float copy
        (L9.562 perf; the same pixels). The upscale stays the CPU float32 bilinear it always was: a GPU upscale
        (float32 or float64) was measured to flip pixels whose value lands on / next to 0.5 (thousands per 1920 x
        1920 frame), so it is not used."""
        import torch.nn.functional as F
        H, W = self.size
        res = self.res
        if isinstance(res, dict):
            packed = res.get("packed_masks")
            if packed is None:
                return torch.zeros(self.n_obj, H, W, dtype=torch.bool)
            from comfy.ldm.sam3.tracker import unpack_masks
            m = unpack_masks(packed[i])[:self.n_obj].float()
        else:                                            # SAM 3 (not multiplex): logits [N, O, h, w]
            m = (res[i, :self.n_obj] > 0).float()
        if m.shape[0] < self.n_obj:
            m = torch.cat([m, torch.zeros(self.n_obj - m.shape[0], *m.shape[1:], device=m.device)], 0)
        m = m.detach().to("cpu", torch.float32)
        if tuple(m.shape[-2:]) != (H, W):
            return F.interpolate(m[None], size=(H, W), mode="bilinear", align_corners=False)[0] > 0.5
        return m > 0.5


class FrameView:
    """Frames [N, H, W, C] of a clip in any order, without copying the clip: 100 frames of 1080p are 2.5 GB.

    As core's tracker wants them with channels_first=True ([n, 3, H, W] float, one frame at a time). Anything else asked
    of it (another ComfyUI version) is answered by the real tensor."""

    def __init__(self, frames: torch.Tensor, order: Optional[Sequence[int]] = None, channels_first: bool = False):
        if isinstance(frames, FrameView):
            order = frames.order if order is None else [frames.order[i] for i in order]
            frames = frames.frames
        self.frames, self.channels_first = frames, channels_first
        self.order = list(range(int(frames.shape[0]))) if order is None else [int(i) for i in order]
        h, w, c = (int(v) for v in frames.shape[1:])
        self.shape = torch.Size((len(self.order), 3, h, w) if channels_first else (len(self.order), h, w, c))
        self.dtype = torch.float32 if channels_first else frames.dtype
        self.device = torch.device("cpu") if channels_first else frames.device

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, i) -> torch.Tensor:
        if isinstance(i, int):
            return self[[i]][0]
        x = self.frames[self.order[i] if isinstance(i, slice) else [self.order[k] for k in i]]
        return x[..., :3].detach().to("cpu", torch.float32).movedim(-1, 1) if self.channels_first else x

    def __getattr__(self, name):
        if name.startswith("__") or name in ("frames", "order", "channels_first"):
            raise AttributeError(name)
        return getattr(self[:], name)


_busy_lock = threading.Lock()


def _at_work(fn):
    """The handle is busy while this method runs (see CoreSAM3.busy), and it is the handle's only user of the model
    on the GPU: one thread at a time per handle (L9.630, see CoreSAM3._using)."""
    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        with self.at_work(), self._using():
            return fn(self, *args, **kwargs)
    return run


def _embed_scoped(fn):
    """L9.576 S1: the call runs inside one image-embedding scope (nested calls share the outermost one)."""
    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        with (_ec.scope() if _ec is not None else contextlib.nullcontext()):
            return fn(self, *args, **kwargs)
    return run


class CoreSAM3:
    """One SAM 3 / 3.1 checkpoint loaded through core.

    Words: the detector head finds every match above THRESHOLD, or above the caller's own threshold when detect() is
    given one (L9.616; strongest first, at most MAX_OBJECTS per name), each mask
    refined by core's SAM decoder pass on the object's box (core's SAM3_Detect does the same, refine_iterations=2).
    Clicks and boxes: the SAM decoder, one object per box (the clicks go with every box), else one object from the
    clicks; REFINE passes feed the mask back with the same prompts. A decoder mask has no detector score, so its
    score is the mean probability inside the mask."""

    SIDE = SIDE
    THRESHOLD = THRESHOLD
    REFINE = REFINE
    _busy = 0
    _model = _clip = None
    _released = False   # emptied by the memory guard (not by unload()): reading model / clip loads it again (L9.620)
    _reload_scope: Optional[str] = None   # prompt_id in which a holder's read loaded it again (L9.620 pin)
    _release_pending = False   # release() found it at work: its last user unloads it on leaving at_work (L9.628)

    def __init__(self, tag: str, path: str):
        self.tag, self.path = tag, path
        self._load_lock = threading.Lock()             # one load at a time per handle (L9.620 round 3)
        self._use_lock = threading.RLock()             # one thread on the patcher at a time (L9.630)
        self.model = self.clip = None
        self._words: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
        self._more_words: Dict[str, List[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = {}    # names 2.. of the text
        self._load()

    @property
    def busy(self) -> bool:
        """At work. ComfyUI frees memory before it loads a model; our memory guard hooks that and used to release
        this very handle while its model was on the way to the GPU (L9.519: 'NoneType' has no attribute 'model')."""
        return self._busy > 0

    @property
    def loaded(self) -> bool:
        """Both models in memory. Never loads (the guard and the viewer ask this)."""
        return self._model is not None and self._clip is not None

    @property
    def pinned(self) -> bool:
        """Loaded again on a holder's read in the prompt that is running now: the memory guard leaves it alone until
        that prompt ends (a release would only force another disk reload for the same holder, L9.620)."""
        scope = self._reload_scope
        if scope is None:
            return False
        return scope == _prompt_scope() or scope in _running_prompt_ids()

    def _loading_lock(self) -> threading.Lock:
        """The per-handle load lock (created on first use for a handle built without __init__)."""
        lock = self.__dict__.get("_load_lock")
        if lock is None:
            with _busy_lock:
                lock = self.__dict__.setdefault("_load_lock", threading.Lock())
        return lock

    def _using(self) -> threading.RLock:
        """L9.630: the per-handle use lock, held from load_model_gpu() to the end of the forward pass. Under dynamic
        VRAM every load_model_gpu() of the loaded ModelPatcherDynamic runs partially_load() again (unpatch, patch,
        restore_loaded_backups(), new vbar transfers), which is not thread-safe: two threads on one handle (the
        touch-preview or body-mask Find route while a prompt runs) crashed with KeyError in restore_loaded_backups /
        'xfer_dest', or computed from weights the other thread was swapping. Reentrant (detect() inside
        segment_union()). Taken after at_work() (a waiting caller counts as a user: the guard leaves the handle
        alone); the guard, release() and the load lock never take it, so it cannot deadlock with them."""
        lock = self.__dict__.get("_use_lock")
        if lock is None:
            with _busy_lock:
                lock = self.__dict__.setdefault("_use_lock", threading.RLock())
        return lock

    @property
    def loading(self) -> bool:
        """A load is in flight on some thread (the guard leaves the handle alone, never waits for it)."""
        return self._loading_lock().locked()

    def _held(self, name: str):
        """model / clip for a holder of this handle. After the memory guard emptied it (core loaded another model:
        its text encoder, SAM3_Detect, a sampler) the read loads it again instead of handing out None (L9.620:
        'NoneType' object has no attribute 'model_patches_models' in code that holds the handle outside at_work).
        After unload() it stays None, as before."""
        for _ in range(8):                                            # a release can land between ensure and read: retry
            value = getattr(self, name)                               # read ONCE: a release between two reads -> None
            if value is not None or not self._released:
                return value
            with self.at_work():                                      # the guard cannot empty it between load and read
                if self._ensure():                                    # this reader loaded it (others waited for it)
                    self._reload_scope = _prompt_scope()              # pinned for the rest of this prompt (if any)
                lock = self._loading_lock()                           # the guard drops models only under this lock
                got = lock.acquire(timeout=5.0)                       # bounded: never deadlock a read inside a load
                try:
                    value = getattr(self, name)
                finally:
                    if got:
                        lock.release()
                if value is not None:
                    return value
        return getattr(self, name)

    @property
    def model(self):
        return self._held("_model")

    @model.setter
    def model(self, value):
        self._model = value

    @property
    def clip(self):
        return self._held("_clip")

    @clip.setter
    def clip(self, value):
        self._clip = value

    @contextlib.contextmanager
    def at_work(self):
        with _busy_lock:
            self._busy += 1
        try:
            yield
        finally:
            with _busy_lock:
                self._busy -= 1
                drop = self._busy == 0 and self._release_pending
                if drop:                                  # the last user left a released handle (L9.628)
                    self._drop()
            if drop:
                _soft_empty_cache()

    def release(self) -> None:
        """release() of the shared handle (another checkpoint asked for, backend unload, ONYX offload): plain
        unload() when idle; at work, the models stay with the running user and its last at_work exit drops them
        (L9.628: a viewer-route thread inside track / _prepare / _encode read self.model as None). Never waits."""
        with _busy_lock:
            if self._busy > 0:
                self._release_pending = True
                return
            self._drop()
        _soft_empty_cache()

    def _drop(self, reload_on_read: bool = False) -> None:
        # set the flag BEFORE dropping the models: a holder reading in between must reload, never see None (L9.620)
        self._released = bool(reload_on_read)
        self._reload_scope = None
        self._release_pending = False
        self._model = self._clip = None
        self._words.clear()
        self._more_words.clear()

    def _load(self):
        import comfy.sd as comfy_sd
        import folder_paths
        tag, path = self.tag, self.path
        try:
            model, clip, _vae, _cv = comfy_sd.load_checkpoint_guess_config(
                path, output_vae=False, output_clip=True,
                embedding_directory=folder_paths.get_folder_paths("embeddings"))
        except Exception as exc:  # noqa: BLE001 - say which file, and which file works
            raise RuntimeError(f"ComfyUI could not read {tag} as a SAM 3 checkpoint ({exc}). {_hint()}") from exc
        net = getattr(getattr(model, "model", None), "diffusion_model", None)
        if net is None or not hasattr(net, "forward_segment") or clip is None:
            raise RuntimeError(f"{tag} is not a SAM 3 checkpoint (ComfyUI read it as another kind of model). "
                               f"{_hint()}")
        self._loaded_ref = weakref.ref(model)                       # L9.576: this handle's own patcher (no keepalive)
        if _ec is not None:
            # instance forward on the trunk; off = unchanged. The file fingerprint keeps results across a reload (S2)
            _ec.install_on(net, _ec.model_fingerprint(path, net, model.model))
        self.model, self.clip = model, clip

    def _ensure(self):
        """Reload after unload(): the viewer, a backend and ONYX can all hold this handle, and release() (another
        checkpoint requested, or the memory guard) empties it while they still do. Reloading on use keeps the
        memory saving and removes the 'NoneType has no attribute model' crash.
        One load at a time (L9.620 round 3): a caller that finds a load in flight waits for it and does not load
        again. Returns True when this call loaded the checkpoint."""
        if self.loaded:
            return False
        with self._loading_lock():
            if self.loaded:
                return False
            self._load()
            self._released = False
            self._reload_scope = None
            return True

    # ── helpers ──
    @_at_work
    def _encode(self, text: str):
        self._ensure()
        if text not in self._words:
            out = self.clip.encode_from_tokens(self.clip.tokenize(text), return_dict=True)
            self._words[text] = (out["cond"], out.get("attention_mask"))
            # "horse, person": core's text encoder puts every name after the first only in sam3_multi_cond
            self._more_words[text] = [(m["cond"], m.get("attention_mask"))
                                      for m in (out.get("sam3_multi_cond") or [])[1:]]
        return self._words[text]

    def _embed_cache_ok(self, model) -> bool:
        """L9.576: cache only for the patcher _load built, with no patches / object patches / weight wrappers /
        injections / hook patches (design 3.2, R2-4, R3-3). Checked once per scope; False logs once at INFO."""
        ref = self.__dict__.get("_loaded_ref")
        if ref is None or ref() is not model:
            reason = "not the handle's own patcher"
        else:
            busy = [n for n in _PATCH_ATTRS if getattr(model, n, None)]
            if not busy:
                return True
            reason = "patched: " + ", ".join(busy)
        if not getattr(self, "_embed_off_logged", False):
            self._embed_off_logged = True
            logger.info("SAM embedding cache off for %s (%s)", self.tag, reason)
        return False

    @_at_work
    def _prepare(self, frame_hwc: np.ndarray):
        import comfy.model_management as mm
        import comfy.utils as comfy_utils
        img = torch.from_numpy(_unit_rgb(frame_hwc))[None]           # [1, H, W, 3], 0..1 like a core IMAGE
        self._ensure()
        model = self.model                                           # held here: unload() only clears the handle
        mm.load_model_gpu(model)
        device, dtype = mm.get_torch_device(), model.model.get_dtype()
        frame = comfy_utils.common_upscale(img.movedim(-1, 1), self.SIDE, self.SIDE, "bilinear",
                                           crop="disabled").to(device=device, dtype=dtype)
        if _ec is not None:                                          # L9.576: once per scope, then the frame (weakref)
            _ec.check_model(lambda: self._embed_cache_ok(model))
            _ec.record_frame(frame)
        return model.model.diffusion_model, frame, img[0], device, dtype

    # ── one frame ──
    @_at_work
    @_embed_scoped
    def detect(self, frame_hwc: np.ndarray, text: str, pos, neg, boxes,
               threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        """Every object on one frame: words through the detector, else clicks / boxes through the SAM decoder.
        [{"mask": HxW float, "box": [x0, y0, x1, y1] px or None, "score": float}]; a word match also has "presence".
        threshold (L9.616): the word matches' score cut (sigmoid probability, kept when above it); None = THRESHOLD
        (0.5, core SAM3_Detect's default). Clicks / boxes are not filtered by it."""
        H, W = int(frame_hwc.shape[0]), int(frame_hwc.shape[1])
        words = self._encode(text) if text else None                 # the text encoder first: it is a separate model
        more = list(getattr(self, "_more_words", {}).get(text, ())) if text else []   # before a release can clear it
        net, frame, image_hwc, device, dtype = self._prepare(frame_hwc)
        if words is not None:
            # no threshold = the old call shape: overrides of _detect_words without it keep working
            kw = {} if threshold is None else {"threshold": float(threshold)}
            out: List[Dict[str, Any]] = []
            for one in [words, *more]:      # one detector pass per comma-separated name
                out += self._detect_words(net, frame, image_hwc, one, H, W, device, dtype, **kw)
            return out
        return self._segment_prompts(net, frame, pos, neg, boxes, H, W, device, dtype)

    def _detect_words(self, net, frame, image_hwc, words, H, W, device, dtype,
                      threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        thr = self.THRESHOLD if threshold is None else float(threshold)
        emb, att = words
        emb = emb.to(device=device, dtype=dtype)
        att = att.to(device) if att is not None else torch.ones(emb.shape[0], emb.shape[1], dtype=torch.int64,
                                                                   device=device)
        res = net(frame, text_embeddings=emb, text_mask=att, boxes=None, threshold=thr, orig_size=(H, W))
        probs = res["scores"][0].float().sigmoid()       # core returns every query's logit; the cut is the caller's
        keep = probs > thr
        pres = res.get("presence")                       # "is this name in the picture at all", 0..1; reported, not applied
        presence = float(pres.float().sigmoid().max()) if pres is not None else 1.0
        kept_boxes, kept_scores, kept_masks = res["boxes"][0][keep].float().cpu(), probs[keep].cpu(), res["masks"][0][keep]
        try:
            from comfy_extras.nodes_sam3 import _refine_mask       # core's own refinement (run time, not copied)
        except Exception:  # noqa: BLE001 - a core without it: the detector's own mask
            _refine_mask = None
        out = []
        for i in kept_scores.argsort(descending=True)[:MAX_OBJECTS].tolist():
            coarse = kept_masks[i]
            if _refine_mask is not None:
                m = _refine_mask(net, image_hwc, coarse, kept_boxes[i], H, W, device, dtype, self.REFINE)[0]
            else:
                m = (coarse > 0).float()
            box = kept_boxes[i].tolist()
            out.append({"mask": m.float().cpu().numpy(), "score": float(kept_scores[i]), "presence": presence,
                        "box": [max(0, int(box[0])), max(0, int(box[1])), min(W, int(round(box[2]))),
                                min(H, int(round(box[3])))]})
        return out

    def _segment_prompts(self, net, frame, pos, neg, boxes, H, W, device, dtype) -> List[Dict[str, Any]]:
        import torch.nn.functional as F
        s = self.SIDE
        points = None
        if pos or neg:
            coords = [[x / W * s, y / H * s] for x, y in list(pos) + list(neg)]
            points = {"point_coords": torch.tensor([coords], dtype=dtype, device=device),
                      "point_labels": torch.tensor([[1] * len(pos) + [0] * len(neg)], dtype=torch.int32,
                                                   device=device)}
        corners = [torch.tensor([[[x0 / W * s, y0 / H * s], [x1 / W * s, y1 / H * s]]], dtype=dtype, device=device)
                   for x0, y0, x1, y1 in boxes] or [None]
        out = []
        for box in corners:
            _ic_check()
            logit = net.forward_segment(frame, point_inputs=points, box_inputs=box)
            for _ in range(max(0, self.REFINE - 1)):
                logit = net.forward_segment(frame, point_inputs=points, box_inputs=box, mask_inputs=logit)
            logit = F.interpolate(logit.float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            m = (logit > 0).float()
            if m.max() <= 0:
                continue
            out.append({"mask": m.cpu().numpy(), "box": None,
                        "score": float(torch.sigmoid(logit)[m > 0].mean())})
        return out

    @_embed_scoped
    def mask_from_prompts(self, frame_hwc: np.ndarray, pos, neg, box) -> Tuple[np.ndarray, float]:
        """One seed mask from clicks and / or one box (the SAM decoder). Empty when SAM finds nothing."""
        H, W = int(frame_hwc.shape[0]), int(frame_hwc.shape[1])
        objs = self.detect(frame_hwc, "", list(pos or []), list(neg or []), [tuple(box)] if box is not None else [])
        if not objs:
            return np.zeros((H, W), np.float32), 0.0
        return np.asarray(objs[0]["mask"], np.float32), float(objs[0]["score"])

    def _carve(self, frame_hwc, o, pos, neg, H, W) -> Dict[str, Any]:
        """One word match with negative clicks inside it: the SAM decoder on the match's box + those clicks, kept
        inside the match. The clicked pixels are background whatever the decoder returns."""
        bx = o.get("box")
        if not bx:
            ys, xs = np.nonzero(np.asarray(o["mask"]) > 0.5)
            bx = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None
        dec = self.detect(frame_hwc, "", list(pos), list(neg), [tuple(bx)] if bx else [])
        m = np.asarray(o["mask"], np.float32)
        if dec:
            m = np.minimum(m, np.max(np.stack([np.asarray(d["mask"], np.float32) for d in dec]), axis=0))
        else:
            m = m.copy()
        for x, y in neg:
            m[int(min(H - 1, max(0, y))), int(min(W - 1, max(0, x)))] = 0.0
        return {**o, "mask": m, "carved": len(neg)}

    @_at_work
    @_embed_scoped
    def segment_union(self, frame_hwc: np.ndarray, pos, neg, bbox, neg_bbox, text) -> Tuple[np.ndarray, float]:
        """The cascade segmenter's per-frame contract (sam31_backend._seg_one): one HxW mask + a score.
        Words: every match; clicks / a box, when given with words, choose among the matches (a match holding a
        positive click or centred in the box), all matches when none is chosen; a negative click carves its part out of
        the chosen (or only) match and drops any other match it lands on. No words: the SAM decoder on the clicks and the box. neg_bbox has no counterpart in core's decoder:
        with words it drops the matches centred in it; its own mask is subtracted in both cases (as the sam3 package
        backend does)."""
        H, W = int(frame_hwc.shape[0]), int(frame_hwc.shape[1])
        pos, neg = list(pos or []), list(neg or [])
        if text and str(text).strip():
            objs = self.detect(frame_hwc, str(text).strip(), [], [], [])

            def holds(o, pt):
                x, y = int(min(W - 1, max(0, pt[0]))), int(min(H - 1, max(0, pt[1])))
                return np.asarray(o["mask"])[y, x] > 0.5

            def centred(o, b):
                bx = o.get("box")
                if not bx or b is None:
                    return False
                cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]

            objs = [o for o in objs if not centred(o, neg_bbox)]
            chosen = [o for o in objs if any(holds(o, p) for p in pos) or centred(o, bbox)] if (pos or bbox) else []
            # Audit 2026-11-27 (masking.md M-02): a negative click inside the matched subject used to drop the WHOLE
            # match ("person" + a click on the necklace = empty mask). Now a click on the selected subject (or on the
            # only match) CARVES that part out through the SAM decoder; a click on any other match still drops it.
            keep = chosen or objs
            out_objs = []
            for o in keep:
                inside = [p for p in neg if holds(o, p)]
                if not inside:
                    out_objs.append(o)
                elif chosen or len(objs) == 1:
                    out_objs.append(self._carve(frame_hwc, o, [p for p in pos if holds(o, p)], inside, H, W))
            objs = [o for o in out_objs if np.asarray(o["mask"]).max() > 0.5]
        else:
            objs = self.detect(frame_hwc, "", pos, neg, [tuple(bbox)] if bbox is not None else [])
        if not objs:
            return np.zeros((H, W), np.float32), 0.0
        m = np.max(np.stack([np.asarray(o["mask"], np.float32) for o in objs]), axis=0)
        if neg_bbox is not None:
            # with words too (M-02): matches centred in neg_bbox are dropped above; what it covers of the rest is cut
            neg_m, _ = self.mask_from_prompts(frame_hwc, [], [], neg_bbox)
            m = np.clip(m - neg_m, 0.0, 1.0)
        return m, max(float(o.get("score", 0.0)) for o in objs)

    # ── video ──
    @_at_work
    def track(self, frames_bhwc: "torch.Tensor | FrameView", init_masks: torch.Tensor) -> TrackResult:
        """Track objects forward through ``frames_bhwc`` [N, H, W, 3] from their masks on its FIRST frame
        (``init_masks`` [O, H, W]). Core keeps the frames on the CPU and moves one at a time."""
        import comfy.model_management as mm
        import comfy.utils as comfy_utils
        N, H, W = int(frames_bhwc.shape[0]), int(frames_bhwc.shape[1]), int(frames_bhwc.shape[2])
        O = int(init_masks.shape[0])
        self._ensure()
        model = self.model
        mm.load_model_gpu(model)
        device, dtype = mm.get_torch_device(), model.model.get_dtype()
        net = model.model.diffusion_model
        frames_in = FrameView(frames_bhwc, channels_first=True)
        init = (init_masks > 0.5).float().unsqueeze(1).to(device=device, dtype=dtype)
        res = net.forward_video(images=frames_in, initial_masks=init, pbar=comfy_utils.ProgressBar(N),
                                text_prompts=None, new_det_thresh=self.THRESHOLD, max_objects=O, detect_interval=1,
                                target_device=device, target_dtype=dtype)
        return TrackResult(res, O, (H, W))

    def unload(self, *, reload_on_read: bool = False):
        """Drop the models (core's model management holds weak refs only, so this frees them once no caller holds
        them). reload_on_read: the memory guard's release; the handle stays the current one, so model / clip load
        again when read (L9.620). The default keeps the old meaning: read as None until the next use."""
        self._drop(reload_on_read)
        _soft_empty_cache()


def _soft_empty_cache() -> None:
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:  # noqa: BLE001
        pass


# ── one checkpoint in memory, shared by the viewer and the matte ──────────────────────────────────────────────────

_lock = threading.Lock()
_current: Dict[str, Any] = {}


def track_window(B: int, seed_frame: int, start_frame: int = 0, end_frame: int = -1,
                 max_frames: int = 0) -> tuple:
    """L9.547 S8: the clamped frame window [lo, hi] a cascade track may visit around seed frame k. end_frame < 0 = the
    last frame; max_frames > 0 caps each direction to that many frames counting the seed; the window always holds k."""
    k = max(0, min(B - 1, int(seed_frame)))
    lo = max(0, min(B - 1, int(start_frame or 0)))
    e = int(-1 if end_frame is None else end_frame)
    hi = B - 1 if e < 0 else max(0, min(B - 1, e))
    lo, hi = min(lo, k), max(hi, k)
    m = int(max_frames or 0)
    if m > 0:
        lo, hi = max(lo, k - m + 1), min(hi, k + m - 1)
    return k, lo, hi


def track_clip(core, frames_bhwc: torch.Tensor, seed_hw: torch.Tensor, seed_frame: int, *, start_frame: int = 0,
               end_frame: int = -1, max_frames: int = 0, direction: str = "forward") -> torch.Tensor:
    """L9.156: a clip's mask [B, H, W] tracked from one segmented frame - forward to the end and backward to frame 0 -
    instead of the same pixel prompts applied to every frame (which loses a subject the moment it moves).

    L9.547 S8: only frames inside track_window() are visited (zeros outside); direction 'backward' skips the forward
    block. Every other direction (including 'forward', owner decision OD-2 pending) tracks both ways. The defaults
    give the old full-clip result unchanged."""
    B, H, W = int(frames_bhwc.shape[0]), int(frames_bhwc.shape[1]), int(frames_bhwc.shape[2])
    k, lo, hi = track_window(B, seed_frame, start_frame, end_frame, max_frames)
    init = (seed_hw.float() > 0.5).float().unsqueeze(0)
    out = torch.zeros(B, H, W)
    out[k] = init[0]
    if k < hi and str(direction or "forward").lower() != "backward":
        fwd = core.track(frames_bhwc[k:hi + 1], init)
        for j in range(1, hi - k + 1):
            _ic_check()  # L9.547: Stop within one frame
            out[k + j] = fwd.frame(j)[0]
    if k > lo:
        bwd = core.track(FrameView(frames_bhwc, range(k, lo - 1, -1)), init)
        for j in range(1, k - lo + 1):
            _ic_check()  # L9.547: Stop within one frame
            out[k - j] = bwd.frame(j)[0]
    return out


def tracking_info(B: int, seed_frame: int, start_frame: int = 0, end_frame: int = -1, max_frames: int = 0,
                  direction: str = "forward") -> dict:
    """L9.547 S8: what track_clip covered, for info['tracking']."""
    k, lo, hi = track_window(B, seed_frame, start_frame, end_frame, max_frames)
    d = str(direction or "forward").lower()
    if d == "backward":
        note = "backward: frames after the seed frame are left empty"
    else:
        note = ("both directions from the seed frame: the cascade still covers the full clip window for "
                "'%s' (owner decision OD-2 pending)" % d)
    last = hi if d != "backward" else k
    info = {"direction": d, "seed_frame": k, "first_frame": lo, "last_frame": last, "note": note}
    empty = int(B) - (last - lo + 1)
    if empty > 0:                       # L9.547 XCA #8: say so when the window leaves frames empty (zeros)
        info["warning"] = (f"{empty} of {int(B)} frames are left empty (mask 0): only frames {lo}-{last} are tracked "
                           f"(start_frame / end_frame / max_frames_to_track / direction '{d}')")
    return info


def release() -> None:
    with _lock:
        h = _current.pop("handle", None)
        _current.clear()
    if h is not None:
        try:
            (getattr(h, "release", None) or h.unload)()   # busy: its last user unloads it (L9.628); idle: unload()
        except Exception:  # noqa: BLE001
            pass


def _prompt_scope() -> Optional[str]:
    """The prompt core is executing on this thread: comfy_execution.utils.get_executing_context() (a ContextVar core
    sets around each node's execute). None outside a prompt, or on a core without it."""
    try:
        from comfy_execution.utils import get_executing_context
        ctx = get_executing_context()
    except Exception:  # noqa: BLE001
        return None
    return getattr(ctx, "prompt_id", None) if ctx is not None else None


def _running_prompt_ids() -> frozenset:
    """Prompt ids core's executor is running now, process-wide: server.PromptServer.instance.prompt_queue
    .currently_running (core 0.46.3: {item_id: queue item}, item[1] = prompt_id; PromptQueue.get adds it before
    execute, task_done pops it after). Read without the queue mutex (the guard must never block); empty when no
    server runs (scripts, tests) or on a core without that queue."""
    srv = sys.modules.get("server")
    inst = getattr(getattr(srv, "PromptServer", None), "instance", None)
    running = getattr(getattr(inst, "prompt_queue", None), "currently_running", None)
    if not running:
        return frozenset()
    for _ in range(3):
        try:
            items = list(running.values())
            break
        except RuntimeError:                    # changed size while copied: try again
            continue
    else:
        return frozenset()
    ids = set()
    for item in items:
        try:
            ids.add(item[1])
        except Exception:  # noqa: BLE001
            pass
    return frozenset(ids)


def guard_can_release(h) -> bool:
    """The memory guard may empty this handle now: loaded, not at work, not pinned, no load in flight."""
    return h is not None and h.loaded and not h.busy and not h.loading and not h.pinned


def guard_release_handle(h) -> bool:
    """The memory guard's release of one handle (the matte's current one, or the same handle held by the viewer's
    Detect registry): unload(reload_on_read=True) unless at work, pinned, or loading. Never waits for the load
    lock (core frees memory on the loading thread itself). True when it emptied the handle."""
    if h is None or h.busy or h.pinned:
        return False
    lock = h._loading_lock()
    if not lock.acquire(blocking=False):
        return False
    try:
        if h.busy or h.pinned:
            return False
        h.unload(reload_on_read=True)
        return True
    finally:
        lock.release()


def _guard_loaded() -> bool:
    return guard_can_release(_current.get("handle"))


def _guard_release() -> None:
    """For the memory guard: empty the handle unless it is at work, pinned (loaded again on a holder's read in the
    running prompt, L9.620) or loading. It stays the current one, so a user that loads it again is seen by the
    guard again."""
    guard_release_handle(_current.get("handle"))


class IncompatibleWeight(RuntimeError):
    """L9.547 P0-1: a .safetensors whose SAM 3 text projection has the wrong shape (e.g. 1038lab's sam3.safetensors);
    ComfyUI's SAM 3 cannot load it. Callers may try the next installed candidate."""


# ComfyUI's SAM 3 text encoder is a CLIPTextModel (comfy/clip_model.py) whose text_projection is
# Linear(hidden_size, hidden_size) with hidden_size 1024 (comfy/text_encoders/sam3_clip.py). A bare
# ``text_projection`` key is transposed on load, so both spellings must be square 1024 x 1024; the original SAM 3
# layout (1024 -> 256, as in 1038lab's sam3.safetensors) fails the load with a size mismatch.
_TEXT_PROJ_SHAPE = [1024, 1024]


def _probe_header(tag: str, path: str) -> None:
    """Read only the safetensors header; raise IncompatibleWeight on a text_projection shape mismatch. Files that are
    not safetensors, cannot be read, or carry no text_projection key pass unchanged (no verdict)."""
    if not str(path).lower().endswith(".safetensors"):
        return
    try:
        import json
        import struct
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if n <= 0 or n > 100 * 1024 * 1024:
                return
            header = json.loads(f.read(n))
    except Exception:  # noqa: BLE001 - not a readable header: leave the verdict to the real load
        return
    for key, meta in header.items():
        if not isinstance(meta, dict) or ("language_backbone" not in key and not key.startswith("text_projection")):
            continue
        if key.endswith(("text_projection", "text_projection.weight")):
            shape = list(meta.get("shape") or [])
            if shape != _TEXT_PROJ_SHAPE:
                raise IncompatibleWeight(
                    f"{tag} is not a checkpoint ComfyUI's SAM 3 can load: {key} has shape {shape}, expected "
                    f"{_TEXT_PROJ_SHAPE}. {_hint()}")


def get(tag: str, path: str) -> CoreSAM3:
    """The loaded checkpoint at ``path`` (loading it, and releasing another one, when needed)."""
    real = os.path.normcase(os.path.realpath(path))
    with _lock:
        h = _current.get("handle")
        if h is not None and _current.get("path") == real:
            return h
    _probe_header(tag, path)
    release()
    h = CoreSAM3(tag, path)
    with _lock:
        _current.update(handle=h, path=real)
    try:
        from ..._c2c_memguard import register
        register("c2c_core_sam3", _guard_release, _guard_loaded)
    except Exception:  # noqa: BLE001
        pass
    return h


# ── ONYX's tracker protocol ──────────────────────────────────────────────────────────────────────────────────────

class CoreVideoTracker:
    """sam3_lib's video-predictor protocol (as ONYX uses it) on core SAM 3.

    Each object's keyframes seed it: points / a box through the SAM decoder, or a mask given with add_mask. An
    object is tracked from each of its keyframes up to its next keyframe (or the range end); objects that share a
    segment are tracked together (SAM 3.1 tracks up to 16 at once). Backward = the same on the reversed frames."""

    def __init__(self, core: CoreSAM3):
        self.core = core
        self.takes_frames = True                           # init_state(frames=...) instead of a list of PIL pictures
        self.model = self                                  # ONYX checks seg._video_predictor.model

    # protocol
    def init_state(self, resource_path=None, offload_video_to_cpu: bool = False, frames: Optional[torch.Tensor] = None):
        if frames is None:
            frames = torch.from_numpy(np.stack([np.asarray(p.convert("RGB"), np.float32) / 255.0
                                                for p in resource_path]))
        return {"frames": frames.detach().to("cpu", torch.float32), "kf": {}, "seeds": {}, "calls": []}

    def add_prompt(self, state, frame_idx, points=None, point_labels=None, obj_id=0, rel_coordinates=True, **_kw):
        state["kf"].setdefault(int(obj_id), {})[int(frame_idx)] = (
            "prompt", [list(map(float, p)) for p in (points or [])], [int(v) for v in (point_labels or [])],
            bool(rel_coordinates))

    def add_mask(self, state, frame_idx, mask, obj_id=0):
        state["kf"].setdefault(int(obj_id), {})[int(frame_idx)] = ("mask", np.asarray(mask, np.float32))

    def reset_state(self, state):
        state.clear()

    # seeds
    def _seed(self, state, obj_id: int, f: int) -> np.ndarray:
        key = (obj_id, f)
        if key in state["seeds"]:
            return state["seeds"][key]
        frames = state["frames"]
        H, W = int(frames.shape[1]), int(frames.shape[2])
        entry = state["kf"][obj_id][f]
        if entry[0] == "mask":
            m = entry[1]
            if m.shape != (H, W):
                import torch.nn.functional as F
                m = F.interpolate(torch.from_numpy(m)[None, None], size=(H, W), mode="bilinear",
                                  align_corners=False)[0, 0].numpy()
            m = (m > 0.5).astype(np.float32)
        else:
            pos, neg, box = self._prompt_parts(entry, W, H)
            m, _s = self.core.mask_from_prompts(frames[f].numpy(), pos, neg, box)
        state["seeds"][key] = m
        return m

    @staticmethod
    def _prompt_parts(entry, W: int, H: int):
        """(positive points, negative points, box or None) of a "prompt" keyframe entry, in pixels."""
        _, pts, lbls, rel = entry
        sx, sy = (W, H) if rel else (1.0, 1.0)
        px = [(p[0] * sx, p[1] * sy) for p in pts]
        pos = [p for p, l in zip(px, lbls) if l == 1]
        neg = [p for p, l in zip(px, lbls) if l == 0]
        corners = [p for p, l in zip(px, lbls) if l in (2, 3)]
        box = None
        if len(corners) >= 2:
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
            box = (min(xs), min(ys), max(xs), max(ys))
        return pos, neg, box

    #: a keyframe seed from points only that covers less than this share of the object's tracked mask on the frame
    #: before is read as "SAM took one part" and re-made with that tracked mask's box (owner triage #7)
    KEYFRAME_PART_SHARE = 0.5

    def _widen_part_seed(self, state, oid: int, f: int, seed: np.ndarray, prev: Optional[np.ndarray]) -> np.ndarray:
        """L9.547 owner triage #7 (gpu96 2026-12-16, live kf100_face): a keyframe re-pick with one keep point and no
        box re-seeded the object from that point alone, so SAM returned one PART (the chest: 0.67 % of the frame
        against ~12 % tracked) and every frame after it kept only that part. When a point-only keyframe seed covers
        less than KEYFRAME_PART_SHARE of the object's tracked mask on the frame before it, the seed is re-made from the
        same points plus that tracked mask's box. A keyframe with a box, a mask keyframe, or an object with no track
        to compare with is left exactly as it was."""
        entry = state["kf"][oid][f]
        if entry[0] != "prompt" or prev is None:
            return seed
        frames = state["frames"]
        H, W = int(frames.shape[1]), int(frames.shape[2])
        pos, neg, box = self._prompt_parts(entry, W, H)
        area_prev = float((prev > 0.5).sum())
        if box is not None or not pos or area_prev <= 0 or float((seed > 0.5).sum()) >= self.KEYFRAME_PART_SHARE * area_prev:
            return seed
        ys, xs = np.nonzero(prev > 0.5)
        x0, x1, y0, y1 = float(xs.min()), float(xs.max()) + 1, float(ys.min()), float(ys.max()) + 1
        mx, my = 0.04 * (x1 - x0), 0.04 * (y1 - y0)       # the drift of one frame, as the picks' detection box margin
        wide = (max(0.0, x0 - mx), max(0.0, y0 - my), min(float(W), x1 + mx), min(float(H), y1 + my))
        frame = frames[f].numpy()
        m, _s = self.core.mask_from_prompts(frame, pos, neg, wide)
        if float((m > 0.5).sum()) <= float((seed > 0.5).sum()):
            return seed
        m = (m > 0.5).astype(np.float32)
        # a take-away click keeps its meaning inside the wider seed (measured: the box outweighs one negative point,
        # so the face the user cut came back): the part it lands on is carved out, as segment_union carves a negative
        # click out of a word match - never more than half the seed, so one click cannot erase the subject
        carved = 0
        for x, y in neg:
            xi, yi = int(min(W - 1, max(0, x))), int(min(H - 1, max(0, y)))
            if m[yi, xi] <= 0.5:
                continue
            part, _ps = self.core.mask_from_prompts(frame, [(x, y)], [], None)
            part = (np.asarray(part) > 0.5) & (m > 0.5)
            if 0 < float(part.sum()) < 0.5 * float(m.sum()):
                m[part] = 0.0
                carved += 1
        state["seeds"][(oid, f)] = m
        state.setdefault("widened_keyframes", []).append(
            {"object": int(oid), "frame": int(f), "seed_share": round(float((seed > 0.5).sum()) / area_prev, 3),
             "widened_share": round(float(m.sum()) / area_prev, 3), "cut_parts": carved})
        return m

    def _refine_seed_frame(self, state, frames, idx, oids, res) -> Dict[int, np.ndarray]:
        """L9.547 owner gpu96 test (2026-12-15): core's tracker does not run its mask decoder on the conditioning frame;
        it hands the seed back after a 288 x 288 round trip, so the PICK frame came out blocky (stair-step edges,
        speckle holes, a broken forearm on the owner's 1920 x 1920 shot) while every tracked frame was clean. A seed
        made from clicks / a box (not a mask the user drew) is re-made like every other frame: tracked one step back
        from the next frame. Mask seeds (hero mask, brush, cuts) keep the seed exactly. {} when nothing applies."""
        if len(idx) < 2:
            return {}
        kf = state["kf"]
        js = [j for j, oid in enumerate(oids) if kf.get(oid, {}).get(idx[0], ("mask",))[0] == "prompt"]
        if not js:
            return {}
        try:
            nxt = res.frame(1)                            # [n_obj, H, W] on the next frame in tracking order
            keep = [j for j in js if float(nxt[j].sum()) > 0]
            if not keep:
                return {}
            back = self.core.track(FrameView(frames, [idx[1], idx[0]]), nxt[keep])
            fm = back.frame(1)
        except Exception as exc:  # noqa: BLE001 - the plain seed frame is still a valid result
            state.setdefault("notes", []).append(f"seed-frame refine skipped: {exc}")
            return {}
        out = {}
        for k, j in enumerate(keep):
            m = fm[k].numpy()
            if m.sum() > 0:
                out[j] = m
        if out:
            state.setdefault("refined_seed_frames", []).append(int(idx[0]))
        return out

    @staticmethod
    def _tracked_before(runs, oid: int, p: int) -> Optional[np.ndarray]:
        """The object's tracked mask on the position just before ``p`` (tracking order), or None."""
        q = p - 1
        for q0, q1, oids, res, refined in runs:
            if q0 <= q < q1 and oid in oids:
                j = oids.index(oid)
                return refined[j] if q == q0 and j in refined else res.frame(q - q0)[j].numpy()
        return None

    def propagate_in_video(self, state, start_frame_idx: int = 0, max_frame_num_to_track: Optional[int] = None,
                           reverse: bool = False, **_kw) -> Iterator[Tuple[int, Dict[str, Any]]]:
        frames = state["frames"]
        B = int(frames.shape[0])
        start = max(0, min(B - 1, int(start_frame_idx)))
        n = int(max_frame_num_to_track) if max_frame_num_to_track else B
        order = list(range(start, max(-1, start - n), -1)) if reverse else list(range(start, min(B, start + n)))
        pos_of = {f: i for i, f in enumerate(order)}
        # segments: (pos_start, pos_end) -> [obj ids]
        groups: Dict[Tuple[int, int], List[int]] = {}
        for oid, kfs in state["kf"].items():
            ps = sorted(pos_of[f] for f in kfs if f in pos_of)
            for i, p0 in enumerate(ps):
                p1 = ps[i + 1] if i + 1 < len(ps) else len(order)
                groups.setdefault((p0, p1), []).append(oid)
        runs = []                                         # (p0, p1, [oids], TrackResult, {j: refined seed frame})
        for (p0, p1), oids in sorted(groups.items()):
            _ic_check()
            idx = order[p0:p1]
            seeds = torch.from_numpy(np.stack([self._widen_part_seed(state, oid, order[p0],
                                                                     self._seed(state, oid, order[p0]),
                                                                     self._tracked_before(runs, oid, p0))
                                               for oid in oids]))
            sub = FrameView(frames, idx)                  # the frames in tracking order (reversed for backward)
            res = self.core.track(sub, seeds)
            runs.append((p0, p1, oids, res, self._refine_seed_frame(state, frames, idx, oids, res)))
            state["calls"].append({"frames": [idx[0], idx[-1]], "objects": list(oids), "reverse": bool(reverse)})
        for p, f in enumerate(order):
            _ic_check()  # L9.547: Stop within one frame
            ids, masks, probs = [], [], []
            whole = None                                  # one run's [n_obj, H, W] as is: no stacking copy
            for p0, p1, oids, res, refined in runs:
                if p0 <= p < p1:
                    fb = getattr(res, "frame_bool", None)  # L9.562 perf: bool, no full-size float copies
                    fm = (fb(p - p0) if fb is not None else res.frame(p - p0)).numpy()
                    any_ref = p == p0 and any(j in refined for j in range(len(oids)))
                    whole = fm if not ids and not any_ref else None
                    for j, oid in enumerate(oids):
                        ids.append(oid)
                        # a refined seed frame is 0/1 float: > 0.5 keeps every pixel
                        masks.append((np.asarray(refined[j]) > 0.5 if fm.dtype == np.bool_ else refined[j])
                                     if p == p0 and j in refined else fm[j])
                        probs.append(res.scores[j] if j < len(res.scores) else 1.0)
            if not ids:
                continue
            out = whole if whole is not None and len(ids) == whole.shape[0] else np.stack(masks)
            yield f, {"out_obj_ids": ids, "out_binary_masks": out, "out_probs": probs}
