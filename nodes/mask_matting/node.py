"""MaskOpsMEC — single multi-backend segmentation + matting + refine + diagnostics node.

Absorbs:
    * MaskMattingMEC (segmenter + matter + VFX) — base node
    * MaskRefineMEC (11-stage training-free mask refinement)
    * TrimapGeneratorMEC (advanced edge-aware trimap)
    * LuminanceKeyerMEC (Nuke-style luma key pre-stage)
    * MaskFailureExplainerMEC (post-mortem severity / suggestion diagnostics)

All previous standalone nodes are hard-removed from the ComfyUI registry; their
Python classes remain importable for use as internal helpers.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .._value_range import value_range
from .._is_changed_util import hash_args_and_kwargs
from .. import _sam_choice             # L7.66: the SAM model dropdown
from . import _engines
from . import _slot_rules            # L7.154: which sockets matter for the current settings
from . import _picks
from . import _anchors
from . import _live_preview as _live   # L7.73: live matte while it runs
from .matters import all_matters, get_matter_cls
from .matters import list_keys as list_matter_keys
from .segmenters import all_segmenters, get_segmenter_cls
from .segmenters import list_keys as list_segmenter_keys
from . import _vfx
from . import _wave2                  # L9.429: SAM-box crop, boundary band, licence badges
from . import _fg_decontam            # L9.530 c: clean premultiplied foreground (appended output)
from . import _propagate              # L9.536: paint-once propagate + interface band (appended)
from . import _temporal_smooth         # L9.530 b: flow-warped EMA of alpha in the unknown band
from . import _pre_grade              # L9.535: analysis-only pre-key grade (segmenter / protect / matter only)
from . import _temporal_refine        # L9.530 a: temporal core mask -> band trimap -> matter on all frames
from . import _four_step              # 2026-12-14 Neon 4-step spec: protect pass, finish, comp_mask
from . import _cleanup                # L9.547 S2: anti-speck stack (min_blob_px / keep_largest_n / max_hole_px)
from . import _antibleed              # L9.547 S3: anti-bleed stack (temporal_median / edge_snap / chroma_guard)
from . import _parts_sapiens2         # L9.560: Sapiens2 body-part ID layers (part_alphas / part_names, opt-in)
from . import _clean_plate            # L9.577: auto clean plate for BGMv2 (opt-in, appended inputs + output)

#: L9.462 slice 1: MaskOpsMEC bidirectional_merge (same tuple as _onyx_pipeline.BIDIR_MERGE_CHOICES; kept here so
#: the node module does not import the pipeline at load time)
_ONYX_MERGE_CHOICES = ("nearest keyframe", "crossfade")
#: L9.463 P4: MaskOpsMEC object_order (same tuple as _onyx_pipeline.OBJECT_ORDERS, kept here for the same reason)
_ONYX_OBJECT_ORDERS = ("as before (scene order)", "by object id")
# Re-anchoring (DINOv2 / optical-flow mask tracking) is an OPTIONAL advanced
# feature. Guard its import so a missing/unsynced `_reanchor.py` (or its lazy
# deps) degrades this one feature to a clear runtime error instead of taking
# down MaskOpsMEC — and, via the parent guards, the whole node pack.
try:
    from ._reanchor import (
        DINORelocator,
        blend_masks,
        compute_confidence,
        compute_farneback_flow,
        flow_warp_reanchor,
        release_dinov2,
    )
    _REANCHOR_OK = True
    _REANCHOR_ERR = None
except Exception as _reanchor_exc:  # noqa: BLE001 — any failure must not kill the node
    _REANCHOR_OK = False
    _REANCHOR_ERR = _reanchor_exc
    logging.getLogger("MEC.MaskOps").warning(
        "Mask re-anchoring unavailable (%s) — MaskOpsMEC loads, but the "
        "DINOv2 / optical-flow re-anchor option will error if selected.",
        _reanchor_exc,
    )

    def _reanchor_missing(*_a, **_k):
        raise RuntimeError(
            "Mask re-anchoring is unavailable in this install: "
            f"{_REANCHOR_ERR}. Ensure nodes/mask_matting/_reanchor.py is "
            "present and `opencv-python` + `transformers` are installed."
        )

    DINORelocator = _reanchor_missing            # type: ignore
    blend_masks = _reanchor_missing              # type: ignore
    compute_confidence = _reanchor_missing       # type: ignore
    compute_farneback_flow = _reanchor_missing   # type: ignore
    flow_warp_reanchor = _reanchor_missing       # type: ignore
    def release_dinov2(*_a, **_k):               # type: ignore
        return None  # safe no-op cleanup
from .utils import (
    apply_subject_preset,
    max_pool2d_exact as _utils_mp,
    backend_first_root,
    bbox_from_mask,
    bbox_to_json,
    download_preset,
    free_vram,
    unload_matter as _unload_matter,
    list_backend_files,
    list_backend_presets,
    mask_to_trimap,
    parse_bbox,
    parse_points,
    to_bhwc,
    to_bhwc_plate,
    to_mask,
)

logger = logging.getLogger("MEC.MaskOps")


# ──────────────────────────────────────────────────────────────────────
# Lazy helper imports — internal classes that used to be standalone nodes.
# Imported on first use to avoid heavy module-load cost.
# ──────────────────────────────────────────────────────────────────────
def _get_luma_keyer():
    from ..luminance_keyer import LuminanceKeyerMEC
    return LuminanceKeyerMEC()


def _get_trimap_advanced():
    from ..trimap_generator import TrimapGeneratorMEC
    return TrimapGeneratorMEC()


def _get_explainer():
    from ..mask_failure_explainer import MaskFailureExplainerMEC
    return MaskFailureExplainerMEC()


def _segmenter_choices() -> List[str]:
    out: List[str] = ["auto_best", "auto"]  # auto_best = full cascade; auto = single-pick heuristic
    for k, cls in all_segmenters().items():
        out.append(f"{k}{_wave2.badge(cls)}")      # L9.429: status + licence badge (e.g. NON-COMMERCIAL (Bria))
    return out or ["sam3"]


def _matter_choices() -> List[str]:
    out: List[str] = ["none", "auto"]
    for k, cls in all_matters().items():
        out.append(f"{k}{_wave2.badge(cls)}")      # L9.429: status + licence badge
    return out


def _strip_badge(s: str) -> str:
    return s.split("  [")[0].strip()


# Values a saved workflow can carry that the current lists no longer offer (L2.14): core's NodeReplace copies
# MaskMattingMEC values verbatim, the SAM 1/2 segmenters were removed (531eb78), and the "  [missing-deps]" badge comes
# and goes with what is installed.
_LEGACY_SEGMENTERS = {"sam": "sam3.1", "sam1": "sam3.1", "sam2": "sam3.1", "sam2.1": "sam3.1", "sam2_1": "sam3.1",
                      "sam_hq": "sam3.1", "hq-sam": "sam3.1"}


def _normalize_legacy_choice(kind: str, value) -> str:
    v = _strip_badge(str(value or ""))
    if kind == "segmenter":
        return _LEGACY_SEGMENTERS.get(v, v) or "auto_best"
    if kind == "matter":
        return v or "none"
    if v in ("", "(auto)"):
        return "(auto)"
    opts = _all_weight_files()
    if v in opts:
        return v
    tail = v.split("] ", 1)[-1].split("/", 1)[-1]
    for o in opts:
        if o.endswith("/" + tail) or o.endswith("] " + tail):
            return o
    return "(auto)"       # a weight this machine does not have: let the backend pick instead of failing


def _vitmatte_tile_kwargs(matte_tile, matte_overlap, matte_tile_batch, device) -> Dict[str, Any]:
    """ViTMatte tiling for the cascade path. On the CPU tiles run one at a time (L2.12, real weights, 1536x1152,
    1024 px tiles): a batch of 4 peaked at 7.66 GB and took 9.3 s, one at a time 2.54 GB and 5.8 s, the same
    tiles and the same matte. Batching only pays on a GPU, where an out-of-memory error halves the batch; on the
    CPU there is no such fallback, the machine pages or the process dies."""
    batch = int(matte_tile_batch)
    if str(device).startswith("cpu"):
        batch = 1
    return {"tile_size": max(64, int(matte_tile)), "tile_overlap": int(matte_overlap), "tile_batch": max(1, batch)}


def _all_weight_files() -> List[str]:
    """Aggregate weights + presets across every backend.

    Entries are tagged so the JS layer can filter by selected backend:
      * ``(auto)``                              — let the backend pick
      * ``<key>/<filename>``                    — installed local weight
      * ``[preset:<key>] <filename>``           — downloadable preset
    """
    items: List[str] = ["(auto)"]
    seen = {"(auto)"}
    for cls in list(all_segmenters().values()) + list(all_matters().values()):
        key = cls.MODELS_KEY
        if not key:
            continue
        for f in list_backend_files(key):
            tag = f"{key}/{f}"
            if tag not in seen:
                items.append(tag)
                seen.add(tag)
        for p in list_backend_presets(key):
            tag = f"[preset:{key}] {p['name']}"
            if tag not in seen:
                items.append(tag)
                seen.add(tag)
    return items


_PRESET_PREFIX = "[preset:"


def _resolve_model_choice(choice: str, expected_key: str,
                          *, auto_download: bool = False) -> str:
    """Resolve a dropdown entry to a concrete weight filename in ``expected_key``.

    Handles three cases:
      * ``(auto)`` / empty → first installed weight for ``expected_key``,
        else first preset (auto-download if allowed).
      * ``<key>/<file>`` → strip prefix; if ``key`` mismatches the expected
        backend, fall back to any installed weight in the expected folder.
      * ``[preset:<key>] <file>`` → download into the backend folder when
        missing and ``auto_download`` is True; raise otherwise.
    """
    if not expected_key:
        return ""

    # L7.114: the viewer's detection model, already resolved to a file on disk (any SAM folder)
    if choice and os.path.isabs(choice) and os.path.isfile(choice):
        return choice

    # Preset entry — bring it down if needed.
    if choice and choice.startswith(_PRESET_PREFIX):
        try:
            tag, name = choice.split("] ", 1)
            preset_key = tag[len(_PRESET_PREFIX):]
        except ValueError:
            preset_key, name = expected_key, ""
        if preset_key != expected_key:
            avail = list_backend_files(expected_key)
            if avail:
                return avail[0]
            # else fall through to download under expected_key (best-effort)
            preset_key = expected_key
        # L9.192: a whole-folder (Transformers repo) preset is fetched by its backend, with the same consent
        from .utils import preset_repo
        if preset_repo(expected_key, name):
            return name
        # already on disk?
        avail = list_backend_files(expected_key)
        if name in avail:
            return name
        # A preset nobody can download (e.g. sam3.1 fp32 - no public file): use an installed weight of the same
        # backend instead of failing over to the approximate model-free path. Owner report 2026-12-05: ONYX dropped
        # to the model-free tracker although sam3.1_multiplex_fp16 was installed.
        _p = next((p for p in list_backend_presets(expected_key) if p.get("name") == name), None)
        if _p is not None and _p.get("unavailable") and avail:
            logger.warning("[MaskOps] %s/%s cannot be downloaded (%s) - using the installed %s/%s instead.",
                           expected_key, name, _p.get("unavailable"), expected_key, avail[0])
            return avail[0]
        if not auto_download:
            # L7.97: the absolute folder ComfyUI looks in (not a relative models/<key>/, which also named the wrong
            # folder for keys whose folder differs, e.g. birefnet -> BiRefNet)
            from .._download_policy import ModelNotDownloaded
            url = next((p.get("url", "") for p in list_backend_presets(expected_key) if p.get("name") == name), "")
            raise ModelNotDownloaded(name, target=os.path.abspath(backend_first_root(expected_key)), file_name=name,
                                     source=url, widget="auto_download")
        download_preset(expected_key, name)
        return name

    if choice == "(auto)" or not choice:
        avail = list_backend_files(expected_key)
        if expected_key in ("sam3.1", "sam3"):  # L9.547 P0-1: an installed SAM 3.1 before a plain sam3 file
            from .utils import rank_sam31_candidates
            avail = rank_sam31_candidates(avail)
        if avail:
            return avail[0]
        # No local weight — auto-download the first preset if allowed.
        presets = list_backend_presets(expected_key)
        if presets and auto_download:
            download_preset(expected_key, presets[0]["name"])
            return presets[0]["name"]
        return ""

    if "/" in choice:
        prefix, _, tail = choice.partition("/")
        if prefix == expected_key:
            return tail
        avail = list_backend_files(expected_key)
        return avail[0] if avail else tail
    return choice


def _model_file_name(choice: str, key: str) -> str:
    """Basename of the weight file ``choice`` resolves to for backend ``key`` (no download); "" if none."""
    try:
        name = _resolve_model_choice(str(choice or ""), str(key or ""), auto_download=False)
    except Exception:  # noqa: BLE001 - a preset not on disk, or no backend
        return ""
    return os.path.basename(str(name or ""))


#: What the shared finishing stage reads (_engines.finish): never part of an engine's stage-cache key.
_FINISH_ONLY = frozenset({
    "edge_mode", "edge_threshold", "edge_feather", "despill", "despill_strength", "preserve_skin",
    "lightwrap_strength", "lightwrap_radius", "edge_band_radius", "premultiply", "enable_diagnose",
    "diag_ring_width", "diag_blur_threshold", "diag_brightness_threshold", "holdout_mask", "core_mask",
    "split_masks",
})


def _engine_cache_key(backend: str, plate_fp: Optional[str], kw: Dict[str, Any]):
    """Stage-cache key of one engine run (L7.114): the plate and every input the engine reads; tensors by content,
    the SAM model object by identity (the cached entry also holds the object and is reused only for it)."""
    from . import _stage_cache as sc
    parts: Dict[str, Any] = {}
    for k, v in sorted(kw.items()):
        if k in _FINISH_ONLY:
            continue
        if torch.is_tensor(v):
            parts[k] = sc.fingerprint(v)
        elif k == "sam_model":
            parts[k] = f"{type(v).__name__}:{id(v)}" if v is not None else None
        else:
            parts[k] = v if isinstance(v, (str, int, float, bool, type(None))) else repr(v)
    return sc.make_key("engine", str(backend), plate_fp or "", parts)


def _picks_model_path(name: str) -> Optional[str]:
    """The viewer's detection model ("<folder key>/<file>", as the viewer's model slot lists it) -> a file on disk."""
    if not name or "/" not in name:
        return None
    key, _, file_name = str(name).partition("/")
    path = None
    try:
        import folder_paths
        path = folder_paths.get_full_path(key, file_name)
    except Exception:  # noqa: BLE001 - e.g. "sam3.1" is not a folder_paths key
        path = None
    if not (path and os.path.isfile(path)):
        # L9.547 owner triage #15: the viewer resolves its model through the pack's backend roots
        # (c2c_viewer/detect.sam_checkpoints); folder_paths has no "sam3.1" key, so info said "not on this machine"
        try:
            from .utils import resolve_backend_weight
            path = resolve_backend_weight(key, file_name)
        except Exception:  # noqa: BLE001
            path = None
    return path if path and os.path.isfile(path) else None


# L7.114 (owner answer 2026-10-28, Q3): what the frames before a mid-clip SeC + MatAnyone2 pick hold, by output index.
# zero = no subject; plate = the input frames (despilled is the plate when nothing is despilled); preview follows
# premultiply (foreground of nothing, or the plate); outside = all outside when that output is on.
_LEAD_FILL = {0: "zero", 1: "zero", 2: "preview", 3: "zero", 8: "plate", 9: "zero", 10: "zero", 11: "zero",
              12: "outside", 13: "zero", 14: "zero", 17: "zero", 18: "zero"}


OUTPUT_MODES = ("soft", "hard", "both")


def _run_plate(image, picks):
    """L9.547 XCA #5: the plate of the frames a run rendered - a viewer selection with a preview range renders only
    [start, stop) of the clip (``_picks.frame_range``), so S3 must read those frames, not the clip's first ones."""
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or not str(picks or "").strip():
        return image
    sel = _picks.parse(picks)
    if sel is None:
        return image
    B = int(image.shape[0])
    start, stop = _run_window(sel, B)
    return _picks.slice_frames(image, start, stop, B)


def _run_window(sel, frames):
    """[start, stop) of the clip a selection renders - the same window _execute_picks renders (keyframe-started
    preview included)."""
    sel, _ = _picks.rebase_to_range(sel, int(frames))
    return _picks.frame_range(sel, int(frames))


def _onyx_reads_same_seed(pipeline, backend, external_mask, image, frame_annotation, picks="", anchors="",
                          scene_prompts=""):
    """L9.547 S9 / L9.585: True when propagate_mode would track external_mask for nothing - ONYX (native backend,
    legacy prompts: no picks / anchors / scene_prompts) seeds its tracker from external_mask[frame_annotation] only
    (_onyx_pipeline.legacy_to_scene mask:"input"), and the propagate seed IS that frame. When the paint sits on
    another frame the propagated mask is what puts a seed on frame_annotation, so it still runs."""
    if str(pipeline).strip().lower() != "onyx" or str(backend) != _engines.NATIVE:
        return False
    if str(picks or "").strip() or str(anchors or "").strip() or str(scene_prompts or "").strip():
        return False
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        return False
    B = int(image.shape[0])
    k, _why = _propagate.find_seed(external_mask, B, int(frame_annotation or 0))
    return k is not None and int(k) == max(0, min(B - 1, int(frame_annotation or 0)))


#: L9.586 exclude_text runaway guard (pass 2, subtract only): the owner's P0CUT thresholds (_onyx_pipeline CUT_GROW_MAX
#: / CUT_FRAME_MAX, ported from FrameMaskEditor's runaway-area guard). A protect frame larger than K x its seed-frame
#: area, or covering FRAME_MAX of the frame, is a tracker leak and is not subtracted; a seed frame that already covers
#: FRAME_MAX of the frame skips the whole pass (the text grabbed the scene, not a hand).
PROTECT_GUARD_K = 3.5
PROTECT_GUARD_FRAME_MAX = 0.5


def _protect_runaway_guard(excl, seed_frame):
    """L9.586: (excl with runaway frames emptied, guard info, skip_pass). ``excl`` = the 0/1 protect mask (B, H, W)."""
    B, H, W = int(excl.shape[0]), int(excl.shape[-2]), int(excl.shape[-1])
    frame_px = float(H * W)
    s = max(0, min(B - 1, int(seed_frame)))
    areas = [float(v) for v in (excl >= 0.5).flatten(1).sum(1).tolist()]
    seed_px = areas[s]
    info = {"k": PROTECT_GUARD_K, "frame_max": PROTECT_GUARD_FRAME_MAX, "seed_frame": s, "seed_px": int(seed_px),
            "rejected_frames": [], "skipped": False}
    if seed_px >= PROTECT_GUARD_FRAME_MAX * frame_px:
        info["skipped"] = True
        info["reason"] = f"the seed frame's protect mask covers {seed_px / frame_px * 100:.0f}% of the frame"
        return excl, info, True
    out = excl
    for t, a in enumerate(areas):
        if t == s or a < 1.0:
            continue
        if (seed_px > 0 and a > PROTECT_GUARD_K * seed_px) or a >= PROTECT_GUARD_FRAME_MAX * frame_px:
            if out is excl:
                out = excl.clone()
            out[t] = 0.0
            info["rejected_frames"].append(t)
    return out, info, False


# ── L9.646: unwired outputs cost ~0 bytes ─────────────────────────────────────────────────────────────────────────
# MaskOps returns 30 outputs; at 158 x 3230 x 2770 one IMAGE is 17 GiB and one MASK 5.7 GiB, and core's cache keeps
# every returned tensor. With the hidden PROMPT / UNIQUE_ID the node reads which slots are linked and returns a
# stride-0 zeros view (same shape, dtype, rank) for the others, without building them. Linked slots keep their exact
# values. Unknown linkage (direct calls, tests, expanded nodes, viewer / picks runs) = everything, as before.
_MO_SKIPPED: Dict[str, bool] = {}
_MO_RERUN = __import__("itertools").count()


def _maskops_need(prompt, unique_id, picks="", fg_decontam="off"):
    """The output slots this run must build, or None = all. Closed over the slots a wired slot is made from:
    clean_foreground (21) IS foreground (18) when fg_decontam is off; preview (2) / foreground (18) are made from
    despilled (8) (also by the refine / smooth / XCA rebuild passes)."""
    if str(picks or "").strip():
        return None                                   # viewer-driven run: its routes read the whole result
    from .._prompt_links import output_links
    slots = output_links(prompt, unique_id)
    if slots is None:
        return None
    need = set(int(i) for i in slots)
    if 21 in need and str(fg_decontam or "off") == "off":
        need.add(18)
    if need & {2, 18}:
        need.add(8)
    return need


def _wants(need, i) -> bool:
    return need is None or i in need


def _drop_unwired(result, need):
    """Every tensor output not in ``need`` -> a stride-0 placeholder (frees it from core's cache)."""
    if need is None:
        return result
    return tuple(_engines.placeholder_like(v) if (isinstance(v, torch.Tensor) and i not in need and v.ndim >= 1)
                 else v for i, v in enumerate(result))


def _maskops_wired_key(unique_id) -> str:
    """IS_CHANGED part (L9.646): the linked slots, so wiring a skipped output re-runs the node (core's cache key
    does not see downstream links). Same scheme as FacepointsLandmarksC2C.IS_CHANGED."""
    if unique_id is None:
        return "linked:all"
    from .._prompt_links import output_links, running_prompt
    uid = str(unique_id)
    p = running_prompt(uid)
    if p is not None:
        slots = output_links(p, uid)
        return "linked:all" if slots is None else "linked:" + ",".join(str(i) for i in sorted(slots))
    if _MO_SKIPPED.get(uid):
        return f"linked:unseen-after-skip:{next(_MO_RERUN)}"
    return "linked:unseen"


def _finish_outputs(out, output_mode: str = "soft", edge_threshold: float = 0.5, need=None):
    """Append binary_mask (alpha >= edge_threshold) and apply output_mode. "soft" / "both": the first 19 outputs
    are untouched; "hard": alpha becomes the binary mask as well."""
    mode = str(output_mode or "soft")
    if mode not in OUTPUT_MODES:
        raise ValueError(f"output_mode {mode!r} is not one of {', '.join(OUTPUT_MODES)}.")
    out = list(out)
    alpha = out[1] if len(out) > 1 else None
    if isinstance(alpha, torch.Tensor) and mode != "hard" and not _wants(need, 19):
        return tuple(out) + (_engines.placeholder_like(alpha),)   # L9.646: binary_mask unwired
    if isinstance(alpha, torch.Tensor):
        t = float(edge_threshold)
        # L9.547 owner triage #13: at its allowed minimum 0.0, ">=" kept every pixel (100 % of each frame)
        binary = ((alpha.float() > t) if t <= 0.0 else (alpha.float() >= t)).to(alpha.dtype)
    else:
        binary = alpha
    if mode == "hard" and isinstance(binary, torch.Tensor):
        out[1] = binary.clone()
    return tuple(out) + (binary,)


def _refine_matter_factory(*, precision="fp16", attention="auto", offload="none", auto_download=False,
                           matter_model="(auto)"):
    """L9.530 a: makes the refine_mode matter (vitmatte / birefnet_hr) on ComfyUI's device, loaded now so a missing
    weight fails here with the key named (auto_download fetches the preset when allowed)."""
    try:
        import comfy.model_management as _mm
        device = str(_mm.get_torch_device())
    except Exception:  # noqa: BLE001
        device = "cuda" if torch.cuda.is_available() else "cpu"

    def make(key):
        cls = get_matter_cls(key)
        if cls is None:
            raise ValueError(f"refine_mode needs the '{key}' matter, which is not registered in this install.")
        choice = matter_model if str(matter_model or "").startswith(key + "/") else "(auto)"
        inst = cls(model_name=_resolve_model_choice(choice, cls.MODELS_KEY, auto_download=bool(auto_download)),
                   device=device, precision=precision, attention=attention, offload=offload)
        if getattr(inst, "_model", None) is None and hasattr(inst, "load"):
            try:
                inst.load()
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"refine_mode: the '{key}' matter could not load ({exc}). Put its weights in "
                                   f"models/ or turn on auto_download.") from exc
        return inst
    make.device = device
    return make


_FOUR_STEP_NAMES = ("exclude_text", "exclude_mode", "exclude_indices", "exclude_threshold", "exclude_expand",
                    "exclude_fill_holes", "exclude_mask", "finish_mode", "extend_left", "extend_right", "extend_up",
                    "extend_down", "comp_mask_expand", "comp_mask_feather")


def _finish_pass(raw, four, edge_threshold=0.5, edge_feather=0.0):
    """Pass 4 (Neon 4-step spec): directional extend then finish_mode on mask (0) and alpha (1). Defaults (auto,
    no extend) return ``raw`` itself, untouched."""
    ext = [int(four.get(k, 0) or 0) for k in ("extend_left", "extend_right", "extend_up", "extend_down")]
    mode = str(four.get("finish_mode") or "auto")
    if mode not in _four_step.FINISH_MODES:
        raise ValueError(f"finish_mode {mode!r} is not one of {', '.join(_four_step.FINISH_MODES)}.")
    if mode == "auto" and not any(ext):
        return raw
    raw = list(raw)
    for i in (0, 1):
        if i < len(raw) and isinstance(raw[i], torch.Tensor):
            m = _four_step.extend_directional(raw[i], *ext)
            raw[i] = _four_step.finish(m, mode, edge_threshold, edge_feather)
    return tuple(raw)


def _hard_rebinarise(out, four, edge_threshold=0.5):
    """L9.567: finish_mode = hard_binary promises mask (0) and alpha (1) of exactly 0 / 1, but pass 4 ran FIRST and
    the S3 anti-bleed stack (chroma_guard scales, edge_snap blends, temporal_median warps with bilinear flow), and
    the Sapiens2 "cut alpha to selection" (a sum of soft part layers) leave fractional values after it (measured: 5053
    alpha pixels with 0.001 < a < 0.999 on a 5-frame clip). Re-threshold at edge_threshold, the rule pass 4 uses
    (_four_step.finish). Any other finish_mode, or both already strict 0 / 1 = ``out`` itself (bit-identical)."""
    if str(four.get("finish_mode") or "auto") != "hard_binary":
        if str(four.get("edge_mode") or "soft") != "hard":
            return out
        # L9.590: edge_mode = hard promises an alpha (1) with no partial values, but refine_mode / temporal_smooth /
        # S3 / S2 / the part cut run after pass 1's edge treatment; re-cut alpha with the same rule (_vfx.edge_treatment)
        t = out[1] if len(out) > 1 else None
        if not (isinstance(t, torch.Tensor) and t.is_floating_point()) or bool(((t == 0) | (t == 1)).all()):
            return out
        new = list(out)
        new[1] = _vfx.edge_treatment(t, "hard", threshold=float(edge_threshold))
        return tuple(new)
    new = list(out)
    changed = False
    for i in (0, 1):
        t = new[i] if i < len(new) else None
        if isinstance(t, torch.Tensor) and t.is_floating_point() and not bool(((t == 0) | (t == 1)).all()):
            new[i] = _four_step.finish(t, "hard_binary", edge_threshold)
            changed = True
    return tuple(new) if changed else out


def _rebuild_alpha_derived(out, alpha_old, image, rebuild):
    """L9.547 XCA #4: after S2 / S3 changed the alpha, the outputs made from it are re-made from the cleaned alpha
    with the builders _execute_impl uses: preview (2, when premultiplied) and foreground (18) where the alpha
    changed, bbox / bbox_json (4 / 5), despilled (8, despill on), lightwrap_rgba (9, light wrap on), edge / inside /
    outside (10-12, split_masks on) and object_alphas (17). ``rebuild`` holds the run's settings; None = unchanged."""
    alpha = out[1] if len(out) > 1 else None
    if rebuild is None or not isinstance(alpha, torch.Tensor) or alpha.ndim != 3 \
            or not isinstance(alpha_old, torch.Tensor) or tuple(alpha_old.shape) != tuple(alpha.shape):
        return out
    out = list(out)
    a = alpha.detach().float().cpu()
    shape = tuple(a.shape)
    plate = image[..., :3].detach().float().cpu() if isinstance(image, torch.Tensor) and image.ndim == 4 \
        and tuple(image.shape[:3]) == shape else None

    def _fits(i, last=None):
        t = out[i] if i < len(out) else None
        return isinstance(t, torch.Tensor) and not _engines.is_placeholder(t) and t.ndim == 4 and \
            tuple(t.shape[:3]) == shape and (last is None or int(t.shape[-1]) == last)   # L9.646: unwired = skip

    lo, hi = value_range(plate) if plate is not None else (0.0, 1.0)     # L9.655: the plate's own range (SDR: 0..1)
    if (lo, hi) != (0.0, 1.0):
        plate = plate.clamp(lo, hi)                          # +-inf -> the finite extremes, as _execute_impl does
    respilled = False
    if plate is not None and _fits(8, 3) and str(rebuild.get("despill") or "off") != "off" \
            and float(rebuild.get("despill_strength") or 0) > 0:
        respilled = True                  # the despill reads the alpha everywhere: 2 / 18 re-made on every pixel
        out[8] = _vfx.despill(plate, a, backing=str(rebuild["despill"]), strength=float(rebuild["despill_strength"]),
                              preserve_skin=bool(rebuild.get("preserve_skin", True))).cpu().to(out[8].dtype)
    if plate is not None and _fits(9, 4) and float(rebuild.get("lightwrap_strength") or 0) > 0:
        out[9] = _vfx.lightwrap_layer(plate, a, bg_color=None, radius=int(rebuild.get("lightwrap_radius", 8)),
                                      strength=float(rebuild["lightwrap_strength"])).cpu().to(out[9].dtype)
    src = out[8].detach().float().cpu() if _fits(8, 3) else plate
    if src is not None:
        # L9.553 (XCA2 review): frame by frame into one copy per output (was ~6 full-clip copies at once); 2 and 18
        # stay ONE tensor when they were one (premultiply on); premultiply off + despill re-run: the preview (2) is
        # the re-despilled image, as _execute_impl builds it
        premult = bool(rebuild.get("premultiply", True))
        old_a = alpha_old.detach().float().cpu()
        shared = len(out) > 18 and out[18] is out[2]
        done = {}
        for i in ((2, 18) if premult else (18,)):
            if not _fits(i, 3):
                continue
            if shared and i == 18 and 2 in done:
                out[18] = done[2]
                continue
            t = out[i].clone()
            for b in range(shape[0]):
                ch = slice(None) if respilled else (a[b] != old_a[b])
                rem = (src[b] * a[b][..., None]).clamp_(lo, hi).to(t.device, t.dtype)
                if respilled:
                    t[b] = rem
                else:
                    t[b][ch] = rem[ch]
            out[i] = done[i] = t
        if not premult and respilled and _fits(2, 3):
            out[2] = out[8].clamp(lo, hi).to(out[2].dtype)
    if len(out) > 5 and isinstance(out[5], str):
        x0, y0, x1, y1 = bbox_from_mask(a[0].numpy())
        out[4], out[5] = [int(x0), int(y0), int(x1), int(y1)], bbox_to_json((x0, y0, x1, y1))
    if bool(rebuild.get("split_masks", True)) and len(out) > 12 and all(
            isinstance(out[i], torch.Tensor) and tuple(out[i].shape) == shape for i in (10, 11, 12)) \
            and not all(_engines.is_placeholder(out[i]) for i in (10, 11, 12)):
        e, i_, o = _vfx.edge_inside_outside(a, edge_radius=int(rebuild.get("edge_band_radius", 4)))
        out[10], out[11], out[12] = e.cpu(), i_.cpu(), o.cpu()
    obj = out[17] if len(out) > 17 else None
    B = shape[0]
    if isinstance(obj, torch.Tensor) and not _engines.is_placeholder(obj) and obj.ndim == 3 and \
            tuple(obj.shape[1:]) == shape[1:] and int(obj.shape[0]) % B == 0:
        old = alpha_old.detach().float().cpu()
        planes = obj.detach().float().cpu()
        if int(obj.shape[0]) == B and torch.equal(planes, old.clamp(0, 1)):
            new = a.clamp(0, 1)                                   # one object: object_alphas IS the alpha
        else:                                                     # each plane scaled by the alpha's change
            O = int(obj.shape[0]) // B
            pv = planes.view(O, B, *shape[1:])
            nv = torch.empty_like(pv)
            for b in range(B):                                    # L9.553: frame by frame
                ob, ab = old[b], a[b]
                ratio = torch.where(ob > 1e-6, ab / ob.clamp_min(1e-6), torch.zeros_like(ab))
                nv[:, b] = torch.minimum(pv[:, b] * ratio[None], ab[None]).clamp(0, 1)   # never above the alpha
                hole = (ob <= 1e-6) & (ab > 0)                    # filled by anti-speck: the nearest object takes it
                grow = pv[:, b]
                for _ in range(64):                               # grow every plane 7 px a step until each hole
                    if not bool(hole.any()) or not bool((grow > 0).any()):   # pixel is reached (never object 0
                        break                                     # by default: an unreached pixel stays empty)
                    grow = _utils_mp(grow[None], 15, 7)[0]
                    best, near = grow.max(0)
                    got = hole & (best > 0)
                    for o in range(O):
                        sel = got & (near == o)
                        nv[o, b][sel] = ab[sel]
                    hole = hole & ~got
            new = nv.view_as(planes)
        out[17] = new.to(obj.dtype)
    return tuple(out)


def _object_labels(info_s) -> List[str]:
    """L9.560: the object labels in object_alphas plane order (info.objects[*].label; ordered by
    object_alphas_planes when a non-default object_order moved them). [] when the info names none."""
    try:
        info = json.loads(info_s) if isinstance(info_s, str) else {}
        objs = info.get("objects") if isinstance(info, dict) else None
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(objs, list):
        return []
    objs = [o for o in objs if isinstance(o, dict)]
    if objs and all(isinstance(o.get("object_alphas_planes"), (list, tuple)) for o in objs):
        objs = sorted(objs, key=lambda o: int(o["object_alphas_planes"][0]))
    else:                                       # scene order packs only the enabled objects (pack_object_alphas)
        objs = [o for o in objs if o.get("enabled", True)]
    return [str(o.get("label") or "") for o in objs]


def _parts_stage(out, image, parts, rebuild):
    """L9.560: the Sapiens2 part-layer pass on the final alpha / object_alphas (``parts`` = the four inputs +
    auto_download; the result goes to ``parts["result"]``). "cut alpha to selection" replaces the alpha (and the
    per-subject object_alphas) and re-makes the alpha-derived outputs, so binary_mask / comp_mask / clean_foreground
    are made from it afterwards. Off never enters (see _finish_stack)."""
    from .._download_policy import allow_downloads
    alpha = out[1] if len(out) > 1 else None
    if not isinstance(alpha, torch.Tensor) or alpha.ndim != 3:
        raise ValueError("part_layers: this run produced no alpha (B,H,W) to split into part layers.")
    obj = out[17] if len(out) > 17 else None
    labels = _object_labels(out[7] if len(out) > 7 else None)
    with allow_downloads(bool(parts.get("auto_download"))):
        new_a, new_obj, pa, names, info = _parts_sapiens2.process(
            image, alpha, obj, labels, parts.get("part_layers"), parts.get("part_select") or "",
            parts.get("part_apply") or "layers only", parts.get("cryptomatte_path") or "",
            keep_model_loaded=bool(parts.get("keep_model_loaded", True)))
    if new_a is not alpha:
        out = list(out)
        out[1] = new_a
        keep = new_a > 0
        for i in (0, 3):                            # mask (-> comp_mask) and trimap follow the cut too
            t = out[i] if len(out) > i else None
            if isinstance(t, torch.Tensor) and tuple(t.shape) == tuple(new_a.shape):
                out[i] = torch.where(keep.to(t.device), t, torch.zeros((), dtype=t.dtype, device=t.device))
        out = list(_rebuild_alpha_derived(tuple(out), alpha, image, rebuild))
        if new_obj is not obj and len(out) > 17:
            out[17] = new_obj                       # per subject, cut by its own layers (not the alpha's ratio)
        out = tuple(out)
    parts["result"] = (pa, names, info)
    return out


def _geometry_stage(out, image, parts):
    """L9.560 slice 2: Sapiens2 normals / pointmap on the final alpha / object_alphas (after a part_layers cut), run
    on its own (part_layers may be off). Reads nothing back into ``out``; the result (normals IMAGE, pointmap IMAGE,
    depth MASK, info) goes to ``parts["geometry"]``."""
    from .._download_policy import allow_downloads
    alpha = out[1] if len(out) > 1 else None
    if not isinstance(alpha, torch.Tensor) or alpha.ndim != 3:
        raise ValueError("geometry_layers: this run produced no alpha (B,H,W) to compute geometry inside.")
    obj = out[17] if len(out) > 17 else None
    labels = _object_labels(out[7] if len(out) > 7 else None)
    with allow_downloads(bool(parts.get("auto_download"))):
        parts["geometry"] = _parts_sapiens2.process_geometry(
            image, alpha, obj, labels, parts.get("geometry_layers"), parts.get("geometry_model") or "0.4b",
            parts.get("cryptomatte_path") or "", keep_model_loaded=bool(parts.get("keep_model_loaded", True)))


def _finish_stack(out, four, output_mode="soft", edge_threshold=0.5, edge_feather=0.0, cleanup=(0, 0, 0),
                  antibleed=("off", 0.0, 0.0), image=None, rebuild=None, parts=None, need=None):
    """L9.547 S2/S3: the one finishing function (MaskOpsMEC). Order:
    pass 4, then the S3 anti-bleed stack (chroma_guard -> edge_snap -> temporal_median, see _antibleed), then the
    S2 anti-speck stack on mask / alpha (and the foreground gate), then (XCA #4) the other alpha-derived outputs are
    re-made from the cleaned alpha (``rebuild`` = the run's settings, see _rebuild_alpha_derived), then binary_mask
    is made from the cleaned alpha; comp_mask is made later from the cleaned mask. Anti-bleed runs before anti-speck
    so the specks it creates or leaves are removed afterwards. ``image`` is the plate of the frames the run rendered
    (the picks range, XCA #5). L9.560: the Sapiens2 part-layer pass (``parts``) runs last, on the final alpha, before
    binary_mask. L9.567: finish_mode = hard_binary re-thresholds mask / alpha to exactly 0 / 1 after S3 / S2 and again
    after the part-layer cut (_hard_rebinarise). Defaults: every stage is a no-op (bit-identical)."""
    out = _finish_pass(out, four, edge_threshold, edge_feather)              # pass 4 (no-op at defaults)
    before = out
    out = _antibleed.apply_to_outputs(out, image, *antibleed, threshold=edge_threshold)  # S3 (off = ``out`` itself)
    out = _cleanup.apply_to_outputs(out, *cleanup, threshold=edge_threshold)  # S2 (all 0 = ``out`` itself)
    out = _hard_rebinarise(out, four, edge_threshold)                    # L9.567: S3 / S2 left soft values
    if out is not before:
        out = _rebuild_alpha_derived(out, before[1] if len(before) > 1 else None, image, rebuild)
    if parts is not None and not _parts_sapiens2.is_off(parts.get("part_layers")):
        out = _parts_stage(out, image, parts, rebuild)                   # L9.560 (off never enters)
        cut = out
        out = _hard_rebinarise(out, four, edge_threshold)                # L9.567: the cut is a soft layer sum
        if out is not cut:
            # mask (-> comp_mask) and trimap follow the cut (_parts_stage kept them where the SOFT cut was > 0);
            # re-apply that rule to the re-thresholded alpha so mask = 1 never sits where alpha was cut to 0
            a = out[1]
            out = list(out)
            for i in (0, 3):
                t = out[i] if len(out) > i else None
                if isinstance(t, torch.Tensor) and isinstance(a, torch.Tensor) and tuple(t.shape) == tuple(a.shape):
                    out[i] = torch.where((a > 0).to(t.device), t, torch.zeros((), dtype=t.dtype, device=t.device))
            out = tuple(out)
            out = _rebuild_alpha_derived(out, cut[1] if len(cut) > 1 else None, image, rebuild)
    if parts is not None and not _parts_sapiens2.geo_is_off(parts.get("geometry_layers")):
        _geometry_stage(out, image, parts)                               # L9.560 slice 2 (off never enters)
    return _finish_outputs(out, output_mode, edge_threshold, need=need)


def _with_wave2_info(out, w2):
    """L9.429: the licence lines of a non-commercial backend and the fusion notes, added to info (output 7) as
    "licence" / "wave2". Nothing to say = ``out`` unchanged (byte-identical info)."""
    if not w2 or not (w2.get("licence") or w2.get("notes")) or len(out) < 8 or not isinstance(out[7], str):
        return out
    try:
        info = json.loads(out[7])
    except Exception:  # noqa: BLE001 - not JSON: leave it
        return out
    if not isinstance(info, dict):
        return out
    if w2.get("licence"):
        info["licence"] = list(w2["licence"])
    if w2.get("notes"):
        info["wave2"] = list(w2["notes"])
    out = list(out)
    out[7] = json.dumps(info, default=str)
    return tuple(out)


def _with_pre_grade_info(out, pg_info):
    """L9.535: info.pre_grade summary; ``pg_info`` None (pre_grade_mode off) = ``out`` unchanged."""
    if not pg_info or len(out) < 8 or not isinstance(out[7], str):
        return out
    try:
        info = json.loads(out[7])
    except Exception:  # noqa: BLE001 - not JSON: leave it
        return out
    if not isinstance(info, dict):
        return out
    info["pre_grade"] = pg_info
    out = list(out)
    out[7] = json.dumps(info, default=str)
    return tuple(out)


def _with_info_key(out, key, value):
    """L9.536: info[key] = value; ``value`` None = ``out`` unchanged (bit-identical)."""
    if value is None or len(out) < 8 or not isinstance(out[7], str):
        return out
    try:
        info = json.loads(out[7])
    except Exception:  # noqa: BLE001
        return out
    if not isinstance(info, dict):
        return out
    info[key] = value
    out = list(out)
    out[7] = json.dumps(info, default=str)
    return tuple(out)


def _remember_colour_parts(unique_id, out) -> None:
    """L9.602: keep info.onyx.colour_band_matte (the parts) of this run for GET /c2c/maskops/colour_parts."""
    try:
        if unique_id is None or len(out) < 8 or not isinstance(out[7], str):
            return
        rep = ((json.loads(out[7]) or {}).get("onyx") or {}).get("colour_band_matte")
        if isinstance(rep, dict):
            from . import _colour_band
            _colour_band.remember(unique_id, rep)
    except Exception as exc:  # noqa: BLE001 - the chips record never fails a run
        logger.debug("[MaskOps] colour parts not recorded: %s", exc)


def _hud_pass_plan(pipeline, matter, four) -> int:
    """L9.587 S7: planned live passes of one run (pass_total of c2c.mask_matting.live): segmentation, matting (ONYX,
    or a matter other than "none") and the Protect re-segmentation (exclude_text set, exclude_mask not wired)."""
    n = 1
    if str(pipeline or "").strip().lower() == "onyx" or str(matter or "none").strip().lower() != "none":
        n += 1
    if str((four or {}).get("exclude_text") or "").strip() and (four or {}).get("exclude_mask") is None:
        n += 1
    return n


def _with_track_health(out, unique_id, anchors_used, image=None, start=0, clip_frames=None, protect_pair=None):
    """L9.530 d: per-frame area / IoU-to-previous of the final alpha, kept for GET /c2c/maskops/track_health. Added
    to info (output 7) only when anchors were used, so a run without anchors is byte-identical.
    L9.587 S7: the route record also gets bbox_ratio_per_frame, bleed_pct_per_frame and bleed_preview
    (``protect_pair`` = (pre-subtraction target alpha, protect mask) of the Protect pass, None when it did not run);
    like the rest of the record they reach info.track_health only on an anchors run (no anchors: info unchanged)."""
    extra: Dict[str, Any] = {}
    try:
        health = _anchors.track_health(out[1] if len(out) > 1 else None)
        if anchors_used:
            health["anchors"] = [int(a["frame"]) for a in anchors_used]
        health["start"] = int(start)                  # clip frame of the record's index 0 (a preview window)
        if clip_frames is not None:
            health["clip_frames"] = int(clip_frames)
        if image is not None:                         # L9.552: per-frame quality (diagnostic only)
            try:
                from . import _quality
                # edge alignment + global colour coherence: the run's own score_quality frames (info.quality), not
                # computed twice; the local colour separation across the outline is _quality's (nothing else has it)
                qf = []
                if len(out) > 7 and isinstance(out[7], str):
                    try:
                        qf = ((json.loads(out[7]) or {}).get("quality") or {}).get("frames") or []
                    except Exception:  # noqa: BLE001
                        qf = []
                if qf:
                    health["edge_align"] = [round(float(f.get("edge_align", 0.0)), 4) for f in qf]
                    health["coherence"] = [round(float(f.get("coherence", 0.0)), 4) for f in qf]
                health["colour_sep"] = _quality.colour_separation(out[1] if len(out) > 1 else None, image)
            except Exception as exc:  # noqa: BLE001 - diagnostics never fail a run
                logger.warning("[MaskOps] quality measures not computed: %s", exc)
        try:                                          # L9.587 S7: drift + bleed (route only)
            pre, prot = (protect_pair[0], protect_pair[1]) if isinstance(protect_pair, tuple) \
                and len(protect_pair) >= 2 else (None, None)
            extra = _anchors.hud_stats(out[1] if len(out) > 1 else None, pre, prot)
            worst = extra.pop("_bleed_worst", None)
            extra["bleed_preview"] = (_anchors.save_bleed_preview(unique_id, worst)
                                      if unique_id is not None else None)
        except Exception as exc:  # noqa: BLE001 - diagnostics never fail a run
            logger.warning("[MaskOps] drift / bleed stats not computed: %s", exc)
            extra = {}
        health.update(extra)
        _anchors.remember(unique_id, health)
    except Exception as exc:  # noqa: BLE001 - diagnostics never fail a run
        logger.warning("[MaskOps] track health not computed: %s", exc)
        return out
    if not anchors_used or len(out) < 8 or not isinstance(out[7], str):
        return out
    try:
        info = json.loads(out[7])
    except Exception:  # noqa: BLE001
        return out
    if not isinstance(info, dict):
        return out
    info["track_health"] = health
    out = list(out)
    out[7] = json.dumps(info, default=str)
    return tuple(out)


def _seeded_frames(out):
    """L9.547 XC#7: the run-local frames whose viewer edits seeded the ONYX tracker (info.onyx.seed_edits)."""
    try:
        info = json.loads(out[7]) if isinstance(out[7], str) else {}
        rows = (info.get("onyx") or {}).get("seed_edits") or []
        return {int(r[1]) for r in rows}
    except Exception:  # noqa: BLE001 - no info: nothing was seeded
        return set()


def _apply_pick_edits(out, pr, image):
    """L9.428 wave 1: the selection's negative boxes and brush / lasso strokes on the run's mask and alpha (after
    segmentation + matting), and the preview / foreground re-made from the edited alpha. No edits = ``out`` as is.
    L9.547 XC#7: strokes on a frame whose edits already seeded the tracker are not composited a second time."""
    if not getattr(pr, "has_edits", False):
        return out
    out = list(out)
    alpha_old = out[1]
    seeded = _seeded_frames(out)
    for i in (0, 1):
        if isinstance(out[i], torch.Tensor) and out[i].ndim == 3:
            out[i] = _picks.apply_edits(out[i].float(), pr, skip_stroke_frames=seeded)
    a_new = out[1]
    if isinstance(a_new, torch.Tensor) and isinstance(alpha_old, torch.Tensor) and a_new.shape == alpha_old.shape:
        for i in (2, 18):                              # preview, foreground: image x alpha, re-made only where edited
            t = out[i] if i < len(out) else None
            if not isinstance(t, torch.Tensor) or t.ndim != 4 or tuple(t.shape[:3]) != tuple(a_new.shape):
                continue
            img = image[..., :3].to(t.device, t.dtype) if isinstance(image, torch.Tensor)                 and tuple(image.shape[:3]) == tuple(a_new.shape) else None
            if img is None:
                continue
            changed = (a_new != alpha_old.to(a_new.dtype)).to(t.device)[..., None]
            remade = img * a_new.to(t.device, t.dtype)[..., None]
            if t.shape[-1] == 4:
                remade = torch.cat([remade, a_new.to(t.device, t.dtype)[..., None]], -1)
            if remade.shape == t.shape:
                out[i] = torch.where(changed, remade, t)
    return tuple(out)


def _join_segments(outs):
    """L9.429 wave 3: the outputs of consecutive keyframe-segment runs as one run. Per-frame outputs (the ones with
    one entry per frame of their run, object_alphas object-major) are joined in frame order; bbox / bbox_json /
    suggested come from the first segment (bbox is the first frame's), score is the frame-weighted mean, severity
    the worst."""
    if len(outs) == 1:
        return outs[0]
    first = list(outs[0])
    ns = [int(o[1].shape[0]) if isinstance(o[1], torch.Tensor) else 0 for o in outs]
    out = list(first)
    for i, t0 in enumerate(first):
        if not isinstance(t0, torch.Tensor) or t0.ndim < 3:
            continue
        parts = [o[i] if i < len(o) else None for o in outs]
        if not all(isinstance(t, torch.Tensor) and t.ndim == t0.ndim for t in parts):
            continue
        if all(int(t.shape[0]) == n for t, n in zip(parts, ns)):
            if all(tuple(t.shape[1:]) == tuple(t0.shape[1:]) for t in parts):
                out[i] = torch.cat([t.to(t0.device, t0.dtype) for t in parts], 0)
            continue
        # object-major (O*B, H, W) with the same O in every segment: join per object
        objs = [int(t.shape[0]) // n if n and int(t.shape[0]) % n == 0 else -1 for t, n in zip(parts, ns)]
        if len(set(objs)) == 1 and objs[0] > 0:
            O = objs[0]
            out[i] = torch.cat([t.reshape(O, n, *t.shape[1:]) for t, n in zip(parts, ns)], 1).reshape(
                O * sum(ns), *t0.shape[1:])
        else:                                          # objects differ between segments: the combined alpha
            out[i] = torch.cat([o[1] for o in outs], 0).to(t0.dtype)
    total = max(1, sum(ns))
    try:
        out[6] = float(sum(float(o[6]) * n for o, n in zip(outs, ns)) / total)
        out[15] = float(max(float(o[15]) for o in outs))
    except Exception:  # noqa: BLE001 - not numbers: keep the first segment's
        pass
    return tuple(out)


def _pad_front(out, lead_plate: torch.Tensor, premultiply: bool = True):
    """Prepend the frames before the pick to every per-frame output of a run that started on the pick frame.
    Outputs that are not per frame (bbox, score, a one-image preview) are left as they are."""
    lead = int(lead_plate.shape[0])
    out = list(out)
    alpha = out[1]
    if lead <= 0 or not isinstance(alpha, torch.Tensor):
        return tuple(out)
    n = int(alpha.shape[0])
    for i, how in _LEAD_FILL.items():
        t = out[i] if i < len(out) else None
        if not isinstance(t, torch.Tensor) or t.ndim < 3 or int(t.shape[0]) != n:
            continue
        shape = (lead,) + tuple(t.shape[1:])
        use_plate = how == "plate" or (how == "preview" and not premultiply)
        if use_plate and tuple(lead_plate.shape[1:]) == shape[1:]:
            fill = lead_plate.to(device=t.device, dtype=t.dtype)
        elif how == "outside" and bool(t.max() > 0):
            fill = torch.ones(shape, device=t.device, dtype=t.dtype)
        else:
            fill = torch.zeros(shape, device=t.device, dtype=t.dtype)
        out[i] = torch.cat([fill, t], 0)
    return tuple(out)


def _la_sam_text_grounding(
    seg_image: torch.Tensor,
    text_prompt: str,
    avail_c: set,
    *,
    device: str,
    precision: str,
    attention: str,
    offload: str,
    auto_download: bool,
    seed: int,
) -> tuple:
    """LocateAnything-3B → SAM bbox refine (training-free, text-only).

    Tries every detection box and keeps the highest-scoring SAM mask.
    Returns ``(mask | None, score, trail_dict)``.
    """
    prompt = (text_prompt or "").strip()
    if not prompt or "locate_anything" not in avail_c:
        return None, 0.0, {}
    sam_key = None
    for k in ("sam3.1", "sam3", "sec"):
        if k in avail_c:
            sam_key = k
            break
    if sam_key is None:
        return None, 0.0, {}

    la_cls = get_segmenter_cls("locate_anything")
    sam_cls = get_segmenter_cls(sam_key)
    if not la_cls or la_cls.STATUS != "ready" or not sam_cls or sam_cls.STATUS != "ready":
        return None, 0.0, {}

    try:
        la_inst = la_cls(device=device, precision=precision)
        la_out = la_inst.segment(seg_image, mode="text", text_prompt=prompt, seed=int(seed))
        bboxes = la_out.get("bboxes") or []
        if not bboxes:
            la_mask = la_out.get("mask")
            la_score = float(la_out.get("score", 0.0))
            if la_mask is not None and la_score > 0.0:
                return la_mask.float().clamp(0, 1), la_score, {
                    "backend": "locate_anything",
                    "score": la_score,
                    "bboxes_found": 0,
                }
            return None, 0.0, {}

        sam_inst = sam_cls(
            model_name=_resolve_model_choice("(auto)", sam_cls.MODELS_KEY,
                                             auto_download=bool(auto_download)),
            device=device, precision=precision,
            attention=attention, offload=offload,
        )
        best_mask = None
        best_score = 0.0
        H, W = int(seg_image.shape[1]), int(seg_image.shape[2])
        for box in bboxes:
            x1 = max(0, min(W - 1, int(round(box["x1"]))))
            y1 = max(0, min(H - 1, int(round(box["y1"]))))
            x2 = max(0, min(W, int(round(box["x2"]))))
            y2 = max(0, min(H, int(round(box["y2"]))))
            if x2 <= x1 + 2 or y2 <= y1 + 2:
                continue
            r_out = sam_inst.segment(
                seg_image, mode="bbox",
                bbox=(x1, y1, x2, y2), seed=int(seed),
            )
            r_mask = r_out["mask"].float().clamp(0, 1)
            r_score = float(r_out.get("score", 0.0))
            if r_score > best_score:
                best_mask, best_score = r_mask, r_score

        if best_mask is not None:
            return best_mask, best_score, {
                "backend": f"locate_anything→{sam_key}",
                "score": best_score,
                "bboxes_found": len(bboxes),
            }
        la_mask = la_out.get("mask")
        if la_mask is not None:
            return la_mask.float().clamp(0, 1), float(la_out.get("score", 0.0)), {
                "backend": "locate_anything",
                "score": float(la_out.get("score", 0.0)),
                "bboxes_found": len(bboxes),
            }
    except Exception as exc:
        logger.warning("[MaskMatting] LA→SAM text grounding failed: %s", exc)
    return None, 0.0, {}


# ══════════════════════════════════════════════════════════════════════
# L7.81 / A28 (ORDERS 29, docs/audit/A28/PARAM_CNP_A.md "MaskOpsMEC"): advanced controls carry a "c2c_section" name,
# folded behind the node's "More" bar in BOTH renderers (js/_c2c_sections.js, asked by js/mask_visibility.js, the
# node's one visibility owner). They no longer carry core's "advanced" flag: Nodes 2.0 would fold them a second time
# behind its own "Show advanced inputs" (README section 3). A switch-gated group (luma key, advanced trimap,
# diagnostics, robust propagation, auto quality) sits in its section AND still needs its switch on.
_SECTIONS = {
    **dict.fromkeys(("individual_objects", "tracking_direction", "frame_annotation", "object_id", "max_frames_to_track",
                     "memory_size", "start_frame", "end_frame", "temporal_stabilise", "robust_propagation",
                     "robust_confidence_threshold", "robust_reanchor_method", "robust_blend_alpha",
                     "bidirectional_merge", "object_order"), "Video"),
    **dict.fromkeys(("tta_flip", "multiscale", "auto_disambiguate", "quality_mode"), "Accuracy"),
    **dict.fromkeys(("lightwrap_strength", "lightwrap_radius", "edge_band_radius", "premultiply", "split_masks"),
                    "Output"),
    **dict.fromkeys(("trimap_dilate", "trimap_erode", "trimap_inner_scale", "trimap_outer_scale", "trimap_smooth",
                     "trimap_threshold"), "Trimap"),
    **dict.fromkeys(("luma_mode", "luma_low", "luma_high", "luma_gamma", "luma_falloff", "luma_invert", "luma_mix"),
                    "Luma key"),
    **dict.fromkeys(("diag_ring_width", "diag_blur_threshold", "diag_brightness_threshold"), "Diagnostics"),
    **dict.fromkeys(("precision", "attention", "offload", "matte_tile", "matte_overlap", "matte_tile_batch",
                     "band_scale", "seed"), "Performance"),
    "auto_download": "Model setup",
    # 2026-12-14 4-step (Neon spec): the Studio Window binds these by name; exclude_mask is a socket (never folded)
    **dict.fromkeys(("exclude_text", "exclude_mode", "exclude_indices", "exclude_threshold", "exclude_expand",
                     "exclude_fill_holes"), "Protect / Subtract"),
    **dict.fromkeys(("finish_mode", "extend_left", "extend_right", "extend_up", "extend_down", "comp_mask_expand",
                     "comp_mask_feather"), "Finish & Comp"),
    # L9.535 (Neon 18:14 spec): analysis-only pre-key grade
    **dict.fromkeys(("pre_grade_mode", "pre_lift", "pre_gamma", "pre_gain", "pre_saturation"), "Pre-Key Grade"),
    # L9.536 (Neon 18:20 phase 1)
    "propagate_mode": "Video",
    **dict.fromkeys(("interface_band_px", "interface_feather_px"), "Protect / Subtract"),
    # L9.560: Sapiens2 body-part ID layers (experimental, opt-in)
    **dict.fromkeys(_parts_sapiens2.ALL_NAMES, "Part layers (Sapiens2)"),   # + slice 2 geometry_layers / _model
    **dict.fromkeys(("sapiens_pipeline", "sapiens_op"), "Part layers (Sapiens2)"),   # L9.662 (3230767 left them out)
}


def _with_sections(spec):
    for group in ("required", "optional"):
        for name, s in (spec.get(group) or {}).items():
            section = _SECTIONS.get(name)
            if section and isinstance(s, tuple) and len(s) > 1 and isinstance(s[1], dict):
                s[1]["c2c_section"] = section
                s[1].pop("advanced", None)
    return spec


def _plate_like(plate, img_bhwc):
    """A clean plate like the image, resized if the size differs: [1,H,W,3] when one frame serves every frame,
    [B,H,W,3] when it is per frame. L9.577 D1: the one frame is no longer expanded to B copies (the BGMv2 backend
    reads plate frame min(i, n - 1)); values unchanged. Round 5 (owner 2026-12-23): a plate of any other length is
    passed through as it is and the backend stops with its error (main's L9.625 ValueError)."""
    bg = plate if plate.ndim == 4 else plate.unsqueeze(0)
    bg = bg[..., :3].to(device=img_bhwc.device, dtype=img_bhwc.dtype)
    B, H, W = img_bhwc.shape[:3]
    if int(bg.shape[0]) not in (1, B):
        return bg                                       # the backend raises (frames neither 1 nor B)
    if tuple(bg.shape[1:3]) != (H, W):
        bg = torch.nn.functional.interpolate(bg.permute(0, 3, 1, 2), size=(H, W), mode="bilinear",
                                             align_corners=False).permute(0, 2, 3, 1)
    return bg.contiguous()



def _ready_segmenters() -> set:
    """Segmenter keys whose backend can run here (STATUS == "ready"). Auto routing must pick from these only
    (L9.156): a registered-but-missing backend (SeC, VideoMaMa, Cutie / XMem without their packages) used to win the
    clip route and fall through to the approximate GrabCut path."""
    try:
        from .segmenters import list_keys
        return set(list_keys(installed_only=True))
    except Exception:  # noqa: BLE001
        return {k for k, c in all_segmenters().items() if getattr(c, "STATUS", "ready") == "ready"}


def _text_capable_segmenters() -> List[str]:
    """L9.592: segmenter keys that take a text prompt on their own (``"text"`` in SUPPORTS_MODES): SAM 3.1, SAM 3,
    Grounding-DINO, LocateAnything, MultiMatte. SeC is NOT one - it tracks from a point, box or mask on one frame and
    raises on text alone (video_backend.SeCSegmenter.segment).

    Review: only the ones that can run here (_ready_segmenters: MultiMatte without nobg is registered but cannot run);
    when none is ready, every text-capable key, so the message still names what to install."""
    keys = [k for k, c in all_segmenters().items() if "text" in (getattr(c, "SUPPORTS_MODES", None) or ())]
    ready = _ready_segmenters()
    return [k for k in keys if k in ready] or keys


def _neg_bbox_exclusion(box, alpha: torch.Tensor, coarse) -> Optional[torch.Tensor]:
    """Exclusion matte N for a negative box (audit M-01): inside the box, everything the segmenter left OUT of its
    mask (N = 1 - coarse, soft); outside the box nothing. Without a usable coarse mask the whole box is excluded.
    Returns [B,H,W] on alpha's device, or None for an empty box."""
    x0, y0, x1, y1 = (int(v) for v in box)
    h, w = int(alpha.shape[-2]), int(alpha.shape[-1])
    x0, x1 = max(0, min(x0, x1)), min(w, max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(h, max(y0, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    rect = torch.zeros_like(alpha)
    rect[..., y0:y1, x0:x1] = 1.0
    if isinstance(coarse, torch.Tensor) and coarse.ndim >= 2 and tuple(coarse.shape[-2:]) == (h, w):
        c = coarse.float().to(alpha.device).clamp(0, 1)
        c = c.reshape(-1, h, w)
        if c.shape[0] == 1 and alpha.ndim == 3 and alpha.shape[0] != 1:
            c = c.expand(alpha.shape[0], h, w)
        if alpha.ndim == 3 and c.shape[0] == alpha.shape[0]:
            return rect * (1.0 - c)
    return rect


def _has_drawn_prompt(values) -> bool:
    for v in values:
        if v is None:
            continue
        if isinstance(v, str):
            if v.strip() not in ("", "[]", "{}"):
                return True
        elif v is not False:
            return True
    return False


# ── L9.547 owner triage (gpu96, 2026-12-16): settings that silently did nothing are now said in info.wave2 ─────────
#: inputs the ONYX pipeline does not read (they drive the cascade / SAM backends); a non-default value is named
_ONYX_IGNORED = ("segmenter", "subject_preset", "trimap_dilate", "trimap_erode", "edge_radius", "enable_advanced_trimap",
                 "trimap_inner_scale", "trimap_outer_scale", "trimap_smooth", "trimap_threshold", "memory_size",
                 "object_id", "individual_objects", "matte_overlap", "matte_tile_batch", "auto_quality",
                 "auto_disambiguate", "quality_mode", "robust_propagation", "robust_confidence_threshold",
                 "robust_reanchor_method", "robust_blend_alpha", "tta_flip", "multiscale")
#: ONYX settings that shape alpha / binary_mask but never output 0 (mask = the tracker's coarse mask)
_ONYX_MATTE_ONLY = ("matter", "matter_model", "band_scale", "matte_tile", "temporal_stabilise", "hard_edge_band",
                    "colour_band_matte", "post_refine", "refine_radius", "refine_iterations", "refine_mode", "edge_mode", "edge_feather")
_INPUT_DEFAULTS: Dict[type, Dict[str, Any]] = {}


def _input_defaults(cls) -> Dict[str, Any]:
    d = _INPUT_DEFAULTS.get(cls)
    if d is None:
        d = {}
        try:
            spec = cls.INPUT_TYPES()
        except Exception:  # noqa: BLE001 - notes are best effort, never stop a run
            spec = {}
        for name, s in {**spec.get("required", {}), **spec.get("optional", {})}.items():
            o = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
            if "default" in o:
                d[name] = o["default"]
            elif isinstance(s[0], (list, tuple)) and s[0]:
                d[name] = s[0][0]
        _INPUT_DEFAULTS[cls] = d
    return d


def _changed(defaults: Dict[str, Any], L: Dict[str, Any], names) -> List[str]:
    out = []
    for n in names:
        if n in L and n in defaults and L[n] is not None and L[n] != defaults[n]:
            out.append(n)
    return out


def _owner_notes(node, L: Dict[str, Any]) -> List[str]:
    """L9.547 owner triage #6, #7, #8, #10, #11, #12, #14: one info line per setting that has no effect on this run
    (outputs never change; nothing to say = no line, so default runs keep a byte-identical info)."""
    notes: List[str] = []
    try:
        image = L.get("image")
        B = int(image.shape[0]) if isinstance(image, torch.Tensor) and image.ndim == 4 else 1
        defaults = _input_defaults(type(node))
        onyx = (str(L.get("backend") or _engines.NATIVE) == _engines.NATIVE
                and str(L.get("pipeline", "")).strip().lower() == "onyx")
        picks = str(L.get("picks") or "").strip()
        afa = str(L.get("anchor_frame_auto") or "")
        if B > 1 and afa and not afa.startswith("off") and _has_drawn_prompt((
                L.get("positive_coords"), L.get("negative_coords"), L.get("pos_bbox"), L.get("normal_bbox"),
                L.get("points_json"), L.get("bbox_json"), picks)):
            src = "the viewer selection (picks)" if picks else "the drawn points / boxes"
            notes.append(f"anchor_frame_auto ({afa}) not used: {src} keep their own frame. Add a keyframe in the "
                         "viewer to re-seed on another frame.")
        if onyx:
            if bool(L.get("enable_luma_key")):
                notes.append("luma key not applied: the ONYX pipeline does not run the luma key (it runs on "
                             "pipeline = cascade (legacy)).")
            ign = _changed(defaults, L, _ONYX_IGNORED)
            if ign:
                notes.append(f"not used by the ONYX pipeline (they drive pipeline = cascade (legacy)): "
                             f"{', '.join(ign)}.")
            mat = _changed(defaults, L, _ONYX_MATTE_ONLY)
            mat += [n for n in ("external_trimap", "core_mask", "holdout_mask") if L.get(n) is not None]
            if mat:
                notes.append(f"output 0 (mask) is the tracker's coarse mask; {', '.join(mat)} shape alpha (output 1) "
                             "and binary_mask, not mask. Wire alpha or binary_mask to see the matte.")
        _cp_set = [n for n, v in (("colour_parts", str(L.get("colour_parts") or "").strip()),
                                  ("colour_band_strength", float(1.0 if L.get("colour_band_strength") is None
                                                                 else L.get("colour_band_strength")) != 1.0)) if v]
        if _cp_set and not (onyx and bool(L.get("colour_band_matte"))):          # L9.602
            notes.append(f"{', '.join(_cp_set)} not used: they shape the colour band matte, which runs with "
                         "colour_band_matte on and pipeline = onyx.")
        _acp_mode = str(L.get("auto_clean_plate") or "off")                      # L9.577: only when not off
        if _acp_mode != "off":
            _native = str(L.get("backend") or _engines.NATIVE) == _engines.NATIVE
            _bgm = _strip_badge(_normalize_legacy_choice("matter", L.get("matter"))) == "bgmattingv2"
            if L.get("background_plate") is not None and _native and not onyx and _bgm:
                notes.append("auto_clean_plate not used: background_plate is wired, and a user plate always wins. "
                             "Unwire it to use the auto plate, or set auto_clean_plate = off.")
            elif (_native and not onyx and not _bgm
                  and _strip_badge(_normalize_legacy_choice("matter", L.get("matter"))) == "auto"):
                # L9.577 round 2: matter = auto never resolves to bgmattingv2 (it picks matanyone for a clip,
                # vitmatte for a still, none after a soft-alpha segmenter), so the auto plate is never used with it
                notes.append("auto_clean_plate does nothing with matter = auto: auto picks matanyone (a clip), "
                             "vitmatte (one image) or none (after a soft-alpha segmenter), never bgmattingv2, and "
                             "only bgmattingv2 uses a clean plate. Set matter = bgmattingv2 to use the auto plate, "
                             "or set auto_clean_plate = off.")
            elif not _native or onyx or not _bgm:
                notes.append("auto_clean_plate does nothing here: v1 works with pipeline = cascade (legacy) and "
                             "matter = bgmattingv2 only (ONYX plate is the planned next step). Switch both, or set "
                             "auto_clean_plate = off.")
        sf = int(L.get("start_frame") or 0)
        if B > 1 and sf >= B:
            notes.append(f"start_frame {sf} is past the last frame ({B - 1}): it is clamped to frame {B - 1}, so a "
                         "forward track leaves the frames before it empty. Set start_frame inside 0.."
                         f"{B - 1}.")
        if picks:
            sel = _picks.parse(picks)
            if sel is not None and sel.version == 2:
                for o in sel.objects:
                    if o.polarity != "pos":
                        continue
                    for f, m in sorted(o.keyframes.items()):
                        if f == sel.frame:
                            continue
                        keep = [p for p in m.points if p[2] == 1]
                        if (len(keep) == 1 and not any(l == 1 for _b, l in m.boxes)
                                and not any(st.mode == "find" for st in m.strokes)):
                            notes.append(f"keyframe {f} of {o.label or 'object ' + str(o.id)} has one keep point "
                                         "and no box: the tracker re-seeds the object there from that point alone "
                                         "and may keep only that part. Add a box or 2-3 more keep points on the "
                                         "subject at that keyframe.")
                if B > 1 and onyx:
                    n_neg = sum(1 for o in sel.objects if o.polarity == "pos"
                                for _x, _y, l in o.points if l == 0)
                    if n_neg and _picks.neg_point_cuts(sel, 1, 1) is None:   # else tracked as cuts (triage #6)
                        notes.append(f"{n_neg} take-away point(s) on the pick frame {sel.frame} steer the seed on "
                                     "that frame only; the tracker does not keep them out later. For a region that "
                                     "enters later (e.g. a face) use a cut (Alt-click), which is tracked and cut on "
                                     "every frame, or add a keyframe with take-away points where it enters.")
    except Exception as exc:  # noqa: BLE001 - notes never stop a run
        logger.debug("[MaskOps] owner notes skipped: %s", exc)
    return notes


def _redundancy_warnings(L: Dict[str, Any]) -> Optional[List[str]]:
    """L9.567: one info.warnings line per pair of controls that do the same job and are both on (text only - the
    outputs never change). None when nothing overlaps, so the info stays byte-identical."""
    out: List[str] = []
    try:
        image = L.get("image")
        B = int(image.shape[0]) if isinstance(image, torch.Tensor) and image.ndim == 4 else 1
        onyx = (str(L.get("backend") or _engines.NATIVE) == _engines.NATIVE
                and str(L.get("pipeline", "")).strip().lower() == "onyx")
        temporal = []
        if B > 1:
            if onyx and bool(L.get("temporal_stabilise")):          # read by the ONYX pipeline only
                temporal.append("temporal_stabilise (ONYX 3-tap median in the band)")
            if str(L.get("temporal_smooth") or "off") != "off":
                temporal.append(f"temporal_smooth ({L.get('temporal_smooth')})")
            if str(L.get("temporal_median") or "off") != "off":
                temporal.append(f"temporal_median ({L.get('temporal_median')})")
        if len(temporal) > 1:
            out.append(f"{len(temporal)} temporal filters are on: {', '.join(temporal)}. Each smooths the alpha over "
                       "time again on top of the other (more lag / softer edges, slower); one is usually enough.")
        if (str(L.get("despill") or "off") != "off" and float(L.get("despill_strength") or 0) > 0
                and str(L.get("fg_decontam") or "off") != "off"):
            out.append(f"despill ({L.get('despill')}) and fg_decontam ({L.get('fg_decontam')}) both clean the edge "
                       "colour: despill makes the despilled / preview / foreground outputs, fg_decontam makes "
                       "clean_foreground from the plate. Use the output of one of them, not both in a chain.")
    except Exception as exc:  # noqa: BLE001 - warnings never stop a run
        logger.debug("[MaskOps] redundancy warnings skipped: %s", exc)
    return out or None


def resolve_anchor_frame(mode, image, frame_annotation, tracking_direction, drawn_prompts=(), roi=None):
    """2026-11-30 (owner): anchor a video track on the middle or the sharpest frame and track both ways from it.
    -> (frame_annotation, tracking_direction). Unchanged when mode is off, the input is a single image, or the
    prompts were drawn (points / boxes belong to the frame they were drawn on)."""
    mode = str(mode or "")
    if mode.startswith("off") or not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] < 2:
        return frame_annotation, tracking_direction
    if _has_drawn_prompt(drawn_prompts):
        logger.info("[MaskOps] anchor_frame_auto ignored: drawn points / boxes keep frame %s", frame_annotation)
        return frame_annotation, tracking_direction
    n = int(image.shape[0])
    if mode.startswith("middle"):
        anchor = n // 2
    else:
        from ..sharpest_frame_proxy import sharpness
        import cv2
        rois = None
        if isinstance(roi, torch.Tensor) and roi.ndim in (2, 3):
            r = roi if roi.ndim == 3 else roi.unsqueeze(0)
            if tuple(r.shape[1:]) == tuple(image.shape[1:3]) and r.shape[0] in (1, n):
                rois = r.detach().float().cpu().numpy()
        scores = []
        for t in range(n):
            _ic_check()
            gray = cv2.cvtColor(image[t, ..., :3].detach().float().cpu().numpy(), cv2.COLOR_RGB2GRAY)
            scores.append(sharpness(gray, None if rois is None else rois[0 if rois.shape[0] == 1 else t]))
        anchor = int(max(range(n), key=lambda i: scores[i]))
    logger.info("[MaskOps] anchor_frame_auto=%s -> frame %d of %d, tracking both ways", mode, anchor, n)
    return anchor, "bidirectional"


#: Inputs appended after the A28 layout pin (2026-11-30, L9.375 / L9.376); kept LAST so saved widget orders hold.
#: L9.602 (owner 2026-12-17): per-part colour-cluster control + band strength of the colour band matte (appended last)
COLOUR_PARTS_NAMES = ("colour_parts", "colour_band_strength")

APPENDED_AFTER_A28 = ("anchor_frame_auto", "video_cross_check", "motion_blur_band", "output_mode",   # + L9.428
                      "sam_box_crop", "sam_box_crop_pad", "band_fusion", "band_fusion_width",       # + L9.429
                     "bidirectional_merge",                                                        # + L9.462
                      "object_order",                                                               # + L9.463 P4
                      "refine_mode", "trimap_band_px",                                              # + L9.530 a
                      "anchors") + _FOUR_STEP_NAMES + ("temporal_smooth", "smooth_strength",
                      "fg_decontam", "fg_despill_strength") + _pre_grade.NAMES \
                      + _propagate.NAMES + _cleanup.NAMES + _antibleed.NAMES \
                      + ("hard_edge_band", "colour_band_matte") \
                      + _parts_sapiens2.ALL_NAMES \
                      + ("sapiens_pipeline", "sapiens_op") \
                      + COLOUR_PARTS_NAMES \
                      + _clean_plate.NAMES + (_sam_choice.INPUT,)   # + L7.66; + L9.577; + L9.602; 2026-12-17 Sapiens2 pipeline; + L9.560 (slice 1 + 2); + L9.550; + L9.547 carry; L9.530 d, c, 4-step, L9.530 b, L9.535, L9.536, L9.547 S2, S3


class MaskOpsMEC:
    """Unified segmenter + matter + refine + diagnose node.

    Pick a ``segmenter`` (e.g. SAM 2.1) and an optional ``matter`` (e.g.
    ViTMatte / RVM). The node auto-detects the prompt mode from the
    inputs you actually wire — points, bbox, text, or video — and routes
    them through the chosen backend. Optional pre-stage luminance key,
    advanced edge-aware trimap, automatic quality-handling (CLAHE /
    unsharp / denoise / chroma stretch for hard images + guided-filter
    alpha polish), and automatic failure diagnostics are bolted into
    the same node, so the entire mask-creation pipeline lives behind
    one socket. For manual 11-stage refinement, chain MaskRefineMEC
    downstream.
    """

    CATEGORY = "MaskEditControl/Pipeline"
    DESCRIPTION = (
        "Production-grade segmentation + matting + AUTO-QUALITY + "
        "diagnostics in one node. Multi-backend (SAM 2.1 / SAM 3 / "
        "SAM 3.1 / BiRefNet / RMBG-2.0 / InSPyReNet + ViTMatte / RVM "
        "/ MatAnyone). Optional Nuke-style luma-key pre-stage, edge-"
        "aware trimap, and AUTO-QUALITY pipeline that detects motion "
        "blur, low light, low contrast, speckle noise and similar bg/"
        "fg, then applies just-enough pre-processing before the "
        "segmenter and a light guided-filter polish on the alpha — no "
        "knobs to tune. When you supply pos+neg points (e.g. pos on "
        "face, neg on neck) it picks the SAM candidate that excludes "
        "the neg points, so you get the face only, not the whole "
        "person. For manual 11-stage refinement (hole-fill, joint "
        "bilateral, DenseCRF, etc.) chain MaskRefineMEC downstream. "
        "The `backend` input also runs SAM + ViTMatte, SeC + MatAnyone2 "
        "or background removal (RMBG-2.0 / BiRefNet) - the former "
        "separate nodes - through the same outputs."
    )
    FUNCTION = "execute"
    RETURN_TYPES = (
        "MASK", "MASK", "IMAGE", "MASK", "BBOX", "STRING", "FLOAT", "STRING",
        "IMAGE", "IMAGE", "MASK", "MASK", "MASK",
        # NEW outputs (refine + diagnose + luma-key debug)
        "MASK", "MASK", "FLOAT", "STRING",
        "MASK",
        # L7.65 P05: appended, the first 18 never move
        "IMAGE",
        # L9.428 wave 1 (2026-12-03): appended, the first 19 never move
        "MASK",
        # 2026-12-14 4-step (Neon spec): appended, the first 20 never move
        "MASK",
        # L9.530 c (2026-12-14): appended, the first 21 never move
        "IMAGE",
        # L9.536 (2026-12-14): appended, the first 22 never move
        "MASK",
        # L9.560 (2026-12-16): appended, the first 23 never move
        "MASK", "STRING",
        # L9.560 slice 2 (2026-12-16): appended, the first 25 never move
        "IMAGE", "IMAGE", "MASK",
        # 2026-12-17: appended last, the first 28 never move (tracked ornament/holdout cuts for latent protection)
        "MASK",
        # L9.577 (O1, owner 2026-12-21): appended last, the first 29 never move
        "IMAGE",
    )
    RETURN_NAMES = (
        "mask", "alpha", "preview", "trimap", "bbox", "bbox_json", "score", "info",
        "despilled", "lightwrap_rgba", "edge_mask", "inside_mask", "outside_mask",
        "luma_key_mask", "problem_regions", "severity", "suggested_method",
        "object_alphas",
        "foreground",
        "binary_mask",
        "comp_mask",
        "clean_foreground",
        "interface_band",
        "part_alphas", "part_names",
        "normals", "pointmap", "depth",
        "cut_mask",
        "clean_plate",
    )
    OUTPUT_TOOLTIPS = (
        "Coarse mask from the segmenter (B,H,W).",
        "Refined alpha after matter + refinement (production output).",
        "image * alpha premultiplied preview.",
        "Trimap (0/0.5/1) used by the matter.",
        "Tight bbox around the alpha as [x0,y0,x1,y1].",
        "Same bbox as JSON {'x','y','w','h'}.",
        "Overall production-quality score in [0,1] (boundary + coherence + size + smoothness).",
        "JSON: backends, modes, per-frame quality breakdown, refine stages run, settings used.",
        "Image with backing-colour spill suppressed (when `despill_strength`>0).",
        "RGBA light-wrap layer to ADD over the new background.",
        "Soft edge band where matting actually matters.",
        "Solid-fg interior mask (safe to colour-grade).",
        "Solid-bg exterior mask (safe to defocus / replace).",
        "Luminance keyer output (empty if `enable_luma_key` is off).",
        "Diagnostic problem-region heatmap from the failure explainer.",
        "Severity score [0,1] from the failure explainer.",
        "Suggested next masking method (string) from the failure explainer.",
        "Per-object alpha mattes stacked object-major as (O*B,H,W).",
        "The image times the final alpha (premultiplied), despilled when despill is on.",
        "The matte as a clean 0/1 mask (alpha >= edge_threshold) - for latent regeneration / inpaint regions, while "
        "alpha keeps the soft edge for the pixel comp. Same as alpha when output_mode = hard.",
        "Compositing mask: mask grown by comp_mask_expand and feathered by comp_mask_feather. The same tensor as "
        "mask when both are 0.",
        "Premultiplied foreground with the edge colour decontaminated (fg_decontam: blur-fusion FG estimation, "
        "optional despill). The same tensor as foreground when fg_decontam = off. Experimental.",
        "Hairline / interface-edge band: dilate(target) n dilate(protect) by interface_band_px (pass 2 Protect "
        "active), feathered by interface_feather_px. Empty (zeros) when interface_band_px = 0 or no Protect pass.",
        "Experimental (part_layers): soft body-part ID layers stacked layer-major as (P*B,H,W) - layer 0 frames "
        "0..B-1, then layer 1 ...; a subject's layers sum to its alpha. One empty frame when part_layers = off.",
        "JSON list of the part_alphas layer names ('<subject>/<Part>', in plane order); '[]' when part_layers = off.",
        "Experimental (geometry_layers): Sapiens2 surface normals per subject, rgb = alpha * (n * 0.5 + 0.5) over "
        "black (camera space). One black frame when geometry_layers has no normals.",
        "Experimental (geometry_layers): Sapiens2 metric pointmap, XYZ in metres (NOT 0..1; each subject crop's "
        "camera, crop-centred X/Y; Z is not comparable across subjects), times alpha, 0 outside. One black frame when "
        "geometry_layers has no pointmap.",
        "Experimental (geometry_layers): pointmap Z normalised over the whole clip PER SUBJECT (body relief, not "
        "which person is nearer), near = 1 inside, 0 outside (metric ranges in info.geometry.z_range_m). One empty "
        "frame without a pointmap.",
        "Tracked union of all subtracted cut objects / Protect holdouts (B,H,W 32-bit float). Wire straight into "
        "LatentMaskOpsC2C.protect_mask or MiniMaxH3_SetAVNoiseMask.protect_mask so subtracted ornaments never bleed in latent space.",
        "Experimental (auto_clean_plate): the clean plate built from the clip (1 frame, source colours, 0..1). One "
        "black frame at the image size when auto_clean_plate is off, refused or skipped (info.clean_plate says why).",
    )

    @classmethod
    def VALIDATE_INPUTS(cls, segmenter, matter, model, matter_model, sam_model_name=_sam_choice.NONE):
        """Old saves keep working (L2.14). Naming these four inputs makes ComfyUI skip its own list check for them;
        each value is normalised as execute() does, and only a backend that does not exist at all is refused."""
        seg = _normalize_legacy_choice("segmenter", segmenter)
        mat = _normalize_legacy_choice("matter", matter)
        if seg not in ("auto", "auto_best") and seg not in all_segmenters():
            return f"Unknown segmenter '{segmenter}'. Pick one of: {', '.join(_segmenter_choices())}"
        if mat not in ("none", "auto") and mat not in all_matters():
            return f"Unknown matter '{matter}'. Pick one of: {', '.join(_matter_choices())}"
        return _sam_choice.validate(sam_model_name)     # L7.66: both spellings of an installed / downloadable model

    @classmethod
    def INPUT_TYPES(cls):
        return _with_sections({
            "required": {
                "image": ("IMAGE", {"tooltip": "Source image or video frames (B,H,W,C).",
                                    "c2c_slots": _slot_rules.table()}),   # L7.154: read by the page
                "segmenter": (_segmenter_choices(), {
                    "default": _segmenter_choices()[0],
                    "tooltip": "Coarse-mask backend. Entries tagged [missing-deps] need an optional pip install to activate; "
                               "[NC] = a non-commercial licence (the info output names it in full). "
                               "sam3 / sam3.1 run on ComfyUI's own SAM 3 (ComfyUI 0.39+; C2C_SAM_CORE=0 turns that off). "
                               "NON-COMMERCIAL weights: rmbg (briaai RMBG-1.4 / 2.0, Bria licences); locate_anything "
                               "(NVIDIA License, academic / non-profit research only - auto / auto_best also use it for "
                               "text prompts when it is installed; info.text_grounding says when); rmbg3 / vrmbg3 "
                               "(Bria RMBG-3.0 CC BY-NC 4.0 / VRMBG-3.0 Bria licence - opt-in, never picked by auto; "
                               "auto_download fetches them, VRMBG-3.0 is gated and needs your Hugging Face token). "
                               "Permissive (MIT / Apache-2.0): birefnet_hr, lucida, feynobg (pip nobg), finegrain_box "
                               "(box prompt, pip refiners). multimatte (pip nobg): name the object in text_prompt "
                               "and/or give a box -> soft alpha; a SAM 3 fine-tune (Meta's SAM License).",
                }),
                "matter": (_matter_choices(), {
                    "default": "vitmatte" if "vitmatte" in [k for k in list_matter_keys()] else "none",
                    "tooltip": "Optional alpha refinement. 'none' returns the segmenter mask as alpha. [NC] = a "
                               "non-commercial licence (the info output names it in full). vitmatte is "
                               "Apache-2.0; matanyone (MatAnyone 1) and matanyone2 (MatAnyone 2, needs the matanyone2 "
                               "package) are S-Lab License 1.0 (NON-COMMERCIAL). rmbg3 / vrmbg3 (Bria) are "
                               "NON-COMMERCIAL and opt-in; auto_download fetches them (VRMBG-3.0 is gated: your Hugging "
                               "Face token), else info names the files, folders and page. multimatte mattes inside the "
                               "coarse mask's box (pip nobg); birefnet_hr / lucida are MIT, feynobg Apache-2.0.",
                }),
                "model": (_all_weight_files(), {
                    "default": "(auto)",
                    "tooltip": "Specific weight file to use. Tag prefix selects the backend folder; '(auto)' lets each backend pick.",
                }),
                "matter_model": (_all_weight_files(), {
                    "default": "(auto)",
                    "tooltip": "Weight file for the matter backend.",
                }),
                "precision": (["fp16", "bf16", "fp32"], {"default": "fp16",
                    "tooltip": "Number format for the model backends that honour it (ViTMatte, RVM, BGMattingV2, salient, LocateAnything). fp16 = fastest, least memory; bf16 = safer on newer cards; fp32 = slowest, exact."}),
                "attention": (["auto", "sdpa", "flash", "sage", "xformers", "eager"], {"default": "auto",
                    "tooltip": "Currently no effect: stored for the backends, but none of them reads it yet."}),
                "offload":   (["none", "cpu", "sequential"], {"default": "none",
                    "tooltip": "VRAM offloading: 'cpu' or 'sequential' releases segmenter/tracker weights before running the matte stage to prevent OOM on long video clips."}),
                "subject_preset": (
                    list(["custom", "hair", "fur", "cloth", "skin_face", "hard_edge", "soft_glow"]),
                    {"default": "custom", "tooltip": "Override trimap_dilate/erode/edge with subject-tuned values."},
                ),
                "trimap_dilate": ("INT", {"default": 8, "min": 0, "max": 128, "step": 1,
                    "tooltip": "Trimap: pixels the mask edge is grown outward to mark 'unknown' (the band the matter solves). Larger = catches more hair, slower."}),
                "trimap_erode":  ("INT", {"default": 8, "min": 0, "max": 128, "step": 1,
                    "tooltip": "Trimap: pixels the mask edge is shrunk inward; what is left is sure foreground."}),
                "edge_radius":   ("INT", {"default": 4, "min": 0, "max": 64, "step": 1,
                    "tooltip": "Edge band width in pixels the matter refines around the coarse mask (the advanced trimap uses it as its base radius)."}),
                # Final say on the matte's edge. A matter hands back whatever
                # softness its model produced — right for hair, wrong for a
                # rotoscoped hard surface — and there was no way to ask for
                # either.
                "edge_mode": (["soft", "feather", "hard", "hard+feather"], {
                    "default": "soft",
                    "tooltip": "Final alpha edge. 'soft' = as the matter produced it. "
                               "'feather' = blur the existing edge. 'hard' = binary cut "
                               "at edge_threshold, no partial alpha (what a holdout or "
                               "garbage matte wants). 'hard+feather' = cut hard then "
                               "feather — the edge width becomes yours rather than the "
                               "model's, which is how you match edges across shots keyed "
                               "by different backends."}),
                "edge_threshold": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Cut point for the hard modes. Lower keeps more of the "
                               "soft fringe as solid; higher eats into it."}),
                "edge_feather": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5,
                    "tooltip": "Feather radius in pixels, read as ~2 sigma of a true "
                               "Gaussian. 0 with a feather mode selected does nothing."}),
                "individual_objects": ("BOOLEAN", {"default": False, "tooltip": "If supported by the backend, return one mask per detected object."}),
                "tracking_direction": (["forward", "backward", "bidirectional", "auto"], {"default": "forward",
                    "tooltip": "Video: which way the tracker runs from the prompted frame. bidirectional covers frames before and after it. auto (ONYX) = bidirectional when the first prompt is after frame 0, else forward."}),
                "frame_annotation": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Frame index (in clip) where prompts are anchored."}),
                "object_id":   ("INT", {"default": 0, "min": 0, "max": 1024,
                    "tooltip": "Video: the tracker's id for the prompted object (change it only to keep ids stable across runs)."}),
                "max_frames_to_track": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "0 = no cap."}),
                "memory_size": ("INT", {"default": 8, "min": 1, "max": 256,
                    "tooltip": "Video: how many past frames the tracker / video matter remembers. More = steadier through occlusion, more memory."}),
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 100000,
                    "tooltip": "Video: first frame to process (0 = from the start)."}),
                "end_frame":   ("INT", {"default": -1, "min": -1, "max": 100000, "tooltip": "-1 = last frame."}),
                "auto_download": ("BOOLEAN", {"default": False, "tooltip": "Allow Download: fetch a missing weight from Hugging Face / torch.hub into its models/ subfolder. Off: installed copies are used wherever they are (this pack, other packs, the HF cache); without one the model-free method runs and the info output says so."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "Seed for the backends that sample (text grounding); same seed + inputs = same result."}),
                # ── VFX / production post-processing ────────────────────
                "tta_flip": ("BOOLEAN", {"default": False, "tooltip": "Test-time augmentation: run segmenter on the H-flipped image and average. Slower but cleaner."}),
                "multiscale": ("BOOLEAN", {"default": False, "tooltip": "Run the segmenter at 0.75x / 1.0x / 1.25x and fuse. Helps small / thin subjects."}),
                "post_refine": (["none", "guided", "crf", "crf+guided"], {"default": "none", "tooltip": "Final alpha refinement. 'guided' = guided filter (fast, torch-only). 'crf' = DenseCRF (requires pydensecrf, sharpest edges)."}),
                "refine_radius": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Spatial radius for guided / CRF refinement."}),
                "refine_iterations": ("INT", {"default": 5, "min": 1, "max": 30, "tooltip": "CRF inference iterations."}),
                "despill": (["off", "green", "blue", "red", "magenta", "cyan", "yellow", "white", "black", "auto"], {"default": "off", "tooltip": "Colour decontamination on the named backing. 'auto' estimates the colour from image corners."}),
                "despill_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "How aggressively to subtract the spill (0 = off)."}),
                "preserve_skin": ("BOOLEAN", {"default": True, "tooltip": "Keep warm pixels (R>G>B) untouched during despill."}),
                "lightwrap_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Light-wrap intensity. 0 = off; ~0.3-0.6 = natural blend over the new BG."}),
                "lightwrap_radius": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Light-wrap halo radius in pixels."}),
                "edge_band_radius": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": "Width of the soft edge band when splitting edge/inside/outside masks."}),
                "premultiply": ("BOOLEAN", {"default": True, "tooltip": "Premultiply preview by alpha. Disable for straight-alpha outputs."}),

                # ── Luma-key pre-stage (Nuke-style LumaKeyer) ───────────
                "enable_luma_key": ("BOOLEAN", {"default": False, "tooltip": "Run a luminance keyer on the source image BEFORE segmentation and use it as a hint / external_mask."}),
                "luma_mode": (["auto", "highlights", "midtones", "shadows", "custom"], {"default": "auto",
                    "tooltip": "Luma key: which brightness range keys in. highlights 0.7-1, midtones 0.3-0.7, shadows 0-0.3, custom = luma_low..luma_high, auto picks from the image."}),
                "luma_low":   ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Luma key, custom mode: bottom of the brightness ramp (BT.709 luma)."}),
                "luma_high":  ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Luma key, custom mode: top of the brightness ramp."}),
                "luma_gamma": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01,
                    "tooltip": "Luma key: gamma on the key. Above 1 thins it, below 1 fattens it."}),
                "luma_falloff": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1,
                    "tooltip": "Luma key: ramp shape. 0 = hard cut, 1 = smoothstep, above 1 = more gradual."}),
                "luma_invert": ("BOOLEAN", {"default": False,
                    "tooltip": "Luma key: swap keyed and unkeyed areas."}),
                "luma_mix": (["intersect", "union", "replace", "hint_only"], {"default": "hint_only",
                    "tooltip": "How to combine the luma-key mask with the segmenter result. 'hint_only' = use as external_mask hint; 'intersect/union/replace' = combine with the final alpha."}),

                # ── Advanced edge-aware trimap (Trimap Generator) ───────
                "enable_advanced_trimap": ("BOOLEAN", {"default": False, "tooltip": "Use the edge-aware trimap generator (asymmetric inner/outer scaling, image-edge snapping, smoothing) instead of the simple dilate/erode trimap."}),
                "trimap_inner_scale": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 3.0, "step": 0.1,
                    "tooltip": "Advanced trimap: inward width of the unknown band, as a multiple of edge_radius."}),
                "trimap_outer_scale": ("FLOAT", {"default": 1.5, "min": 0.5, "max": 5.0, "step": 0.1,
                    "tooltip": "Advanced trimap: outward width of the unknown band, as a multiple of edge_radius (wider outside catches loose hair)."}),
                "trimap_smooth": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.5,
                    "tooltip": "Advanced trimap: blur (sigma, pixels) on the band transitions; sure foreground / background stay hard. 0 = off."}),
                "trimap_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Advanced trimap: mask value above which a pixel counts as foreground before the band is built."}),

                # ── Auto-Quality (zero-knob hard-case handling) ─────────
                # Replaces the old 25-widget refine cluster.  Power users
                # who want manual refinement should chain MaskRefineMEC.
                "auto_quality": ("BOOLEAN", {"default": True, "tooltip":
                    "AUTOMATIC robustness for hard images. Detects motion "
                    "blur, low light, low contrast, speckle noise and "
                    "low bg/fg colour separation, then applies just-enough "
                    "pre-processing (CLAHE, unsharp, NL-means, chroma "
                    "stretch) BEFORE the segmenter, and a light guided-"
                    "filter+edge-snap polish on the alpha. No knobs."}),
                "auto_disambiguate": ("BOOLEAN", {"default": True, "tooltip":
                    "When BOTH positive and negative points are supplied, "
                    "score SAM's 3 candidate masks by (pos-coverage − "
                    "neg-coverage − size-penalty) instead of raw score. "
                    "This is what makes `pos=face, neg=neck` return just "
                    "the face, not the whole person."}),
                "quality_mode": (["fast", "balanced", "max_fidelity"],
                    {"default": "balanced", "tooltip":
                        "Strength of auto_quality pre/post processing. "
                        "fast = mild, balanced = default, max_fidelity = "
                        "NL-means denoise + larger guided filter."}),

                # ── Failure diagnostics ─────────────────────────────────
                "enable_diagnose": ("BOOLEAN", {"default": True, "tooltip": "Run automatic mask-failure diagnostics (severity score + suggested method)."}),
                "diag_ring_width": ("INT", {"default": 5, "min": 1, "max": 50,
                    "tooltip": "Diagnostics: width in pixels of the ring around the mask edge where contrast and colour confusion are measured."}),
                "diag_blur_threshold": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 1000.0, "step": 1.0,
                    "tooltip": "Diagnostics: sharpness score (Laplacian variance x 1000) below which a frame is reported as blurry."}),
                "diag_brightness_threshold": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Diagnostics: mean brightness below which a frame is reported as too dark."}),

                # ── Robust propagation (video mode) ─────────────────────
                # Confidence-aware re-anchor loop. Survives motion blur,
                # lighting drift, gamma/gain mismatch, occlusion. Only
                # active when B>1 AND segmenter ran in video mode.
                "robust_propagation": ("BOOLEAN", {"default": False, "tooltip":
                    "Confidence-aware re-anchor loop for video. After SAM2 "
                    "propagation, every frame's mask is scored vs the last "
                    "good mask (IoU \u00d7 size-ratio). When confidence "
                    "drops below the threshold, the chosen re-anchor "
                    "strategy fires (flow warp / DINOv2 region search / "
                    "convex blend). Robust against motion blur + lighting "
                    "drift. Single-image inputs skip this stage."}),
                "robust_confidence_threshold": ("FLOAT", {
                    "default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Below this confidence the re-anchor fires."}),
                "robust_reanchor_method": (["blend", "flow", "dino", "none"],
                    {"default": "blend", "tooltip":
                        "flow=Farneback optical-flow warp of last good mask. "
                        "dino=DINOv2 patch-feature region search + SAM2 "
                        "re-prompt. blend=convex mix of current+warped. "
                        "none=accept drifted output (debug)."}),
                "robust_blend_alpha": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Blend weight for current SAM2 mask when method=blend."}),
            },
            "optional": {
                # Slot order shown on the node's left edge: these two come
                # immediately after `image` and BEFORE the bbox slots so the
                # standard wiring from the Image Mask Editor (C2C) lines up cleanly.
                # forceInput=True makes them appear as connector slots, not
                # as multiline text widgets at the bottom of the node.
                "positive_coords": ("STRING", {"forceInput": True, "default": "",
                    "tooltip": "JSON list of positive points [[x,y],...], e.g. the Image Mask Editor (C2C) positive_coords output."}),
                "negative_coords": ("STRING", {"forceInput": True, "default": "",
                    "tooltip": "JSON list of negative points [[x,y],...], e.g. the Image Mask Editor (C2C) negative_coords output."}),
                "pos_bbox":   ("BBOX", {"tooltip": "Single positive bbox [x0,y0,x1,y1]."}),
                "neg_bbox":   ("BBOX", {"tooltip": "Optional negative bbox (excluded region)."}),
                "normal_bbox": ("BBOX", {"tooltip": "Generic bbox if you don't care about polarity."}),
                "text_prompt": ("STRING", {"forceInput": True, "default": "",
                    "tooltip": "Open-vocabulary text prompt (SAM3 / GroundingDINO / VideoMaMa). Wire from any STRING source."}),
                "external_mask": ("MASK", {"tooltip": "Optional mask used as a hint or overridden when input_mode='auto' falls through."}),
                "external_trimap": ("MASK", {"tooltip": "Optional pre-computed trimap that bypasses internal trimap generation."}),
                "holdout_mask": ("MASK", {"tooltip": "Garbage / holdout matte. Pixels where this is >0 are FORCED to alpha=0 (used to chop out boom mics, rigs, etc)."}),
                "core_mask": ("MASK", {"tooltip": "Core / inside matte. Pixels where this is >0 are FORCED to alpha=1 (used to lock down opaque interiors)."}),
                "pipeline": (["onyx", "cascade (legacy)"], {
                    "default": "onyx",
                    "tooltip": "onyx = SAM3.1 video session + tiled ViTMatte. "
                               "cascade (legacy) = previous multi-backend auto_best path.",
                }),
                "scene_prompts": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Optional ONYX scene JSON (version 1). When empty, legacy prompt sockets map to object 1.",
                }),
                "band_scale": ("FLOAT", {
                    "default": 1.0, "min": 0.1, "max": 5.0, "step": 0.05,
                    "tooltip": "Width of the edge band the matting model solves (ONYX path), scaled to the resolution. "
                               "Use 3-4 for hair, fur and soft focus: in our test (hair with a known matte) the edge error "
                               "fell 12-16 % at the same speed. Keep 1 for hard edges.",
                }),
                "matte_tile": ("INT", {
                    "default": 1024, "min": 256, "max": 4096, "step": 64,
                    "tooltip": "ViTMatte tile size in pixels for both the ONYX and cascade pipelines.",
                }),
                "temporal_stabilise": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "3-tap temporal median on alpha inside the unknown trimap band (ONYX path).",
                }),
                "matte_overlap": ("INT", {
                    "default": 64, "min": 16, "max": 256, "step": 1,
                    "advanced": True,
                    "tooltip": "Overlap between ViTMatte tiles in pixels. Larger overlaps reduce seams but run more tiles.",
                }),
                "matte_tile_batch": ("INT", {
                    "default": 4, "min": 1, "max": 16, "step": 1,
                    "advanced": True,
                    "tooltip": "How many tiles to run per GPU forward pass. Lower this if you hit out-of-memory errors. On the CPU tiles always run one at a time (faster there, and a third of the memory).",
                }),
                # L7.65 P05: the backend choice and the inputs of the three former matte nodes, APPENDED so saved
                # MaskOps workflows keep their widget order (nodes/mask_matting/_engines.py)
                **_engines.appended_inputs(),
                # L9.39: the clean plate BackgroundMattingV2 is built for (it synthesised one from a blurred,
                # masked copy of the shot otherwise). A socket, appended last: saved links keep their slots.
                "background_plate": ("IMAGE", {"tooltip":
                    "cascade pipeline + matter = bgmattingv2 only (ONYX does not read it yet): the same shot WITHOUT "
                    "the subject (a clean plate). One frame serves every frame; a plate batch as long as the clip is "
                    "used frame by frame (and trimmed with the viewer's preview window); a batch of any other length "
                    "stops with an error. A different size is resized to the image; with a pre-key grade on, the "
                    "plate is graded like the clip. Not connected: a rough plate is synthesised from the coarse mask "
                    "and its eroded core is kept as subject while the model only refines the narrow edge band (adds "
                    "little over the coarse mask - connect a real static clean plate for full BackgroundMattingV2 "
                    "quality), or built from the clip: auto_clean_plate."}),
                # L7.114: the viewer's selection, APPENDED last (old saves keep their widget order). Empty = the
                # node runs as it always did. The viewer hides this row; with C2C_VIEWER=0 it is a plain text box.
                "picks": ("STRING", {
                    "default": "", "multiline": False,
                    "tooltip": "The selection made in the viewer on this node (JSON: frame, subject, excluded "
                               "objects, added / cut parts). When set it replaces the prompt inputs of the chosen "
                               "backend. Empty = the prompt inputs as wired.",
                    "c2c_viewer": _picks.viewer_enabled(),
                }),
                # 2026-11-30 (owner): anchor the video track on a middle / the sharpest frame and track BOTH ways
                # from it. APPENDED last (old saves keep their widget order); "off" = frame_annotation as before.
                "anchor_frame_auto": (["off (use frame_annotation)", "middle frame", "sharpest frame"], {
                    "default": "off (use frame_annotation)",
                    "tooltip": "Video: pick the frame the prompt is read on - the middle of the clip, or the "
                               "sharpest (least motion-blurred) one - and track backward AND forward from it. Used "
                               "for text / mask prompts; drawn points and boxes belong to the frame they were drawn "
                               "on, so they keep frame_annotation.",
                }),
                # L9.376 (2026-11-30): appended after anchor_frame_auto; "off" = as before
                "video_cross_check": (["off", "SeC + SAM 3 (flag disagreements)"], {
                    "default": "off",
                    "tooltip": "Video: track with BOTH SeC and SAM 3 from the same anchor and compare them frame by "
                               "frame. Where they agree the mask is kept; where they disagree the frame is listed in "
                               "the report with the worst one suggested as the next anchor - no frame is wrong "
                               "silently. Cascade (auto_best): disagreeing frames take the steadier engine's mask. "
                               "ONYX: SeC runs beside SAM 3.1 and the result is reported only (the matte stays in "
                               "sync). Doubles the tracking time.",
                }),
                # L9.381 (2026-11-30): appended after video_cross_check; "off" = as before
                "motion_blur_band": (["off", "on (experimental)"], {
                    "default": "off",
                    "tooltip": "ONYX video: where an edge moves fast its motion blur is wider than the normal edge "
                               "band, so the matter is told those pixels are solid. On: the band widens by half the "
                               "local motion (optical flow, capped at 3x) only where the edge moves. Experimental - "
                               "not yet compared on real footage.",
                }),
                # L9.428 wave 1 (2026-12-03): appended after motion_blur_band; "soft" = exactly as before
                "output_mode": (["soft", "hard", "both"], {
                    "default": "soft",
                    "tooltip": "What alpha and binary_mask carry. soft: alpha as before (soft edge), binary_mask = "
                               "alpha thresholded at edge_threshold. hard: alpha IS that 0/1 mask too (preview and "
                               "foreground keep the soft matte; use edge_mode = hard for a hard edge everywhere). "
                               "both: soft alpha for the pixel comp + binary_mask for latent regeneration.",
                }),
                # L9.429 wave 2 (2026-12-04): appended after output_mode; "off" = exactly as before
                "sam_box_crop": (list(_wave2.CROP_CHOICES), {
                    "default": "off",
                    "tooltip": "Cascade, drawn box / points: run the segmenter on a padded crop around the positive "
                               "box(es) and points instead of the whole frame, then paste the mask back at the exact "
                               "same pixels. A small or distant subject gets the model's full resolution. Not used "
                               "for video tracking (the subject moves out of a fixed crop) or the ONYX pipeline.",
                }),
                "sam_box_crop_pad": ("FLOAT", {
                    "default": 0.15, "min": 0.0, "max": 2.0, "step": 0.01,
                    "tooltip": "sam_box_crop: margin added on each side, as a share of the box's own width / height "
                               "(at least 8 px). 0.15 = 15 % - room for hair and a little background context.",
                }),
                "band_fusion": (list(_wave2.BAND_CHOICES), {
                    "default": "off",
                    "tooltip": "Cascade with a matter: the matter refines only a band around the segmenter's edge. "
                               "Inside the mask (shrunk by band_fusion_width) alpha is 1 and outside it (grown by "
                               "band_fusion_width) 0, both taken from the segmenter - so a salient matter (BiRefNet, "
                               "RMBG) cannot add another object or punch a hole in the subject.",
                }),
                "band_fusion_width": ("INT", {
                    "default": 16, "min": 1, "max": 256, "step": 1,
                    "tooltip": "band_fusion: half-width of the edge band in pixels (inward and outward from the "
                               "segmenter's edge). Wider = more room for hair and motion blur; narrower = the "
                               "segmenter's outline is trusted more.",
                }),
                # L9.462 slice 1 (2026-12-06): appended last; "nearest keyframe" = exactly as before
                "bidirectional_merge": (list(_ONYX_MERGE_CHOICES), {
                    "default": _ONYX_MERGE_CHOICES[0],
                    "tooltip": "ONYX, tracking both ways: how a frame both passes reached is resolved. nearest "
                               "keyframe = the pass seeded closer (a hard switch half-way between keyframes). "
                               "crossfade = the two masks morph into each other by distance to each keyframe, so "
                               "there is no pop at the switch; two passes that found different shapes still keep "
                               "the nearer one.",
                }),
                # L9.463 P4 (2026-12-07): appended last; "as before" = exactly the old object_alphas
                "object_order": (list(_ONYX_OBJECT_ORDERS), {
                    "default": _ONYX_OBJECT_ORDERS[0],
                    "tooltip": "ONYX: the order of the objects in object_alphas (object 0, 1, ... - the numbers "
                               "Mask Placement's z_keys_json uses). as before = the enabled objects in scene order, "
                               "so disabling or reordering one renumbers the rest; by object id = object id N is "
                               "always object N-1 (a disabled id stays as empty frames).",
                }),
                # L9.530 a (2026-12-14): appended last; "off" = exactly as before
                "refine_mode": (list(_temporal_refine.REFINE_MODES), {
                    "default": "off",
                    "tooltip": "Temporal-guided refine (experimental): the tracker's core mask (output mask) becomes a "
                               "trimap on every frame - solid inside, solid outside, unknown in a band of "
                               "trimap_band_px around its edge - and a matter re-mattes ALL frames inside that band "
                               "only. trimap_vitmatte = ViTMatte (Apache-2.0); trimap_birefnet_hr = BiRefNet "
                               "HR-matting (MIT), clamped to the band. Identity stays the tracker's; only the edge "
                               "changes. off = as before.",
                }),
                "trimap_band_px": ("INT", {
                    "default": 12, "min": 1, "max": 256, "step": 1,
                    "tooltip": "refine_mode: half-width of the unknown band in pixels (inward and outward from the "
                               "core mask's edge). Wider = more room for hair and motion blur.",
                }),
                # L9.530 d (2026-12-14): appended last; "" = exactly as before
                "anchors": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "Multi-keyframe re-anchor (video): JSON list of anchor frames, e.g. "
                               "[{\"frame\": 0, \"points\": [[x, y]]}, {\"frame\": 48, \"box\": [x0, y0, x1, y1]}, "
                               "{\"frame\": 90, \"mask_frame\": 90}] in plate pixels (\"normalized\": true for 0..1; "
                               "neg_points for points to leave out; mask_frame = box + centre of external_mask on that "
                               "frame). The tracker re-seeds at every anchor and propagates forward / backward between "
                               "them. Ignored while the viewer selection (picks) is set. Empty = as before.",
                }),
                # 2026-12-14 (Neon 4-step spec): pass 2 protect + pass 4 finish, APPENDED last; defaults = as before
                **_four_step.appended_inputs(),
                # L9.530 b (2026-12-14): appended last; "off" = exactly as before
                "temporal_smooth": (list(_temporal_smooth.SMOOTH_MODES), {
                    "default": "off",
                    "tooltip": "Flow-warped temporal alpha smoothing (experimental, video): the previous frame's "
                               "smoothed alpha is warped onto each frame with OpenCV DIS optical flow and EMA-blended "
                               "in, only inside the unknown trimap band and only where the warp matches the image "
                               "(occlusions keep their own alpha). Reduces edge shimmer. off = as before.",
                }),
                "smooth_strength": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "temporal_smooth: weight of the warped previous alpha (0 = none, 1 = carry it fully "
                               "where trusted). Higher = steadier edges, more lag on fast motion.",
                }),
                # L9.530 c (2026-12-14): appended last; "off" = clean_foreground is the foreground output as is
                "fg_decontam": (list(_fg_decontam.DECONTAM_MODES), {
                    "default": "off",
                    "tooltip": "Foreground colour decontamination for the clean_foreground output (experimental): "
                               "blur_fusion re-estimates the edge foreground colour (Forte & Pitie 2021) so the old "
                               "background does not tint hair / motion-blur edges; blur_fusion_despill also clamps "
                               "green / blue backing spill in the edge band. off = foreground as is.",
                }),
                "fg_despill_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "fg_decontam = blur_fusion_despill: how much of the backing-colour excess to remove.",
                }),
                # L9.535 (2026-12-14): appended last; "off" = exactly as before
                **_pre_grade.appended_inputs(),
                # L9.536 (2026-12-14): appended last; off / 0 = exactly as before
                **_propagate.appended_inputs(),
                # L9.547 S2 (2026-12-15): appended last; all 0 = exactly as before
                **_cleanup.appended_inputs(),
                # L9.547 S3 (2026-12-15): appended last; off / 0 = exactly as before
                **_antibleed.appended_inputs(),
                # L9.547 carry (2026-12-15): appended last; False = exactly as before
                "hard_edge_band": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "ONYX: shrink the unknown trimap band to about 2 px on hard, static edges (crisp "
                               "skin / binary look); moving edges keep the full band. Off = as before.",
                }),
                # L9.550 (2026-12-16): appended last; False = exactly as before
                "colour_band_matte": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "ONYX, experimental: on MOVING edges (plate motion over 1.5 px/frame) solve the "
                               "band alpha from the subject's and the background's local colours (alpha = "
                               "(C-B).(F-B)/|F-B|^2) - for motion-blurred edges. Measured on synthetic motion blur: "
                               "edge error down 10-35 % vs ViTMatte; a noisy plate with mild blur can be ~7 % worse; "
                               "still edges are left to the matter. On real footage where subject and nearby objects share a colour "
                               "(e.g. wooden beads on skin) it can speckle and dot the edge - compare before using. "
                               "Off = as before.",
                }),
                # L9.560 (2026-12-16): appended last; off = exactly as before
                **_parts_sapiens2.appended_inputs(),
                # L9.560 slice 2 (2026-12-16): appended last; off = exactly as before
                **_parts_sapiens2.geometry_inputs(),
                # 2026-12-17: Sapiens2 + SAM 3.1 combined pipeline mode (appended last; post_filter = as before)
                **_parts_sapiens2.pipeline_inputs(),
                # L9.602 (2026-12-17): appended last; "" / 1.0 = exactly as before. Read only with colour_band_matte
                # on (pipeline onyx); _visibility.py folds them otherwise.
                "colour_parts": ("STRING", {
                    "default": "",
                    "tooltip": "Colour band matte, per part: JSON {\"parts\": [{\"id\": 0, \"enabled\": true, "
                               "\"strength\": 1.0}, ...]} with the part ids a run reports (info.onyx."
                               "colour_band_matte.parts: skin / part N with their mean colour). A disabled part "
                               "(or strength 0) keeps the matter's alpha on its edges; unlisted parts stay at full "
                               "strength. Empty = every part at full strength (as before).",
                }),
                "colour_band_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Colour band matte: how much of the colour solve replaces the matter's alpha in the "
                               "band, everywhere (times each part's strength). 1 = as before, 0 = the matter's "
                               "alpha (same as colour_band_matte off).",
                }),
                # L9.577: auto clean plate (appended LAST; off = bit-identical outputs, no info key)
                **_clean_plate.appended_inputs(),
                # L7.66: the SAM model dropdown (appended LAST; "none" = as before)
                _sam_choice.INPUT: _sam_choice.spec(f"backend {_engines.SAM_VITMATTE}", "auto_download"),
            },
            # L9.646: PROMPT added (hidden: never saved in a workflow) to see which outputs are wired
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        })

    @classmethod
    def IS_CHANGED(cls, image, segmenter, matter, model, matter_model,
                   precision, attention, offload, subject_preset,
                   trimap_dilate, trimap_erode, edge_radius,
                   individual_objects, tracking_direction, frame_annotation,
                   object_id, max_frames_to_track, memory_size, start_frame,
                   end_frame, auto_download, seed,
                   pipeline, scene_prompts, band_scale, matte_tile,
                   temporal_stabilise, matte_overlap, matte_tile_batch,
                   **kwargs):
        _uid = kwargs.pop("unique_id", None)        # L9.530 d: hidden id, not a result input
        kwargs.pop("prompt", None)                  # L9.646: hidden (core passes {} here)
        return _maskops_wired_key(_uid) + "|" + hash_args_and_kwargs(
            image, segmenter, matter, model, matter_model,
            precision, attention, offload, subject_preset,
            trimap_dilate, trimap_erode, edge_radius,
            individual_objects, tracking_direction, frame_annotation,
            object_id, max_frames_to_track, memory_size, start_frame,
            end_frame, auto_download, seed,
            pipeline, scene_prompts, band_scale, matte_tile,
            temporal_stabilise, matte_overlap, matte_tile_batch,
            **kwargs,
        )

    # ------------------------------------------------------------------
    def _resolve_mode(self, mode: str, B: int, has_pts: bool, has_bbox: bool,
                      has_text: bool, supports: set) -> str:
        if mode != "auto":
            return mode
        # video first if multi-frame and supported
        if B > 1 and "video" in supports:
            return "video"
        if has_text and "text" in supports:
            return "text"
        if has_bbox and "bbox" in supports:
            return "bbox"
        if has_pts and "points" in supports:
            return "points"
        # final fallback
        if "auto" in supports:
            return "auto"
        for fb in ("points", "bbox", "text", "video"):
            if fb in supports:
                return fb
        return "auto"

    # ------------------------------------------------------------------
    def execute(self, image, segmenter, matter, model, matter_model,
                precision, attention, offload, subject_preset,
                trimap_dilate, trimap_erode, edge_radius,
                individual_objects, tracking_direction, frame_annotation,
                object_id, max_frames_to_track, memory_size, start_frame, end_frame,
                auto_download, seed,
                tta_flip=False, multiscale=False, post_refine="none",
                refine_radius=8, refine_iterations=5,
                despill="off", despill_strength=1.0, preserve_skin=True,
                lightwrap_strength=0.0, lightwrap_radius=8,
                edge_band_radius=4, premultiply=True,
                edge_mode="soft", edge_threshold=0.5, edge_feather=0.0,
                # NEW: luma key
                enable_luma_key=False, luma_mode="auto",
                luma_low=0.0, luma_high=1.0, luma_gamma=1.0,
                luma_falloff=1.0, luma_invert=False, luma_mix="hint_only",
                # NEW: advanced trimap
                enable_advanced_trimap=False,
                trimap_inner_scale=1.0, trimap_outer_scale=1.5,
                trimap_smooth=0.0, trimap_threshold=0.5,
                # NEW: auto-quality (replaces the old refine_* cluster)
                auto_quality=True, auto_disambiguate=True,
                quality_mode="balanced",
                # NEW: diagnose
                enable_diagnose=True, diag_ring_width=5,
                diag_blur_threshold=50.0, diag_brightness_threshold=0.15,
                # NEW: robust propagation (folded-in pipeline)
                robust_propagation=False,
                robust_confidence_threshold=0.65,
                robust_reanchor_method="blend",
                robust_blend_alpha=0.7,
                positive_coords="", negative_coords="",
                pos_points="", neg_points="", pos_bbox=None, neg_bbox=None,
                normal_bbox=None, text_prompt="", external_mask=None,
                external_trimap=None, holdout_mask=None, core_mask=None,
                pipeline="cascade (legacy)", scene_prompts="",
                band_scale=1.0, matte_tile=1024, temporal_stabilise=True,
                matte_overlap=64, matte_tile_batch=4,
                # L7.65 P05: the backend choice + the former matte nodes' inputs (_engines.appended_inputs)
                backend=_engines.NATIVE, sam_model=None,
                points_json="[]", bbox_json="",
                sam_iterations=2, sam_refine_method="auto", sam_edge_radius=12,
                sam_detail_preservation=0.85, sam_edge_contrast=1.0,
                sam_multimask_output=True, sam_mask_index=0, sam_score_threshold=0.0,
                sam_trimap_dilate=0, sam_trimap_erode=0, sam_batch_mode=False,
                sec_model=None, sec_text_prompt="", sec_matting_backend="auto",
                sec_edge_radius=15, sec_n_warmup=5, sec_edge_refine_method="none",
                bg_model=None, bg_threshold=0.5, bg_invert=False, bg_mask_blur=0,
                fill_holes_enabled=True, min_region_size=64,
                keep_model_loaded=True, split_masks=True, background_plate=None,
                # L7.114: the viewer's selection (appended input); _viewer is private (set by _execute_picks only)
                picks="", _viewer=None, anchor_frame_auto="off (use frame_annotation)",
                video_cross_check="off", motion_blur_band="off",
                output_mode="soft",
                sam_box_crop="off", sam_box_crop_pad=0.15, band_fusion="off", band_fusion_width=16,
                bidirectional_merge="nearest keyframe", object_order=_ONYX_OBJECT_ORDERS[0],
                refine_mode="off", trimap_band_px=12, anchors="", unique_id=None, prompt=None,
                # 2026-12-14 4-step (Neon spec): appended; defaults = bit-identical outputs
                exclude_text="", exclude_mode="subtract", exclude_indices="", exclude_threshold=0.5,
                exclude_expand=0, exclude_fill_holes=True, exclude_mask=None,
                finish_mode="auto", extend_left=0, extend_right=0, extend_up=0, extend_down=0,
                comp_mask_expand=0, comp_mask_feather=0.0,
                temporal_smooth="off", smooth_strength=0.5,
                fg_decontam="off", fg_despill_strength=1.0,
                pre_grade_mode="off", pre_lift=0.0, pre_gamma=1.0, pre_gain=1.0, pre_saturation=1.0,
                propagate_mode="off", interface_band_px=0, interface_feather_px=0.0,
                min_blob_px=0, keep_largest_n=0, max_hole_px=0,
                temporal_median="off", edge_snap=0.0, chroma_guard=0.0, hard_edge_band=False,
                colour_band_matte=False, part_layers="off", part_select="", part_apply="layers only",
                cryptomatte_path="", geometry_layers="off", geometry_model="0.4b",
                sapiens_pipeline="post_filter", sapiens_op="keep_only",
                colour_parts="", colour_band_strength=1.0,
                auto_clean_plate="off", clean_plate_samples=32, clean_plate_margin_px=0,
                clean_plate_fill="telea", sam_model_name=_sam_choice.NONE):
        """L9.428 wave 1: the run (``_execute_main``, same inputs) plus the appended binary_mask output; output_mode
        "soft" leaves the first 19 outputs exactly as before. Explicit signature: tools read it (inspect).
        L9.429 wave 2: sam_box_crop / band_fusion (cascade opt-ins, read in _execute_impl via self._w2) and the
        licence / fusion notes added to info."""
        # L9.611: cv2.grabCut (model-free segmenter / tracker / matte fallbacks) seeds its colour GMMs by k-means on
        # OpenCV's thread-local theRNG(), which no one reset: each run continued the previous run's random stream, so
        # the same inputs gave a different mask / alpha on every run in one process. Reset it to OpenCV's own initial
        # state (RNG(0) == the fresh-thread state 0xffffffff), so every run equals a first run in a fresh process.
        try:
            import cv2 as _cv2_rng
            _cv2_rng.setRNGSeed(0)
        except Exception:                                 # no OpenCV: nothing in the run draws from theRNG
            pass
        w2_names = ("sam_box_crop", "sam_box_crop_pad", "band_fusion", "band_fusion_width", "bidirectional_merge",
                    "object_order", "refine_mode", "trimap_band_px") + _FOUR_STEP_NAMES + ("temporal_smooth", "smooth_strength",
                                                             "fg_decontam", "fg_despill_strength") + _pre_grade.NAMES + _propagate.NAMES + _cleanup.NAMES + _antibleed.NAMES + ("hard_edge_band", "colour_band_matte") \
            + _parts_sapiens2.ALL_NAMES + ("sapiens_pipeline", "sapiens_op") \
            + COLOUR_PARTS_NAMES \
            + _clean_plate.NAMES + (_sam_choice.INPUT,)   # L9.560: read only by the finishing pass; L9.602: read by the ONYX call; L9.577; L7.66: resolved into sam_model below
        # L9.577: the auto clean plate options (None = off: never entered, no info / cache key); read via self._acp
        self._need = _maskops_need(prompt, unique_id, picks, fg_decontam)      # L9.646: None = build everything
        if unique_id is not None:
            _MO_SKIPPED[str(unique_id)] = self._need is not None
        self._acp = None
        self._acp_runs = []
        self._acp_window = None
        self._acp = _clean_plate.options(auto_clean_plate, clean_plate_samples, clean_plate_margin_px,
                                         clean_plate_fill)
        _sap_pipe = str(sapiens_pipeline or "post_filter").strip().lower()
        if _sap_pipe not in _parts_sapiens2.PIPELINE_MODES:
            _sap_pipe = "post_filter"
        self._sapiens_pre_matte = None
        self._sapiens_seed_mask = None
        self._cut_mask = None
        if not _parts_sapiens2.is_off(part_layers):                   # fail fast before 2m matte run
            _sel_ids, _keep_oth = _parts_sapiens2.parse_select(part_select)
            if _sap_pipe == "post_filter" and (str(part_apply or "layers only") != "cut alpha to selection" or str(cryptomatte_path or "").strip()):
                _parts_sapiens2._check_memory(len(_sel_ids) + (1 if _keep_oth else 0),
                                              int(image.shape[0]), int(image.shape[1]), int(image.shape[2]))
        if not _parts_sapiens2.geo_is_off(geometry_layers):           # L9.560 slice 2: fail before the matte run
            _parts_sapiens2.check_geometry_args(geometry_layers, geometry_model, cryptomatte_path or "")
        # L9.535: the graded copy for pass 1 / 2 segmenters + pass 3 matter (read in _execute_impl); "off" = None
        _pg, _pg_info = _pre_grade.apply(image, pre_grade_mode, pre_lift, pre_gamma, pre_gain, pre_saturation)
        # L9.577 (N9, D5): the same grade as a pointwise function (the auto plate and a wired plate are graded per
        # frame in the BGMv2 backend); None when the grade is off. Built only when someone reads it (no extra cost
        # at defaults).
        self._pre_grade_fn = None
        if _pg is not None and (self._acp is not None or background_plate is not None):
            self._pre_grade_fn, _ = _pre_grade.make_grade(image, pre_grade_mode, pre_lift, pre_gamma, pre_gain,
                                                          pre_saturation)
        if _pg_info is not None and str(backend) != _engines.NATIVE:
            _pg_info["note"] = f"backend {backend} runs its own node on the original plate: pre-key grade not used"
        self._pre_graded = _pg
        self._pre_grade_miss = []                     # L9.547: runs where the graded copy could not match the plate
        self._pre_grade_sig = (_pre_grade.signature(pre_grade_mode, pre_lift, pre_gamma, pre_gain, pre_saturation)
                               if _pg is not None else None)
        four = {k: v for k, v in locals().items() if k in _FOUR_STEP_NAMES}
        self._obj_order = str(object_order or _ONYX_OBJECT_ORDERS[0])        # read by the ONYX call (L9.463 P4)
        self._bidir_merge = str(bidirectional_merge or _ONYX_MERGE_CHOICES[0])     # read by the ONYX call (L9.462)
        self._hard_edge = bool(hard_edge_band)                               # read by the ONYX call (L9.547 carry)
        self._colour_band = bool(colour_band_matte)                          # read by the ONYX call (L9.550)
        # L9.602: per-part gains + band strength, parsed before the run (bad JSON fails here, naming the input);
        # None = the defaults (the solve exactly as before)
        self._colour_opts = None
        if self._colour_band:
            from ._colour_band import parse_parts as _cb_parse
            _cb_parts = _cb_parse(colour_parts, "colour_parts")
            _cb_str = float(1.0 if colour_band_strength is None else colour_band_strength)
            if not 0.0 <= _cb_str <= 1.0:
                raise ValueError(f"colour_band_strength must be from 0 to 1 (got {_cb_str}); 1 = as before.")
            if _cb_parts is not None or _cb_str != 1.0:
                self._colour_opts = {"parts": _cb_parts, "strength": _cb_str}
        if str(tracking_direction) == "auto" and str(pipeline).strip().lower() != "onyx":
            # L9.462: only ONYX resolves "auto" itself (from its keyframes); the other trackers get a plain direction
            tracking_direction = "bidirectional" if int(frame_annotation or 0) > 0 else "forward"
        _prop_info = None                             # L9.536: "off" never enters (bit-identical outputs)
        if (str(propagate_mode or "off") != "off" and external_mask is not None
                and _onyx_reads_same_seed(pipeline, backend, external_mask, image, frame_annotation, picks, anchors,
                                          scene_prompts)):
            # L9.547 S9 / L9.585: ONYX seeds its own tracker from external_mask[frame_annotation] only (legacy prompt
            # mask:"input") - the propagated frames were never read; skip the duplicate track and say so
            _prop_info = {"mode": str(propagate_mode), "skipped": "onyx_tracks_from_seed"}
        elif str(propagate_mode or "off") != "off" and external_mask is not None:
            _prop, _prop_info = _propagate.propagate(
                image, external_mask, str(propagate_mode), int(frame_annotation or 0),
                dict(segmenter=segmenter, model=model, precision=precision, attention=attention, offload=offload,
                     auto_download=auto_download))
            if _prop is not None:
                external_mask = _prop
        _anc = None                                   # L9.530 d: "" never enters (bit-identical outputs)
        _anc_notes = []
        if str(anchors or "").strip() and not str(picks or "").strip():
            # L9.547 owner triage #2: a mask_frame anchor with no external_mask is dropped with a note, not an error
            _anc_text, _anc_notes = _anchors.drop_unusable(anchors, external_mask)
            _anc = _anchors.parse(_anc_text, int(image.shape[0]), int(image.shape[2]), int(image.shape[1]),
                                  external_mask=external_mask)
            if _anc:
                picks = _anchors.to_picks(_anc, int(image.shape[0]), int(image.shape[2]), int(image.shape[1]))
        if str(anchors or "").strip() and str(picks or "").strip() and _anc is None:   # L9.547: anchors + picks
            picks, _anc, _anc_more = _anchors.merge_into_picks(
                picks, anchors, int(image.shape[0]), int(image.shape[2]), int(image.shape[1]),
                external_mask=external_mask)
            _anc_notes = _anc_notes + list(_anc_more)
        _anc_notes = _anc_notes + _owner_notes(self, locals())         # L9.547 owner triage: silent no-ops said
        if str(backend) == _engines.SAM_VITMATTE:     # L7.66: the only backend that reads a SAM model
            sam_model = _sam_choice.pick(self, sam_model, sam_model_name, auto_download)
        kw = {k: v for k, v in locals().items()
              if not k.startswith("_")
              and k not in ("self", "output_mode", "w2_names", "anchors", "unique_id", "four", "prompt") + w2_names}
        self._w2 = {"crop": str(sam_box_crop) == "on", "pad": float(sam_box_crop_pad),
                    "band": str(band_fusion) == "on", "width": int(band_fusion_width), "notes": list(_anc_notes),
                    "licence": []}
        for kind, val, reg in (("segmenter", segmenter, all_segmenters()), ("matter", matter, all_matters())):
            cls = reg.get(_normalize_legacy_choice(kind, val))
            for line in _wave2.licence_notes(cls, None):
                self._w2["licence"].append(line)
        # 2026-12-17: CoTracker3 dense patch / Pen spline tracker mode (works even with part_layers = off!)
        _sap_pipe_info = None
        if _sap_pipe == "cotracker3_patch":
            from . import _cotracker3
            _B_img, _H_img, _W_img = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
            _sel_ct = _picks.parse(picks) if str(picks or "").strip() else None
            # Honor viewer preview window (e.g. Preview 17 frames) so output frame count always matches _run_plate!
            _win_s, _win_e = _run_window(_sel_ct, _B_img) if _sel_ct is not None else (0, _B_img)
            _ct_img = image[_win_s:_win_e]
            _B_win = int(_ct_img.shape[0])
            _sf_global = max(_win_s, min(_win_e - 1, int(_sel_ct.frame if _sel_ct is not None else (frame_annotation or 0))))
            _key_masks: Dict[int, torch.Tensor] = {}

            def _mask_from_strokes_or_box(strokes_list, neg_boxes_list, pos_box=None, hero_rle_val=None) -> Optional[torch.Tensor]:
                if hero_rle_val is not None:
                    return torch.from_numpy(_picks.decode_rle(hero_rle_val, _H_img, _W_img).astype(np.float32))
                _pe = {"strokes": [s for s in (strokes_list or []) if s.get("mode") in ("paint", "erase")],
                       "neg_boxes": list(neg_boxes_list or [])}
                if _pe["strokes"]:
                    m = torch.from_numpy(_picks.hero_mask([], _pe, _H_img, _W_img))
                    if float(m.max()) >= 0.05:
                        return m
                if pos_box is not None and len(pos_box) >= 4:
                    m = torch.zeros((_H_img, _W_img), dtype=torch.float32)
                    x0, y0, x1, y1 = [int(round(v)) for v in pos_box[:4]]
                    m[max(0, y0):min(_H_img, y1), max(0, x0):min(_W_img, x1)] = 1.0
                    for nb in (neg_boxes_list or []):
                        nx0, ny0, nx1, ny1 = [int(round(v)) for v in nb[:4]]
                        m[max(0, ny0):min(_H_img, ny1), max(0, nx0):min(_W_img, nx1)] = 0.0
                    if float(m.max()) >= 0.05:
                        return m
                return None

            if _sel_ct is not None:
                _pr0 = _picks.prompts(_sel_ct, _W_img, _H_img, _win_s)
                _m0 = _mask_from_strokes_or_box(_pr0.strokes, _pr0.neg_boxes, _pr0.box, _sel_ct.hero_rle)
                if _m0 is not None:
                    _key_masks[_sf_global - _win_s] = _m0
                # Collect ALL additional multi-frame keyframe strokes / boxes from Prompts.frame_strokes!
                _kf_local_keys = sorted(set((_pr0.frame_strokes or {}).keys()) | set((_pr0.frame_neg_boxes or {}).keys()))
                for _kf_loc in _kf_local_keys:
                    if 0 <= int(_kf_loc) < _B_win and int(_kf_loc) not in _key_masks:
                        _km = _mask_from_strokes_or_box(
                            (_pr0.frame_strokes or {}).get(_kf_loc, []),
                            (_pr0.frame_neg_boxes or {}).get(_kf_loc, []),
                            None, None,
                        )
                        if _km is not None:
                            _key_masks[int(_kf_loc)] = _km

            if not _key_masks and external_mask is not None:
                _em = external_mask.detach().cpu().float()
                if _em.ndim == 2:
                    _key_masks[_sf_global - _win_s] = _em
                elif _em.ndim == 3:
                    _key_masks[_sf_global - _win_s] = _em[min(_sf_global, int(_em.shape[0]) - 1)]

            if not _key_masks:
                raise ValueError("cotracker3_patch: paint a Brush/Pen/Lasso/Box patch in the viewer (or wire external_mask) "
                                 "on the seed frame to track.")
            _ct_masks, _ct_info = _cotracker3.track_patch_video_multikey(
                _ct_img, _key_masks, auto_download=bool(auto_download),
            )
            _sap_pipe_info = {"mode": "cotracker3_patch", "window": [_win_s, _win_e], **_ct_info}
            kw["image"] = _ct_img
            kw["external_mask"] = _ct_masks
            kw["segmenter"] = "none"
            kw["picks"] = ""
            kw["pipeline"] = "cascade (legacy)"
        elif _sap_pipe != "post_filter" and not _parts_sapiens2.is_off(part_layers):
            from .._download_policy import allow_downloads as _sap_allow_dl
            with _sap_allow_dl(bool(auto_download)):
                if _sap_pipe == "sam_plus_sapiens_per_frame":
                    self._sapiens_pre_matte = {
                        "model": str(part_layers),
                        "select": str(part_select or ""),
                        "op": str(sapiens_op or "keep_only"),
                        "keep_model_loaded": bool(keep_model_loaded),
                    }
                elif _sap_pipe == "sapiens_seed_to_sam":
                    _seed_f = max(0, min(int(image.shape[0]) - 1, int(frame_annotation or 0)))
                    _click_pts = []
                    _sel_tmp = _picks.parse(picks) if str(picks or "").strip() else None
                    if _sel_tmp is not None:
                        _seed_f = max(0, min(int(image.shape[0]) - 1, int(_sel_tmp.frame)))
                        _pr_tmp = _picks.prompts(_sel_tmp, int(image.shape[2]), int(image.shape[1]), 0)
                        _click_pts = list(_pr_tmp.positive)
                    _sap_seed, _sap_pipe_info = _parts_sapiens2.sapiens_mask_for_frames(
                        image[_seed_f:_seed_f + 1], None, str(part_layers), str(part_select or ""),
                        keep_model_loaded=bool(keep_model_loaded), click_pts=_click_pts or None,
                    )
                    # If the artist painted a Brush/Lasso region or drew a Box on the seed frame, intersect with Sapiens2
                    # so you can isolate e.g. just a small shoulder patch or area within beads!
                    if _sel_tmp is not None and _pr_tmp.strokes:
                        _paint_e = {"strokes": [s for s in _pr_tmp.strokes if s.get("mode") in ("paint", "erase")],
                                    "neg_boxes": list(_pr_tmp.neg_boxes)}
                        if _paint_e["strokes"]:
                            _hm = torch.from_numpy(_picks.hero_mask([], _paint_e, int(image.shape[1]), int(image.shape[2])))
                            if float(_hm.sum()) > 0:
                                _sap_seed[0] = _sap_seed[0] * _hm
                                _sap_pipe_info["brush_intersected"] = True
                    # Build a full-clip external_mask with the Sapiens2 seed on _seed_f (ONYX seeds SAM 3.1 from it)
                    _ext = torch.zeros((int(image.shape[0]), int(image.shape[1]), int(image.shape[2])), dtype=torch.float32)
                    _ext[_seed_f] = _sap_seed[0]
                    kw["external_mask"] = _ext
                    kw["frame_annotation"] = _seed_f
                    self._sapiens_seed_mask = (_seed_f, _sap_seed[0].detach().cpu().float())
                    _sap_pipe_info["mode"] = "sapiens_seed_to_sam"
                elif _sap_pipe == "sapiens_direct":
                    _sap_all, _sap_pipe_info = _parts_sapiens2.sapiens_mask_for_frames(
                        image, external_mask, str(part_layers), str(part_select or ""),
                        keep_model_loaded=bool(keep_model_loaded),
                    )
                    _sap_pipe_info["mode"] = "sapiens_direct"
                    kw["external_mask"] = _sap_all
                    kw["segmenter"] = "none"
                    kw["picks"] = ""
                    kw["pipeline"] = "cascade (legacy)"
        _plate_run = _run_plate(image, picks)               # the frames this run rendered (preview window)
        image_run = image                                 # L9.547 S1 / L9.585: what every post-pass reads
        self._run_rng = None
        _live.plan(_hud_pass_plan(kw.get("pipeline", pipeline), kw.get("matter", matter), four))   # L9.587 S7
        try:
            out = self._execute_main(**kw)
            if (_plate_run is not image and isinstance(out[1], torch.Tensor)
                    and int(out[1].shape[0]) == int(_plate_run.shape[0])):
                # a picks preview range rendered [start, stop): refine / smooth / protect / fg_decontam read those
                # frames (they raised, or paired frame t with clip frame t, on the whole clip)
                image_run = _plate_run
                _rs = _run_window(_picks.parse(picks), int(image.shape[0]))
                self._run_rng = (int(_rs[0]), int(_rs[1]))
            if str(refine_mode or "off") != "off":      # L9.530 a: "off" never enters (bit-identical outputs)
                fac = _refine_matter_factory(precision=precision, attention=attention, offload=offload,
                                             auto_download=auto_download, matter_model=matter_model)
                out = _temporal_refine.apply_to_outputs(
                    out, image_run, str(refine_mode), int(trimap_band_px), fac,
                    premultiply=bool(premultiply), split_masks=bool(split_masks),
                    edge_band_radius=int(edge_band_radius),
                    matte_kwargs=(_vitmatte_tile_kwargs(matte_tile, matte_overlap, matte_tile_batch,
                                                        getattr(fac, "device", "cpu"))
                                  if str(refine_mode) == "trimap_vitmatte" else None))
            if str(temporal_smooth or "off") != "off":  # L9.530 b: "off" never enters (bit-identical outputs)
                out = _temporal_smooth.apply_to_outputs(
                    out, image_run, str(temporal_smooth), float(smooth_strength), premultiply=bool(premultiply),
                    split_masks=bool(split_masks), edge_band_radius=int(edge_band_radius))
        except BaseException as exc:
            # L9.535 / L9.547: the graded copy never outlives a run that fails (pass 1, refine or smooth)
            self._pre_graded = None
            self._pre_grade_sig = None
            self._pre_grade_fn = None
            self._acp_runs = []
            _dropped = [n_ for n_ in _anc_notes if "skipped" in n_ and "anchor on frame" in n_]
            if _dropped and isinstance(exc, ValueError) and str(exc).startswith("No prompts found"):
                # L9.547 owner triage #2 (gpu96 rerun i4): the dropped anchor WAS the only prompt - say that, with
                # its fix, instead of the generic message (no dead ends)
                raise ValueError("Nothing to track: " + " ".join(_dropped) + " Or click the subject in the "
                                 "Mask + Matting window.") from exc
            raise
        self._protect_pair = None                                                # L9.536: (target alpha, protect)
        self._run_image = image_run                       # L9.585: read by _protect_pass (S1 range, S6 rebuild)
        self._run_rebuild = dict(premultiply=premultiply, despill=despill, despill_strength=despill_strength,
                                 preserve_skin=preserve_skin, lightwrap_strength=lightwrap_strength,
                                 lightwrap_radius=lightwrap_radius, split_masks=split_masks,
                                 edge_band_radius=edge_band_radius)
        try:
            out = self._protect_pass(out, kw, four)                              # pass 2 (skipped at defaults)
        finally:
            self._pre_graded = None                                              # L9.535: never outlives the run
            self._pre_grade_sig = None
            self._pre_grade_fn = None
            self._run_rng = self._run_image = self._run_rebuild = None
        four = dict(four, edge_mode=edge_mode)            # L9.590: read by _hard_rebinarise
        _parts = dict(part_layers=("off" if _sap_pipe != "post_filter" else part_layers),
                      part_select=part_select, part_apply=part_apply,     # L9.560
                      cryptomatte_path=cryptomatte_path, auto_download=auto_download,
                      geometry_layers=geometry_layers, geometry_model=geometry_model,
                      keep_model_loaded=keep_model_loaded)
        out = _finish_stack(out, four, output_mode, edge_threshold, edge_feather,
                            (min_blob_px, keep_largest_n, max_hole_px),
                            (temporal_median, edge_snap, chroma_guard), _plate_run,
                            dict(premultiply=premultiply, despill=despill, despill_strength=despill_strength,
                                 preserve_skin=preserve_skin, lightwrap_strength=lightwrap_strength,
                                 lightwrap_radius=lightwrap_radius, split_masks=split_masks,
                                 edge_band_radius=edge_band_radius),
                            parts=_parts, need=self._need)   # pass 4 + S3 + S2 + L9.560 parts (no-op at defaults)
        out = _with_wave2_info(out, self._w2)
        _clip_n = int(image.shape[0]) if isinstance(image, torch.Tensor) and image.ndim == 4 else None
        _sel = _picks.parse(picks) if _clip_n and str(picks or "").strip() else None
        _start = _run_window(_sel, _clip_n)[0] if _sel is not None else 0
        out = _with_track_health(out, unique_id, _anc, _plate_run, start=_start, clip_frames=_clip_n,
                                 protect_pair=getattr(self, "_protect_pair", None))
        out, clean_fg = _fg_decontam.append_output(out, image_run, str(fg_decontam), float(fg_despill_strength))
        _miss = getattr(self, "_pre_grade_miss", None) or []
        if _pg_info is not None and _miss:                # L9.547: say so when a run fell back to the plate
            _pg_info["applies_to"] = []
            _pg_info["not_applied"] = (f"the graded copy did not match the plate ({_miss[0]}): the ungraded plate "
                                       "was keyed")
        self._pre_grade_miss = []
        out = _with_pre_grade_info(out, _pg_info)                                # L9.535 (None = unchanged)
        out = _with_info_key(out, "propagate", _prop_info)                       # L9.536 (None = unchanged)
        _pp_saved = getattr(self, "_protect_pair", None)
        band, band_info = self._interface_band(out, int(interface_band_px or 0), float(interface_feather_px or 0.0))
        out = _with_info_key(out, "interface_band", band_info)
        out = _with_info_key(out, "warnings", _redundancy_warnings(dict(            # L9.567 (None = unchanged)
            image=image, backend=backend, pipeline=pipeline, temporal_stabilise=temporal_stabilise,
            temporal_smooth=temporal_smooth, temporal_median=temporal_median, despill=despill,
            despill_strength=despill_strength, fg_decontam=fg_decontam)))
        _pr = _parts.get("result")                    # L9.560: None = part_layers off (info unchanged)
        if _pr is None:
            _a = out[1] if len(out) > 1 and isinstance(out[1], torch.Tensor) else None
            part_alphas = torch.zeros_like(_a[:1]) if _a is not None else torch.zeros(1, 64, 64)
            part_names = "[]"
        else:
            part_alphas, _pn, _pinfo = _pr
            part_names = json.dumps(list(_pn))
            if int(part_alphas.shape[0]) == 0 and isinstance(out[1], torch.Tensor):
                part_alphas = torch.zeros_like(out[1][:1])   # no layer: one empty frame (never a 0-frame MASK)
            out = _with_info_key(out, "part_layers", _pinfo)
        _geo = _parts.get("geometry")                 # L9.560 slice 2: None = geometry_layers off (info unchanged)
        if _geo is None:
            if isinstance(image, torch.Tensor) and image.ndim == 4:
                geo_n = torch.zeros((1, int(image.shape[1]), int(image.shape[2]), 3), dtype=image.dtype)
            else:
                geo_n = torch.zeros(1, 64, 64, 3)
            geo_p = torch.zeros_like(geo_n)
            _a = out[1] if len(out) > 1 and isinstance(out[1], torch.Tensor) else None
            geo_d = torch.zeros_like(_a[:1]) if _a is not None else torch.zeros(1, 64, 64)
        else:
            geo_n, geo_p, geo_d, _ginfo = _geo
            out = _with_info_key(out, "geometry", _ginfo)
        _cut_out = getattr(self, "_cut_mask", None)
        if isinstance(_pp_saved, tuple) and len(_pp_saved) >= 2 and isinstance(_pp_saved[1], torch.Tensor):
            _pm = _pp_saved[1].detach().cpu().float()
            _cut_out = _pm if _cut_out is None else torch.maximum(_cut_out.to(dtype=_pm.dtype), _pm)
        self._cut_mask = None
        if _cut_out is None:
            _a = out[1] if len(out) > 1 and isinstance(out[1], torch.Tensor) else None
            _cut_out = torch.zeros_like(_a[:1], dtype=torch.float32) if _a is not None else torch.zeros(1, 64, 64, dtype=torch.float32)
        if _sap_pipe_info is not None:
            out = _with_info_key(out, "sapiens_pipeline", _sap_pipe_info)
        if self._colour_band:                         # L9.602: GET /c2c/maskops/colour_parts (Neon's chips)
            _remember_colour_parts(unique_id, out)
        out, clean_plate = self._clean_plate_output(out, image, unique_id, dict(
            backend=backend, pipeline=pipeline, matter=matter, background_plate=background_plate))
        need = self._need
        comp = (_four_step.comp_mask(out[0], comp_mask_expand, comp_mask_feather) if _wants(need, 20)
                or not isinstance(out[0], torch.Tensor) else _engines.placeholder_like(out[0]))
        res = tuple(out) + (comp, clean_fg, band,
                            part_alphas, part_names, geo_n, geo_p, geo_d, _cut_out.clamp(0.0, 1.0).float(),
                            clean_plate)
        del out, clean_fg, band, comp
        self._need = None                             # L9.646: never outlives the run (routes reuse instances)
        return _drop_unwired(res, need)

    def _clean_plate_output(self, out, image, unique_id, args):
        """L9.577 O1 output (index 29) + info.clean_plate. Off: a 1xHxWx3 float32 zero image (the geo_n rule) and
        ``out`` unchanged. On: the plate built by the run (or restored from the stage cache), else zeros and a
        'skipped' info naming why nothing read it."""
        if isinstance(image, torch.Tensor) and image.ndim == 4:
            zeros = torch.zeros((1, int(image.shape[1]), int(image.shape[2]), 3), dtype=torch.float32)
        else:
            zeros = torch.zeros(1, 64, 64, 3, dtype=torch.float32)
        runs = list(getattr(self, "_acp_runs", None) or [])
        self._acp_runs = []
        opts = getattr(self, "_acp", None)
        if opts is None:
            return out, zeros
        if not runs:
            if str(args.get("backend") or _engines.NATIVE) != _engines.NATIVE:
                why = "backend is not native"
            elif str(args.get("pipeline", "")).strip().lower() == "onyx":
                why = "pipeline onyx (v1.2)"
            elif _strip_badge(_normalize_legacy_choice("matter", args.get("matter"))) != "bgmattingv2":
                why = "matter is not bgmattingv2"
            elif args.get("background_plate") is not None:
                why = "user plate wired"
            else:
                why = "matter is not bgmattingv2"
            info = _clean_plate.skipped_info(opts, why)
            _clean_plate.remember(unique_id, info, None)
            return _with_info_key(out, "clean_plate", info), zeros
        first = runs[0]
        info = dict(first["info"])
        if len(runs) > 1:                             # keyframe segments: one plate each (O2); the first is output
            info["segments"] = [r["info"] for r in runs]
        _clean_plate.remember(unique_id, info, first.get("previews"))
        plate = first.get("plate")
        if isinstance(plate, torch.Tensor) and tuple(plate.shape[1:3]) == tuple(zeros.shape[1:3]):
            zeros = plate.float().cpu()                # already in the source clip's range (output_image, L9.655)
        return _with_info_key(out, "clean_plate", info), zeros

    def _interface_band(self, out, band_px, feather):
        """L9.536: (interface_band [B,H,W], info or None). Zeros like alpha when band_px = 0 / no Protect pass."""
        pair = getattr(self, "_protect_pair", None)
        self._protect_pair = None
        alpha = out[1] if len(out) > 1 and isinstance(out[1], torch.Tensor) else None
        zeros = (torch.zeros_like(alpha) if alpha is not None else torch.zeros(1, 64, 64))
        if band_px <= 0:
            return zeros, None
        if pair is None:
            return zeros, {"applied": False, "note": "interface_band_px > 0 but the Protect pass did not run "
                                                     "(set exclude_text or wire exclude_mask)"}
        band = _propagate.interface_band(pair[0], pair[1], band_px, feather)
        if band is None:
            return zeros, {"applied": False, "note": "no target / protect mask"}
        band = band.to(device=zeros.device, dtype=zeros.dtype)
        return band, {"applied": True, "band_px": band_px, "feather_px": feather,
                      "coverage": round(float(band.mean()), 6)}

    def _protect_pass(self, raw, kw, four):
        """Pass 2 (Neon 4-step spec): combine a protect mask with mask (output 0) and alpha (output 1). Skipped
        entirely (``raw`` returned as is) when exclude_text is empty and exclude_mask is not wired. The protect
        segmentation is a second run of the SAME segmenter / model (the registry keeps it loaded: no reload),
        prompted by exclude_text only, with no matter."""
        text = str(four.get("exclude_text") or "").strip()
        wired = four.get("exclude_mask")
        if not text and wired is None:
            return raw
        _ic_check()  # L9.547: Stop before pass 2 (its segmenter run checks per frame)
        raw = list(raw)
        target_m, target_a = raw[0], raw[1]
        if not isinstance(target_a, torch.Tensor):
            return tuple(raw)
        B, H, W = target_a.shape[0], target_a.shape[-2], target_a.shape[-1]
        # L9.547 S1 / L9.585: a picks preview range rendered [s0, s1) of the clip: the protect run and a wired per-frame
        # exclude_mask are cut to it (start_frame / end_frame / frame_annotation shifted by -s0)
        Bf = int(kw["image"].shape[0]) if isinstance(kw.get("image"), torch.Tensor) else int(B)
        rng = getattr(self, "_run_rng", None)
        s0, s1 = rng if (rng is not None and Bf != int(B) and rng[1] - rng[0] == int(B)) else (0, Bf)
        saved_pg = getattr(self, "_pre_graded", None)
        seed_frame = 0
        if wired is not None:
            src, how = _picks.slice_frames(wired, s0, s1, Bf), "exclude_mask (wired)"
        else:
            k2 = dict(kw)
            if (s0, s1) != (0, Bf):
                for name in ("image", "external_mask", "external_trimap", "holdout_mask", "core_mask"):
                    k2[name] = _picks.slice_frames(k2.get(name), s0, s1, Bf)
                k2["start_frame"] = max(0, int(k2.get("start_frame") or 0) - s0)
                if int(k2.get("end_frame") if k2.get("end_frame") is not None else -1) >= 0:
                    k2["end_frame"] = max(0, int(k2["end_frame"]) - s0)
                k2["frame_annotation"] = min(max(0, int(k2.get("frame_annotation") or 0) - s0), s1 - s0 - 1)
                self._pre_graded = _picks.slice_frames(saved_pg, s0, s1, Bf)
            seed_frame = int(k2.get("frame_annotation") or 0)
            k2.update(text_prompt=text, sec_text_prompt=text, positive_coords="", negative_coords="",
                      pos_points="", neg_points="", pos_bbox=None, neg_bbox=None, normal_bbox=None,
                      external_mask=None, external_trimap=None, holdout_mask=None, core_mask=None, picks="",
                      scene_prompts="", points_json="[]", bbox_json="", matter="none",
                      enable_diagnose=False, auto_quality=False, _viewer=None)
            saved = self._w2
            self._w2 = {**saved, "notes": [], "licence": []}
            saved_need, self._need = getattr(self, "_need", None), None   # L9.646: pass 2 reads object_alphas
            try:
                ex = self._execute_main(**k2)
            except Exception as exc:  # noqa: BLE001 - say which pass failed, keep the cause
                raise RuntimeError(f"MaskOpsMEC pass 2 (Protect / Subtract) could not segment {text!r} with "
                                   f"segmenter {kw.get('segmenter')!r}: {exc}. Use a segmenter that takes a text "
                                   f"prompt ({', '.join(_text_capable_segmenters())}) or wire exclude_mask. SeC "
                                   f"cannot start from text (it needs a point or a box).") from exc
            finally:
                self._w2 = saved
                self._pre_graded = saved_pg
                self._need = saved_need
            idx = _four_step.parse_indices(four.get("exclude_indices"))
            src = _four_step.select_objects(ex[17] if len(ex) > 17 else None, ex[0], B, idx)
            how = f"text {text!r}" + (f" objects {idx}" if idx else "")
        soft = bool(isinstance(src, torch.Tensor) and ((src > 0) & (src < 1)).any())
        excl = _four_step.prepare_exclusion(src, (H, W), B, four.get("exclude_threshold", 0.5),
                                            four.get("exclude_expand", 0), bool(four.get("exclude_fill_holes", True)))
        mode = str(four.get("exclude_mode") or "subtract")
        ex_info = {"threshold_effective": soft, "threshold": float(four.get("exclude_threshold", 0.5))}
        if wired is None and mode == "subtract":
            # L9.586: a text-prompted protect track that runs away (grows over the subject / the frame) is not
            # subtracted on those frames; a seed that is already huge skips the pass. Wired masks are the artist's.
            excl, guard, skip = _protect_runaway_guard(excl, seed_frame)
            ex_info["guard"] = guard
            if skip or guard["rejected_frames"]:
                msg = (f"pass 2 protect: runaway guard skipped {text!r} ({guard['reason']})" if skip else
                       f"pass 2 protect: runaway guard rejected {text!r} on frames {guard['rejected_frames']} "
                       f"(area > {PROTECT_GUARD_K} x seed frame {guard['seed_frame']} = {guard['seed_px']} px, or >= "
                       f"{int(PROTECT_GUARD_FRAME_MAX * 100)}% of the frame)")
                logger.warning("[MaskOps] %s", msg)
                self._w2.setdefault("notes", []).append(msg)
            if skip:
                if len(raw) > 7 and isinstance(raw[7], str):
                    raw[7] = _with_info_key(tuple(raw), "exclude", ex_info)[7]
                return tuple(raw)
        self._protect_pair = (target_a, excl)                    # L9.536: interface band (pre-protect target)
        if isinstance(target_m, torch.Tensor) and tuple(target_m.shape[-2:]) == (H, W):
            raw[0] = _four_step.combine(target_m, excl.to(target_m.device), mode)
        raw[1] = _four_step.combine(target_a, excl.to(target_a.device), mode)
        # L9.547 S6 / L9.585: preview / foreground / despill / bbox / edge masks / object planes follow the new alpha
        # (they kept the pass-1 matte); the same builders S2 / S3 use (_rebuild_alpha_derived)
        rb = getattr(self, "_run_rebuild", None)
        img_run = getattr(self, "_run_image", None)
        if rb is None:
            rb = {k: kw.get(k) for k in ("premultiply", "despill", "despill_strength", "preserve_skin",
                                         "lightwrap_strength", "lightwrap_radius", "split_masks", "edge_band_radius")
                  if kw.get(k) is not None}
        if img_run is None:
            img_run = kw.get("image")
        if isinstance(img_run, torch.Tensor) and img_run.ndim == 4 and int(img_run.shape[0]) != int(B) \
                and (s0, s1) != (0, Bf):
            img_run = _picks.slice_frames(img_run, s0, s1, Bf)
        raw = list(_rebuild_alpha_derived(tuple(raw), target_a, img_run, rb))
        self._w2.setdefault("notes", []).append(
            f"pass 2 protect: {mode} {how}, {float(excl.mean()) * 100:.1f}% of the frame (mask, alpha, preview "
            f"and foreground)")
        if len(raw) > 7 and isinstance(raw[7], str):        # L9.547 S6: exclude_threshold only acts on a soft mask
            raw[7] = _with_info_key(tuple(raw), "exclude", ex_info)[7]
        return tuple(raw)

    def _execute_main(self, image, segmenter, matter, model, matter_model,
                precision, attention, offload, subject_preset,
                trimap_dilate, trimap_erode, edge_radius,
                individual_objects, tracking_direction, frame_annotation,
                object_id, max_frames_to_track, memory_size, start_frame, end_frame,
                auto_download, seed,
                tta_flip=False, multiscale=False, post_refine="none",
                refine_radius=8, refine_iterations=5,
                despill="off", despill_strength=1.0, preserve_skin=True,
                lightwrap_strength=0.0, lightwrap_radius=8,
                edge_band_radius=4, premultiply=True,
                edge_mode="soft", edge_threshold=0.5, edge_feather=0.0,
                # NEW: luma key
                enable_luma_key=False, luma_mode="auto",
                luma_low=0.0, luma_high=1.0, luma_gamma=1.0,
                luma_falloff=1.0, luma_invert=False, luma_mix="hint_only",
                # NEW: advanced trimap
                enable_advanced_trimap=False,
                trimap_inner_scale=1.0, trimap_outer_scale=1.5,
                trimap_smooth=0.0, trimap_threshold=0.5,
                # NEW: auto-quality (replaces the old refine_* cluster)
                auto_quality=True, auto_disambiguate=True,
                quality_mode="balanced",
                # NEW: diagnose
                enable_diagnose=True, diag_ring_width=5,
                diag_blur_threshold=50.0, diag_brightness_threshold=0.15,
                # NEW: robust propagation (folded-in pipeline)
                robust_propagation=False,
                robust_confidence_threshold=0.65,
                robust_reanchor_method="blend",
                robust_blend_alpha=0.7,
                positive_coords="", negative_coords="",
                pos_points="", neg_points="", pos_bbox=None, neg_bbox=None,
                normal_bbox=None, text_prompt="", external_mask=None,
                external_trimap=None, holdout_mask=None, core_mask=None,
                pipeline="cascade (legacy)", scene_prompts="",
                band_scale=1.0, matte_tile=1024, temporal_stabilise=True,
                matte_overlap=64, matte_tile_batch=4,
                # L7.65 P05: the backend choice + the former matte nodes' inputs (_engines.appended_inputs)
                backend=_engines.NATIVE, sam_model=None,
                points_json="[]", bbox_json="",
                sam_iterations=2, sam_refine_method="auto", sam_edge_radius=12,
                sam_detail_preservation=0.85, sam_edge_contrast=1.0,
                sam_multimask_output=True, sam_mask_index=0, sam_score_threshold=0.0,
                sam_trimap_dilate=0, sam_trimap_erode=0, sam_batch_mode=False,
                sec_model=None, sec_text_prompt="", sec_matting_backend="auto",
                sec_edge_radius=15, sec_n_warmup=5, sec_edge_refine_method="none",
                bg_model=None, bg_threshold=0.5, bg_invert=False, bg_mask_blur=0,
                fill_holes_enabled=True, min_region_size=64,
                keep_model_loaded=True, split_masks=True, background_plate=None,
                # L7.114: the viewer's selection (appended input); _viewer is private (set by _execute_picks only)
                picks="", _viewer=None, anchor_frame_auto="off (use frame_annotation)",
                video_cross_check="off", motion_blur_band="off"):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("MaskOpsMEC expects IMAGE tensor [B,H,W,C]")
        self._xcheck = "off" if str(video_cross_check).startswith("off") else "on"   # read by the cascade (L9.376)
        self._motion_band = str(motion_blur_band).startswith("on")                  # read by the ONYX call (L9.381)
        self._xcheck_report = None
        frame_annotation, tracking_direction = resolve_anchor_frame(
            anchor_frame_auto, image, frame_annotation, tracking_direction,
            drawn_prompts=(positive_coords, negative_coords, pos_bbox, normal_bbox, points_json, bbox_json, picks),
            roi=external_mask)
        # L7.114: a selection made in the viewer replaces the backend's prompt inputs; empty = everything below
        # runs exactly as before (tests/test_matte_picks.py)
        if _viewer is None and str(picks or "").strip():
            _sel = _picks.parse(picks)
            if _sel is not None:
                _args = {k: v for k, v in locals().items() if k not in ("self", "_sel", "picks", "_viewer")}
                return self._execute_picks(_sel, _args)
        for _label, _m in (
            ("external_mask", external_mask),
            ("external_trimap", external_trimap),
            ("holdout_mask", holdout_mask),
            ("core_mask", core_mask),
        ):
            if _m is not None and (
                not isinstance(_m, torch.Tensor) or _m.ndim not in (2, 3)
            ):
                raise ValueError(
                    f"MaskOpsMEC {_label} expects MASK tensor [H,W] or [B,H,W]"
                )

        # L7.65 P05: SAM + ViTMatte, SeC + MatAnyone2 and background removal run the former nodes' own code
        # (_engines.run_engine), then the finishing stage every backend shares. segment + matte is below, unchanged.
        if _engines.is_engine(backend):
            return self._execute_engine(backend, image, {
                "subject_preset": subject_preset, "precision": precision, "auto_download": auto_download,
                "edge_mode": edge_mode, "edge_threshold": edge_threshold, "edge_feather": edge_feather,
                "despill": despill, "despill_strength": despill_strength, "preserve_skin": preserve_skin,
                "lightwrap_strength": lightwrap_strength, "lightwrap_radius": lightwrap_radius,
                "edge_band_radius": edge_band_radius, "premultiply": premultiply,
                "enable_diagnose": enable_diagnose, "diag_ring_width": diag_ring_width,
                "diag_blur_threshold": diag_blur_threshold, "diag_brightness_threshold": diag_brightness_threshold,
                "positive_coords": positive_coords, "negative_coords": negative_coords,
                "pos_bbox": pos_bbox, "normal_bbox": normal_bbox, "text_prompt": text_prompt,
                "external_mask": external_mask, "external_trimap": external_trimap,
                "holdout_mask": holdout_mask, "core_mask": core_mask,
                "sam_model": sam_model, "points_json": points_json, "bbox_json": bbox_json,
                "sam_iterations": sam_iterations, "sam_refine_method": sam_refine_method,
                "sam_edge_radius": sam_edge_radius, "sam_detail_preservation": sam_detail_preservation,
                "sam_edge_contrast": sam_edge_contrast, "sam_multimask_output": sam_multimask_output,
                "sam_mask_index": sam_mask_index, "sam_score_threshold": sam_score_threshold,
                "sam_trimap_dilate": sam_trimap_dilate, "sam_trimap_erode": sam_trimap_erode,
                "sam_batch_mode": sam_batch_mode,
                "sec_model": sec_model if sec_model else _engines.sec_model_choices()[0],
                "sec_text_prompt": sec_text_prompt, "sec_matting_backend": sec_matting_backend,
                "sec_edge_radius": sec_edge_radius, "sec_n_warmup": sec_n_warmup,
                "sec_edge_refine_method": sec_edge_refine_method,
                "bg_model": bg_model if bg_model else _engines.bg_model_choices()[0],
                "bg_threshold": bg_threshold, "bg_invert": bg_invert, "bg_mask_blur": bg_mask_blur,
                "fill_holes_enabled": fill_holes_enabled, "min_region_size": min_region_size,
                "keep_model_loaded": keep_model_loaded, "split_masks": split_masks,
            }, viewer=_viewer)

        with torch.no_grad():
            return self._execute_impl(
                image, segmenter, matter, model, matter_model,
                precision, attention, offload, subject_preset,
                trimap_dilate, trimap_erode, edge_radius,
                individual_objects, tracking_direction, frame_annotation,
                object_id, max_frames_to_track, memory_size, start_frame, end_frame,
                auto_download, seed,
                tta_flip, multiscale, post_refine,
                refine_radius, refine_iterations,
                despill, despill_strength, preserve_skin,
                lightwrap_strength, lightwrap_radius,
                edge_band_radius, premultiply,
                edge_mode, edge_threshold, edge_feather,
                enable_luma_key, luma_mode,
                luma_low, luma_high, luma_gamma,
                luma_falloff, luma_invert, luma_mix,
                enable_advanced_trimap,
                trimap_inner_scale, trimap_outer_scale,
                trimap_smooth, trimap_threshold,
                auto_quality, auto_disambiguate,
                quality_mode,
                enable_diagnose, diag_ring_width,
                diag_blur_threshold, diag_brightness_threshold,
                robust_propagation,
                robust_confidence_threshold,
                robust_reanchor_method,
                robust_blend_alpha,
                positive_coords, negative_coords,
                pos_points, neg_points, pos_bbox, neg_bbox,
                normal_bbox, text_prompt, external_mask,
                external_trimap, holdout_mask, core_mask,
                pipeline, scene_prompts, band_scale, matte_tile,
                temporal_stabilise, matte_overlap, matte_tile_batch,
                split_masks=bool(split_masks), background_plate=background_plate,
                _viewer=_viewer,
            )

    def _execute_engine(self, backend, image, kw, viewer=None):
        """One of the three former matte nodes as a backend (L7.65 P05): its own code with its own arguments
        (`_engines.run_engine`), then the shared finishing stage. No free_vram() here - each engine cleans up as it
        always did (keep_model_loaded is theirs). auto_download is this node's Allow Download for all of them.

        L7.114: on a viewer-driven run the engine's result is kept in the stage cache (the engine is one stage: its
        code is the shipped file, not split), so a finishing setting reruns only the finishing stage."""
        from .._download_policy import allow_downloads
        cache = viewer.get("cache") if viewer else None
        with torch.no_grad(), allow_downloads(bool(kw.get("auto_download"))):
            res = None
            key = None
            if cache is not None:
                key = _engine_cache_key(backend, viewer.get("plate_fp"), kw)
                hit = cache.get(key)
                # a SAM model is an object, not data: reuse only with the very same object
                if hit is not None and hit.get("sam_model") is kw.get("sam_model"):
                    res = _engines.EngineResult(**hit["res"])
                    viewer.setdefault("info", {})["stage_cache"] = {"engine": "reused"}
            if res is None:
                res = _engines.run_engine(backend, image, kw)
                if cache is not None:
                    cache.put(key, {"res": dict(vars(res)), "sam_model": kw.get("sam_model")})
                    viewer.setdefault("info", {})["stage_cache"] = {"engine": "ran"}
            out = _engines.finish(res, image, backend, kw)
            if viewer is not None:
                info = json.loads(out[7])
                info["viewer"] = viewer.get("info", {})
                out = out[:7] + (json.dumps(info, indent=2),) + out[8:]
            return out

    # ------------------------------------------------------------------
    def _execute_picks(self, sel, args, _segment=False):
        """A run driven by the viewer's selection (L7.114): the selection becomes the chosen backend's prompts, a
        preview chunk cuts the plate, and the stage cache is switched on. Then the normal path runs.

        L9.429 wave 3: keyframes on other frames re-prompt the tracker there - in one ONYX session (scene_prompts,
        one object per positive object, re-seeded at each of its keyframes), or, for the cascade / SAM + ViTMatte /
        SeC + MatAnyone2, one run per keyframe segment (_execute_keyframe_segments). ``_segment`` = such a segment's
        run: no keyframe split and no edits (the caller applies the whole selection's edits once)."""
        from . import _stage_cache
        image = args["image"]
        B, H, W = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        sel, _rebased = _picks.rebase_to_range(sel, B)     # L9.547: a preview window that starts at a keyframe
        notes = _picks.check_plate(sel, B, W, H)
        if _rebased:
            notes.append(_rebased)
        start, stop = _picks.frame_range(sel, B)
        backend = str(args.get("backend") or _engines.NATIVE)
        _onyx = backend == _engines.NATIVE and str(args.get("pipeline", "")).strip().lower() == "onyx"
        kf_re = [] if _segment else _picks.reprompt_frames(sel, start, stop)
        # L9.547: the pre-key grade copy (L9.535) is trimmed exactly as the plate is, or _execute_impl's shape check
        # silently dropped the grade on every trimmed / SeC-lead run
        _pg_full = getattr(self, "_pre_graded", None)
        _pg = _pg_full
        if kf_re and not _onyx and backend != _engines.REMOVE_BG:
            return self._execute_keyframe_segments(sel, args, kf_re, start, stop, notes)
        if (start, stop) != (0, B):
            for name in ("image", "external_mask", "external_trimap", "holdout_mask", "core_mask"):
                args[name] = _picks.slice_frames(args.get(name), start, stop, B)
            _pg = _picks.slice_frames(_pg, start, stop, B)
            # L9.577 D6 (owner 2026-12-21: fixed by default): a per-frame plate as long as the clip is trimmed like
            # the image (a 1-frame plate, or any other length, is left as is)
            _bp = args.get("background_plate")
            if isinstance(_bp, torch.Tensor) and _bp.ndim == 4 and int(_bp.shape[0]) == B:
                args["background_plate"] = _picks.slice_frames(_bp, start, stop, B)
            args["start_frame"] = max(0, int(args["start_frame"]) - start)
            if int(args["end_frame"]) >= 0:
                args["end_frame"] = max(0, int(args["end_frame"]) - start)
        pr = _picks.prompts(sel, W, H, frame_offset=start)
        lead_plate = None                     # SeC + MatAnyone2 picked mid-clip: the plate frames before the pick
        kf_info = None
        if not _segment:
            edit_only = [f for f in _picks.keyframes_in(sel, start, stop) if f not in kf_re]
            if edit_only:
                notes.append(f"keyframe{'s' if len(edit_only) > 1 else ''} {', '.join(map(str, edit_only))} "
                             "hold no keep mark (point, box or find stroke on a subject): they only edit their own "
                             "frame and do not re-prompt the tracker")
        # the prompt inputs each backend reads (the ones a selection replaces)
        reads = {
            _engines.NATIVE: ("positive_coords", "negative_coords", "pos_points", "neg_points", "pos_bbox",
                              "neg_bbox", "normal_bbox", "text_prompt", "scene_prompts"),
            _engines.SAM_VITMATTE: ("points_json", "bbox_json", "pos_bbox", "normal_bbox"),
            _engines.SEC_MATANYONE: ("points_json", "bbox_json", "pos_bbox", "normal_bbox", "positive_coords",
                                     "negative_coords", "text_prompt", "sec_text_prompt"),
        }.get(backend, ())

        def _set(v):
            return v is not None and not (isinstance(v, str) and v.strip() in ("", "[]"))

        ignored = [n for n in reads if _set(args.get(n))]
        clear = {"positive_coords": "", "negative_coords": "", "pos_points": "", "neg_points": "",
                 "pos_bbox": None, "neg_bbox": None, "normal_bbox": None, "text_prompt": "", "scene_prompts": ""}
        if backend == _engines.NATIVE:
            args.update(clear)
            args.update(positive_coords=pr.positive_json(), negative_coords=pr.negative_json(), pos_bbox=pr.box,
                        frame_annotation=pr.frame)
            if str(args.get("pipeline", "")).strip().lower() == "onyx" and args.get("external_mask") is not None:
                args["external_mask"] = None             # ONYX reads external_mask as a mask PROMPT
                ignored.append("external_mask")
            first = pr.frame
            # L9.547 P0CUT: the viewer's hero mask / cut parts seed object 1 as a MASK; v1 cut points no longer reach
            # the tracker as negative points (1 click ringed by 14 cuts collapsed SAM to the clicked island)
            _cs = _picks.cut_seed(sel, W, H, start) if (_onyx and not _segment) else None
            if _cs is not None and sel.version == 1:
                args["negative_coords"] = json.dumps([[round(x, 2), round(y, 2)] for x, y in _cs["neg"]]) \
                    if _cs["neg"] else ""
            # L9.547 carry (R4): paint / erase / negative boxes go through the scene so the tracker is seeded with them
            _edits = _onyx and not _segment and pr.has_edits
            # L9.547 owner triage #5: two or more positive objects were flattened into ONE tracker object (all points
            # + the union box), so object 2's box was paired with object 1's point and the two merged / went empty.
            # Each positive object is now its own tracker object (the scene), keyframes or not.
            _multi = _onyx and not _segment and len(_picks.object_frames(sel, start, stop)) > 1
            if _onyx and (kf_re or _edits or _multi):
                # wave 3: one tracker session, each positive object re-seeded at every keyframe it is marked on
                scene, plan = _picks.scene_json(
                    sel, W, H, start, stop - start, direction=str(args.get("tracking_direction") or "forward"),
                    start_frame=int(args.get("start_frame") or 0), max_frames=int(args.get("max_frames_to_track") or 0))
                _all_kf_frames = [k["frame"] for o in scene["objects"] for k in o["keyframes"]]
                if _all_kf_frames:
                    first = min(_all_kf_frames)
                    if first > 0 and str(args.get("tracking_direction")) == "forward":
                        scene["tracking"]["direction"] = "both"
                    args["scene_prompts"] = json.dumps(scene)
                used = sorted({f for fs in plan.values() for f in fs if f != sel.frame})
                if kf_re:
                    kf_info = {"used": used, "how": "onyx: one tracker session, each object re-seeded at its "
                               "keyframes", "objects": {str(k): v for k, v in plan.items()}}
                    notes.append(f"keyframe{'s' if len(used) > 1 else ''} {', '.join(map(str, used))} re-prompt the "
                                 f"tracker (ONYX, {len(plan)} object{'s' if len(plan) != 1 else ''}; each object is "
                                 "tracked from each of its keyframes to the next)")
                if _multi and not kf_re:
                    notes.append(f"{len(plan)} objects are tracked one by one (ONYX, one tracker object each)")
                if _edits:
                    _seed = _picks.seed_edits(sel, W, H, start, stop - start, plan)
                    if _seed:
                        args["_seed_edits"] = _seed
                        notes.append("the paint / erase strokes and negative boxes on the seed frame(s) "
                                     f"{', '.join(str(f + start) for f in sorted({k[1] for k in _seed}))} seed the "
                                     "tracker (the subject as the viewer showed it, with your edits)")
            if _cs is not None:
                _seed = dict(args.get("_seed_edits") or {})
                key = (1, int(_cs["frame"]))
                base = _seed.get(key) or {"pos": _cs["pos"], "neg": _cs["neg"], "boxes": _cs["boxes"],
                                          "strokes": [], "neg_boxes": []}
                _seed[key] = {**base, "hero": _cs["hero"], "cuts": _cs["cuts"]}
                args["_seed_edits"] = _seed
                notes.append("the subject is seeded from the viewer's own pick mask" if _cs["hero"] is not None else
                             f"the subject is seeded as the viewer showed it: subject minus {len(_cs['cuts'])} cut "
                             "part(s), each detected on its own")
            # 2026-12-17: sapiens_seed_to_sam injects the Sapiens2 seed mask even when viewer picks/cuts are active
            _ssm = getattr(self, "_sapiens_seed_mask", None)
            if _onyx and not _segment and isinstance(_ssm, tuple) and len(_ssm) == 2:
                _sf_abs, _sf_mask = _ssm
                _sf_rel = int(_sf_abs) - int(start)
                if 0 <= _sf_rel < (stop - start):
                    _seed = dict(args.get("_seed_edits") or {})
                    key = (1, _sf_rel)
                    base = _seed.get(key) or {"pos": [], "neg": [], "boxes": [], "strokes": [], "neg_boxes": []}
                    _seed[key] = {**base, "hero_tensor": _sf_mask, "keep_point_seed": False}
                    args["_seed_edits"] = _seed
                    notes.append(f"Sapiens2 seed mask injected on frame {_sf_abs} (cuts & keyframes preserved)")
            # L9.547 owner triage #6 + multi-keyframe cuts: take-away points on the pick frame AND any keyframe are
            # tracked as cuts and kept out on every frame (skipping the pick frame only if _cs already owns its cuts)
            _npcs = (_picks.neg_point_cuts_all(sel, W, H, start, stop - start)
                     if (_onyx and not _segment and stop - start > 1) else [])
            for _npc in _npcs:
                if _cs is not None and int(_npc["frame"]) == int(_cs["frame"]):
                    continue
                _seed = dict(args.get("_seed_edits") or {})
                key = (1, int(_npc["frame"]))
                # no other edit on that frame: the subject keeps its point seed, only the cuts are tracked (a mask
                # seed made the pick frame blocky - owner shot, measured)
                base = _seed.get(key) or {"pos": _npc["pos"], "neg": _npc["neg"], "boxes": _npc["boxes"],
                                          "strokes": [], "neg_boxes": [], "keep_point_seed": True}
                _seed[key] = {**base, "cuts": list(base.get("cuts") or []) + _npc["cuts"]}
                args["_seed_edits"] = _seed
                notes.append(f"{len(_npc['cuts'])} take-away point(s) on frame {_npc.get('plate_frame', sel.frame)} "
                             "are tracked as cut part(s) and kept out on every frame (a cut that would swallow the "
                             "subject is dropped; see info.onyx.cut_tracking)")
            if first > 0 and str(args.get("tracking_direction")) == "forward":
                args["tracking_direction"] = "bidirectional"
                notes.append(f"tracking_direction forward -> bidirectional: the subject was picked on frame "
                             f"{sel.frame}, so the frames before it are tracked too")
        elif backend == _engines.SAM_VITMATTE:
            args.update(clear)
            args.update(points_json=pr.points_json(), bbox_json=pr.bbox_json())
            notes.append("SAM + ViTMatte reads the points on every frame (it does not track)")
        elif backend == _engines.SEC_MATANYONE:
            if pr.frame > 0:
                # owner answer 2026-10-28 (Q3): SeC reads its prompts on the clip's first frame, so the clip starts on
                # the pick frame; the frames before it come back empty (padded after the run) and the info says so
                lead = pr.frame
                rendered = int(args["image"].shape[0])
                lead_plate = args["image"][:lead]
                for name in ("image", "external_mask", "external_trimap", "holdout_mask", "core_mask"):
                    args[name] = _picks.slice_frames(args.get(name), lead, rendered, rendered)
                _pg = _picks.slice_frames(_pg, lead, rendered, rendered)
                args["start_frame"] = max(0, int(args["start_frame"]) - lead)
                if int(args["end_frame"]) >= 0:
                    args["end_frame"] = max(0, int(args["end_frame"]) - lead)
                pr = _picks.prompts(sel, W, H, frame_offset=start + lead)
                notes.append(f"SeC + MatAnyone2 starts on the pick frame {sel.frame}: frames {start}-{sel.frame - 1} "
                             "are empty (no subject)")
            args.update(clear)
            args.update(points_json=pr.points_json(), bbox_json=pr.bbox_json(), sec_text_prompt="")
        else:
            notes.append("remove background takes no prompts: the selection only chooses the frames")
            if _picks.keyframes_in(sel, start, stop):
                notes.append("keyframes only edit their own frame here (remove background is not prompted)")
        model_path = _picks_model_path(sel.model)
        if sel.model and not model_path:
            notes.append(f"the viewer's detection model {sel.model} is not on this machine - the node's own "
                         "model choice is used")
        _seed_e = args.pop("_seed_edits", None)
        cache = _stage_cache.get_cache()
        viewer = {
            "cache": cache,
            "plate_fp": _stage_cache.fingerprint(args["image"]) if cache is not None else None,
            "model": model_path,
            "info": {"picks": _picks.summary(sel), "frames": [start, stop], "prompts": {
                "positive": len(pr.positive), "negative": len(pr.negative), "box": pr.box is not None,
                "frame": pr.frame}, "replaced_inputs": ignored, "notes": notes,
                "cache": cache.stats() if cache is not None else "off"},
        }
        if pr.notes:
            notes.extend(pr.notes)                   # v2: negative boxes, strokes, keyframe edits
        if kf_info is not None:
            viewer["info"]["keyframes"] = kf_info
        if _seed_e:
            viewer["seed_edits"] = _seed_e
        edit = (lambda o: o) if _segment else (lambda o: _apply_pick_edits(o, pr, args["image"]))
        self._pre_graded = _pg
        self._acp_window = (int(start), int(stop))       # L9.577: info.clean_plate.segment (clip frames)
        try:
            if lead_plate is None:
                return edit(self._execute_main(**args, picks="", _viewer=viewer))
            viewer["info"]["empty_frames"] = [start, start + int(lead_plate.shape[0])]
            out = edit(self._execute_main(**args, picks="", _viewer=viewer))
        finally:
            self._pre_graded = _pg_full          # keyframe segments each trim the full-length copy again
        return _pad_front(out, lead_plate, premultiply=bool(args.get("premultiply", True)))

    def _execute_keyframe_segments(self, sel, args, kf_re, start, stop, notes):
        """L9.429 wave 3, the cascade / SAM + ViTMatte / SeC + MatAnyone2: one run per keyframe segment. The frames
        from one prompt frame (the pick frame or a keyframe) up to the next are run with THAT frame's marks as the
        prompts (SeC / the tracker restart there, so the keyframe corrects the subject from that frame on); the first
        segment also covers the frames before its prompt frame as a plain run would. The outputs are joined in frame
        order and the whole selection's edits (strokes, negative boxes, keyframe edits) are applied once."""
        image = args["image"]
        B, H, W = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        anchors = sorted({int(sel.frame), *kf_re})
        bounds = [start] + anchors[1:] + [stop]
        outs, segs = [], []
        for i, anchor in enumerate(anchors):
            s0, s1 = bounds[i], bounds[i + 1]
            sub = _picks.segment_selection(sel, anchor, s0, s1 - s0)
            spr = _picks.prompts(sub, W, H, frame_offset=s0)
            if not spr.has_prompt:
                raise ValueError(f"Frame {anchor} of the selection has nothing to start from (no keep point, box or "
                                 "find stroke). Mark the subject there, or remove that keyframe.")
            outs.append(self._execute_picks(sub, dict(args), _segment=True))
            segs.append({"frames": [s0, s1], "prompt_frame": anchor, "positive": len(spr.positive),
                         "negative": len(spr.negative), "box": spr.box is not None})
        out = _join_segments(outs)
        used = [f for f in anchors if f != sel.frame]
        backend = str(args.get("backend") or _engines.NATIVE)
        how = {_engines.SEC_MATANYONE: "SeC + MatAnyone2 restarts on each keyframe",
               _engines.SAM_VITMATTE: "SAM + ViTMatte reads each keyframe's points on the frames up to the next"}.get(
            backend, "the segmenter / tracker restarts on each keyframe")
        kf_notes = [f"keyframe{'s' if len(used) > 1 else ''} {', '.join(map(str, used))} re-prompt the run: {how} "
                    f"({len(segs)} segments; an object not marked on a keyframe is not followed past it)"]
        pr = _picks.prompts(sel, W, H, frame_offset=start)
        try:
            info = json.loads(out[7]) if isinstance(out[7], str) else {}
        except Exception:  # noqa: BLE001
            info = {}
        if isinstance(info, dict):
            v = info.setdefault("viewer", {})
            if isinstance(v, dict):
                v["frames"] = [start, stop]
                v["keyframes"] = {"used": used, "how": how, "segments": segs}
                v["notes"] = list(dict.fromkeys([*(v.get("notes") or []), *kf_notes, *pr.notes]))
                v["picks"] = _picks.summary(sel)
            out = list(out)
            out[7] = json.dumps(info, default=str)
            out = tuple(out)
        image_run = _picks.slice_frames(image, start, stop, B)
        return _apply_pick_edits(out, pr, image_run)

    def _execute_impl(self, image, segmenter, matter, model, matter_model,
                precision, attention, offload, subject_preset,
                trimap_dilate, trimap_erode, edge_radius,
                individual_objects, tracking_direction, frame_annotation,
                object_id, max_frames_to_track, memory_size, start_frame, end_frame,
                auto_download, seed,
                tta_flip=False, multiscale=False, post_refine="none",
                refine_radius=8, refine_iterations=5,
                despill="off", despill_strength=1.0, preserve_skin=True,
                lightwrap_strength=0.0, lightwrap_radius=8,
                edge_band_radius=4, premultiply=True,
                edge_mode="soft", edge_threshold=0.5, edge_feather=0.0,
                enable_luma_key=False, luma_mode="auto",
                luma_low=0.0, luma_high=1.0, luma_gamma=1.0,
                luma_falloff=1.0, luma_invert=False, luma_mix="hint_only",
                enable_advanced_trimap=False,
                trimap_inner_scale=1.0, trimap_outer_scale=1.5,
                trimap_smooth=0.0, trimap_threshold=0.5,
                auto_quality=True, auto_disambiguate=True,
                quality_mode="balanced",
                enable_diagnose=True, diag_ring_width=5,
                diag_blur_threshold=50.0, diag_brightness_threshold=0.15,
                robust_propagation=False,
                robust_confidence_threshold=0.65,
                robust_reanchor_method="blend",
                robust_blend_alpha=0.7,
                positive_coords="", negative_coords="",
                pos_points="", neg_points="", pos_bbox=None, neg_bbox=None,
                normal_bbox=None, text_prompt="", external_mask=None,
                external_trimap=None, holdout_mask=None, core_mask=None,
                pipeline="cascade (legacy)", scene_prompts="",
                band_scale=1.0, matte_tile=1024, temporal_stabilise=True,
                matte_overlap=64, matte_tile_batch=4, split_masks=True, background_plate=None, _viewer=None):
        _plate_note = _multi_note = ""          # L9.39: what info says about the plate / per-object matting
        _plate_warn = ""                        # L9.577 D3 (round 5: never set - another length is an error)
        _acp_res = None                         # L9.577: the auto clean plate of this run (PlateResult)
        _acp_cached = None                      # L9.577: the same, restored from the stage cache
        _mask_notes: list = []                  # L9.261: holdout / core masks resized to the matte (never dropped)

        def _fit_mask(m, hw, what):
            if tuple(m.shape[-2:]) == tuple(hw):
                return m
            _mask_notes.append(f"{what} was {m.shape[-1]}x{m.shape[-2]}, resized to the matte's {hw[1]}x{hw[0]}")
            return torch.nn.functional.interpolate(m.float().unsqueeze(1), size=tuple(hw), mode="bilinear",
                                                   align_corners=False).squeeze(1).clamp(0, 1)
        # Merge slot inputs (positive_coords/negative_coords) with the legacy
        # widget inputs (pos_points/neg_points). Slot wins if both supplied.
        pos_points = positive_coords or pos_points or ""
        neg_points = negative_coords or neg_points or ""
        # Always auto: node infers mode (points/bbox/text/video) from wired inputs and B>1.
        input_mode = "auto"
        segmenter = _normalize_legacy_choice("segmenter", segmenter)
        matter = _normalize_legacy_choice("matter", matter)
        model = _normalize_legacy_choice("weight", model)
        matter_model = _normalize_legacy_choice("weight", matter_model)
        seg_key = _strip_badge(segmenter)
        mat_key = _strip_badge(matter)
        # L9.156: the segmenter the USER chose, before auto routing rewrites seg_key
        _user_seg = seg_key
        _text_grounding: Dict[str, Any] = {}
        _use_onyx = str(pipeline).strip().lower() == "onyx"
        # L7.114: viewer-driven runs only - the stage cache and the detection model the viewer used
        _cache = _viewer.get("cache") if _viewer else None
        _plate_fp = _viewer.get("plate_fp") if _viewer else None
        if _plate_fp and getattr(self, "_pre_grade_sig", None):    # L9.535: a graded run never reuses ungraded stages
            _plate_fp = f"{_plate_fp}|pre_grade:{self._pre_grade_sig}"
        _vstage: Dict[str, str] = {}
        # L9.587 S6: the TRACK (pass-1) stage's cache. Viewer runs keep theirs; a plain run gets the small pass-1
        # cache (C2C_MASKOPS_CACHE_MB, 2 entries, RAM floor + memory guard) for the TRACK stage only, keyed by the
        # exact plate content - a matting / refine / finishing change then reuses the segmentation.
        _tcache, _tplate_fp = _cache, _plate_fp
        if _viewer is None:
            from . import _stage_cache as _sc6
            _tcache = _sc6.get_pass1_cache()
            if _tcache is not None:
                _tplate_fp = "p1:" + _sc6.fast_fingerprint(image)
                if getattr(self, "_pre_grade_sig", None):
                    _tplate_fp = f"{_tplate_fp}|pre_grade:{self._pre_grade_sig}"

        # ── auto_route: pick best segmenter/matter from image stats ────
        # Triggered when user picks "auto" (added to the choices list)
        # OR auto_quality=True AND segmenter="sam3" (default) AND no
        # explicit user choice override.  Heuristic:
        #   text prompt present                  → sam3 (open-vocabulary)
        #   B>1 (video)                          → sec, else sam3
        #   boundary_ambig>0.6 or hair preset    → vitmatte + birefnet
        #   speckle_score>0.5 + B==1             → sam3 (more robust)
        #   else                                 → sam3 (general best)
        #
        # Video goes to SeC first because SAM propagates by APPEARANCE and
        # loses the subject when they turn, are occluded, change costume, or
        # leave frame - and sometimes latches onto the wrong person, which is
        # worse than losing them. SeC carries a concept, so it survives all
        # four. SAM3 stays the fallback: on a short clip with no occlusion it
        # reaches the same answer far faster.
        # Auto-route metadata gets baked into the `info` JSON.
        _auto_routed = False
        _auto_route_reasons: list[str] = []
        _cascade_trail: list = []
        # L7.91: what ran model-free instead of the chosen model, and why (empty = nothing did)
        _model_free: Dict[str, Any] = {}
        # ── auto_best: full cascade (SAM2.1 + SAM3 ensemble → SeC video
        # fallback → BiRefNet salient fallback → trimap → ViTMatte +
        # guided polish + CLAHE pre-stage + motion-blur temporal median).
        _cascade_mode = False
        if not _use_onyx:
            if seg_key == "auto_best":
                _cascade_mode = True
                _auto_routed = True
                _avail0 = _ready_segmenters()
                # Primary: SAM3, or SeC when this is a clip. SAM2.1 is gone -
                # SAM3 supersedes it on every axis this pack uses, including the
                # text prompts SAM2 never had.
                _is_clip = int(getattr(image, "shape", [1])[0]) > 1
                # L9.547 T7a: SeC tracks from a point, box or mask on one frame - never from text alone. A
                # text-only clip goes to SAM 3.1 / SAM 3 (as when SeC was not installed) instead of raising.
                _text_only = bool(str(text_prompt or "").strip()) and not (
                    parse_points(pos_points)[0] or any(parse_points(neg_points))
                    or parse_bbox(pos_bbox) or parse_bbox(normal_bbox))
                if _is_clip and "sec" in _avail0 and not _text_only:
                    seg_key = "sec"
                elif "sam3.1" in _avail0:
                    seg_key = "sam3.1"
                elif "sam3" in _avail0:
                    seg_key = "sam3"
                elif "birefnet" in _avail0:
                    seg_key = "birefnet"
                else:
                    seg_key = next(iter(_avail0), "sam3")
                _auto_route_reasons.append(f"auto_best_primary→{seg_key}")
                # auto_best implies the production-quality bundle.
                auto_quality = True
                enable_advanced_trimap = True
                if mat_key in ("none", ""):
                    mat_key = "auto"
                # post_refine guided polish unless user explicitly chose crf.
                if post_refine == "none":
                    post_refine = "guided"

            if seg_key == "auto":
                _auto_routed = True
                try:
                    from ._auto_quality import analyze_image as _ar_analyze
                    _stats = _ar_analyze(to_bhwc(image))
                except Exception:
                    _stats = {"boundary_ambig": 0.0, "speckle_score": 0.0,
                              "blur_score": 0.0, "lowlight_score": 0.0}
                _avail = _ready_segmenters()
                _has_text = bool(text_prompt and text_prompt.strip())
                _B = int(image.shape[0]) if hasattr(image, "shape") else 1
                if _has_text and "sam3" in _avail:
                    seg_key = "sam3"
                    _auto_route_reasons.append("text_prompt→sam3")
                elif _B > 1 and "sec" in _avail:
                    # Concept tracking, not appearance matching: this is the case
                    # where a subject turns away or passes behind something.
                    seg_key = "sec"
                    _auto_route_reasons.append(f"video(B={_B})→sec (occlusion-robust)")
                elif _B > 1 and ("sam3.1" in _avail or "sam3" in _avail):
                    seg_key = "sam3.1" if "sam3.1" in _avail else "sam3"
                    _auto_route_reasons.append(
                        f"video(B={_B})→{seg_key} (SeC unavailable; appearance "
                        "matching, so expect drift through an occlusion)")
                elif _stats.get("boundary_ambig", 0) > 0.6 and "birefnet" in _avail:
                    seg_key = "birefnet"
                    _auto_route_reasons.append(
                        f"boundary_ambig={_stats['boundary_ambig']:.2f}→birefnet"
                    )
                elif _stats.get("speckle_score", 0) > 0.5 and "sam3" in _avail:
                    seg_key = "sam3"
                    _auto_route_reasons.append(
                        f"speckle={_stats['speckle_score']:.2f}→sam3"
                    )
                else:
                    # General best: prefer sam3.1, then sam3, then first ready.
                    for _pref in ("sam3.1", "sam3", "rmbg", "birefnet"):
                        if _pref in _avail:
                            seg_key = _pref
                            _auto_route_reasons.append(f"default→{_pref}")
                            break
                    else:
                        seg_key = next(iter(_avail), "sam3")
                        _auto_route_reasons.append(f"fallback→{seg_key}")
                logger.info(
                    "[MaskMatting] auto_route picked segmenter=%s (reasons: %s)",
                    seg_key, "; ".join(_auto_route_reasons),
                )

            if mat_key == "auto":
                _auto_routed = True
                _avail_m = set(all_matters().keys())
                # If we used a salient segmenter (birefnet/rmbg) the alpha
                # is already a soft matte → "none". Otherwise ViTMatte wins
                # for hair/fur/cloth; matanyone for video; bgmattingv2 last.
                if seg_key in ("birefnet", "rmbg") or getattr(all_segmenters().get(seg_key), "SOFT_ALPHA", False):
                    # L9.156: the key is rmbg (rmbg2 never matched); L9.429: any backend that returns soft alpha
                    mat_key = "none"
                    _auto_route_reasons.append("salient_seg→matter=none")
                else:
                    try:
                        _B2 = int(image.shape[0]) if hasattr(image, "shape") else 1
                    except Exception:
                        _B2 = 1
                    if _B2 > 1 and "matanyone" in _avail_m:
                        mat_key = "matanyone"
                        _auto_route_reasons.append(f"video(B={_B2})→matanyone")
                    elif "vitmatte" in _avail_m:
                        mat_key = "vitmatte"
                        _auto_route_reasons.append("default→vitmatte")
                    else:
                        mat_key = "none"
                        _auto_route_reasons.append("no_matter_available→none")
                logger.info(
                    "[MaskMatting] auto_route picked matter=%s (reasons: %s)",
                    mat_key, "; ".join(_auto_route_reasons),
                )

        if _viewer and _viewer.get("model") and model == "(auto)" and (_use_onyx or seg_key == "sam3.1"):
            model = _viewer["model"]
        if _use_onyx:
            seg_key = "sam3.1"
            mat_cls = None
            if mat_key == "auto":
                # L9.156: ONYX is a trimap pipeline - auto = the best trimap matter here (it raised "Unknown matter
                # 'auto'" before): ViTMatte when it is registered, else the model-free guided filter
                mat_key = "vitmatte" if get_matter_cls("vitmatte") is not None else "guided_filter"
                _auto_routed = True
                _auto_route_reasons.append(f"onyx: matter auto→{mat_key}")
            if mat_key not in ("none", ""):
                mat_cls = get_matter_cls(mat_key)
                if mat_cls is None:
                    raise ValueError(f"Unknown matter '{mat_key}'.")
            seg_cls = None
        elif seg_key == "none" and external_mask is not None:
            seg_cls = None
            mat_cls = None
            if mat_key == "auto":
                mat_key = "vitmatte" if get_matter_cls("vitmatte") is not None else "guided_filter"
            if mat_key not in ("none", ""):
                mat_cls = get_matter_cls(mat_key)
                if mat_cls is None:
                    raise ValueError(f"Unknown matter '{mat_key}'.")
        else:
            seg_cls = get_segmenter_cls(seg_key)
            if seg_cls is None:
                raise ValueError(f"Unknown segmenter '{seg_key}'. Choices: {list(all_segmenters())}")
            if seg_cls.STATUS != "ready":
                logger.warning("[MaskMatting] segmenter '%s' is %s — attempting anyway.", seg_key, seg_cls.STATUS)
            mat_cls = None
            if mat_key not in ("none", ""):
                mat_cls = get_matter_cls(mat_key)
                if mat_cls is None:
                    raise ValueError(f"Unknown matter '{mat_key}'.")

        try:                                       # L9.262 (CNP-NODES-1 audit): ComfyUI's device first (--cpu, the chosen GPU); torch's own guess only outside ComfyUI
            import comfy.model_management as _mm
            device = str(_mm.get_torch_device())
        except Exception:  # noqa: BLE001
            device = "cuda" if torch.cuda.is_available() else "cpu"
        # L7.97: auto_download (default off) is this node's "Allow Download" - for the presets it always was, and now
        # for the backends' own Hugging Face / torch.hub loads too, which used to fetch weights regardless.
        from .._download_policy import allow_downloads
        _dl = allow_downloads(bool(auto_download))
        _dl.__enter__()
        try:
            img_bhwc = to_bhwc(image)
            B, H, W, _ = img_bhwc.shape
            # L9.535: what the segmenter / matter see (graded copy, or the plate itself when pre_grade_mode = off)
            _pgc = getattr(self, "_pre_graded", None)
            key_bhwc = to_bhwc(_pgc) if isinstance(_pgc, torch.Tensor) and tuple(_pgc.shape[:3]) == \
                tuple(image.shape[:3]) else img_bhwc
            if isinstance(_pgc, torch.Tensor) and key_bhwc is img_bhwc:   # L9.547: reported in info.pre_grade
                getattr(self, "_pre_grade_miss", []).append(f"{tuple(_pgc.shape[:3])} vs {tuple(image.shape[:3])}")
            object_alphas_out: Optional[torch.Tensor] = None
            onyx_pipeline_info: Dict[str, Any] = {}
            onyx_objects_meta: List[Dict[str, Any]] = []

            if _use_onyx:
                from ._onyx_pipeline import LegacyPrompts, run_onyx_pipeline
                onyx = _live.within(_live.onyx(B), run_onyx_pipeline)(
                    key_bhwc,
                    scene_raw=str(scene_prompts or ""),
                    legacy=LegacyPrompts(
                        frame_annotation=int(frame_annotation),
                        tracking_direction=str(tracking_direction),
                        start_frame=int(start_frame),
                        max_frames_to_track=int(max_frames_to_track),
                        positive_coords=str(pos_points or ""),
                        negative_coords=str(neg_points or ""),
                        pos_bbox=pos_bbox,
                        neg_bbox=neg_bbox,
                        normal_bbox=normal_bbox,
                        text_prompt=str(text_prompt or ""),
                    ),
                    matter_key=mat_key,
                    matter_model=matter_model,
                    matter_cls=mat_cls,
                    sam31_model_name=model,
                    device=device,
                    precision=precision,
                    attention=attention,
                    offload=offload,
                    auto_download=bool(auto_download),
                    band_scale=float(band_scale),
                    matte_tile=int(matte_tile),
                    temporal_stabilise=bool(temporal_stabilise),
                    motion_blur_band=bool(getattr(self, "_motion_band", False)),
                    bidirectional_merge=str(getattr(self, "_bidir_merge", "nearest")),
                    object_order=str(getattr(self, "_obj_order", _ONYX_OBJECT_ORDERS[0])),
                    seed_edits=(_viewer or {}).get("seed_edits"),
                    sapiens_pre_matte=getattr(self, "_sapiens_pre_matte", None),
                    hard_edge_band=bool(getattr(self, "_hard_edge", False)),
                    colour_band_matte=bool(getattr(self, "_colour_band", False)),
                    colour_band_opts=getattr(self, "_colour_opts", None),
                    post_refine=str(post_refine),
                    refine_radius=int(refine_radius),
                    refine_iterations=int(refine_iterations),
                    external_mask=external_mask,
                    external_trimap=external_trimap,
                    stage_cache=_tcache,
                    plate_fp=_tplate_fp,
                    stage_cache_track_only=_viewer is None,     # L9.587 S6: a plain run caches pass 1 only
                )
                _vstage.update(onyx.pipeline_info.get("stage_cache", {}))
                key_bhwc = None              # L9.553: the graded copy is only read by the cascade branch below
                mask_t = onyx.mask_coarse
                alpha_t = onyx.alpha_combined
                trimap_t = onyx.trimap_combined
                object_alphas_out = onyx.object_alphas
                if onyx.cut_mask is not None:
                    self._cut_mask = onyx.cut_mask
                score = float(onyx.segmenter_score)
                mode = "onyx"
                auto_q_info = {"enabled": False, "skipped": "onyx pipeline"}
                auto_q_steps_post: list = []
                luma_mask_t = None
                robust_info = {"enabled": False, "skipped": "onyx pipeline"}
                onyx_pipeline_info = onyx.pipeline_info
                # never report SAM 3.1 / the chosen matter when the model-free stand-ins did the work
                if onyx_pipeline_info.get("fallback_from"):
                    seg_key = "classic"
                    _model_free["segmenter"] = {**onyx_pipeline_info["fallback_from"],
                                                "used": onyx_pipeline_info.get("tracker", "")}
                if onyx_pipeline_info.get("matter_fallback"):
                    mat_key = "guided_filter"
                    _model_free["matter"] = dict(onyx_pipeline_info["matter_fallback"])
                onyx_objects_meta = onyx.objects_meta
                # L9.553: the per-object coarse masks and trimaps (one clip-sized tensor each per object) are never read
                # here; dropping the result frees them for the rest of the run
                del onyx
                # L9.376 (owner 2026-11-30): SeC on the same clip + prompts vs ONYX's SAM 3.1 mask - report only
                if getattr(self, "_xcheck", "off") != "off" and B > 1:
                    from .cross_check import sec_against as _sec_against
                    _sec_cls = get_segmenter_cls("sec")
                    _pp, _ = parse_points(pos_points)
                    _na, _nb = parse_points(neg_points)
                    _xb = parse_bbox(pos_bbox) or parse_bbox(normal_bbox)
                    _sec_mode = "auto"
                    if _sec_cls is not None:
                        _sec_mode = self._resolve_mode(
                            "auto", B, has_pts=bool(_pp or _na or _nb), has_bbox=_xb is not None,
                            has_text=bool(str(text_prompt or "").strip()),
                            supports=getattr(_sec_cls, "SUPPORTS_MODES", set()))
                    self._xcheck_report, _xreason = _sec_against(
                        mask_t, _sec_cls, img_bhwc, anchor=int(frame_annotation),
                        init_kwargs=dict(
                            model_name=_resolve_model_choice(
                                "(auto)", getattr(_sec_cls, "MODELS_KEY", "sec"),
                                auto_download=bool(auto_download)) if _sec_cls is not None else None,
                            device=device, precision=precision, attention=attention, offload=offload),
                        segment_kwargs=dict(
                            mode=_sec_mode, positive_points=_pp, negative_points=_na + _nb,
                            bbox=_xb, neg_bbox=parse_bbox(neg_bbox), text_prompt=str(text_prompt or ""),
                            frame_annotation=int(frame_annotation), object_id=int(object_id),
                            max_frames=int(max_frames_to_track), memory_size=int(memory_size),
                            start_frame=int(start_frame), end_frame=int(end_frame),
                            individual_objects=bool(individual_objects),
                            tracking_direction=tracking_direction, seed=int(seed)))
                    _auto_route_reasons.append(_xreason)
                d, e, edge = apply_subject_preset(
                    subject_preset, int(trimap_dilate), int(trimap_erode), int(edge_radius),
                )

            if not _use_onyx:
                # L7.114: TRACK stage behind the stage cache (viewer-driven runs; _cache is None otherwise)
                _s1 = _s2 = _k1 = _k2 = None
                _n_reasons, _n_trail = len(_auto_route_reasons), len(_cascade_trail)
                _n_notes = len(_mask_notes)
                _n_w2 = len((getattr(self, "_w2", None) or {}).get("notes") or [])   # L9.587 S6: wave-2 notes of pass 1
                if seg_cls is None and seg_key == "none" and external_mask is not None:
                    # Direct pre-tracked external mask bypass (cotracker3_patch / sapiens_direct)
                    mask_t = _fit_mask(to_mask(external_mask), (H, W), "external_mask").float().clamp(0, 1)
                    if mask_t.ndim == 2:
                        mask_t = mask_t.unsqueeze(0)
                    if mask_t.shape[0] == 1 and B > 1:
                        mask_t = mask_t.expand(B, H, W).clone()
                    elif mask_t.shape[0] > B:
                        mask_t = mask_t[:B]
                    score = 1.0
                    mode = "external_mask"
                    seg_out = {}
                    auto_q_info = {"enabled": False, "skipped": "external_mask_direct"}
                    luma_mask_t = None
                    robust_info = {"enabled": False, "skipped": "external_mask_direct"}
                    _vstage["track"] = "external"
                    _s1 = {"_bypass": True}
                if _s1 is None and _tcache is not None:
                    from . import _stage_cache as _sc
                    _k1 = _sc.make_key("cascade.track", _tplate_fp, seg_key, model, precision, attention, offload,
                                       _sc.installed(getattr(seg_cls, "MODELS_KEY", "") or ""),
                                       # L9.587 S6: the segmenter's code (a reload / patch is another model) and
                                       # the SeC x SAM 3 cross-check, which rewrites mask_t inside this stage
                                       f"{getattr(seg_cls, '__qualname__', seg_cls)}:"
                                       f"{id(getattr(seg_cls, 'segment', None))}",
                                       f"xcheck:{getattr(self, '_xcheck', 'off')}",
                                       {k: _sc.value_key(v) for k, v in dict(
                        input_mode=input_mode, cascade=_cascade_mode, auto_quality=auto_quality,
                        quality_mode=quality_mode, auto_disambiguate=auto_disambiguate,
                        enable_luma_key=enable_luma_key, luma_mode=luma_mode, luma_low=luma_low, luma_high=luma_high,
                        luma_gamma=luma_gamma, luma_falloff=luma_falloff, luma_invert=luma_invert, luma_mix=luma_mix,
                        pos_points=pos_points, neg_points=neg_points, pos_bbox=pos_bbox, neg_bbox=neg_bbox,
                        normal_bbox=normal_bbox, text_prompt=text_prompt, frame_annotation=frame_annotation,
                        object_id=object_id, max_frames_to_track=max_frames_to_track, memory_size=memory_size,
                        start_frame=start_frame, end_frame=end_frame, individual_objects=individual_objects,
                        tracking_direction=tracking_direction, seed=seed, tta_flip=tta_flip, multiscale=multiscale,
                        robust_propagation=robust_propagation, robust_confidence_threshold=robust_confidence_threshold,
                        robust_reanchor_method=robust_reanchor_method, robust_blend_alpha=robust_blend_alpha,
                        external_mask=external_mask, auto_download=auto_download,
                        w2_crop=(getattr(self, "_w2", None) or {}).get("crop", False),
                        w2_pad=(getattr(self, "_w2", None) or {}).get("pad", 0.15)).items()})
                    _s1 = _tcache.get(_k1)
                if _s1 is None:
                    # ── Auto-Quality: detect hard-case issues + preprocess ─────
                    # Original `img_bhwc` is preserved for matting + preview;
                    # only the segmenter sees the cleaned copy.
                    auto_q_info: Dict[str, Any] = {"enabled": bool(auto_quality)}
                    seg_image = key_bhwc
                    if bool(auto_quality):
                        try:
                            from ._auto_quality import (
                                analyze_image as _analyze,
                                preprocess_for_segmentation as _preproc,
                            )
                            issues = _analyze(key_bhwc)
                            seg_image, pre_steps = _preproc(
                                key_bhwc, issues, quality_mode=quality_mode,
                            )
                            auto_q_info.update({
                                "issues": issues,
                                "pre_steps": pre_steps,
                                "mode": quality_mode,
                            })
                        except Exception as _e:
                            logger.warning("[MaskOps] auto preprocess failed: %s", _e)
                            seg_image = key_bhwc

                    # ── Luma-key pre-stage ────────────────────────────────────
                    luma_mask_t: Optional[torch.Tensor] = None
                    if bool(enable_luma_key):
                        try:
                            keyer = _get_luma_keyer()
                            luma_mask_t, _luma_info = keyer._key_luminance_impl(
                                img_bhwc, luma_mode,
                                float(luma_low), float(luma_high),
                                float(luma_gamma), float(luma_falloff),
                                bool(luma_invert),
                            )
                            # Use as hint when nothing else is wired.
                            if external_mask is None and luma_mix == "hint_only":
                                external_mask = luma_mask_t
                        except Exception as _e:
                            logger.warning("[MaskOps] luma keyer failed: %s", _e)
                            luma_mask_t = None

                    pos_pts, _ = parse_points(pos_points)
                    neg_a, neg_b = parse_points(neg_points)
                    neg_pts = neg_a + neg_b
                    bbox_used = (
                        parse_bbox(pos_bbox)
                        or parse_bbox(normal_bbox)
                    )
                    neg_bbox_used = parse_bbox(neg_bbox)

                    # If a bbox slot is wired but the upstream produced nothing usable,
                    # bail loudly. Silent fallthrough was masking misconfigured editors
                    # (e.g. a PointsMaskEditor with no box drawn whose 'primary_bbox'
                    # output is still connected here).
                    bbox_wired = (pos_bbox is not None) or (normal_bbox is not None)
                    if bbox_wired and bbox_used is None:
                        raise ValueError(
                            "[MaskMatting] A bbox input is connected but no valid box was "
                            "received. Draw a bounding box in the upstream editor "
                            "(or disconnect the bbox link if you only want point/text prompting)."
                        )
                    mode = self._resolve_mode(
                        input_mode, B,
                        has_pts=bool(pos_pts or neg_pts),
                        has_bbox=bbox_used is not None,
                        has_text=bool(text_prompt.strip()),
                        supports=seg_cls.SUPPORTS_MODES,
                    )

                    logger.warning(
                        "[MaskMatting] seg=%s matter=%s mode=%s B=%d  "
                        "pts(+%d/-%d) bbox=%s neg_bbox=%s text=%r model=%r matter_model=%r ext_mask=%s ext_trimap=%s",
                        seg_key, mat_key, mode, B,
                        len(pos_pts), len(neg_pts),
                        bbox_used, neg_bbox_used, (text_prompt or "")[:32],
                        model, matter_model,
                        None if external_mask is None else tuple(external_mask.shape),
                        None if external_trimap is None else tuple(external_trimap.shape),
                    )

                    def _model_free_segmenter(exc: BaseException, wanted: str):
                        """L7.91: the chosen model is not installed (no package / library / weights) -> the model-free
                        segmenter, labelled. Anything else (a bug, a bad prompt) is raised as it was."""
                        from . import _classic
                        if wanted == "classic" or not (_classic.fallback_allowed()
                                                       and _classic.is_missing_model_error(exc)):
                            raise exc
                        _model_free["segmenter"] = {**_classic.describe_fallback(wanted, exc),
                                                    "used": _classic.LABEL_SEGMENT}
                        logger.warning("[MaskOps] segmenter '%s' unavailable (%s) - using the model-free segmenter; "
                                       "the mask is approximate.", wanted, _model_free["segmenter"]["why"][:160])
                        cls_ = get_segmenter_cls("classic")
                        mode_ = self._resolve_mode(
                            input_mode, B, has_pts=bool(pos_pts or neg_pts), has_bbox=bbox_used is not None,
                            has_text=bool(text_prompt.strip()), supports=cls_.SUPPORTS_MODES)
                        return "classic", cls_, cls_(device=device), mode_

                    try:
                        seg_inst = seg_cls(
                            model_name=_resolve_model_choice(model, seg_cls.MODELS_KEY,
                                                             auto_download=bool(auto_download)),
                            device=device, precision=precision,
                            attention=attention, offload=offload,
                        )
                    except Exception as _exc:
                        seg_key, seg_cls, seg_inst, mode = _model_free_segmenter(_exc, seg_key)
                    # Tell the backend whether to use smart pos/neg disambiguation
                    # when SAM returns multiple candidate masks.
                    try:
                        setattr(seg_inst, "auto_disambiguate", bool(auto_disambiguate))
                    except Exception:
                        pass
                    # L9.429: SAM-box crop (opt-in) - the segmenter sees a padded crop around the positive box /
                    # points; the mask is pasted back at the same pixels (_wave2.BoxCropSegmenter)
                    _w2 = getattr(self, "_w2", None) or {}
                    if _w2.get("crop"):
                        _region = None
                        if mode == "video":
                            _w2["notes"].append("sam_box_crop skipped: video tracking (a moving subject leaves a "
                                                "fixed crop)")
                        else:
                            _region = _wave2.crop_region(bbox_used, pos_pts, int(seg_image.shape[2]),
                                                         int(seg_image.shape[1]), _w2.get("pad", 0.15))
                            if _region is None:
                                _w2["notes"].append("sam_box_crop skipped: no positive box or point to crop around "
                                                    "(or the crop is the whole frame)")
                        if _region is not None:
                            seg_inst = _wave2.BoxCropSegmenter(
                                seg_inst, _region, (int(seg_image.shape[1]), int(seg_image.shape[2])))
                            _w2["notes"].append(f"sam_box_crop: segmenter given x{_region[0]}-{_region[2]} "
                                                f"y{_region[1]}-{_region[3]} of {int(seg_image.shape[2])}x"
                                                f"{int(seg_image.shape[1])}, mask pasted back")

                    def _segment_once(img_in: torch.Tensor) -> torch.Tensor:
                        out = seg_inst.segment(
                            img_in, mode=mode,
                            positive_points=pos_pts, negative_points=neg_pts,
                            bbox=bbox_used, neg_bbox=neg_bbox_used,
                            text_prompt=text_prompt,
                            frame_annotation=int(frame_annotation), object_id=int(object_id),
                            max_frames=int(max_frames_to_track), memory_size=int(memory_size),
                            start_frame=int(start_frame), end_frame=int(end_frame),
                            individual_objects=bool(individual_objects),
                            tracking_direction=tracking_direction, seed=int(seed),
                        )
                        return out["mask"].float().clamp(0, 1)

                    # Text-only / text-primary: LocateAnything → SAM bbox refine
                    # runs first (no training). Beats raw SAM text mode on open-vocab.
                    # L9.156: only when the user asked for automatic choice (or for LocateAnything itself) - an
                    # explicitly chosen segmenter (sam3, classic, ...) is what runs, not a 3B detector in front of it.
                    _la_done = False
                    if (text_prompt and text_prompt.strip()
                            and _user_seg in ("auto", "auto_best", "locate_anything")
                            and B == 1 and not pos_pts and not neg_pts
                            and bbox_used is None):
                        _avail_la = _ready_segmenters()
                        m_la, s_la, tr_la = _la_sam_text_grounding(
                            seg_image, text_prompt, _avail_la,
                            device=device, precision=precision,
                            attention=attention, offload=offload,
                            auto_download=bool(auto_download), seed=int(seed),
                        )
                        if m_la is not None and s_la >= 0.20:
                            mask_t = m_la
                            score = s_la
                            _la_done = True
                            _text_grounding = dict(tr_la or {}, replaced=seg_key,
                                                   licence="LocateAnything-3B: NVIDIA License, non-commercial")
                            if tr_la:
                                _cascade_trail.append(tr_la)
                                _auto_route_reasons.append(
                                    f"text_grounding:{tr_la.get('backend', 'la')}({s_la:.2f})")

                    # First pass — also captures score metadata. seg_out starts empty: when
                    # text grounding already produced the mask the segmenter never runs, and
                    # the multi-object matte gate below still reads it.
                    seg_out: dict = {}
                    if not _la_done:
                        def _first_pass() -> dict:
                            return seg_inst.segment(
                                seg_image, mode=mode,
                                positive_points=pos_pts, negative_points=neg_pts,
                                bbox=bbox_used, neg_bbox=neg_bbox_used,
                                text_prompt=text_prompt,
                                frame_annotation=int(frame_annotation), object_id=int(object_id),
                                max_frames=int(max_frames_to_track), memory_size=int(memory_size),
                                start_frame=int(start_frame), end_frame=int(end_frame),
                                individual_objects=bool(individual_objects),
                                tracking_direction=tracking_direction, seed=int(seed),
                            )
                        try:
                            seg_out = _live.within(_live.segmentation(seg_inst, B), _first_pass)()
                        except Exception as _exc:
                            # the backend loads lazily: a missing model shows up here, not at construction
                            seg_key, seg_cls, seg_inst, mode = _model_free_segmenter(_exc, seg_key)
                            seg_out = _live.within(_live.segmentation(seg_inst, B), _first_pass)()
                        mask_t = seg_out["mask"].float().clamp(0, 1)
                        score = float(seg_out.get("score", 1.0))
                        if (getattr(self, "_w2", None) or {}).get("crop") and mode != "video"                                 and not isinstance(seg_inst, _wave2.BoxCropSegmenter)                                 and _model_free.get("segmenter"):
                            self._w2["notes"].append("sam_box_crop: the model-free fallback segmenter ran on the "
                                                     "whole frame (the chosen model is not installed)")

                    # ── auto_best cascade: ensemble + fallback ────────────────
                    # Primary already ran above (SAM3, or SeC on a clip). For
                    # B==1 we also run the other SAM and pick the higher-scoring
                    # mask; if BOTH score below 0.30 we drop to BiRefNet salient.
                    # For B>1 we keep the primary's mask; if its score is below
                    # 0.40 we fall back to SeC, which tracks a CONCEPT rather than
                    # an appearance and so survives the occlusion that usually
                    # caused the low score in the first place.
                    if _cascade_mode:
                        _avail_c = _ready_segmenters()
                        def _run_alt(alt_key: str) -> tuple:
                            alt_cls = get_segmenter_cls(alt_key)
                            if alt_cls is None or alt_cls.STATUS != "ready":
                                return None, 0.0
                            alt_mode = self._resolve_mode(
                                "auto", B,
                                has_pts=bool(pos_pts or neg_pts),
                                has_bbox=bbox_used is not None,
                                has_text=bool(text_prompt.strip()),
                                supports=alt_cls.SUPPORTS_MODES,
                            )
                            try:
                                alt_inst = alt_cls(
                                    model_name=_resolve_model_choice(
                                        "(auto)", alt_cls.MODELS_KEY,
                                        auto_download=bool(auto_download)),
                                    device=device, precision=precision,
                                    attention=attention, offload=offload,
                                )
                                try:
                                    setattr(alt_inst, "auto_disambiguate",
                                            bool(auto_disambiguate))
                                except Exception:
                                    pass
                                alt_out = alt_inst.segment(
                                    seg_image, mode=alt_mode,
                                    positive_points=pos_pts, negative_points=neg_pts,
                                    bbox=bbox_used, neg_bbox=neg_bbox_used,
                                    text_prompt=text_prompt,
                                    frame_annotation=int(frame_annotation),
                                    object_id=int(object_id),
                                    max_frames=int(max_frames_to_track),
                                    memory_size=int(memory_size),
                                    start_frame=int(start_frame),
                                    end_frame=int(end_frame),
                                    individual_objects=bool(individual_objects),
                                    tracking_direction=tracking_direction,
                                    seed=int(seed),
                                )
                                return (alt_out["mask"].float().clamp(0, 1),
                                        float(alt_out.get("score", 0.0)))
                            except Exception as _exc:
                                logger.warning("[MaskMatting] auto_best alt '%s' failed: %s",
                                               alt_key, _exc)
                                return None, 0.0

                        # LocateAnything → SAM: upgrade mask when text prompt + cascade
                        # (skipped if text_grounding already ran as primary).
                        if (text_prompt and text_prompt.strip()
                                and not _la_done and B == 1):
                            m_la, s_la, tr_la = _la_sam_text_grounding(
                                seg_image, text_prompt, _avail_c,
                                device=device, precision=precision,
                                attention=attention, offload=offload,
                                auto_download=bool(auto_download), seed=int(seed),
                            )
                            if m_la is not None and s_la > score:
                                mask_t, score = m_la, s_la
                                if tr_la:
                                    _cascade_trail.append(tr_la)
                                    _auto_route_reasons.append(
                                        f"cascade:{tr_la.get('backend', 'la')}({s_la:.2f})")

                        if B == 1 and "sam3" in _avail_c and seg_key != "sam3":
                            m2, s2 = _run_alt("sam3")
                            _cascade_trail.append({"backend": "sam3", "score": s2})
                            if m2 is not None and m2.shape == mask_t.shape:
                                if s2 > score and s2 >= 0.30:
                                    prev_score = score
                                    mask_t, score = m2, s2
                                    _auto_route_reasons.append(
                                        f"cascade:sam3({s2:.2f})>primary({prev_score:.2f})")
                                elif score >= 0.50 and s2 >= 0.50:
                                    # both confident → union (max) for hair / thin edges.
                                    mask_t = torch.maximum(mask_t, m2.to(mask_t.device))
                                    _auto_route_reasons.append(
                                        f"cascade:union(primary,sam3)")

                        if score < 0.30:
                            if B > 1 and "sec" in _avail_c:
                                m3, s3 = _run_alt("sec")
                                _cascade_trail.append({"backend": "sec", "score": s3})
                                if m3 is not None and m3.shape == mask_t.shape and s3 > score:
                                    mask_t, score = m3, s3
                                    seg_key = "sec"
                                    _auto_route_reasons.append(
                                        f"cascade:fallback→sec({s3:.2f})")
                            elif B == 1 and "birefnet" in _avail_c:
                                m3, s3 = _run_alt("birefnet")
                                _cascade_trail.append({"backend": "birefnet", "score": s3})
                                if m3 is not None and m3.shape == mask_t.shape and s3 > score:
                                    mask_t, score = m3, s3
                                    seg_key = "birefnet"
                                    _auto_route_reasons.append(
                                        f"cascade:fallback→birefnet({s3:.2f})")
                        elif B > 1 and score < 0.40 and "sec" in _avail_c:
                            m3, s3 = _run_alt("sec")
                            _cascade_trail.append({"backend": "sec", "score": s3})
                            if m3 is not None and m3.shape == mask_t.shape and s3 > score:
                                mask_t, score = m3, s3
                                seg_key = "sec"
                                _auto_route_reasons.append(
                                    f"cascade:video_fallback→sec({s3:.2f})")

                        # L9.376 (owner 2026-11-30): SeC AND SAM 3 from the same anchor, compared per frame;
                        # disagreeing frames are flagged (never silent) and the worst is the suggested re-anchor
                        if (getattr(self, "_xcheck", "off") != "off" and B > 1
                                and "sec" in _avail_c and "sam3" in _avail_c):
                            from .cross_check import cross_check as _cross_check
                            ma, _sa = _run_alt("sam3")
                            mb, _sb = _run_alt("sec")
                            if (ma is not None and mb is not None and ma.shape == mb.shape
                                    and ma.ndim == 3 and ma.shape[0] == B):
                                xr = _cross_check(ma.float().cpu(), mb.float().cpu(),
                                                  anchor=int(frame_annotation))
                                mask_t = xr["mask"].to(mask_t.device, mask_t.dtype).reshape(mask_t.shape)
                                self._xcheck_report = {k: v for k, v in xr.items() if k != "mask"}
                                _auto_route_reasons.append(
                                    f"cross_check: agreement {xr['agreement']:.2f}, flagged frames "
                                    f"{xr['flagged'][:12]}{'...' if len(xr['flagged']) > 12 else ''}, "
                                    f"suggested re-anchor {xr['suggested_anchor']}")
                            else:
                                _auto_route_reasons.append("cross_check: skipped (an engine gave no clip mask)")

                    # Optional ensembling — fuse first pass with augmented passes.
                    if bool(multiscale) and bool(tta_flip):
                        fused = _vfx.multiscale_fuse(
                            seg_image, lambda x: _vfx.tta_flip_fuse(x, _segment_once))
                        mask_t = 0.5 * (mask_t + fused.to(mask_t.device))
                    elif bool(tta_flip):
                        fused = _vfx.tta_flip_fuse(seg_image, _segment_once)
                        mask_t = 0.5 * (mask_t + fused.to(mask_t.device))
                    elif bool(multiscale):
                        fused = _vfx.multiscale_fuse(seg_image, _segment_once)
                        mask_t = 0.5 * (mask_t + fused.to(mask_t.device))
                    logger.warning("[MaskMatting] seg done \u2014 mask sum=%.1f score=%.3f shape=%s",
                                   float(mask_t.sum()), score, tuple(mask_t.shape))

                    # ── Robust propagation: confidence-aware re-anchor ────────
                    # Only meaningful for video (B>1) with a single seed frame.
                    robust_info: Dict[str, Any] = {"enabled": bool(robust_propagation)}
                    if bool(robust_propagation) and mask_t.ndim == 3 and mask_t.shape[0] > 1:
                        try:
                            method = str(robust_reanchor_method).lower()
                            conf_thr = float(robust_confidence_threshold)
                            blend_w = float(robust_blend_alpha)
                            src_idx = max(0, min(int(frame_annotation), mask_t.shape[0] - 1))
                            confidences: List[float] = [1.0] * mask_t.shape[0]
                            events: List[Dict[str, Any]] = []
                            last_good = mask_t[src_idx].clone()
                            last_good_idx = src_idx
                            dino = None
                            if method == "dino":
                                try:
                                    dino = DINORelocator(device=device)
                                    dino.encode_reference(seg_image[src_idx], last_good)
                                except Exception as _e:
                                    logger.warning("[MaskOps] dino init failed: %s — falling back to flow", _e)
                                    method = "flow"
                            from ._reanchor import visit_order as _visit_order, is_absent as _is_absent
                            for t, _restart in _visit_order(mask_t.shape[0], src_idx):
                                _ic_check()  # L9.525: Stop button
                                if _restart:                       # L9.378: backward pass starts from the anchor
                                    last_good = mask_t[src_idx].clone()
                                    last_good_idx = src_idx
                                conf = compute_confidence(mask_t[t], last_good)
                                confidences[t] = conf
                                if conf >= conf_thr:
                                    last_good = mask_t[t].clone()
                                    last_good_idx = t
                                    continue
                                # Re-anchor
                                if method == "none":
                                    events.append({"frame": t, "conf": conf, "action": "skip"})
                                    continue
                                if method == "flow":
                                    try:
                                        flow = compute_farneback_flow(
                                            seg_image[last_good_idx], seg_image[t])
                                        warped = flow_warp_reanchor(last_good, flow)
                                        mask_t[t] = warped.to(mask_t.device).clamp(0, 1)
                                        events.append({"frame": t, "conf": conf, "action": "flow"})
                                    except Exception as _e:
                                        events.append({"frame": t, "conf": conf, "action": f"flow_err:{_e}"})
                                elif method == "blend":
                                    try:
                                        flow = compute_farneback_flow(
                                            seg_image[last_good_idx], seg_image[t])
                                        warped = flow_warp_reanchor(last_good, flow).to(mask_t.device)
                                        mask_t[t] = blend_masks(mask_t[t], warped, alpha=blend_w).clamp(0, 1)
                                        events.append({"frame": t, "conf": conf, "action": "blend"})
                                    except Exception as _e:
                                        events.append({"frame": t, "conf": conf, "action": f"blend_err:{_e}"})
                                elif method == "dino" and dino is not None:
                                    try:
                                        x0, y0, x1, y1 = dino.find_best_region(seg_image[t])
                                        if _is_absent(mask_t[t], getattr(dino, "last_score", None),
                                                      getattr(dino, "ref_score", None)):
                                            mask_t[t] = torch.zeros_like(mask_t[t])   # gone: no invented mask
                                            events.append({"frame": t, "conf": conf, "action": "absent",
                                                           "match": round(float(dino.last_score), 4),
                                                           "ref": round(float(dino.ref_score), 4)})
                                            continue
                                        # Re-prompt SAM2 single-frame on this region
                                        alt_out = seg_inst.segment(
                                            seg_image[t:t+1], mode="bbox",
                                            positive_points=[], negative_points=[],
                                            bbox=[x0, y0, x1, y1], neg_bbox=None,
                                            text_prompt="",
                                            frame_annotation=0, object_id=int(object_id),
                                            max_frames=0, memory_size=int(memory_size),
                                            start_frame=0, end_frame=0,
                                            individual_objects=False,
                                            tracking_direction="forward", seed=int(seed),
                                        )
                                        alt_m = alt_out["mask"].float().clamp(0, 1).to(mask_t.device)
                                        if alt_m.ndim == 3 and alt_m.shape[0] >= 1:
                                            mask_t[t] = alt_m[0]
                                        events.append({"frame": t, "conf": conf, "action": "dino",
                                                       "bbox": [x0, y0, x1, y1]})
                                    except Exception as _e:
                                        events.append({"frame": t, "conf": conf, "action": f"dino_err:{_e}"})
                                # Update last_good if re-anchored mask is now consistent.
                                new_conf = compute_confidence(mask_t[t], last_good)
                                if new_conf >= conf_thr:
                                    last_good = mask_t[t].clone()
                                    last_good_idx = t
                            mean_conf = float(sum(confidences) / max(len(confidences), 1))
                            robust_info.update({
                                "method": method,
                                "threshold": conf_thr,
                                "blend_alpha": blend_w,
                                "mean_confidence": mean_conf,
                                "events": events[:64],   # cap for JSON size
                                "n_events": len(events),
                            })
                            if method == "dino":
                                try:
                                    release_dinov2()
                                except Exception:
                                    pass
                        except Exception as _e:
                            logger.warning("[MaskOps] robust_propagation failed: %s", _e)
                            robust_info["error"] = str(_e)

                    if external_mask is not None:
                        em = _fit_mask(to_mask(external_mask), mask_t.shape[-2:], "external_mask")
                        if em.ndim == mask_t.ndim == 3 and em.shape[0] == 1 and mask_t.shape[0] > 1:
                            em = em.expand_as(mask_t)          # one drawn frame applies to the whole clip (M-04)
                        if em.shape != mask_t.shape:
                            _mask_notes.append(f"external_mask has {em.shape[0]} frames but the clip has "
                                               f"{mask_t.shape[0]}: it was NOT applied (give 1 frame or one per "
                                               f"frame)")
                        if em.shape == mask_t.shape:
                            # Skip AND-merge if the external mask is effectively empty
                            # (e.g. an unconfigured SplineMaskEditor with 0 shapes).
                            em_sum = float(em.sum())
                            if em_sum < 1.0:
                                logger.warning(
                                    "[MaskMatting] external_mask is empty (sum=%.1f) \u2014 skipping AND-merge",
                                    em_sum,
                                )
                            else:
                                # logical AND: refine the user's hint
                                mask_t = torch.minimum(mask_t, em.to(mask_t.device, mask_t.dtype))

                    if _tcache is not None:
                        _vstage["track"] = "ran"
                        _tcache.put(_k1, {
                            "mask_t": mask_t, "score": score, "mode": mode, "seg_key": seg_key,
                            "seg_out": {k: seg_out[k] for k in ("object_masks", "object_boxes", "info") if k in seg_out},
                            "auto_q_info": auto_q_info, "luma_mask_t": luma_mask_t, "robust_info": robust_info,
                            "reasons": list(_auto_route_reasons[_n_reasons:]),
                            "trail": list(_cascade_trail[_n_trail:]),
                            "model_free": _model_free.get("segmenter"),
                            # L9.587 S6: the rest this stage writes for info (a hit gives the same info)
                            "text_grounding": dict(_text_grounding), "mask_notes": list(_mask_notes[_n_notes:]),
                            "w2_notes": list(((getattr(self, "_w2", None) or {}).get("notes") or [])[_n_w2:]),
                            "xcheck_report": getattr(self, "_xcheck_report", None)})
                    # Honor offload != "none": free segmenter weights before loading the matte stage
                    if str(offload or "none").lower() != "none":
                        try:
                            if hasattr(seg_inst, "unload"):
                                seg_inst.unload()
                        except Exception:
                            pass
                        free_vram()
                elif not _s1.get("_bypass"):
                    _vstage["track"] = "reused"
                    mask_t, score, mode, seg_key = _s1["mask_t"], _s1["score"], _s1["mode"], _s1["seg_key"]
                    seg_out = dict(_s1["seg_out"])
                    auto_q_info, luma_mask_t = dict(_s1["auto_q_info"]), _s1["luma_mask_t"]
                    robust_info = dict(_s1["robust_info"])
                    _auto_route_reasons.extend(_s1["reasons"])
                    _cascade_trail.extend(_s1["trail"])
                    if _s1["model_free"]:
                        _model_free["segmenter"] = _s1["model_free"]
                    if _s1.get("text_grounding"):
                        _text_grounding = dict(_s1["text_grounding"])
                    _mask_notes.extend(_s1.get("mask_notes") or [])
                    if _s1.get("w2_notes") and isinstance(getattr(self, "_w2", None), dict):
                        self._w2.setdefault("notes", []).extend(_s1["w2_notes"])
                    if _s1.get("xcheck_report") is not None:
                        self._xcheck_report = _s1["xcheck_report"]
                    _live.set_cache_hit(True)                    # L9.587 S6: the HUD's cache_hit

                # L7.114: EDGE stage (trimap + matter) behind the stage cache
                if _cache is not None:
                    _k2 = _sc.make_key("cascade.edge", _k1, mat_key, matter_model,
                                       _sc.installed(getattr(mat_cls, "MODELS_KEY", "") or ""),
                                       {k: _sc.value_key(v) for k, v in dict(
                        subject_preset=subject_preset, trimap_dilate=trimap_dilate, trimap_erode=trimap_erode,
                        edge_radius=edge_radius, enable_advanced_trimap=enable_advanced_trimap,
                        trimap_inner_scale=trimap_inner_scale, trimap_outer_scale=trimap_outer_scale,
                        trimap_smooth=trimap_smooth, trimap_threshold=trimap_threshold,
                        external_trimap=external_trimap, matte_tile=matte_tile, matte_overlap=matte_overlap,
                        matte_tile_batch=matte_tile_batch, memory_size=memory_size, auto_download=auto_download,
                        precision=precision, attention=attention, offload=offload,
                        background_plate=background_plate,
                        **(dict(getattr(self, "_acp", None) or {}))).items()})      # L9.39 / L9.577 (only when on)
                    _s2 = _cache.get(_k2)
                if _s2 is None:
                    # Trimap
                    d, e, edge = apply_subject_preset(subject_preset, int(trimap_dilate), int(trimap_erode), int(edge_radius))
                    if external_trimap is not None:
                        trimap_t = to_mask(external_trimap)
                    elif bool(enable_advanced_trimap):
                        # Edge-aware trimap via the absorbed TrimapGeneratorMEC.
                        try:
                            tg = _get_trimap_advanced()
                            trimap_t, _fg_m, _unk_m = tg.generate(
                                mask_t,
                                edge_radius=int(edge if edge > 0 else 15),
                                inner_erosion=float(trimap_inner_scale),
                                outer_dilation=float(trimap_outer_scale),
                                smooth=float(trimap_smooth),
                                threshold=float(trimap_threshold),
                                image=img_bhwc,
                            )
                        except Exception as _e:
                            logger.warning("[MaskOps] advanced trimap failed (%s) — falling back to simple.", _e)
                            trimap_t = mask_to_trimap(mask_t, dilate=d, erode=e)
                    else:
                        trimap_t = mask_to_trimap(mask_t, dilate=d, erode=e)

                    # Matte
                    if mat_cls is not None:
                        try:
                            mat_inst = mat_cls(
                                model_name=_resolve_model_choice(matter_model, mat_cls.MODELS_KEY,
                                                                 auto_download=bool(auto_download)),
                                device=device, precision=precision,
                                attention=attention, offload=offload,
                            )
                            if getattr(mat_inst, "_model", None) is None and hasattr(mat_inst, "load"):
                                mat_inst.load()        # load now, so a missing model is caught here, not mid-matte
                        except Exception as _exc:
                            from . import _classic
                            if mat_key == "guided_filter" or not (_classic.fallback_allowed()
                                                                  and _classic.is_missing_model_error(_exc)):
                                raise
                            _model_free["matter"] = {**_classic.describe_fallback(mat_key, _exc),
                                                     "used": _classic.LABEL_MATTE}
                            logger.warning("[MaskOps] matter '%s' unavailable (%s) - using the model-free guided "
                                           "filter.", mat_key, _model_free["matter"]["why"][:160])
                            mat_key = "guided_filter"
                            mat_cls = get_matter_cls("guided_filter")
                            mat_inst = mat_cls(device=device)
                        # Multi-object path: activates when the segmenter returns
                        # per-object masks/boxes, B==1, and the backend has matte_multi.
                        # Falls back silently to the single-object path otherwise.
                        obj_masks_raw = seg_out.get("object_masks")  # [N,H,W] or None
                        obj_boxes_raw = seg_out.get("object_boxes", [])
                        use_multi = (
                            isinstance(obj_masks_raw, torch.Tensor)
                            and obj_masks_raw.ndim >= 2
                            and len(obj_boxes_raw) > 0
                            and B == 1
                            and hasattr(mat_inst, "matte_multi")
                        )
                        _vit_kw: Dict[str, Any] = {}
                        if mat_key == "vitmatte":
                            _vit_kw = _vitmatte_tile_kwargs(matte_tile, matte_overlap, matte_tile_batch, device)
                        if mat_key == "bgmattingv2" and background_plate is not None:
                            _vit_kw["background"] = _plate_like(background_plate, img_bhwc)
                            _plate_note = "user plate"
                            _pfn = getattr(self, "_pre_grade_fn", None)
                            if key_bhwc is not img_bhwc and _pfn is not None:
                                # L9.577 D5 (owner 2026-12-21: fixed by default): BGMv2 differences the graded clip,
                                # so the plate is graded with the clip's own grade (per frame in the backend)
                                _vit_kw["background_grade"] = _pfn
                                _plate_note = "user plate (pre-graded like the clip)"
                            # L9.577 round 5: a plate of any other length is an error (backend), no D3 warning
                        elif mat_key == "bgmattingv2" and getattr(self, "_acp", None):
                            # L9.577: the auto clean plate, built from the ungraded clip; the backend grades it per
                            # frame like key_bhwc (N9). Refused: today's synthesis, unchanged.
                            _seg_i = (locals().get("seg_out") or {}).get("info")
                            _src_hdr, _src_rng = to_bhwc_plate(image, img_bhwc)     # L9.655
                            _acp_res = _clean_plate.estimate(
                                img_bhwc, mask_t,
                                grade_fn=(getattr(self, "_pre_grade_fn", None) if key_bhwc is not img_bhwc
                                          else None),
                                tracking=(_seg_i.get("tracking") if isinstance(_seg_i, dict) else None),
                                mode=self._acp["auto_clean_plate"], samples=self._acp["clean_plate_samples"],
                                margin_px=self._acp["clean_plate_margin_px"], fill=self._acp["clean_plate_fill"],
                                device=("cpu" if str(device) == "cpu" else str(device)),
                                segment=getattr(self, "_acp_window", None),
                                colour_src=(None if _src_hdr is img_bhwc else _src_hdr), value_range=_src_rng)
                            del _src_hdr
                            if _acp_res.usable:
                                _vit_kw["background"] = _acp_res.plate
                                _vit_kw["background_frame_ok"] = _acp_res.frame_ok
                                if _acp_res.gains is not None:
                                    _vit_kw["background_gain"] = _acp_res.gains
                                if _acp_res.grade_fn is not None:
                                    _vit_kw["background_grade"] = _acp_res.grade_fn
                                if self._acp["clean_plate_fill"] == _clean_plate.FILLS[1]:
                                    _vit_kw["background_coverage"] = (_acp_res.coverage_n > 0)[None]
                                _plate_note = "auto clean plate"
                            else:
                                _plate_note = ("synthesised from the coarse mask (connect background_plate for a "
                                               "real one)")
                        elif mat_key == "bgmattingv2":
                            _plate_note = "synthesised from the coarse mask (connect background_plate for a real one)"
                        # L9.39: per-object matting needs one frame and a backend with matte_multi; otherwise the
                        # objects are matted together - said in info instead of silently.
                        _n_obj = int(obj_masks_raw.shape[0]) if isinstance(obj_masks_raw, torch.Tensor) and \
                            obj_masks_raw.ndim >= 3 else 0
                        if _n_obj > 1 and not use_multi:
                            _why = ("a video (per-object matting runs on single images)" if B > 1 else
                                    f"the {mat_key} matter has no per-object mode")
                            _multi_note = f"{_n_obj} objects matted as one: {_why}"
                        if use_multi:
                            n_obj = min(int(obj_masks_raw.shape[0]), len(obj_boxes_raw))
                            om_list = [
                                obj_masks_raw[i].unsqueeze(0) for i in range(n_obj)
                            ]
                            boxes = obj_boxes_raw[:n_obj]
                            mat_out = _live.within(_live.matting(mat_inst, B), mat_inst.matte_multi)(
                                key_bhwc, om_list, boxes,
                                edge_radius=edge, memory_size=int(memory_size),
                                **_vit_kw,
                            )
                        else:
                            mat_out = _live.within(_live.matting(mat_inst, B), mat_inst.matte)(
                                key_bhwc, mask_t, trimap=trimap_t,
                                edge_radius=edge, memory_size=int(memory_size),
                                **_vit_kw,
                            )
                        alpha_t = mat_out["alpha"].float().clamp(0, 1)
                        # L9.655: offload != "none" frees the matter too (only the segmenter was unloaded before it)
                        if str(offload or "none").lower() != "none":
                            _unload_matter(mat_inst)
                            mat_inst = None
                        if mat_key == "bgmattingv2" and isinstance(mat_out.get("info"), dict):
                            # L9.625: a too-small frame (empty alpha) is said in info instead of silently.
                            _w = mat_out["info"].get("warning")
                            if _w:
                                _plate_note = f"{_plate_note}; {_w}" if _plate_note else str(_w)
                    else:
                        alpha_t = mask_t
                    if _cache is not None:
                        _vstage["edge"] = "ran"
                        _s2_val = {"trimap_t": trimap_t, "alpha_t": alpha_t, "mat_key": mat_key,
                                   "dee": [d, e, edge], "model_free": _model_free.get("matter"),
                                   "notes": [_plate_note, _multi_note]}
                        if _plate_warn:
                            _s2_val["plate_warn"] = _plate_warn
                        if _acp_res is not None:              # L9.577: the plate rides with the edge stage
                            _s2_val["clean_plate"] = {
                                "plate": _acp_res.plate, "gains": _acp_res.gains, "frame_ok": _acp_res.frame_ok,
                                "coverage": (None if _acp_res.coverage_n is None else _acp_res.coverage_n > 0),
                                "value_range": _acp_res.value_range,
                                "info": dict(_acp_res.info), "previews": dict(_acp_res.previews)}
                        _cache.put(_k2, _s2_val)
                else:
                    _vstage["edge"] = "reused"
                    trimap_t, alpha_t, mat_key = _s2["trimap_t"], _s2["alpha_t"], _s2["mat_key"]
                    d, e, edge = _s2["dee"]
                    _plate_note, _multi_note = _s2.get("notes") or ["", ""]     # L9.39 info, kept with the stage
                    _plate_warn = _s2.get("plate_warn") or ""
                    _cpc = _s2.get("clean_plate")
                    if isinstance(_cpc, dict):                # L9.577: restored with the stage (info.cached)
                        _acp_cached = {"plate": _cpc.get("plate"), "range": _cpc.get("value_range") or (0.0, 1.0),
                                       "previews": dict(_cpc.get("previews") or {}),
                                       "info": {**dict(_cpc.get("info") or {}), "cached": True}}
                    if _s2["model_free"]:
                        _model_free["matter"] = _s2["model_free"]

            # L9.429: boundary-band fusion (opt-in) - the matter's alpha only in a band around the segmenter's edge
            _w2b = getattr(self, "_w2", None) or {}
            if _w2b.get("band") and not _use_onyx:
                if mat_key in ("none", "") or mat_cls is None:
                    _w2b["notes"].append("band_fusion skipped: no matter ran (alpha is the segmenter's mask)")
                elif not (isinstance(mask_t, torch.Tensor) and isinstance(alpha_t, torch.Tensor)
                          and tuple(mask_t.shape) == tuple(alpha_t.shape)):
                    _w2b["notes"].append("band_fusion skipped: mask and alpha differ in shape (per-object matte)")
                else:
                    alpha_t, _band = _wave2.band_fuse(mask_t, alpha_t, _w2b.get("width", 16))
                    _w2b["notes"].append(f"band_fusion: {mat_key} alpha used in a {_w2b.get('width', 16)} px band "
                                         f"({float(_band.mean()) * 100:.1f} % of pixels); inside / outside from "
                                         f"{seg_key}")
            elif _w2b.get("band"):
                _w2b["notes"].append("band_fusion skipped: the ONYX pipeline builds its own edge band")

            # ── VFX post-processing pipeline ─────────────────────────
            # 1. Post refinement (CRF / guided filter).
            if not _use_onyx and post_refine in ("guided", "crf+guided"):
                alpha_t = _vfx.guided_refine(
                    img_bhwc.to(alpha_t.device), alpha_t,
                    radius=int(refine_radius), epsilon=1e-4)
            if not _use_onyx and post_refine in ("crf", "crf+guided"):
                alpha_t = _vfx.crf_refine(
                    img_bhwc.to(alpha_t.device), alpha_t,
                    iterations=int(refine_iterations))
            # 1.5. AUTO-QUALITY post-matting polish (replaces the
            # old 25-widget refine cluster).  Power users who want a
            # full 11-stage refinement chain should connect a
            # MaskRefineMEC node downstream.
            if not _use_onyx:
                auto_q_steps_post: list = []
                if bool(auto_quality):
                    try:
                        from ._auto_quality import polish_alpha as _polish
                        alpha_t = _polish(img_bhwc, alpha_t,
                                           quality_mode=quality_mode)
                        auto_q_steps_post.append(f"polish({quality_mode})")
                    except Exception as _e:
                        logger.warning("[MaskOps] auto polish failed: %s", _e)
                # 1.55. auto_best motion-blur temporal median (B>=3 only).
                if _cascade_mode and alpha_t.ndim == 3 and alpha_t.shape[0] >= 3:
                    try:
                        from ._auto_quality import temporal_alpha_median as _tmed
                        alpha_t = _tmed(alpha_t)
                        auto_q_steps_post.append("temporal_median(3-tap)")
                    except Exception as _e:
                        logger.warning("[MaskOps] temporal median failed: %s", _e)
            # 1.6. Luma-key combine (intersect/union/replace post-segmentation).
            if luma_mask_t is not None and luma_mix in ("intersect", "union", "replace"):
                lm = luma_mask_t.to(alpha_t.device).float().clamp(0, 1)
                if lm.shape[0] != alpha_t.shape[0] and lm.shape[0] == 1:
                    lm = lm.expand_as(alpha_t)
                if lm.shape[-2:] == alpha_t.shape[-2:]:
                    if luma_mix == "intersect":
                        alpha_t = torch.minimum(alpha_t, lm)
                    elif luma_mix == "union":
                        alpha_t = torch.maximum(alpha_t, lm)
                    elif luma_mix == "replace":
                        alpha_t = lm
            # 2a. Final edge treatment (hard binary / feather) FIRST, then core and holdout on top of it, so a
            #     feather can neither re-soften a forced core nor bleed alpha back into a holdout (audit M-05), and
            #     the exclusion wins where holdout and core overlap (M-06). Despill / lightwrap / edge bands below
            #     still read this final alpha.
            if str(edge_mode) not in ("soft", ""):
                alpha_t = _vfx.edge_treatment(
                    alpha_t, str(edge_mode),
                    threshold=float(edge_threshold),
                    feather=float(edge_feather))
            # 2b. Core (forced opaque), then exclusions: what the segmenter carved out of a neg_bbox, and the
            #     holdout (garbage) matte. A_out = max(A, core) * (1 - N): the matter cannot bring an excluded region
            #     back (audit M-01: the trimap made the carved box "unknown" and the matter re-filled it to ~0.56).
            if core_mask is not None:
                cm = _fit_mask(to_mask(core_mask), alpha_t.shape[-2:], "core_mask")
                if cm.shape[-2:] == alpha_t.shape[-2:]:
                    if cm.shape[0] != alpha_t.shape[0] and cm.shape[0] == 1:
                        cm = cm.expand_as(alpha_t)
                    alpha_t = torch.maximum(alpha_t, cm.to(alpha_t.device)).clamp(0, 1)
            _nb = parse_bbox(neg_bbox) if neg_bbox is not None else None
            if _nb is not None:
                excl = _neg_bbox_exclusion(_nb, alpha_t, locals().get("mask_t"))
                if excl is not None:
                    alpha_t = (alpha_t * (1.0 - excl)).clamp(0, 1)
                    _mask_notes.append("neg_bbox: what the segmenter excluded inside the box is kept at alpha 0 "
                                       "after matting")
            if holdout_mask is not None:
                hm = _fit_mask(to_mask(holdout_mask), alpha_t.shape[-2:], "holdout_mask")
                if hm.shape[-2:] == alpha_t.shape[-2:]:
                    if hm.shape[0] != alpha_t.shape[0] and hm.shape[0] == 1:
                        hm = hm.expand_as(alpha_t)
                    alpha_t = (alpha_t * (1.0 - hm.to(alpha_t.device))).clamp(0, 1)
            if object_alphas_out is not None and object_alphas_out.numel() > 0:
                # Same order as the main alpha: core first (max), then the exclusions (multiply), so the holdout wins
                # where they overlap and the core still applies everywhere else (agy review: core was skipped on the
                # object planes whenever a holdout was also connected).
                n_planes = object_alphas_out.shape[0]
                oh, ow = int(object_alphas_out.shape[-2]), int(object_alphas_out.shape[-1])

                def _planes(m):
                    m = to_mask(m).float()
                    if tuple(m.shape[-2:]) != (oh, ow):
                        m = torch.nn.functional.interpolate(m.unsqueeze(1), size=(oh, ow), mode="bilinear",
                                                            align_corners=False).squeeze(1).clamp(0, 1)
                    if m.shape[0] == n_planes:
                        return m.to(object_alphas_out.device)
                    if m.shape[0] == B and n_planes % B == 0:
                        m = m.repeat(n_planes // B, 1, 1)
                    else:
                        m = m[:1].expand(n_planes, oh, ow)
                    return m.contiguous().to(object_alphas_out.device)

                if core_mask is not None:
                    object_alphas_out = torch.maximum(object_alphas_out, _planes(core_mask)).clamp(0, 1)
                if _nb is not None:
                    _ex = _neg_bbox_exclusion(_nb, alpha_t, locals().get("mask_t"))
                    if _ex is not None:
                        object_alphas_out = (object_alphas_out * (1.0 - _planes(_ex))).clamp(0, 1)
                if holdout_mask is not None:
                    object_alphas_out = (object_alphas_out * (1.0 - _planes(holdout_mask))).clamp(0, 1)
            # L9.646: which outputs to build (None = all; see _maskops_need)
            _need = getattr(self, "_need", None)
            _want = lambda i: _wants(_need, i)  # noqa: E731
            # 3. Despill on the source image (using the FINAL alpha as mask).
            # L9.655: the RGB outputs are made from the plate with its own range; img_bhwc stays the 0..1 copy the
            # models and measurements read. An SDR plate gives img_bhwc itself (no copy, same values).
            _rgb, (_lo, _hi) = to_bhwc_plate(image, img_bhwc) \
                if any(_want(i) for i in (2, 8, 9, 18)) else (img_bhwc, (0.0, 1.0))
            if despill != "off" and float(despill_strength) > 0 and not _want(8):
                despilled = _engines.placeholder_like(img_bhwc)          # L9.646: despilled / preview / fg unwired
            elif despill != "off" and float(despill_strength) > 0:
                despilled = _vfx.despill(
                    _rgb.to(alpha_t.device), alpha_t,
                    backing=despill, strength=float(despill_strength),
                    preserve_skin=bool(preserve_skin)).cpu()
            else:
                despilled = _rgb.cpu()       # L9.553: already a private copy (to_bhwc / to_bhwc_plate); no 2nd clip copy
            # 4. Light wrap layer.
            if float(lightwrap_strength) > 0 and _want(9):
                lightwrap = _vfx.lightwrap_layer(
                    _rgb.to(alpha_t.device), alpha_t,
                    bg_color=None, radius=int(lightwrap_radius),
                    strength=float(lightwrap_strength)).cpu()
            else:
                lightwrap = _engines._empty((*alpha_t.shape, 4))   # L9.553: zero view, as the engine path does
            # 5. Edge / inside / outside masks.
            if bool(split_masks) and (_want(10) or _want(11) or _want(12)):
                edge_m, inside_m, outside_m = _vfx.edge_inside_outside(
                    alpha_t, edge_radius=int(edge_band_radius))
                edge_m, inside_m, outside_m = edge_m.cpu(), inside_m.cpu(), outside_m.cpu()
            else:
                # L7.65 P05: split_masks off - three empty outputs that take no memory
                edge_m = inside_m = outside_m = _engines._empty(tuple(alpha_t.shape))

            # Preview = image * alpha (premultiplied) or straight alpha.
            alpha_cpu = alpha_t.cpu()
            _ph_rgb = None
            if bool(premultiply):
                if _want(2) or _want(18):
                    preview = (despilled * alpha_cpu.unsqueeze(-1)).clamp_(_lo, _hi)   # L9.553: in place (same values)
                else:
                    preview = _ph_rgb = _engines.placeholder_like(img_bhwc)      # L9.646: unwired
            elif _want(2):
                preview = despilled.clamp(_lo, _hi)
            else:
                preview = _ph_rgb = _engines.placeholder_like(img_bhwc)
            # L7.65 P05: the premultiplied foreground; with premultiply on it IS the preview (no second copy)
            if bool(premultiply):
                foreground = preview
            elif _want(18):
                foreground = (despilled * alpha_cpu.unsqueeze(-1)).clamp_(_lo, _hi)
            else:
                foreground = _ph_rgb if _ph_rgb is not None else _engines.placeholder_like(img_bhwc)

            # Bbox from alpha (first frame)
            x0, y0, x1, y1 = bbox_from_mask(alpha_cpu[0].numpy())
            bbox_list = [int(x0), int(y0), int(x1), int(y1)]
            bjson = bbox_to_json((x0, y0, x1, y1))

            # 6. Production quality scoring (no GT).
            quality = _vfx.score_quality(img_bhwc, alpha_t.cpu())
            final_score = float(quality["overall"])

            # 7. NEW: failure diagnostics.
            explanation_str = ""
            problem_heatmap = _engines._empty(tuple(alpha_cpu.shape))   # L9.553: replaced (never written) below
            severity_val = 0.0
            suggested = ""
            if bool(enable_diagnose):
                try:
                    explainer = _get_explainer()
                    # L9.429 live: _analyze_impl returns 7 values since L9.174 (timeline + fix preview/report
                    # appended); MaskOps reads the first four - unpacking all of them failed every run
                    explanation_str, problem_heatmap, severity_val, suggested = \
                        explainer._analyze_impl(
                            img_bhwc, alpha_t,
                            int(diag_ring_width),
                            float(diag_blur_threshold),
                            float(diag_brightness_threshold),
                        )[:4]
                    problem_heatmap = (problem_heatmap.cpu().float().clamp(0, 1) if _want(14)
                                       else _engines.placeholder_like(alpha_cpu))   # L9.646: unwired
                    severity_val = float(severity_val)
                except Exception as _e:
                    logger.warning("[MaskOps] diagnose failed: %s", _e)
                    explanation_str = f"diagnose_error: {_e}"

            info_obj = {
                "pipeline": "onyx" if _use_onyx else "cascade (legacy)",
                "segmenter": seg_key,
                "matter": mat_key,
                "model_file": _model_file_name(model, seg_key),  # L9.547: the weight file actually picked
                # L9.156: when text grounding produced the mask, say so (segmenter names what was routed to)
                **({"text_grounding": _text_grounding} if _text_grounding else {}),
                "auto_route": {
                    "applied": bool(_auto_routed),
                    "reasons": _auto_route_reasons,
                    "cascade_mode": bool(_cascade_mode),
                    "cascade_trail": _cascade_trail if _cascade_mode else [],
                },
                "mode": mode,
                "frames": int(B),
                "segmenter_score": score,
                "production_score": final_score,
                "subject_preset": subject_preset,
                # L9.567: ONYX builds its own band (band_scale) and never reads subject_preset / trimap_dilate /
                # trimap_erode / edge_radius / enable_advanced_trimap (_visibility.ONYX_IGNORES): say so instead of
                # numbers that were never used. The cascade reports them as before.
                "trimap": ({"subject_preset": f"{subject_preset} (ignored by onyx)",
                            "note": "ONYX builds its own trimap band (band_scale, or the wired external_trimap); "
                                    "trimap_dilate / trimap_erode / edge_radius / enable_advanced_trimap are not "
                                    "read"} if _use_onyx else
                           {"dilate": d, "erode": e, "edge": edge, "advanced": bool(enable_advanced_trimap)}),
                "vfx": {
                    "tta_flip": bool(tta_flip),
                    "multiscale": bool(multiscale),
                    "post_refine": post_refine,
                    "despill": despill,
                    "despill_strength": float(despill_strength),
                    "lightwrap_strength": float(lightwrap_strength),
                    "premultiply": bool(premultiply),
                },
                "luma_key": {
                    "enabled": bool(enable_luma_key),
                    "mode": luma_mode,
                    "mix": luma_mix,
                },
                "refine": {
                    "enabled": False,
                    "note": "11-stage refinement now lives in MaskRefineMEC; chain it downstream for power-user tweaking.",
                },
                "auto_quality": {
                    **auto_q_info,
                    "post_steps": auto_q_steps_post,
                    "disambiguate": bool(auto_disambiguate),
                },
                "diagnose": {
                    "enabled": bool(enable_diagnose),
                    "severity": float(severity_val),
                    "suggested_method": suggested,
                    "explanation": explanation_str,
                },
                "robust_propagation": robust_info,
                "quality": quality,
            }
            if _use_onyx:
                info_obj["onyx"] = onyx_pipeline_info
                _qc = dict(onyx_pipeline_info.get("qc") or {})  # L9.547 P0CUT: seed fidelity + cut tracking checks
                if onyx_pipeline_info.get("cut_tracking"):
                    _qc["cut_tracking"] = onyx_pipeline_info["cut_tracking"]
                if _qc:
                    info_obj["qc"] = _qc
                info_obj["objects"] = onyx_objects_meta
            if _plate_note:
                info_obj["background_plate"] = _plate_note
            if _plate_warn:
                info_obj["background_plate_warning"] = _plate_warn
            if getattr(self, "_acp", None) is not None:    # L9.577: info.clean_plate is added by execute
                if _acp_res is not None:
                    self._acp_runs.append({"plate": _acp_res.output_image() if _acp_res.usable else None,
                                           "info": dict(_acp_res.info), "previews": dict(_acp_res.previews)})
                elif _acp_cached is not None:
                    _p = _acp_cached.get("plate")
                    self._acp_runs.append({"plate": (_p.clamp(*_acp_cached["range"]).float() if isinstance(_p, torch.Tensor)
                                                     and _acp_cached["info"].get("status") in ("ok", "partial")
                                                     else None),
                                           "info": _acp_cached["info"], "previews": _acp_cached["previews"]})
            if _multi_note:
                info_obj["multi_object"] = _multi_note
            if _mask_notes:
                info_obj["mask_inputs"] = _mask_notes
            # L9.547 XCA #8: the cascade tracker's window left frames empty - said in info (only then: defaults
            # keep the info unchanged)
            _seg_info = (locals().get("seg_out") or {}).get("info")
            _trk = _seg_info.get("tracking") if isinstance(_seg_info, dict) else None
            if isinstance(_trk, dict) and _trk.get("warning"):
                info_obj["tracking"] = _trk
            if _model_free:
                info_obj["approximate"] = True
                info_obj["model_free"] = _model_free
            elif seg_key == "classic" or mat_key == "guided_filter":
                info_obj["approximate"] = True             # picked directly: still a model-free approximation
            # L7.65 P05: which backend ran (the others report it too), and whether the split masks were made
            info_obj["backend"] = _engines.NATIVE
            info_obj["split_masks"] = bool(split_masks)
            # L7.114: what the viewer's selection did (only on viewer-driven runs)
            if _viewer is not None:
                info_obj["viewer"] = {**_viewer.get("info", {}), "stage_cache": dict(_vstage)}
                _cskip = (onyx_pipeline_info or {}).get("seed_cuts_skipped") if _use_onyx else None
                if isinstance(_cskip, dict):            # L9.547 P0CUT review (2): the cuts did not reach the mask
                    info_obj["viewer"]["notes"] = list(info_obj["viewer"].get("notes") or []) + [_cskip["why"]]
            # Output luma-key mask (zeros if not run).
            # L9.646: "not run" = zeros as a stride-0 view (same values, 0 bytes), as lightwrap / edge masks do
            if luma_mask_t is None or not _want(13):
                luma_out = _engines.placeholder_like(alpha_cpu.float())
            else:
                luma_out = luma_mask_t.cpu().float().clamp(0, 1)
                if luma_out.shape != alpha_cpu.shape:
                    luma_out = _engines.placeholder_like(alpha_cpu.float())
            if not _want(17):
                object_alphas_out = _engines.placeholder_like(alpha_cpu.float())
            elif object_alphas_out is None:
                object_alphas_out = alpha_cpu     # L9.646: was .clone() then .clamp() below = two copies; one now
            return (
                mask_t.cpu(),
                alpha_cpu,
                preview,
                trimap_t.cpu(),
                bbox_list,
                bjson,
                final_score,
                json.dumps(info_obj),
                despilled,
                lightwrap,
                edge_m,
                inside_m,
                outside_m,
                luma_out,
                problem_heatmap,
                float(severity_val),
                suggested,
                (object_alphas_out if _engines.is_placeholder(object_alphas_out)
                 else object_alphas_out.cpu().float().clamp(0, 1)),
                foreground,
            )
        finally:
            _dl.__exit__(None, None, None)
            free_vram()


NODE_CLASS_MAPPINGS = {"MaskOpsMEC": MaskOpsMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"MaskOpsMEC": "Mask + Matting"}
