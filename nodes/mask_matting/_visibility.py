"""Which of MaskOps' 68 widgets are worth showing right now.

THE PROBLEM. MaskOpsMEC exposes 68 parameters. Most of them belong to one
backend or one optional feature, so on any given setup the large majority do
nothing — but they all sit on the node looking like they do. That is worse
than clutter: a control that is visible and ignored teaches you the wrong
thing about what the node does, and then you spend an afternoon adjusting
`trimap_dilate` on a matter that has no trimap.

Measured at default settings, not estimated: of the node's 71 parameters,
SAM3.1 + ViTMatte puts 46 on screen and BiRefNet + ViTMatte 39, rising to 57
once the luma key, despill and a hard edge are switched on. Every optional
feature group stays folded until its own switch is on. Not a dozen — the core
set plus the feature switches is already about forty — but the ones left all
do something.

TWO KINDS OF RULE, because there are two reasons a widget is irrelevant:

  BACKEND    `trimap_dilate` exists for ViTMatte and nothing else. The
             backends already declare what they read in their own PARAMS, so
             this reads the registry rather than keeping a second list —
             a second list is how the folder incrementer's loader table went
             stale.

  TOGGLE     `luma_low` only matters while `enable_luma_key` is on. That is
             not backend knowledge, it is a feature switch, so it is declared
             here in one table.

WHAT IS NEVER HIDDEN. Anything carrying data — image, external_mask,
holdout_mask — and anything a hidden widget would silently change the meaning
of. Hiding a socket that is WIRED would leave the user with a connection they
cannot see; the rule is that sockets stay, only widgets fold away.
"""

from __future__ import annotations

from typing import Any, Dict, List

#: Widgets that are always on screen: the picture, the two model pickers, and
#: the controls that decide what the other rules do.
ALWAYS = (
    "image", "segmenter", "matter", "model", "matter_model",
    "edge_mode", "edge_radius", "subject_preset",
    "auto_quality", "post_refine", "despill",
    "enable_luma_key", "enable_advanced_trimap", "enable_diagnose",
    "robust_propagation", "auto_download", "seed",
    # which pipeline runs decides what everything else means
    "pipeline",
    # L7.65 P05: which backend makes the matte (segment + matte or one of the former matte nodes)
    "backend",
    # L9.428 wave 1: what alpha / binary_mask carry (every backend, every pipeline)
    "output_mode",
    # L9.429 wave 2 switches (cascade only; their amounts fold in FEATURE + TOGGLES)
    "sam_box_crop", "band_fusion",
    # 2026-12-14 4-step (Neon spec): pass 2 protect + pass 4 finish, every backend / pipeline; folded behind the
    # node's "More" bar in their sections (node._SECTIONS "Protect / Subtract" / "Finish & Comp")
    "exclude_text", "finish_mode", "comp_mask_expand", "comp_mask_feather",
)

#: Pipeline-level widgets: they belong to the NODE, not to a backend, so no
#: segmenter will ever name them in PARAMS. They have to be listed somewhere
#: or they can never be shown at all — which is the bug this tuple fixes:
#: every one of these had a TOGGLES entry and no way into the candidate set,
#: so turning on `enable_luma_key` revealed nothing and the feature looked
#: broken. A TOGGLES entry RESTRICTS when a widget is shown; it never grants.
FEATURE = (
    # 2026-12-14 4-step: pass 2 protect amounts (gated on exclude_text in TOGGLES)
    "exclude_mode", "exclude_indices", "exclude_threshold", "exclude_expand", "exclude_fill_holes",
    "extend_left", "extend_right", "extend_up", "extend_down",          # gated on finish_mode in TOGGLES
    # colour / compositing stage
    "despill_strength", "preserve_skin",
    "lightwrap_strength", "lightwrap_radius",
    "edge_band_radius", "premultiply",
    "edge_threshold", "edge_feather",
    # accuracy stage
    "tta_flip", "multiscale",
    "refine_radius", "refine_iterations",
    "quality_mode", "auto_disambiguate",
    # trimap stage
    "trimap_dilate", "trimap_erode",
    "trimap_inner_scale", "trimap_outer_scale",
    "trimap_smooth", "trimap_threshold",
    # luma-key pre-stage
    "luma_mode", "luma_low", "luma_high", "luma_gamma",
    "luma_falloff", "luma_invert", "luma_mix",
    # diagnostics
    "diag_ring_width", "diag_blur_threshold", "diag_brightness_threshold",
    # robust propagation
    "robust_confidence_threshold", "robust_reanchor_method",
    "robust_blend_alpha",
    # runtime
    "precision", "attention", "offload",
    # the ONYX pipeline's own controls (gated on `pipeline` in TOGGLES)
    "scene_prompts", "band_scale", "matte_tile", "temporal_stabilise", "motion_blur_band",
    "hard_edge_band",                 # L9.547 carry: ONYX's trimap only
    "colour_band_matte",              # L9.550: ONYX's edge stage only
    "colour_parts", "colour_band_strength",   # L9.602: shown while colour_band_matte is on (TOGGLES)
    # L9.577: auto clean plate (the sub-options are shown only while auto_clean_plate is not off, TOGGLES)
    "auto_clean_plate", "clean_plate_samples", "clean_plate_margin_px", "clean_plate_fill",
    # L7.147: read only by the ONYX call (node.py -> run_onyx: tracking merge + object_alphas order)
    "bidirectional_merge", "object_order",
    # ViTMatte cascade tiling (gated on matter + pipeline in tiling_visible)
    "matte_overlap", "matte_tile_batch",
    # L7.65 P05: whether the edge / inside / outside masks are made (every backend)
    "split_masks",
    "sam_box_crop_pad", "band_fusion_width",   # L9.429: shown while their switch is on
    # L9.530 a: temporal-guided refine runs on the finished outputs of every pipeline / backend (trimap_band_px is
    # always shown until the front end watches refine_mode as a switch)
    "refine_mode", "trimap_band_px",
    "anchors",   # L9.530 d: multi-keyframe re-anchor JSON (every tracker)
    "temporal_smooth", "smooth_strength",   # L9.530 b: flow-warped alpha EMA (every pipeline)
    "fg_decontam", "fg_despill_strength",   # L9.530 c: clean_foreground decontamination (every pipeline)
    "pre_grade_mode", "pre_lift", "pre_gamma", "pre_gain", "pre_saturation",   # L9.535: pre-key grade (every pipeline)
    # L9.536: paint-once propagate + interface band (always shown until the front end watches them)
    "propagate_mode", "interface_band_px", "interface_feather_px",
    "min_blob_px", "keep_largest_n", "max_hole_px",   # L9.547 S2: anti-speck stack (every pipeline)
    "temporal_median", "edge_snap", "chroma_guard",   # L9.547 S3: anti-bleed stack (every pipeline)
    # L9.560: Sapiens2 body-part ID layers (every pipeline). Not gated in TOGGLES: js/mask_visibility.js would have to
    # list part_layers as a refresh switch (front end = Neon); they sit folded in their own section instead.
    "part_layers", "part_select", "part_apply", "cryptomatte_path",
    "geometry_layers", "geometry_model",              # L9.560 slice 2: Sapiens2 normals / pointmap (same rule)
    # L9.662: added to the node by 3230767 without an entry here, so no combination could ever show them. Not gated
    # on part_layers: sapiens_pipeline = cotracker3_patch runs without it. They sit folded in the same section.
    "sapiens_pipeline", "sapiens_op",
)

#: pipeline="onyx" is ONE fixed pipeline - a SAM 3.1 video session, a trimap
#: whose band follows the resolution, tiled ViTMatte - so the cascade's own
#: machinery reads nothing there: the segmenter picker, the accuracy stages,
#: the luma pre-key, the pixel-sized trimap knobs, the re-anchoring. Showing
#: them teaches that they matter. The front-end drops these while ONYX is on.
ONYX_IGNORES = (
    "segmenter", "tta_flip", "multiscale",
    "auto_quality", "quality_mode", "auto_disambiguate",
    "robust_propagation", "robust_confidence_threshold",
    "robust_reanchor_method", "robust_blend_alpha",
    "enable_luma_key", "luma_mode", "luma_low", "luma_high", "luma_gamma",
    "luma_falloff", "luma_invert", "luma_mix",
    "enable_advanced_trimap", "trimap_inner_scale", "trimap_outer_scale",
    "trimap_smooth", "trimap_threshold",
    "trimap_dilate", "trimap_erode", "edge_radius", "subject_preset",
    "individual_objects", "object_id", "memory_size", "end_frame",
    "sam_box_crop", "sam_box_crop_pad", "band_fusion", "band_fusion_width",   # L9.429: cascade-only fusions
)
#: ...and what it DOES read beyond the core: the single-object shorthand
#: (legacy prompt sockets + the tracking window) used when scene_prompts is
#: empty.
ONYX_KEEPS = (
    "frame_annotation", "tracking_direction", "start_frame", "max_frames_to_track",
    "text_prompt", "positive_coords", "negative_coords",
    "anchor_frame_auto",              # 2026-11-30: ONYX reads frame_annotation, so the auto anchor applies too
    "video_cross_check",              # 2026-11-30 owner: ONYX runs SeC alongside and reports disagreement
    # L9.567: the Sapiens2 part / geometry pass (L9.560, MaskOps finishing stack, every pipeline) drops its model
    # when this is off; on ONYX it sat in no list (always / feature / keeps / ignores), so it was never shown there.
    # Also an engine read (ENGINE_READS): BACKEND_ONLY leaves ONYX_KEEPS out, so it is not folded as engine-only.
    "keep_model_loaded",
)
_ONYX_ONLY = ("scene_prompts", "band_scale", "temporal_stabilise", "motion_blur_band",
              "bidirectional_merge", "object_order", "hard_edge_band", "colour_band_matte")   # L7.147; L9.547 carry; L9.550

#: The simple trimap pair belongs to the MATTER that builds a trimap: ViTMatte names both in its PARAMS, RVM
#: and the salient matters name neither. Listing them in FEATURE (every pair) put them on screen for RVM,
#: visible and ignored - the exact failure this module exists to stop (tests/test_mask_visibility.py,
#: "trimap widget only appears for a matter that uses one"). They reach the candidate set through the
#: matter's PARAMS instead; the served spec omits them from "feature" so the front-end agrees.
TRIMAP_WIDGETS = frozenset({"trimap_dilate", "trimap_erode"})

#: ViTMatte tile controls — matte_tile on ONYX and cascade+vitmatte; overlap/batch
#: cascade+vitmatte only (ONYX tiling is internal to _onyx_pipeline).
_VITMATTE_TILE_WIDGETS = frozenset({"matte_tile", "matte_overlap", "matte_tile_batch"})
_CASCADE_VITMATTE_TILE = frozenset({"matte_overlap", "matte_tile_batch"})

#: Inputs that take data down a wire. Never folded away: a hidden socket that
#: is wired is a connection the user cannot see or undo.
SOCKETS = (
    "image", "external_mask", "external_trimap", "holdout_mask", "core_mask",
    "pos_bbox", "neg_bbox", "normal_bbox",
    "sam_model",
    "background_plate",      # L9.39: BackgroundMattingV2's clean plate (read only by that matter)
    "exclude_mask",          # 2026-12-14 4-step: pass 2's wired protect mask
)

#: widget -> the switch that has to be on for it to matter.
#: `(widget, value)` means "visible while that widget is not this value".
TOGGLES: Dict[str, Any] = {
    "luma_mode": "enable_luma_key",
    "luma_low": "enable_luma_key",
    "luma_high": "enable_luma_key",
    "luma_gamma": "enable_luma_key",
    "luma_falloff": "enable_luma_key",
    "luma_invert": "enable_luma_key",
    "luma_mix": "enable_luma_key",

    "trimap_inner_scale": "enable_advanced_trimap",
    "trimap_outer_scale": "enable_advanced_trimap",
    "trimap_smooth": "enable_advanced_trimap",
    "trimap_threshold": "enable_advanced_trimap",

    "diag_ring_width": "enable_diagnose",
    "diag_blur_threshold": "enable_diagnose",
    "diag_brightness_threshold": "enable_diagnose",

    "robust_confidence_threshold": "robust_propagation",
    "robust_reanchor_method": "robust_propagation",
    "robust_blend_alpha": "robust_propagation",

    "quality_mode": "auto_quality",
    "auto_disambiguate": "auto_quality",

    "refine_radius": ("post_refine", "none"),
    # CRF only (node.py:1987): the guided filter has no iterations (A28, PARAM_CNP_A.md MaskOps note)
    "refine_iterations": ("post_refine", ["none", "guided"]),

    # The widget's off-value is "off", not "none" — gating on the wrong
    # string kept these on screen permanently, which looked like the rule
    # was not running at all.
    "despill_strength": ("despill", "off"),
    "preserve_skin": ("despill", "off"),

    # Light wrap is NOT part of despill: you can wrap without decontaminating
    # and frequently want to. It gates on its own strength being non-zero.
    "lightwrap_radius": "lightwrap_strength",

    # The hard/feather controls only mean something once a mode is chosen.
    "edge_threshold": ("edge_mode", "soft"),
    "edge_feather": ("edge_mode", "soft"),

    # ONYX's own controls read nothing on the legacy cascade.
    "scene_prompts": ("pipeline", "cascade (legacy)"),
    "motion_blur_band": ("pipeline", "cascade (legacy)"),     # L9.381: ONYX's trimap only
    "hard_edge_band": ("pipeline", "cascade (legacy)"),       # L9.547 carry: ONYX's trimap only
    "colour_band_matte": ("pipeline", "cascade (legacy)"),    # L9.550: ONYX's edge stage only
    "colour_parts": "colour_band_matte",                      # L9.602: read only while the colour band matte is on
    "colour_band_strength": "colour_band_matte",              # L9.602
    # L9.577: the auto clean plate's options matter only while it is on
    **dict.fromkeys(("clean_plate_samples", "clean_plate_margin_px", "clean_plate_fill"), ("auto_clean_plate", "off")),
    "band_scale": ("pipeline", "cascade (legacy)"),
    "temporal_stabilise": ("pipeline", "cascade (legacy)"),
    # L7.147: only run_onyx reads these (the cascade never merges two passes or packs object_alphas). Not gated on
    # tracking_direction: a scene_prompts JSON can ask for both-way tracking on its own.
    "bidirectional_merge": ("pipeline", "cascade (legacy)"),
    "object_order": ("pipeline", "cascade (legacy)"),

    # 2026-12-14 4-step: the protect amounts matter once exclude_text names something (the Studio Window shows them
    # always; a wired exclude_mask with empty text uses their values too)
    **dict.fromkeys(("exclude_mode", "exclude_indices", "exclude_threshold", "exclude_expand", "exclude_fill_holes"),
                    ("exclude_text", "")),
    # the directional extend shows once a finish_mode is picked (it also runs on auto when set, e.g. from the Studio)
    **dict.fromkeys(("extend_left", "extend_right", "extend_up", "extend_down"), ("finish_mode", "auto")),
    "smooth_strength": ("temporal_smooth", "off"),        # L9.530 b: the EMA weight matters once smoothing is on
    "fg_despill_strength": ("fg_decontam", "off"),        # L9.530 c: shown once decontamination is on
    # L9.535: lift/gamma/gain/saturation are read by manual + auto_plus_manual (shown once a grade mode is on)
    **dict.fromkeys(("pre_lift", "pre_gamma", "pre_gain", "pre_saturation"),
                     ("pre_grade_mode", ["off", "auto_clip_normalize"])),   # L9.547: auto ignores them
    "sam_box_crop_pad": ("sam_box_crop", "off"),          # L9.429
    "band_fusion_width": ("band_fusion", "off"),          # L9.429
}

#: `edge_band_radius` and `premultiply` are deliberately NOT toggled: the
#: edge/inside/outside outputs and the preview are produced on every run, so
#: both always do something.

#: Widgets a segmenter reads that its PARAMS may not name, because they are
#: about the CLIP rather than the prompt. Any backend that needs the whole
#: clip (NEEDS_VIDEO) gets the tracking window.
VIDEO_WINDOW = (
    "frame_annotation", "object_id", "memory_size", "max_frames_to_track",
    "start_frame", "end_frame", "tracking_direction", "individual_objects",
    "robust_propagation",
    "anchor_frame_auto", "video_cross_check",    # 2026-11-30 appends (L9.375 / L9.376); cascade swaps, ONYX reports
)

#: The prompt widgets, and which mode each belongs to. A backend that cannot
#: take text should not show a text box: typing in it and getting nothing is
#: the single most confusing thing this node can do.
BY_MODE = {
    "text": ("text_prompt",),
    "points": ("positive_coords", "negative_coords"),
    "bbox": ("pos_bbox", "neg_bbox"),
}


#: A backend's PARAMS names the kwargs ITS OWN `segment()` takes, which is not
#: the same vocabulary as MaskOps' widget names — `positive_points` is the
#: backend's word for what the node calls `pos_points`, and `bbox` covers three
#: separate widgets. Reusing PARAMS directly added names that matched no widget
#: and therefore did nothing, silently. This translates; PARAMS keeps its
#: existing meaning rather than every backend growing a second list to go
#: stale.
PARAM_TO_WIDGET: Dict[str, tuple] = {
    # Only the *_coords pair are real widgets; pos_points / neg_points are
    # legacy kwargs on the implementation and appear on no node.
    "positive_points": ("positive_coords",),
    "negative_points": ("negative_coords",),
    "bbox": ("pos_bbox", "neg_bbox", "normal_bbox"),
    "max_frames": ("max_frames_to_track",),
    "text": ("text_prompt",),
    "prompt": ("text_prompt",),
}

#: Backend params that are real, are used, and deliberately have NO widget —
#: they are computed or fixed by the node. Listed so that a NEW param arriving
#: from a new backend fails the parity test loudly instead of being dropped on
#: the floor, which is how `positive_points` went unnoticed.
NOT_EXPOSED = frozenset({
    "multimask",         # node always takes the best mask
    "matte_resolution",  # follows the image
    "downsample_ratio",  # RVM picks from the frame size
    "recurrent_state",   # carried internally between frames
    "warmup_frames",     # MatAnyone, fixed
    "box_threshold", "text_threshold",   # locate_anything, fixed
})


# ── L7.65 P05: the three former matte nodes as backends ─────────────────────
# What each backend reads. With backend = segment + matte everything above
# applies. With one of the other three, the segmenter / matter machinery reads
# nothing: the engine reads its own controls (ENGINE_READS) and the finishing
# stage every backend shares (FINISHING). Controls only an engine reads
# (BACKEND_ONLY) never show for segment + matte. The spec serves these tables
# and js/mask_visibility.js applies them as they are (no sections, no new UI):
# the node's next UI is a separate, viewer-first design (owner 2026-10-15).
from ._engines import NATIVE, REMOVE_BG, SAM_VITMATTE, SEC_MATANYONE, is_engine  # noqa: E402

FINISHING = (
    "backend", "edge_mode", "edge_threshold", "edge_feather", "despill", "despill_strength",
    "preserve_skin", "lightwrap_strength", "lightwrap_radius", "edge_band_radius", "split_masks",
    "enable_diagnose", "diag_ring_width", "diag_blur_threshold", "diag_brightness_threshold",
    "auto_download", "output_mode",
)
ENGINE_READS: Dict[str, tuple] = {
    SAM_VITMATTE: ("sam_model_name", "subject_preset", "points_json", "bbox_json", "sam_iterations", "sam_refine_method",
                   "sam_edge_radius", "sam_detail_preservation", "sam_edge_contrast", "sam_multimask_output",
                   "sam_mask_index", "sam_score_threshold", "sam_trimap_dilate", "sam_trimap_erode",
                   "sam_batch_mode", "fill_holes_enabled", "min_region_size"),
    SEC_MATANYONE: ("sec_model", "sec_text_prompt", "points_json", "bbox_json", "sec_matting_backend",
                    "sec_edge_radius", "sec_n_warmup", "sec_edge_refine_method", "precision",
                    "fill_holes_enabled", "min_region_size", "keep_model_loaded"),
    REMOVE_BG: ("bg_model", "bg_threshold", "bg_invert", "bg_mask_blur", "keep_model_loaded", "premultiply"),
}
# L9.567: minus ONYX_KEEPS too - keep_model_loaded is an engine read AND read on segment + matte (the Sapiens2
# finishing pass), so it is not engine-only
BACKEND_ONLY = (frozenset(n for reads in ENGINE_READS.values() for n in reads) - set(ALWAYS) - set(FEATURE)
                - set(ONYX_KEEPS))

#: L7.114: written by the viewer on the node (js/c2c_viewer/), never shown as a row while the viewer is on; with
#: C2C_VIEWER=0 the front end shows it as a plain text box (reachable either way).
VIEWER = ("picks",)


def _engine_visible(backend: str, values: Dict[str, Any]) -> List[str]:
    cand = set(SOCKETS) | set(FINISHING) | set(ENGINE_READS.get(backend, ()))
    return sorted(n for n in cand if n in SOCKETS or toggle_allows(n, values))


def _widgets_of(params) -> set:
    """Translate a backend's PARAMS into MaskOps widget names."""
    out = set()
    for name in params or ():
        if name in PARAM_TO_WIDGET:
            out.update(PARAM_TO_WIDGET[name])
        elif name not in NOT_EXPOSED:
            out.add(name)
    return out


def _seg_classes() -> Dict[str, type]:
    try:
        from .segmenters import all_segmenters
        return all_segmenters()
    except Exception:  # noqa: BLE001 - a registry that will not load is not fatal
        return {}


def _mat_classes() -> Dict[str, type]:
    try:
        from .matters import all_matters
        return all_matters()
    except Exception:  # noqa: BLE001
        return {}


def widgets_for(segmenter: str, matter: str) -> List[str]:
    """Every widget worth showing for this pair, ignoring toggles.

    PARAMS of None means the backend has not said, and the honest answer
    there is to show everything rather than hide a control that might matter.
    An empty tuple is a real declaration - "reads nothing extra" - and shows
    the core only. Collapsing the two would make silence look like a claim.
    """
    out = set(ALWAYS) | set(SOCKETS) | (set(FEATURE) - TRIMAP_WIDGETS)

    seg = _seg_classes().get(segmenter)
    if seg is None:
        return sorted(out)                       # unknown: show the core only
    declared = getattr(seg, "PARAMS", None)
    if declared is None:
        return ["*"]          # has not said: show everything, and say why
    out.update(_widgets_of(declared))
    for mode, names in BY_MODE.items():
        if mode in (getattr(seg, "SUPPORTS_MODES", set()) or set()):
            out.update(names)
    if getattr(seg, "NEEDS_VIDEO", False):
        out.update(VIDEO_WINDOW)

    mat = _mat_classes().get(matter)
    if mat is not None:
        mdec = getattr(mat, "PARAMS", None)
        if mdec is None:
            return ["*"]
        out.update(_widgets_of(mdec))
    return sorted(out)


def tiling_visible(name: str, matter: str, values: Dict[str, Any]) -> bool:
    """ViTMatte tile widgets: matte_tile on ONYX and cascade+vitmatte."""
    if name not in _VITMATTE_TILE_WIDGETS:
        return True
    if matter != "vitmatte":
        return False
    pipeline = str(values.get("pipeline", "cascade (legacy)"))
    if pipeline == "onyx":
        return name == "matte_tile"
    if pipeline == "cascade (legacy)":
        return True
    return False


def toggle_allows(name: str, values: Dict[str, Any]) -> bool:
    """Is this widget's feature switch currently on?

    `(widget, value)` means "visible while that widget is NOT this value" (a list of values: none of them, A28);
    a bare name means "visible while that widget is truthy".
    """
    rule = TOGGLES.get(name)
    if rule is None:
        return True
    if isinstance(rule, tuple):
        off = rule[1] if isinstance(rule[1], (list, tuple)) else [rule[1]]
        return str(values.get(rule[0])) not in [str(x) for x in off]
    v = values.get(rule)
    return not (v is False or v == 0 or v is None or v == "")


def visible(segmenter: str, matter: str, values: Dict[str, Any]) -> List[str]:
    """What is actually ON SCREEN for this pair at these settings.

    `widgets_for` is the candidate set — everything this pair could ever read.
    This is the smaller number that the user sees, because a feature group
    stays folded until its own switch is on. The front-end applies the same
    two rules from the served spec; this is the reference they are tested
    against.
    """
    if is_engine(values.get("backend")):
        return _engine_visible(str(values.get("backend")), values)
    if str(values.get("pipeline", "")) == "onyx":
        # One fixed pipeline: the segmenter picker does not decide anything,
        # so the candidates are the core + ONYX's reads + the matter's own.
        cand = set(ALWAYS) | set(SOCKETS) | set(FEATURE) | set(ONYX_KEEPS)
        mat = _mat_classes().get(matter)
        if mat is not None:
            cand |= _widgets_of(getattr(mat, "PARAMS", ()) or ())
        cand -= set(ONYX_IGNORES)
        cand -= BACKEND_ONLY
        cand -= INERT
        return sorted(
            n for n in cand
            if n in SOCKETS
            or (toggle_allows(n, values) and tiling_visible(n, matter, values))
        )
    cand = widgets_for(segmenter, matter)
    if cand == ["*"]:
        return cand
    return sorted(
        n for n in cand
        if n not in BACKEND_ONLY and n not in INERT
        and (n in SOCKETS
             or (toggle_allows(n, values) and tiling_visible(n, matter, values)))
    )



#: L9.294: stored on every backend (segmenters/__init__.py, matters/__init__.py) and read by none - folded on every
#: backend, the "has not declared, show everything" case included. Still declared, saved and passed, so saved
#: workflows keep their values; a backend that starts reading one takes it out of here
#: (tests/test_mask_visibility_inert.py checks the claim against the backend code).
#: L9.662: "offload" left this list - since d307bcb a value other than "none" frees the segmenter / tracker before the
#: matte stage (and the matter after it, L9.655), so it is a working control on both pipelines.
INERT = frozenset({"attention"})


def build_spec() -> Dict[str, Any]:
    """The whole table, for the front-end to apply without asking again.

    Sent as data rather than reimplemented in JS: the backends' PARAMS are the
    single source of truth, and a second copy in the front-end is how it goes
    stale the first time a backend is added.
    """
    segs = _seg_classes()
    mats = _mat_classes()
    return {
        "always": list(ALWAYS),
        # who reads the seed: LocateAnything, chosen or used by "auto" for a text prompt (node.py _la_sam_text_grounding)
        "seed_readers": {"segmenters": ["locate_anything"], "sockets": ["text_prompt"]},
        "feature": [f for f in FEATURE if f not in TRIMAP_WIDGETS],
        "sockets": list(SOCKETS),
        "toggles": {k: (list(v) if isinstance(v, tuple) else v)
                    for k, v in TOGGLES.items()},
        "segmenters": {
            key: {
                "params": sorted(_widgets_of(getattr(cls, "PARAMS", ()) or ())),
                "modes": sorted(getattr(cls, "SUPPORTS_MODES", set()) or set()),
                "needs_video": bool(getattr(cls, "NEEDS_VIDEO", False)),
                "status": getattr(cls, "STATUS", "unknown"),
                "display": getattr(cls, "DISPLAY", key),
            }
            for key, cls in segs.items()
        },
        "matters": {
            key: {
                "params": sorted(_widgets_of(getattr(cls, "PARAMS", ()) or ())),
                "temporal": bool(getattr(cls, "TEMPORAL", False)),
                "status": getattr(cls, "STATUS", "unknown"),
                "display": getattr(cls, "DISPLAY", key),
            }
            for key, cls in mats.items()
        },
        "video_window": list(VIDEO_WINDOW),
        "by_mode": {k: list(v) for k, v in BY_MODE.items()},
        "onyx": {"ignores": list(ONYX_IGNORES), "keeps": list(ONYX_KEEPS),
                 "only": list(_ONYX_ONLY)},
        "vitmatte_tiling": {
            "widgets": sorted(_VITMATTE_TILE_WIDGETS),
            "cascade_only": sorted(_CASCADE_VITMATTE_TILE),
        },
        # L7.65 P05: what each of the three other backends reads, the shared finishing stage, and the controls
        # segment + matte never shows
        "native": NATIVE,
        "backends": {k: list(v) for k, v in ENGINE_READS.items()},
        "finishing": list(FINISHING),
        "backend_only": sorted(BACKEND_ONLY),
        "viewer": list(VIEWER),
        "inert": sorted(INERT),
    }


def describe(segmenter: str, matter: str, total: int) -> str:
    """What was hidden and why — so a missing control is never a mystery."""
    shown = widgets_for(segmenter, matter)
    if shown == ["*"]:
        return (f"{segmenter} has not declared which parameters it reads, so "
                "every control is shown. That is deliberate: hiding a control "
                "that might matter is worse than showing one that does not.")
    n = len(shown)
    lines = [
        f"{segmenter} + {matter}: {n} of {total} parameters apply; the rest "
        "are folded away because this combination does not read them.",
    ]
    seg = _seg_classes().get(segmenter)
    if seg is not None:
        modes = sorted(getattr(seg, "SUPPORTS_MODES", set()) or set())
        lines.append("Prompting: " + (", ".join(modes) if modes else "none"))
        if getattr(seg, "NEEDS_VIDEO", False):
            lines.append(
                "This backend tracks over time, so the tracking-window "
                "controls are shown and it wants the whole clip rather than a "
                "single frame.")
    mat = _mat_classes().get(matter)
    if mat is not None and not getattr(mat, "TEMPORAL", False):
        lines.append(
            f"NOTE: {matter} mattes each frame independently. On a clip that "
            "flickers — it is the commonest complaint about an otherwise good "
            "matte. RVM or MatAnyone carry state between frames.")
    return "\n".join(lines)


# ── serving the spec to the front-end ───────────────────────────────────────

def register_routes() -> bool:
    """Expose the spec at /c2c/mask/visibility.

    Served rather than baked into the JS because the answer depends on which
    backends this install actually has: a machine without SeC must not be
    shown SeC's controls. Never raises — a front-end that cannot reach the
    route falls back to showing everything, which is the same honest default
    an undeclared backend gets.
    """
    try:
        from server import PromptServer
        from aiohttp import web
    except Exception:  # noqa: BLE001 - no server here; nothing to register
        return False
    inst = getattr(PromptServer, "instance", None)
    routes = getattr(inst, "routes", None) if inst else None
    if routes is None or not hasattr(routes, "get"):
        return False

    @routes.get("/c2c/mask/visibility")
    async def _visibility(_request):           # noqa: ANN001
        try:
            return web.json_response(build_spec())
        except Exception as exc:  # noqa: BLE001
            return web.json_response(
                {"error": str(exc), "always": list(ALWAYS)}, status=200)

    return True
