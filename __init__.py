"""
ComfyUI-CustomNodePacks
=======================
A growing collection of custom nodes:
  - FolderIncrementer – auto-incrementing version strings
  - MaskEditControl  – pinpoint mask editing, SAM2/SAM3, per-axis erode/expand,
                       point editing, bbox tools, video mask propagation,
                       alpha matting (ViTMatte / MatAnyone2)
  - Universal Reroute – Nuke-style Dot node for clean wire management
  - Parameter Memory  – tracks every parameter change with history & defaults
"""

print("[MEC] Loading MaskEditControl node pack …")

try:  # L3 S6: keys never reach the log through a C2C / MEC logger
    from .nodes._c2c_redact import install_log_filter as _c2c_install_log_filter
    _c2c_install_log_filter()
except Exception:  # noqa: BLE001 - never block the pack
    pass


def _c2c_try_import(mod: str, *names: str):
    """L9.196: one module that fails to import must cost only its own nodes, not the whole pack (memory
    customnodepacks-import-cascade). Returns the module (no names) or a tuple of the names; on failure None for each,
    logged and recorded in the C2C failure registry (its UI lists it)."""
    import importlib
    try:
        m = importlib.import_module(mod, __name__)
        return m if not names else tuple(getattr(m, n) for n in names)
    except Exception as exc:  # noqa: BLE001 - reported, the rest of the pack loads
        import logging
        logging.getLogger("MEC").error("[C2C] %s failed to import (%s: %s); its nodes are not registered, the rest "
                                       "of the pack is.", mod, type(exc).__name__, exc)
        try:
            from .nodes._c2c_registry import record_failure
            record_failure(mod.lstrip("."), exc, hint=f"{mod} failed to import; its nodes are missing.", group="nodes")
        except Exception:  # noqa: BLE001
            pass
        return None if not names else tuple(None for _ in names)

# ── FolderIncrementer nodes ────────────────────────────────────────────
_FOLDER_MAPPINGS, _FOLDER_DISPLAY = (m or {} for m in _c2c_try_import(
    ".folder_incrementer", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"))

# ── Model Manager (shared cache / download) ───────────────────────────
_model_manager = _c2c_try_import(".nodes.model_manager")  # noqa: F841

# ── Live-preview guard: force sampling previews on even if launched with
#    --preview-method none (Latent2RGB fallback, cannot fail). Best-effort. ──
try:
    from .nodes import _c2c_preview_guard as _c2c_preview_guard  # noqa: F401
except Exception:  # never block the pack on a preview tweak
    pass

# ── Memory guard: release pack-owned GPU caches when ComfyUI frees VRAM ──
try:
    from .nodes._c2c_memguard import install as _c2c_memguard_install
    _c2c_memguard_install()
except Exception:  # never block the pack on a memory hook
    pass

# ── MaskEditControl nodes ─────────────────────────────────────────────
# Unified composition wrappers — these replace 12 legacy node classes:
#   MaskEditMEC      replaces MaskTransformXY, MaskDrawFrame, DrawShapeMEC,
#                    PointsMaskEditor, BBoxSmooth
#   SplineMaskMEC    replaces SplineMaskEditorMEC, SplineMaskTrackerMEC,
#                    SplinePathFlowMaskMEC
#   MaskTrackerMEC   replaces MotionMaskTrackerMEC, MaskPropagateVideo,
#                    TemporalAnchorMEC, TemporalConsistencyCheckerMEC
# The original source files remain on disk as internal implementation
# modules; they are imported by the unified wrappers via composition.
# No legacy NODE_CLASS_MAPPINGS entries are registered.
# L7.65 P01: Mask Edit and Spline Mask are not registered either - their drawing modes are Image Mask Editor modes,
# transform is Mask Tools', bbox_smooth / track are Mask Track's (rows in nodes/_legacy_replacements.json).
MaskTrackerMEC, = _c2c_try_import(".nodes.mask_tracker_mec", "MaskTrackerMEC")
ParameterHistoryMEC, = _c2c_try_import(".nodes.parameter_memory", "ParameterHistoryMEC")
# SAM + ViTMatte, SeC + MatAnyone2 and Background Remover are backends of MaskOps (nodes/mask_matting, L7.65 P05).
# Inpaint Paste Back, Inpaint Mask Prepare, Smart Image Crop / Stitch and Context Inpainter are modes of these two
# (L7.65 P08); saved workflows migrate on load (nodes/_legacy_replacements.json).
InpaintCropProMEC, InpaintStitchProMEC = _c2c_try_import(".nodes.inpaint_suite", "InpaintCropProMEC",
                                                         "InpaintStitchProMEC")
# VideoComparerC2C (renamed from VideoComparerMEC) replaces the deprecated
# ImageComparerMEC. The old image_comparer.py is retained on disk as an
# importable helper (ImageComparerMEC class), but only VideoComparerC2C is
# registered — with "VideoComparerMEC" kept as a back-compat alias key so
# saved workflows still load.
VideoComparerC2C, = _c2c_try_import(".nodes.video_comparer", "VideoComparerC2C")
VideoFramePlayerMEC, = _c2c_try_import(".nodes.video_frame_player", "VideoFramePlayerMEC")
# Video Mask Editor: the Image Mask Editor's "video" mode since L7.65 P01; its keyframe store and routes stay here
_register_vme_routes, = _c2c_try_import(".nodes.video_mask_editor", "register_routes")
VAEMergeMEC, = _c2c_try_import(".nodes.vae_merge", "VAEMergeMEC")
ModelMetadataExtractorMEC, = _c2c_try_import(".nodes.model_metadata_extractor", "ModelMetadataExtractorMEC")
MaskFailureExplainerMEC, = _c2c_try_import(".nodes.mask_failure_explainer", "MaskFailureExplainerMEC")

# MEC Paint Suite registers nothing now: Context Inpainter is Inpaint Stitch Pro's 'context blend' (L7.65 P08), the
# Advanced Paint Canvas is the Image Mask Editor's paint mode, colour layer (L7.65 P01).
# Face Fixer (auto YOLO11 detection + per-face KSampler + smart blend)
_FACE_FIXER_MAPPINGS, _FACE_FIXER_DISPLAY = (m or {} for m in _c2c_try_import(
    ".nodes.mec_face_fixer", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"))
# Face/Pose Delta Editor: moved to ComfyUI-WanAnimatePreprocessV2 (L7.65 P21, owner 2026-10-31), same node id, now also
# reading / writing that pack's POSEDATA; its editor script moved with it. C2C_LEGACY_FACE_POSE_DELTA=1 registers it here
# again for an install without WanAnimatePreprocessV2 (the node, not the editor).
_FPDELTA_MAPPINGS, _FPDELTA_DISPLAY = {}, {}
try:
    if __import__("os").environ.get("C2C_LEGACY_FACE_POSE_DELTA", "").strip() == "1":
        from .nodes.face_pose_delta import (
            NODE_CLASS_MAPPINGS as _FPDELTA_MAPPINGS,
            NODE_DISPLAY_NAME_MAPPINGS as _FPDELTA_DISPLAY,
        )
except Exception as _fpd_exc:  # pragma: no cover
    _FPDELTA_MAPPINGS, _FPDELTA_DISPLAY = {}, {}
    try:
        from .nodes._c2c_registry import record_failure as _c2c_rec_fail_fpd
        _c2c_rec_fail_fpd(
            "face_pose_delta", _fpd_exc,
            hint="Face/Pose Delta Editor failed to import. "
                 "Ensure NumPy is installed and temporal_anchor.py is intact.",
            group="nodes",
        )
    except Exception:
        import logging as _lg
        _lg.getLogger("MEC").warning(
            "[MEC] face_pose_delta import failed: %s", _fpd_exc,
        )
# Image Mask Editor (C2C) — persistent native-resolution mask editor
try:
    from .nodes.image_mask_editor import (
        NODE_CLASS_MAPPINGS as _IMEMASK_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _IMEMASK_DISPLAY,
        register_routes as _register_imemask_routes,
    )
except Exception as _ime_exc:  # pragma: no cover
    _IMEMASK_MAPPINGS, _IMEMASK_DISPLAY = {}, {}
    _register_imemask_routes = None
    try:
        from .nodes._c2c_registry import record_failure as _c2c_rec_fail_ime
        _c2c_rec_fail_ime(
            "image_mask_editor", _ime_exc,
            hint="Image Mask Editor failed to import. Check nodes/image_mask_editor/.",
            group="nodes",
        )
    except Exception:
        import logging as _lg
        _lg.getLogger("MEC").warning(
            "[MEC] image_mask_editor import failed: %s", _ime_exc,
        )
# Mask + Matting (multi-backend: SAM2.1, SAM3 + ViTMatte, RVM, ...)
# Guarded: a failure inside mask_matting (e.g. a missing _reanchor.py helper
# on an out-of-sync install) must NOT abort this __init__ — that would drop
# every other node in the pack (NanoBanana, WanDirector, OmniPill, Wizard…).
try:
    from .nodes.mask_matting import (
        NODE_CLASS_MAPPINGS as _MASKMATTE_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _MASKMATTE_DISPLAY,
    )
except Exception as _mm_exc:  # pragma: no cover
    _MASKMATTE_MAPPINGS, _MASKMATTE_DISPLAY = {}, {}
    try:
        from .nodes._c2c_registry import record_failure as _c2c_rec_fail_mm
        _c2c_rec_fail_mm(
            "mask_matting", _mm_exc,
            hint="Mask+Matting pack failed to import. Ensure "
                 "nodes/mask_matting/_reanchor.py is present and "
                 "opencv-python / transformers are installed.",
            group="nodes",
        )
    except Exception:
        import logging as _lg
        _lg.getLogger("MEC").warning(
            "[MEC] mask_matting import failed: %s", _mm_exc,
        )
# Layer Effects (Photoshop-style — torch-native, batch-correct)
try:
    from .nodes.layer_effects import (
        NODE_CLASS_MAPPINGS as _LAYERFX_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _LAYERFX_DISPLAY,
    )
except Exception as _lfx_exc:  # pragma: no cover
    _LAYERFX_MAPPINGS, _LAYERFX_DISPLAY = {}, {}
    try:
        from .nodes._c2c_registry import record_failure as _c2c_rec_fail_lfx
        _c2c_rec_fail_lfx(
            "layer_effects", _lfx_exc,
            hint="Layer Effects failed to import. Check nodes/layer_effects/_blend.py and _ops.py.",
            group="nodes",
        )
    except Exception:
        import logging as _lg
        _lg.getLogger("MEC").warning(
            "[MEC] layer_effects import failed: %s", _lfx_exc,
        )
# ── Central failure registry (surface silent drops to the user) ───────
# Per ideas_summary.md §2.1: the #1 reason this pack "feels like stubs"
# is that optional sub-imports were swallowed by `except: pass` / quiet
# logger.debug() calls. From here on every optional-import block routes
# its failure through _c2c_registry.record_failure() so the user sees
# (a) a console line in the ComfyUI log, (b) a boot toast in the UI, and
# (c) a queryable /c2c/registry/status endpoint listing every miss with
# an actionable hint.
try:
    from .nodes._c2c_registry import (
        record_failure as _c2c_rec_fail,
        register_routes as _c2c_reg_register_routes,
    )
except Exception as _reg_exc:  # pragma: no cover
    import logging
    logging.getLogger("C2C").error(
        "c2c registry helper missing — falling back to plain logging: %s", _reg_exc
    )
    def _c2c_rec_fail(key, exc, *, hint=None, group="root", severity="warning"):  # type: ignore
        import logging
        logging.getLogger("C2C").warning("%s unavailable: %s (hint=%s)", key, exc, hint)
    def _c2c_reg_register_routes(_server):  # type: ignore
        return None

# Unified Segmentation — DEPRECATED (superseded by mask_matting + sam_model_loader
# + sam_mask_generator). The file is kept on disk for reference only.
_USEG_MAPPINGS, _USEG_DISPLAY = {}, {}

# SAM Model Loader + Mask Generator (standalone SAM2.1/SAM3 inference nodes)
try:
    from .nodes.sam_model_loader import SAMModelLoaderMEC
    from .nodes.sam_mask_generator import SAMMaskGeneratorMEC
    _SAM_MAPPINGS = {
        "SAMModelLoaderMEC": SAMModelLoaderMEC,
        "SAMMaskGeneratorMEC": SAMMaskGeneratorMEC,
    }
    _SAM_DISPLAY = {
        "SAMModelLoaderMEC": "SAM Model Loader \u2014 SAM2.1 / SAM3",
        "SAMMaskGeneratorMEC": "SAM Mask Generator \u2014 Points + BBox + Text",
    }
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "SAM Loader/Generator", _exc,
        hint="SAM nodes require the sam2 package and model weights under models/sam2/.",
        group="nodes",
    )
    _SAM_MAPPINGS, _SAM_DISPLAY = {}, {}

# Mask Placement — prompt/ref -> alpha -> quad placement -> propagate
# (Slice 1: static; Cutie tracking + landmark-lock staged. Design doc:
# MASK_PLACEMENT_NODE_DESIGN.md at the workspace root.)
try:
    from .nodes.mask_placement import MaskPlacementMEC
    _MASKPLACE_MAPPINGS = {"MaskPlacementMEC": MaskPlacementMEC}
    _MASKPLACE_DISPLAY = {
        "MaskPlacementMEC": "Mask Placement — Prompt/Ref → Place → Track",
    }
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "MaskPlacement", _exc,
        hint="Requires opencv-python; prompt segmentation additionally needs the SAM stack.",
        group="nodes",
    )
    _MASKPLACE_MAPPINGS, _MASKPLACE_DISPLAY = {}, {}

# Foot-Anchored Pose & Mask Scale (owner 2026-11-30, Varanasi doc section 2): one person 1.15x around the planted foot
try:
    from .nodes.foot_anchor_scale import (NODE_CLASS_MAPPINGS as _FOOTSCALE_MAPPINGS,
                                          NODE_DISPLAY_NAME_MAPPINGS as _FOOTSCALE_DISPLAY)
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail("FootAnchoredPoseScale", _exc, hint="Requires opencv-python and numpy.", group="nodes")
    _FOOTSCALE_MAPPINGS, _FOOTSCALE_DISPLAY = {}, {}

# Varanasi doc A1/A3/A5 (owner 2026-11-30): sharpest seed frame + tracking proxy, sectional latent/comp mask split
try:
    from .nodes.sharpest_frame_proxy import (NODE_CLASS_MAPPINGS as _SHARPEST_MAPPINGS,
                                             NODE_DISPLAY_NAME_MAPPINGS as _SHARPEST_DISPLAY)
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail("SharpestFrameProxy", _exc, hint="Requires opencv-python and numpy.", group="nodes")
    _SHARPEST_MAPPINGS, _SHARPEST_DISPLAY = {}, {}
try:
    from .nodes.sectional_split_mask import (NODE_CLASS_MAPPINGS as _SECTIONAL_MAPPINGS,
                                             NODE_DISPLAY_NAME_MAPPINGS as _SECTIONAL_DISPLAY)
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail("SectionalSplitMask", _exc, hint="Requires opencv-python and torch.", group="nodes")
    _SECTIONAL_MAPPINGS, _SECTIONAL_DISPLAY = {}, {}

# Mask Combine: any number of masks, growing inputs (core Autogrow; owner request 2026-11-27)
_MASKCOMBINE_MAPPINGS, _MASKCOMBINE_DISPLAY = (m or {} for m in _c2c_try_import(
    ".nodes.mask_combine", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"))

# SAM + ViTMatte is a backend of MaskOps (nodes/mask_matting, L7.65 P05).

# Mask toolkit (LayerMask port — torch-native, batch-correct)
try:
    from .nodes.mask_toolkit import (
        NODE_CLASS_MAPPINGS as _MASKTOOLKIT_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _MASKTOOLKIT_DISPLAY,
    )
except Exception as _mtk_exc:  # pragma: no cover
    _MASKTOOLKIT_MAPPINGS, _MASKTOOLKIT_DISPLAY = {}, {}
    try:
        from .nodes._c2c_registry import record_failure as _c2c_rec_fail_mtk
        _c2c_rec_fail_mtk(
            "mask_toolkit", _mtk_exc,
            hint="Mask toolkit failed to import. Check nodes/mask_toolkit/_ops.py and nodes.py.",
            group="nodes",
        )
    except Exception:
        import logging as _lg
        _lg.getLogger("MEC").warning(
            "[MEC] mask_toolkit import failed: %s", _mtk_exc,
        )
# Frequency / Grain (NKD Basic Tools port — frequency separation + film grain)
try:
    from .nodes.frequency_grain import (
        NODE_CLASS_MAPPINGS as _FREQGRAIN_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _FREQGRAIN_DISPLAY,
    )
except Exception as _fg_exc:  # pragma: no cover
    _FREQGRAIN_MAPPINGS, _FREQGRAIN_DISPLAY = {}, {}
    try:
        from .nodes._c2c_registry import record_failure as _c2c_rec_fail_fg
        _c2c_rec_fail_fg(
            "frequency_grain", _fg_exc,
            hint="Frequency / Grain failed to import. Check nodes/frequency_grain/_ops.py and nodes.py.",
            group="nodes",
        )
    except Exception:
        import logging as _lg
        _lg.getLogger("MEC").warning(
            "[MEC] frequency_grain import failed: %s", _fg_exc,
        )
# AV Handles (ComfyUI-AV-Handles port, MIT — Add + Trim combined into one)
try:
    from .nodes.av_handles import (
        NODE_CLASS_MAPPINGS as _AVH_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _AVH_DISPLAY,
    )
except Exception as _avh_exc:  # pragma: no cover
    _AVH_MAPPINGS, _AVH_DISPLAY = {}, {}
    try:
        from .nodes._c2c_registry import record_failure as _c2c_rec_fail_avh
        _c2c_rec_fail_avh(
            "av_handles", _avh_exc,
            hint="AV Handles failed to import. Check nodes/av_handles.py.",
            group="nodes",
        )
    except Exception:
        import logging as _lg
        _lg.getLogger("MEC").warning("[MEC] av_handles import failed: %s", _avh_exc)
# Save Video (C2C) — streaming pro-format writer
try:
    from .nodes.save_video import (
        NODE_CLASS_MAPPINGS as _SAVEVIDEO_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _SAVEVIDEO_DISPLAY,
    )
except Exception as _sv_exc:  # pragma: no cover
    _SAVEVIDEO_MAPPINGS, _SAVEVIDEO_DISPLAY = {}, {}
    try:
        from .nodes._c2c_registry import record_failure as _c2c_rec_fail_sv
        _c2c_rec_fail_sv(
            "save_video", _sv_exc,
            hint="Save Video (C2C) failed to import. Check nodes/save_video.py.",
            group="nodes",
        )
    except Exception:
        import logging as _lg
        _lg.getLogger("MEC").warning("[MEC] save_video import failed: %s", _sv_exc)
# Tiled video refinement (tile plan / split / merge / identity lock)
try:
    from .nodes.tiling import (
        NODE_CLASS_MAPPINGS as _TILING_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _TILING_DISPLAY,
    )
except Exception as _tile_exc:  # pragma: no cover
    _TILING_MAPPINGS, _TILING_DISPLAY = {}, {}
    try:
        from .nodes._c2c_registry import record_failure as _c2c_rec_fail_tile
        _c2c_rec_fail_tile(
            "tiling", _tile_exc,
            hint="Tiled refinement failed to import. Check nodes/tiling/.",
            group="nodes",
        )
    except Exception:
        import logging as _lg
        _lg.getLogger("MEC").warning(
            "[MEC] tiling import failed: %s", _tile_exc,
        )
# Magnific (vendor pack ported in — hosted generation / upscale / stock)
#
# ComfyUI-OmniScale (the owner's API-key pack, D0.14) registers the same 15 Magnific* node ids and the same
# /magnific/* routes. Node ids go to the pack loaded LAST, routes to the one registered FIRST, so with both
# installed OmniScale's nodes talked to this copy's sign-in routes and asked for a key they could never receive
# (A9, L2.28). When OmniScale is installed and enabled, this copy stands down; C2C_MAGNIFIC_KEEP_CNP=1 keeps it.
def _c2c_omniscale_installed() -> bool:
    import os as _os
    try:
        parent = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        for _name in _os.listdir(parent):
            low = _name.lower()
            if low.startswith("comfyui-omniscale") and not low.endswith(".disabled") \
                    and _os.path.isfile(_os.path.join(parent, _name, "__init__.py")):
                return True
    except OSError:
        pass
    return False


try:
    import os as _c2c_os
    if _c2c_omniscale_installed() and _c2c_os.environ.get("C2C_MAGNIFIC_KEEP_CNP") != "1":
        _MAGNIFIC_MAPPINGS, _MAGNIFIC_DISPLAY = {}, {}
        import logging as _lg
        _lg.getLogger("MEC").info(
            "[C2C] ComfyUI-OmniScale is installed: its API-key nodes provide Magnific*; CustomNodePacks' "
            "sign-in copy is not registered (set C2C_MAGNIFIC_KEEP_CNP=1 to keep it).")
    else:
        from .nodes.magnific import (
            NODE_CLASS_MAPPINGS as _MAGNIFIC_MAPPINGS,
            NODE_DISPLAY_NAME_MAPPINGS as _MAGNIFIC_DISPLAY,
        )
except Exception as _mag_exc:  # pragma: no cover
    _MAGNIFIC_MAPPINGS, _MAGNIFIC_DISPLAY = {}, {}
    try:
        from .nodes._c2c_registry import record_failure as _c2c_rec_fail_mag
        _c2c_rec_fail_mag(
            "magnific", _mag_exc,
            hint="Magnific failed to import. Check nodes/magnific/.",
            group="nodes",
        )
    except Exception:
        import logging as _lg
        _lg.getLogger("MEC").warning(
            "[MEC] magnific import failed: %s", _mag_exc,
        )
# VAE Clean was merged into VAE Decode (C2C), nodes/hdr_color_science.py (L7.65 P15).
# Smart Image Crop / Stitch are modes of Inpaint Crop Pro / Stitch Pro (nodes/inpaint_suite.py, L7.65 P08).
# Luminance Keyer, Shuffle and Mask Batch Combine are modes of Mask Tools (nodes/mask_toolkit, L7.65 P03).

# Background Remover is MaskOps' "remove background" backend (nodes/mask_matting, L7.65 P05).
# C2C_LEGACY_MATTE_NODES=1 registers the three former matte nodes again (kill switch, design matte_unified.md 7).
try:
    from .nodes.mask_matting._engines import legacy_matte_mappings as _legacy_matte
    _LEGACY_MATTE_MAPPINGS, _LEGACY_MATTE_DISPLAY = _legacy_matte()
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "LegacyMatteNodes", _exc,
        hint="C2C_LEGACY_MATTE_NODES=1 could not bring back the former matte nodes.",
        group="nodes",
    )
    _LEGACY_MATTE_MAPPINGS, _LEGACY_MATTE_DISPLAY = {}, {}

# Mask Edit, Spline Mask, Vector Roto, Video Mask Editor and the Paint Canvas are Image Mask Editor modes (L7.65 P01).
# C2C_LEGACY_MASK_EDITORS=1 registers the five former editors again (kill switch, design image_mask_editor_modes.md 6).
try:
    from .nodes.image_mask_editor.legacy import legacy_editor_mappings as _legacy_editors
    _LEGACY_EDITOR_MAPPINGS, _LEGACY_EDITOR_DISPLAY = _legacy_editors()
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "LegacyMaskEditors", _exc,
        hint="C2C_LEGACY_MASK_EDITORS=1 could not bring back the former mask editors.",
        group="nodes",
    )
    _LEGACY_EDITOR_MAPPINGS, _LEGACY_EDITOR_DISPLAY = {}, {}

# Semantic Segment (SegFormer face / clothes parsing)
try:
    from .nodes.semantic_segment import SemanticSegmentMEC
    _SEMSEG_MAPPINGS = {"SemanticSegmentMEC": SemanticSegmentMEC}
    _SEMSEG_DISPLAY = {
        "SemanticSegmentMEC": "Semantic Segment \u2014 Face / Clothes Parsing",
    }
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "SemanticSegment", _exc,
        hint="Requires transformers + SegFormer model weights.",
        group="nodes",
    )
    _SEMSEG_MAPPINGS, _SEMSEG_DISPLAY = {}, {}

# SAM Multi-Mask Picker — interactive 3-thumbnail mask chooser
# (user-recalled feature: pick best of N SAM candidates by score)
try:
    from .nodes.sam_multi_mask_picker import SamMultiMaskPickerMEC
    _SAMPICKER_MAPPINGS = {"SamMultiMaskPickerMEC": SamMultiMaskPickerMEC}
    _SAMPICKER_DISPLAY = {
        "SamMultiMaskPickerMEC": "SAM Multi-Mask Picker \u2014 3 candidates + scores",
    }
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "SamMultiMaskPickerMEC", _exc,
        hint="Install SAM (sam2 or segment-anything) so candidate masks can be scored.",
        group="nodes",
    )
    _SAMPICKER_MAPPINGS, _SAMPICKER_DISPLAY = {}, {}

# Wan Director is owned by ComfyUI-WanNodeExperiments, which holds the whole
# director family (WanDirectorInspector, WanDirectorExtraArgs). The copy that
# lived here duplicated the WanDirectorC2C id and was resolved by unsorted
# os.listdir order; it is deleted (2026-08-29 dedup). Removed rather than left
# guarded, so the loader does not record a spurious import failure.
_WANDIR_MAPPINGS, _WANDIR_DISPLAY = {}, {}

# ── C2C Vault: password-locked subgraph ──────────────────────────────
# Guarded independently: the node stays registered even without
# `cryptography`, so a workflow containing a vault still LOADS and reports a
# clear install message instead of the node vanishing from the graph.
try:
    from .nodes.vault_node import (
        NODE_CLASS_MAPPINGS as _VAULT_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _VAULT_DISPLAY,
        register_routes as _register_vault_routes,
    )
except Exception as _exc:
    _c2c_rec_fail(
        "C2CVault", _exc,
        hint="Install `cryptography` for the password-locked subgraph node.",
        group="nodes",
    )
    _VAULT_MAPPINGS, _VAULT_DISPLAY, _register_vault_routes = {}, {}, None

# C2C Vault as a protected native subgraph (A18): ComfyUI's scheduler runs the inside (docs/VAULT_DESIGN_A18.md).
try:
    from .nodes import secure_subgraph as _secure_subgraph
    _VAULT_MAPPINGS = dict(_VAULT_MAPPINGS, **_secure_subgraph.NODE_CLASS_MAPPINGS)
    _VAULT_DISPLAY = dict(_VAULT_DISPLAY, **_secure_subgraph.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as _exc:
    _secure_subgraph = None
    _c2c_rec_fail(
        "C2CSecureSubgraph", _exc,
        hint="C2C Vault protected subgraph (needs `cryptography`).",
        group="nodes",
    )

# C2C helpers (12 tiny utilities)
try:
    from .nodes.helpers import (
        NODE_CLASS_MAPPINGS as _HELPERS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _HELPERS_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "C2C helpers", _exc,
        hint="Helper utilities should always load — report this traceback as a bug.",
        group="nodes", severity="error",
    )
    _HELPERS_MAPPINGS, _HELPERS_DISPLAY = {}, {}

# Prompt Relay — refined port (native + Kijai + generic-fallback backends).
# Algorithm credit: Gordon Chen & contributors. See nodes/prompt_relay/NOTICE.md.
try:
    from .nodes.prompt_relay import (
        NODE_CLASS_MAPPINGS as _PROMPTRELAY_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _PROMPTRELAY_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "PromptRelay", _exc,
        hint="Prompt Relay requires Wan 2.x or compatible video model nodes for full backends.",
        group="nodes",
    )
    _PROMPTRELAY_MAPPINGS, _PROMPTRELAY_DISPLAY = {}, {}

# AsymFlow sampler patch — Apache-2.0; algorithm by Lakonik/LakonLab.
try:
    from .nodes.asymflow_sampler import (
        NODE_CLASS_MAPPINGS as _ASYMFLOW_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _ASYMFLOW_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "AsymFlow sampler", _exc,
        hint="AsymFlow patches ComfyUI's sampler module; a Comfy upgrade may have broken the patch surface.",
        group="nodes",
    )
    _ASYMFLOW_MAPPINGS, _ASYMFLOW_DISPLAY = {}, {}

# Frequency-Energy CFG (experimental, L9.422) - FDG / LF-CFG / EP-CFG post-CFG patch, torch only.
try:
    from .nodes.c2c_freq_energy_cfg import (
        NODE_CLASS_MAPPINGS as _FECFG_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _FECFG_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "Frequency-Energy CFG", _exc,
        hint="C2C Frequency-Energy CFG failed to import; check nodes/c2c_freq_energy_cfg.py.",
        group="nodes",
    )
    _FECFG_MAPPINGS, _FECFG_DISPLAY = {}, {}

# Latent Stats Normalizer (experimental, L9.422 Q2) - pre-VAE per-channel latent drift clamp, torch only.
try:
    from .nodes.latent_stats_normalizer import (
        NODE_CLASS_MAPPINGS as _LSN_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _LSN_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "Latent Stats Normalizer", _exc,
        hint="C2C Latent Stats Normalizer failed to import; check nodes/latent_stats_normalizer.py.",
        group="nodes",
    )
    _LSN_MAPPINGS, _LSN_DISPLAY = {}, {}

# HDR Color Science (VAE quality decode)
try:
    from .nodes.hdr_color_science import (
        NODE_CLASS_MAPPINGS as _HDR_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _HDR_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "HDR Color Science", _exc,
        hint="HDR VAE quality decode node (fp32, tiling, optional ACES on decode).",
        group="nodes",
    )
    _HDR_MAPPINGS, _HDR_DISPLAY = {}, {}

# Segment (C2C) - the unified segmentation node of owner card P04 (L7.123), slice 1: objects on core SAM 3
try:
    from .nodes.segment_c2c import (
        NODE_CLASS_MAPPINGS as _SEGMENT_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _SEGMENT_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "Segment (C2C)", _exc,
        hint="Unified segmentation on ComfyUI's own SAM 3 (core 0.39+).",
        group="nodes",
    )
    _SEGMENT_MAPPINGS, _SEGMENT_DISPLAY = {}, {}

# LocateAnything-3B grounding (open-vocabulary object detection → SAM prompts)
try:
    from .nodes.locate_anything import (
        NODE_CLASS_MAPPINGS as _LOCATE_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _LOCATE_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "LocateAnything", _exc,
        hint="Requires transformers + nvidia/LocateAnything-3B weights for open-vocabulary grounding.",
        group="nodes",
    )
    _LOCATE_MAPPINGS, _LOCATE_DISPLAY = {}, {}

# Facepoints face landmarks (myned-ai/facepoints: 620 GNM points + 68/98 sets; L9.199)
try:
    from .nodes.facepoints_landmarks import (
        NODE_CLASS_MAPPINGS as _FACEPOINTS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _FACEPOINTS_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "Facepoints", _exc,
        hint="Face landmark node; needs timm + safetensors + opencv and the myned-ai/facepoints weights.",
        group="nodes",
    )
    _FACEPOINTS_MAPPINGS, _FACEPOINTS_DISPLAY = {}, {}

# Face Guide GNM: one part of a tracked 3D head over the plate, for reference / driving video inputs (L9.688)
try:
    from .nodes.gnm_face_guide import (
        NODE_CLASS_MAPPINGS as _GNM_GUIDE_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _GNM_GUIDE_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "Face Guide GNM", _exc,
        hint="Face guide node; needs opencv. Its model files and ai-edge-litert are only asked for when it runs.",
        group="nodes",
    )
    _GNM_GUIDE_MAPPINGS, _GNM_GUIDE_DISPLAY = {}, {}

# C2C Image & Fast-Mask Suite (L9.589)
try:
    from .nodes.image_suite import (
        NODE_CLASS_MAPPINGS as _IMAGE_SUITE_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _IMAGE_SUITE_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "ImageSuite", _exc,
        hint="C2C Image & Fast-Mask Suite (L9.589); needs torch, numpy, Pillow/OpenCV.",
        group="nodes",
    )
    _IMAGE_SUITE_MAPPINGS, _IMAGE_SUITE_DISPLAY = {}, {}

# Universal Protect-Aware Latent Mask Ops (C2C)
try:
    from .nodes.latent_mask_ops import (
        NODE_CLASS_MAPPINGS as _LATENT_MASK_OPS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _LATENT_MASK_OPS_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "LatentMaskOps", _exc,
        hint="Universal Protect-Aware Latent Mask Ops (C2C); needs torch.",
        group="nodes",
    )
    _LATENT_MASK_OPS_MAPPINGS, _LATENT_MASK_OPS_DISPLAY = {}, {}

# Olm VFX Color, Curves, 3D LUT & Scopes Suite (32-bit float HDR)
try:
    from .nodes.olm_vfx_suite import (
        NODE_CLASS_MAPPINGS as _OLM_VFX_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _OLM_VFX_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "OlmVFXSuite", _exc,
        hint="Olm 32-bit float ImageAdjust / CurveEditor / 3D LUT / Scopes; needs torch + numpy.",
        group="nodes",
    )
    _OLM_VFX_MAPPINGS, _OLM_VFX_DISPLAY = {}, {}

# Pixaroma Pro & Olm DragCrop Suite
try:
    from .nodes.pixaroma_olm_pro import (
        NODE_CLASS_MAPPINGS as _PIXAROMA_OLM_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _PIXAROMA_OLM_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "PixaromaOlmPro", _exc,
        hint="GroupSwitchDashboard / PromptLibrary / RichNote / OlmDragCrop; needs torch.",
        group="nodes",
    )
    _PIXAROMA_OLM_MAPPINGS, _PIXAROMA_OLM_DISPLAY = {}, {}

# 32-bit Float Face Crop & Stitch Back Pro (Any Aspect / Resolution, ONNX-free)
try:
    from .nodes.face_crop_pro import (
        NODE_CLASS_MAPPINGS as _FACE_CROP_PRO_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _FACE_CROP_PRO_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "FaceCropPro", _exc,
        hint="32-bit float FaceCropProC2C & FaceStitchProC2C; needs torch + opencv.",
        group="nodes",
    )
    _FACE_CROP_PRO_MAPPINGS, _FACE_CROP_PRO_DISPLAY = {}, {}

# 32-bit Float VFX Compositing, Alpha Despill/EdgeExtend & Optical Lens Suite (Nuke/NKD/Pro-Alpha)
try:
    from .nodes.vfx_comp_pro import (
        NODE_CLASS_MAPPINGS as _VFX_COMP_PRO_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _VFX_COMP_PRO_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "VFXCompPro", _exc,
        hint="32-bit float VFXMergePro / AlphaDespillEdgePro / OpticalLensDistort / OpticalDefocusPro; needs torch.",
        group="nodes",
    )
    _VFX_COMP_PRO_MAPPINGS, _VFX_COMP_PRO_DISPLAY = {}, {}

# 32-bit Float VFX Element / Face / Mouth Seamless Replace Prep, Look-Dev Finish & Multi-Band Laplacian Composite Pro
try:
    from .nodes.vfx_element_replace_pro import (
        NODE_CLASS_MAPPINGS as _VFX_ELEM_REPLACE_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _VFX_ELEM_REPLACE_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "VFXElementReplacePro", _exc,
        hint="32-bit float VFXElementReplacePrepC2C, VFXLookDevFinishC2C & VFXElementCompositeProC2C; needs torch + opencv.",
        group="nodes",
    )
    _VFX_ELEM_REPLACE_MAPPINGS, _VFX_ELEM_REPLACE_DISPLAY = {}, {}

# 32-bit Float Rust-Accelerated 2D Prep Pro (Click Clean-Plate Pro & Beauty Skin Soften / Surface Blend Pro)
try:
    from .nodes.vfx_2d_prep_pro import (
        NODE_CLASS_MAPPINGS as _VFX_2D_PREP_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _VFX_2D_PREP_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "VFX2DPrepPro", _exc,
        hint="32-bit float Rust-accelerated VFXCleanPlateProC2C & VFXBeautySkinPrepC2C; needs torch + opencv.",
        group="nodes",
    )
    _VFX_2D_PREP_MAPPINGS, _VFX_2D_PREP_DISPLAY = {}, {}

# Generalized SOTA Flow-DiT Guidance, Dynamic Shift & Differential Latent Edit Lock (Qwen 2.1, Flux, Fibo, Ideogram, SDXL)
try:
    from .nodes.vfx_flow_dit_pro import (
        NODE_CLASS_MAPPINGS as _VFX_FLOW_DIT_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _VFX_FLOW_DIT_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "VFXFlowDiTPro", _exc,
        hint="FlowDiTProTunerC2C (CFG-Zero*, APG, FreSca, Dynamic Shift, Differential Lock); needs torch + comfy.",
        group="nodes",
    )
    _VFX_FLOW_DIT_MAPPINGS, _VFX_FLOW_DIT_DISPLAY = {}, {}

# Nano Banana (Google Gemini image API: gemini-3-pro-image + 2.5-flash-image)
try:
    from .nodes.nano_banana import (
        NODE_CLASS_MAPPINGS as _NANOBANANA_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _NANOBANANA_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "NanoBanana", _exc,
        hint="Gemini image-generation node; needs only stdlib + PIL + a GEMINI_API_KEY.",
        group="nodes",
    )
    _NANOBANANA_MAPPINGS, _NANOBANANA_DISPLAY = {}, {}

# ── NukeNodeMax suite (P0..F7) ────────────────────────────────────────
# ── ProPainter unified dispatcher (absorbs Temporal/Remove/Stitch/StitchRefine/FlowRefine) ──
# Helper source files are kept on disk as importable Python classes; only
# ProPainterMEC is registered here.
ProPainterMEC, = _c2c_try_import(".nodes.propainter_unified", "ProPainterMEC")
_STABILIZER_MAPPINGS, _STABILIZER_DISPLAY = (m or {} for m in _c2c_try_import(
    ".nodes.video_stabilizer_mec", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"))
# NOTE: The following node families now live EXCLUSIVELY in
# ComfyUI-NukeMaxNodes (May 2026 migration) to avoid duplicate functionality
# and divergent type semantics. The MEC copies have been moved to _deprecated/.
#   - Deep*    (DeepFromImage / DeepMerge / DeepHoldout / DeepComposite)
#   - Roto     (VectorRotoMEC      -> NukeMax_RotoSplineEditor + suite)
#   - Shuffle  (ShuffleMEC         -> NukeMax_ShuffleImage / NukeMax_ShuffleLatent)
#   - Flow     (OpticalFlowMEC     -> NukeMax_ComputeOpticalFlow + warps)
#   - Tcl/Nk   (TclSerialize/Parse -> NukeMax_NkScriptSerialize / Parse)
# FlowRefineMEC (post-flow inpainting prep) is kept here because it is part of
# the ProPainter pipeline, not a generic Nuke flow utility.
_install_insight_hook, = _c2c_try_import(".nodes.insight", "install")
_register_integrity_routes, _start_integrity_scan = _c2c_try_import(".nodes.integrity_guard", "register_routes",
                                                                    "start_background_scan")

_NUKEMAX_MAPPINGS = {
    "ProPainterMEC": ProPainterMEC,
}
_NUKEMAX_DISPLAY = {
    "ProPainterMEC": "ProPainter \u2014 Temporal / Remove / Stitch / Refine / Flow",
}

# ── VFX nodes migrated to ComfyUI-NukeMaxNodes (Apr 2026) ─────────────
# (color_science, exr_io, render_pass, plate_tools, geometry_nodes,
#  metadata_nodes, exr_metadata_reader, universal_reroute)
# Model analysis stays here:
_MA_MAPPINGS, _MA_DISPLAY = (m or {} for m in _c2c_try_import(
    ".nodes.model_analysis", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"))
_LORAI_MAPPINGS, _LORAI_DISPLAY = (m or {} for m in _c2c_try_import(   # L9.467 LoRA Inspect, own guard
    ".nodes.lora_inspector", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"))
# Legacy mask refinement suite (DenseCRF / Guided / Thin / QualityScore / Trimap)
# is fully replaced by the single ``MaskRefineMEC`` node registered via
# ``mask_matting`` package — no separate registration here.

_MEC_MAPPINGS = {
    "MaskTrackerMEC": MaskTrackerMEC,
    "ParameterHistoryMEC": ParameterHistoryMEC,
    "InpaintCropProMEC": InpaintCropProMEC,
    "InpaintStitchProMEC": InpaintStitchProMEC,
    "VideoComparerC2C": VideoComparerC2C,
    # NOTE: "VideoComparerMEC" was the legacy class key. To prevent it from
    # showing up as a separate (duplicate) entry in the node search palette,
    # it is NO LONGER registered here. Saved workflows that reference the old
    # type are migrated at graph-load time by js/video_comparer_c2c.js, which
    # rewrites `type: "VideoComparerMEC"` -> `"VideoComparerC2C"` before
    # LiteGraph instantiates the node.
    "VideoFramePlayerMEC": VideoFramePlayerMEC,
    "VAEMergeMEC": VAEMergeMEC,
    "ModelMetadataExtractorMEC": ModelMetadataExtractorMEC,
    "MaskFailureExplainerMEC": MaskFailureExplainerMEC,
}

_MEC_DISPLAY = {
    "MaskTrackerMEC": "Mask Track \u2014 Motion/Propagate/Anchor/Consistency/Stabilize",
    "ParameterHistoryMEC": "Parameter History",
    "InpaintCropProMEC": "Inpaint Crop Pro",
    "InpaintStitchProMEC": "Inpaint Stitch Pro",
    "VideoComparerC2C": "Video Comparer \u2014 Player + Wipe/Diff/Scopes",
    "VideoFramePlayerMEC": "Video Frame Player",
    "VAEMergeMEC": "VAE Merge",
    "ModelMetadataExtractorMEC": "Model Metadata Extractor",
    "MaskFailureExplainerMEC": "Mask Failure Explainer \u2014 Diagnostics",
}

# ── Merge all mappings ────────────────────────────────────────────────
try:
    from .nodes.control_forge import (
        NODE_CLASS_MAPPINGS as _CONTROLFORGE_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _CONTROLFORGE_DISPLAY,
    )
except Exception as _cf_exc:  # pragma: no cover
    try:
        _c2c_rec_fail("Control AOV", _cf_exc,
                      hint="control_forge needs numpy + torch (OpenCV optional for Canny/motion).",
                      group="nodes")
    except Exception:
        pass
    _CONTROLFORGE_MAPPINGS, _CONTROLFORGE_DISPLAY = {}, {}

# Clipboard TCL — Nuke-style copy/paste of node graphs (F5). L7.65 P32 (owner-approved move, 2026-10-29): it lives in
# ComfyUI-NukeMaxNodes as NkScript Parse / Serialize + its Ctrl+Shift+C / V (both packs bound the same keys, so a copy
# ran twice). Saved TCL Parse / Serialize nodes load as the NukeMax nodes (nodes/_legacy_replacements.json).
# C2C_LEGACY_TCL=1 registers the two former nodes and their routes again (not the shortcut: NukeMax owns it).
_TCL_MAPPINGS, _TCL_DISPLAY = {}, {}


def _register_tcl_routes(_server):  # noqa: F811 - replaced below when the kill switch brings the module back
    return None


try:
    if __import__("os").environ.get("C2C_LEGACY_TCL", "").strip() == "1":
        from .nodes.clipboard_tcl import (
            NODE_CLASS_MAPPINGS as _TCL_MAPPINGS,
            NODE_DISPLAY_NAME_MAPPINGS as _TCL_DISPLAY,
            register_routes as _register_tcl_routes,
        )
except Exception as _exc:  # pragma: no cover
    _c2c_rec_fail(
        "ClipboardTCL", _exc,
        hint="Nuke-style TCL copy/paste of node graphs (F5); stdlib only.",
        group="nodes",
    )
    _TCL_MAPPINGS, _TCL_DISPLAY = {}, {}
    def _register_tcl_routes(_server):  # type: ignore
        return None


# ── Restored VFX / utility nodes (removed in a 2026-05 "deprecated cleanup";
#    verified they have NO replacement in the current pack, so brought back).
#    Each module is guarded independently so one failure never drops the rest.
_RESTORED_MAPPINGS, _RESTORED_DISPLAY = {}, {}
# NOTE (2026-08-29 dedup): color_science, exr_metadata_reader, geometry_nodes,
# metadata_nodes, plate_tools and render_pass were REMOVED from this list and
# deleted. They had been migrated to ComfyUI-NukeMaxNodes in Apr 2026, then
# re-registered here by a 2026-05 "restore" whose check ("no replacement in the
# current pack") only looked inside THIS pack - the replacement was in another
# one. That restore is what created 18 duplicate node ids, resolved by unsorted
# os.listdir order (ComfyUI/nodes.py:2295 last-write-wins, :2356 unsorted).
# exr_io (Load / Save EXR) moved to ComfyUI-NukeMaxNodes in L7.65 P30 (owner answer 2026-10-30): its OpenImageIO
# engine was ported there unchanged (nukemax/nodes/io/exr_c2c.py) and saved nodes load as EXR Sequence Read
# (single_file) / Write (file_path); C2C_LEGACY_EXR=1 registers the two former nodes again.
# video_frame_extractor was merged into Batch Range (nodes/helpers, L7.65 P23).
# roto (Vector Roto) is the Image Mask Editor's "roto" mode since L7.65 P01 and registers nothing.
for _rmod in ((("exr_io",) if __import__("os").environ.get("C2C_LEGACY_EXR", "").strip() == "1" else ())
              + ("optical_flow", "pixel_aspect")):
    try:
        _rm = __import__(f"{__name__}.nodes.{_rmod}", fromlist=["NODE_CLASS_MAPPINGS"])
        _RESTORED_MAPPINGS.update(getattr(_rm, "NODE_CLASS_MAPPINGS", {}) or {})
        _RESTORED_DISPLAY.update(getattr(_rm, "NODE_DISPLAY_NAME_MAPPINGS", {}) or {})
    except Exception as _rexc:  # pragma: no cover
        _c2c_rec_fail(
            f"restored:{_rmod}", _rexc,
            hint="VFX/utility node restored from git history; may need cv2/OpenEXR.",
            group="nodes",
        )


# ── Fluid Shots & Audio FX (temporal normalizer pair + audio reverser) ──
_FLUID_MAPPINGS, _FLUID_DISPLAY = {}, {}
try:
    from .nodes import fluid_shots_audio as _fluid
    _FLUID_MAPPINGS.update(_fluid.NODE_CLASS_MAPPINGS)
    _FLUID_DISPLAY.update(_fluid.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as _fexc:  # pragma: no cover
    _c2c_rec_fail(
        "fluid_shots_audio", _fexc,
        hint="Fluid Shot Encoder/Decoder + Audio Reverser; needs cv2 for optical flow.",
        group="nodes",
    )

# ── C2C Video loaders (S1a — lazy-handle decode nodes) ──
_C2CVIDEO_MAPPINGS, _C2CVIDEO_DISPLAY = {}, {}
try:
    from .nodes.c2c_video import nodes_load as _c2c_video_nodes
    _C2CVIDEO_MAPPINGS.update(_c2c_video_nodes.NODE_CLASS_MAPPINGS)
    _C2CVIDEO_DISPLAY.update(_c2c_video_nodes.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as _cv_exc:  # pragma: no cover
    _c2c_rec_fail(
        "c2c_video_nodes", _cv_exc,
        hint="C2C Video loaders need PyAV, OpenImageIO, torch, and psutil.",
        group="nodes",
    )

# ── C2C Farm render-farm spooler (Tractor-style multi-cloud dispatch) ──
_FARM_MAPPINGS, _FARM_DISPLAY = {}, {}
try:
    from .nodes import render_farm as _farm
    _FARM_MAPPINGS.update(_farm.NODE_CLASS_MAPPINGS)
    _FARM_DISPLAY.update(_farm.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as _farm_exc:  # pragma: no cover
    _c2c_rec_fail(
        "render_farm", _farm_exc,
        hint="C2C Farm spooler (C2C_Submit / ClusterStatus / JobHistory); "
             "check renderfarm/config/*.json is intact.",
        group="nodes",
    )

# ── C2C Distributed: multi-GPU (GPU inventory, sequence parallel) ──────
# Sub-package c2c_distributed/ (design: docs/c2c-distributed.md). Kill switch C2C_DISTRIBUTED=off.
_DIST_MAPPINGS, _DIST_DISPLAY = {}, {}
try:
    from .c2c_distributed import nodes as _dist
    _DIST_MAPPINGS.update(_dist.NODE_CLASS_MAPPINGS)
    _DIST_DISPLAY.update(_dist.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as _dist_exc:  # pragma: no cover
    _c2c_rec_fail(
        "c2c_distributed", _dist_exc,
        hint="C2C Distributed (GPU Inventory / Sequence Parallel); needs torch. "
             "Set C2C_DISTRIBUTED=off to switch the nodes off.",
        group="nodes",
    )

# L9.82 s5: read-only worker health route, loopback-only (GET /c2c/distributed/health; built on request, no polling).
try:
    import server as _dist_server
    from .c2c_distributed.health import register_routes as _dist_health_routes
    _dist_health_routes(_dist_server.PromptServer.instance)
except Exception:  # noqa: BLE001 - no server (import-only tests) or no aiohttp
    pass

_C2C_FAMILIES = [
    ("Vault", _VAULT_MAPPINGS, _VAULT_DISPLAY),
    ("Folder Incrementer", _FOLDER_MAPPINGS, _FOLDER_DISPLAY),
    ("Render farm", _FARM_MAPPINGS, _FARM_DISPLAY),
    ("C2C Distributed", _DIST_MAPPINGS, _DIST_DISPLAY),
    ("Fluid Shots/Audio", _FLUID_MAPPINGS, _FLUID_DISPLAY),
    ("C2C video", _C2CVIDEO_MAPPINGS, _C2CVIDEO_DISPLAY),
    ("MaskEditControl", _MEC_MAPPINGS, _MEC_DISPLAY),
    ("Image Mask Editor", _IMEMASK_MAPPINGS, _IMEMASK_DISPLAY),
    ("Model analysis", _MA_MAPPINGS, _MA_DISPLAY),
    ("LoRA Inspect", _LORAI_MAPPINGS, _LORAI_DISPLAY),
    ("Face Fixer", _FACE_FIXER_MAPPINGS, _FACE_FIXER_DISPLAY),
    ("Face/Pose Delta", _FPDELTA_MAPPINGS, _FPDELTA_DISPLAY),
    ("Mask + Matting", _MASKMATTE_MAPPINGS, _MASKMATTE_DISPLAY),
    ("Layer Effects", _LAYERFX_MAPPINGS, _LAYERFX_DISPLAY),
    ("Mask toolkit", _MASKTOOLKIT_MAPPINGS, _MASKTOOLKIT_DISPLAY),
    ("Frequency / Grain", _FREQGRAIN_MAPPINGS, _FREQGRAIN_DISPLAY),
    ("Tiled refinement", _TILING_MAPPINGS, _TILING_DISPLAY),
    ("Magnific", _MAGNIFIC_MAPPINGS, _MAGNIFIC_DISPLAY),
    ("AV Handles", _AVH_MAPPINGS, _AVH_DISPLAY),
    ("Save Video", _SAVEVIDEO_MAPPINGS, _SAVEVIDEO_DISPLAY),
    ("Unified Segmentation", _USEG_MAPPINGS, _USEG_DISPLAY),
    ("SAM Multi-Mask Picker", _SAMPICKER_MAPPINGS, _SAMPICKER_DISPLAY),
    ("SAM Loader/Generator", _SAM_MAPPINGS, _SAM_DISPLAY),
    ("Mask Placement", _MASKPLACE_MAPPINGS, _MASKPLACE_DISPLAY),
    ("Foot-Anchored Pose Scale", _FOOTSCALE_MAPPINGS, _FOOTSCALE_DISPLAY),
    ("Sharpest Frame Proxy", _SHARPEST_MAPPINGS, _SHARPEST_DISPLAY),
    ("Sectional Split Mask", _SECTIONAL_MAPPINGS, _SECTIONAL_DISPLAY),
    ("Mask Combine", _MASKCOMBINE_MAPPINGS, _MASKCOMBINE_DISPLAY),
    ("Matte (legacy)", _LEGACY_MATTE_MAPPINGS, _LEGACY_MATTE_DISPLAY),
    ("Mask editors (legacy)", _LEGACY_EDITOR_MAPPINGS, _LEGACY_EDITOR_DISPLAY),
    ("Semantic Segment", _SEMSEG_MAPPINGS, _SEMSEG_DISPLAY),
    ("NukeNodeMax", _NUKEMAX_MAPPINGS, _NUKEMAX_DISPLAY),
    ("Video Stabilizer", _STABILIZER_MAPPINGS, _STABILIZER_DISPLAY),
    ("WanDirector", _WANDIR_MAPPINGS, _WANDIR_DISPLAY),
    ("C2C helpers", _HELPERS_MAPPINGS, _HELPERS_DISPLAY),
    ("Prompt Relay", _PROMPTRELAY_MAPPINGS, _PROMPTRELAY_DISPLAY),
    ("AsymFlow sampler", _ASYMFLOW_MAPPINGS, _ASYMFLOW_DISPLAY),
    ("Frequency-Energy CFG", _FECFG_MAPPINGS, _FECFG_DISPLAY),
    ("Latent Stats Normalizer", _LSN_MAPPINGS, _LSN_DISPLAY),
    ("HDR Color Science", _HDR_MAPPINGS, _HDR_DISPLAY),
    ("LocateAnything", _LOCATE_MAPPINGS, _LOCATE_DISPLAY),
    ("Segment (C2C)", _SEGMENT_MAPPINGS, _SEGMENT_DISPLAY),
    ("Facepoints", _FACEPOINTS_MAPPINGS, _FACEPOINTS_DISPLAY),
    ("Face Guide GNM", _GNM_GUIDE_MAPPINGS, _GNM_GUIDE_DISPLAY),
    ("Image Suite", _IMAGE_SUITE_MAPPINGS, _IMAGE_SUITE_DISPLAY),
    ("Latent Mask Ops", _LATENT_MASK_OPS_MAPPINGS, _LATENT_MASK_OPS_DISPLAY),
    ("Olm VFX Color/LUT/Scopes", _OLM_VFX_MAPPINGS, _OLM_VFX_DISPLAY),
    ("Pixaroma Pro & DragCrop", _PIXAROMA_OLM_MAPPINGS, _PIXAROMA_OLM_DISPLAY),
    ("Face Crop & Stitch Pro", _FACE_CROP_PRO_MAPPINGS, _FACE_CROP_PRO_DISPLAY),
    ("VFX Comp & Optics Pro", _VFX_COMP_PRO_MAPPINGS, _VFX_COMP_PRO_DISPLAY),
    ("VFX Element Replace Pro", _VFX_ELEM_REPLACE_MAPPINGS, _VFX_ELEM_REPLACE_DISPLAY),
    ("VFX 2D Prep Pro (Rust)", _VFX_2D_PREP_MAPPINGS, _VFX_2D_PREP_DISPLAY),
    ("Flow-DiT Pro Guidance", _VFX_FLOW_DIT_MAPPINGS, _VFX_FLOW_DIT_DISPLAY),
    ("Nano Banana", _NANOBANANA_MAPPINGS, _NANOBANANA_DISPLAY),
    ("Control AOV", _CONTROLFORGE_MAPPINGS, _CONTROLFORGE_DISPLAY),
    ("Clipboard TCL", _TCL_MAPPINGS, _TCL_DISPLAY),
    ("Restored VFX", _RESTORED_MAPPINGS, _RESTORED_DISPLAY),
]

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for _label, _maps, _disp in _C2C_FAMILIES:
    # L9.196: a class whose module failed to import is None - left out, with its display name
    _ok = {k: v for k, v in _maps.items() if v is not None}
    NODE_CLASS_MAPPINGS.update(_ok)
    NODE_DISPLAY_NAME_MAPPINGS.update({k: v for k, v in _disp.items() if k in _ok or k not in _maps})

C2C_LOAD_SUMMARY = {
    "pack": "ComfyUI-CustomNodePacks",
    "total": len(NODE_CLASS_MAPPINGS),
    "families": [[_lbl, len(_maps)] for _lbl, _maps, _ in _C2C_FAMILIES if len(_maps) > 0],
    "failed": [],
}
try:
    from .nodes._c2c_registry import summary as _c2c_reg_summary

    C2C_LOAD_SUMMARY["failed"] = [
        {
            "key": _rec["key"],
            "group": _rec["group"],
            "error": f"{_rec['exception_type']}: {_rec['message']}",
        }
        for _rec in _c2c_reg_summary()["failures"]
        if _rec.get("group") in ("nodes", "root")
    ]
except Exception:
    pass

# Front-end kill switch (L2.49): C2C_NO_FRONTEND=1 registers no web directory, so none of this pack's JS loads in
# the browser while its nodes keep working. One restart tells whether a front-end problem comes from this pack.
WEB_DIRECTORY = "./js"
if __import__("os").environ.get("C2C_NO_FRONTEND", "").strip() == "1":
    WEB_DIRECTORY = None

# ── One menu root for every Code2Collapse pack ─────────────────────────────
# Every node lands under "🐺 C2C/<pack>/<family>" in the Add Node menu and the
# node library (see _c2c_menu.py). Node ids are untouched, so saved workflows
# are unaffected. Guarded: a menu placement must never cost the pack its nodes.
try:
    from ._c2c_menu import rebrand_v1 as _c2c_menu_rebrand

    _c2c_menu_rebrand(
        NODE_CLASS_MAPPINGS, "\U0001F9F0 Core",
        strip=("C2C", "MEC", "MaskEditControl", "MaskEnhancedControl", "Code2Collapse",
               "ComfyUI-CustomNodePacks"),
        rename={
            "ModelAnalysis": "Model Analysis", "VideoMask": "Video Mask",
            "PromptRelay": "Prompt Relay", "LayerEffects": "Layer Effects",
            "RenderFarm": "Render Farm", "Masking": "Mask", "MaskMatting": "Matting",
            "Channels": "Mask", "Edit": "Mask", "Grounding": "Segmentation",
            "utils": "Utils",
        },
    )
except Exception as _c2c_menu_exc:  # noqa: BLE001
    import logging as _c2c_menu_log

    _c2c_menu_log.getLogger(__name__).warning("C2C menu root not applied: %s", _c2c_menu_exc)


__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

# ── Browsers re-check our .mjs modules after an update (L9.687) ───────
try:
    import server as _comfy_server_mjs
    from .nodes._mjs_cache import install as _install_mjs_cache
    _install_mjs_cache(_comfy_server_mjs.PromptServer.instance)
except Exception as _exc:  # noqa: BLE001 - a missing header must never stop the pack from loading
    print(f"[MEC] .mjs cache header not installed: {type(_exc).__name__}")

# ── Register server routes for Parameter Memory ──────────────────────
try:
    import server as _comfy_server
    from .nodes.parameter_memory import register_routes as _register_pm_routes
    _register_pm_routes(_comfy_server.PromptServer.instance)
    print("[MEC] Parameter Memory server route registered.")
except Exception:
    pass  # Server not available (e.g. during import-only testing)

# ── Autobatch: opt-in frame chunking (config reloads each prompt) ────
try:
    from .nodes._autobatch import register_prompt_hook as _c2c_autobatch_register
    _c2c_autobatch_register()
except Exception as _ab_exc:  # pragma: no cover
    try:
        _c2c_rec_fail(
            "autobatch", _ab_exc,
            hint="Automatic frame batching hook failed to register. "
                 "Set C2C_AUTOBATCH=0 to disable chunking.",
            group="nodes",
        )
    except Exception:
        import logging as _ab_log
        _ab_log.getLogger("C2C").warning("[C2C] autobatch hook failed: %s", _ab_exc)

# ── Register C2C Vault routes ────────────────────────────────────────
# The password only ever travels over these routes. It is never a widget and
# never enters the queued prompt, so it cannot be serialised into the workflow
# JSON that the vault exists to protect.
try:
    if _register_vault_routes is not None:
        import server as _comfy_server_vault
        _register_vault_routes(_comfy_server_vault.PromptServer.instance)
except Exception:
    pass  # Server not available
try:
    if _secure_subgraph is not None:
        import server as _comfy_server_ss
        _secure_subgraph.install_message_filter(_comfy_server_ss.PromptServer.instance)
        try:   # V6-A: locked parameter values never reach history, PNG metadata or the queue views
            from .nodes import lock_params as _lock_params
            _lock_params.install(_comfy_server_ss.PromptServer.instance)
        except Exception as _exc:  # noqa: BLE001 - the vault routes below must register regardless
            print(f"[C2C] lock parameters: server redaction not installed: {_exc}")
        from .nodes import secure_subgraph_routes as _ss_routes
        _ss_routes.register_routes(_comfy_server_ss.PromptServer.instance)
except Exception:
    pass  # Server not available

# ── Register server routes for Video Mask Editor ─────────────────────
try:
    import server as _comfy_server_vme
    if _register_vme_routes is not None:
        _register_vme_routes(_comfy_server_vme.PromptServer.instance)
except Exception:
    pass  # Server not available

# L9.537: Mask Placement track preview (POST /c2c/mask_placement/track_preview, local only)
try:
    import server as _comfy_server_mpt
    _register_mpt_routes, = _c2c_try_import(".nodes._mask_placement_routes", "register_routes")
    if _register_mpt_routes is not None:
        _register_mpt_routes(_comfy_server_mpt.PromptServer.instance)
except Exception:
    pass  # Server not available

# L9.402: Video Frame Player float pixel readout (GET /c2c/vfp/pixel)
try:
    import server as _comfy_server_vfp
    _register_vfp_pixel, = _c2c_try_import(".nodes.video_frame_player", "register_pixel_routes")
    if _register_vfp_pixel is not None:
        _register_vfp_pixel(_comfy_server_vfp.PromptServer.instance)
except Exception:
    pass  # Server not available

# L9.589 U3: Video Comparer Erase save and Align (POST /c2c/compare/erase_save, /c2c/compare/align)
try:
    import server as _comfy_server_cmp
    _register_compare_routes, = _c2c_try_import(".nodes._compare_erase", "register_routes")
    if _register_compare_routes is not None:
        _register_compare_routes(_comfy_server_cmp.PromptServer.instance)
except Exception:
    pass  # Server not available

# ── Register server routes for Image Mask Editor (C2C) ───────────────
try:
    if _register_imemask_routes is not None:
        import server as _comfy_server_ime
        _register_imemask_routes(_comfy_server_ime.PromptServer.instance)
except Exception:
    pass  # Server not available

# ── Register Clipboard TCL (Nuke-style copy/paste) routes ────────────
try:
    import server as _comfy_server_tcl
    _register_tcl_routes(_comfy_server_tcl.PromptServer.instance)
    print("[MEC] Clipboard TCL (Nuke-style copy/paste) routes registered.")
except Exception:
    pass  # Server not available

# ── Register NukeNodeMax server-side hooks & routes ───────────────────
try:
    import server as _comfy_server  # noqa: F811
    _ps = _comfy_server.PromptServer.instance
    # Surface the central failure registry FIRST so it's queryable even if
    # everything below fails to register.
    try:
        _c2c_reg_register_routes(_ps)
    except Exception as _re:
        print(f"[C2C] registry routes deferred: {_re}")
    try:  # L3.01: settings registry schema / effective routes
        from .nodes._c2c_settings import register_routes as _c2c_settings_routes
        _c2c_settings_routes(_ps)
    except Exception as _se:  # noqa: BLE001 - static JS settings keep working without it
        print(f"[C2C] settings registry routes unavailable: {_se}")
    try:  # L3.04: C2C Control Center report (local only)
        from .nodes._c2c_control_center import register_routes as _c2c_control_routes
        _c2c_control_routes(_ps)
    except Exception as _ce:  # noqa: BLE001
        print(f"[C2C] Control Center route unavailable: {_ce}")
    try:  # Node Identity: admin policy + permission answers (docs/node-identity.md)
        from .nodes.node_identity.routes import register_routes as _c2c_ni_routes
        _c2c_ni_routes(_ps)
    except Exception as _nie:  # noqa: BLE001 - titles / renaming keep their local defaults without it
        print(f"[C2C] Node Identity routes unavailable: {_nie}")
    for _hook, _args in ((_register_integrity_routes, (_ps,)), (_start_integrity_scan, ()),
                         (_install_insight_hook, ())):
        if _hook is not None:                    # L9.196: a module that failed to import is skipped, not fatal
            _hook(*_args)
    try:  # L9.605 S1 Precision Guard: detect-only executor hooks (C2C_PRECISION=0 = not installed) + its routes
        from .nodes import _precision_guard as _c2c_precision
        _c2c_precision.install()
        _c2c_precision.register_routes(_ps)
    except Exception as _pg:  # noqa: BLE001 - the pack keeps loading without it
        print(f"[C2C] precision guard unavailable: {_pg}")
    try:  # L9.632 Universal Mask Finish: node.properties.c2c_mask_finish hooks (C2C_MASK_FINISH_DISABLE=1 = off)
        from .nodes import _mask_finish as _c2c_mask_finish
        _c2c_mask_finish.install()
        _c2c_mask_finish.register_routes(_ps)
    except Exception as _mf:  # noqa: BLE001 - the pack keeps loading without it
        print(f"[C2C] mask finish unavailable: {_mf}")
    try:
        from .nodes.mec_diagnostics_api import (
            register_routes as _register_mec_diag_routes,
            install_insight_bridge as _install_mec_diag_bridge,
        )
        _register_mec_diag_routes(_ps)
        _install_mec_diag_bridge()
        print("[MEC] mec_diagnostics sidebar API registered.")
    except Exception as _diag_e:
        print(f"[MEC] mec_diagnostics deferred: {_diag_e}")
    try:
        # L7.99: Inpaint Crop Pro's preview follows a changed setting without a run (/c2c/inpaint_crop/plan)
        from .nodes._inpaint_preview_live import register_routes as _register_inpaint_live_routes
        _register_inpaint_live_routes(_ps)
    except Exception as _il:
        print(f"[MEC] inpaint crop live preview deferred: {_il}")
    try:
        # A28: per-node-type status for the layout engine's c2c_show_if_status (js/_c2c_node_layout.js)
        from .nodes._node_status import register_routes as _register_node_status_routes
        _register_node_status_routes(_ps)
    except Exception as _ns:
        print(f"[C2C] node status route deferred: {_ns}")
    try:
        from .nodes.node_explain import register_routes as _register_node_explain_routes
        _register_node_explain_routes(_ps)
        print("[MEC] node_explain routes registered.")
    except Exception as _ne:
        print(f"[MEC] node_explain deferred: {_ne}")
    try:
        from .nodes.error_translator import register_routes as _register_error_translator_routes
        _register_error_translator_routes(_ps)
        print("[MEC] error_translator routes registered.")
    except Exception as _et:
        print(f"[MEC] error_translator deferred: {_et}")
    try:
        from .nodes.ai_workflow_builder import register_routes as _register_wf_builder_routes
        _register_wf_builder_routes(_ps)
        print("[MEC] ai_workflow_builder routes registered.")
    except Exception as _wb:
        print(f"[MEC] ai_workflow_builder deferred: {_wb}")
    try:
        from .nodes.ai_diagnose import register_routes as _register_ai_diagnose_routes
        _register_ai_diagnose_routes(_ps)
        print("[MEC] ai_diagnose routes registered.")
    except Exception as _ad:
        print(f"[MEC] ai_diagnose deferred: {_ad}")
    try:
        from .nodes.error_introspector import register_routes as _register_error_introspector_routes
        _register_error_introspector_routes(_ps)
        print("[MEC] error_introspector routes registered.")
    except Exception as _ei:
        print(f"[MEC] error_introspector deferred: {_ei}")
    try:
        # Model Browser backend (/c2c/models/search|download|dest_dirs). The JS
        # panel (c2c_model_browser.js) has shipped for a while but this
        # registration was missing — every search 404'd ("Error: check console").
        from .nodes.model_browser_routes import register_routes as _register_model_browser_routes
        _register_model_browser_routes(_ps)
        print("[MEC] model_browser routes registered.")
    except Exception as _mb:
        print(f"[MEC] model_browser deferred: {_mb}")
    try:                                                # body node window (L9.519): model list, clip and mask files
        from .nodes import _body_auto as _body_auto_routes, _body_models as _body_model_routes
        _body_model_routes.register_routes(_ps)
        _body_auto_routes.register_routes(_ps)
    except Exception as _ba:
        print(f"[MEC] body node routes deferred: {_ba}")
    try:
        from .nodes.flamegraph import register_routes as _register_flamegraph_routes
        _register_flamegraph_routes(_ps)
        print("[MEC] flamegraph routes registered.")
    except Exception as _fg:
        print(f"[MEC] flamegraph deferred: {_fg}")
    try:
        from .nodes.tensor_inspector import register_routes as _register_tensor_inspector_routes
        _register_tensor_inspector_routes(_ps)
        print("[MEC] tensor_inspector routes registered.")
    except Exception as _ti:
        print(f"[MEC] tensor_inspector deferred: {_ti}")
    try:
        from .nodes.token_counter import register_routes as _register_token_counter_routes
        _register_token_counter_routes(_ps)
        print("[MEC] token_counter routes registered.")
    except Exception as _tc:
        print(f"[MEC] token_counter deferred: {_tc}")
    try:
        from .nodes.group_presets import register_routes as _register_group_presets_routes
        _register_group_presets_routes(_ps)
        print("[MEC] group_presets routes registered.")
    except Exception as _gp:
        print(f"[MEC] group_presets deferred: {_gp}")
    try:
        from .nodes.cost_estimator import register_routes as _register_cost_estimator_routes
        _register_cost_estimator_routes(_ps)
        print("[MEC] cost_estimator routes registered.")
    except Exception as _ce:
        print(f"[MEC] cost_estimator deferred: {_ce}")
    try:
        from .nodes.wizard import register_routes as _register_wizard_routes
        _register_wizard_routes(_ps)
        print("[MEC] wizard routes registered.")
    except Exception as _wz:
        print(f"[MEC] wizard deferred: {_wz}")
    try:
        from .nodes.workflow_doctor import register_routes as _register_workflow_doctor_routes
        _register_workflow_doctor_routes(_ps)
        print("[C2C] workflow_doctor routes registered.")
    except Exception as _wd:
        print(f"[C2C] workflow_doctor deferred: {_wd}")
    try:
        from .nodes.c2c_int_aggregator import register_routes as _register_c2c_int_routes
        _register_c2c_int_routes(_ps)
        print("[C2C] int aggregator routes registered (/c2c/int/*).")
    except Exception as _int:
        print(f"[C2C] int aggregator deferred: {_int}")
    try:
        from .nodes.c2c_doctor import register_routes as _register_c2c_doctor_routes
        _register_c2c_doctor_routes(_ps)
        print("[C2C] doctor routes registered (/c2c/doctor/{pyenv,disk,scan_file}).")
    except Exception as _doc:
        print(f"[C2C] doctor deferred: {_doc}")
    try:
        from .nodes.c2c_workflow_library import register_routes as _register_c2c_library_routes
        _register_c2c_library_routes(_ps)
        print("[C2C] workflow library routes registered (/c2c/library/{locations,scan,load}).")
    except Exception as _lib:
        print(f"[C2C] workflow library deferred: {_lib}")
    try:
        from .nodes._c2c_autoconnect import register_routes as _register_c2c_autoconnect_routes
        _register_c2c_autoconnect_routes(_ps)
        print("[C2C] autoconnect routes registered (/c2c/autoconnect/*).")
    except Exception as _ac:
        print(f"[C2C] autoconnect deferred: {_ac}")
    try:
        from .nodes.c2c_sys_metrics import register_routes as _register_c2c_sys_metrics_routes
        _register_c2c_sys_metrics_routes(_ps)
        print("[C2C] sys metrics routes registered (/c2c/sys/metrics).")
    except Exception as _sm:
        print(f"[C2C] sys metrics deferred: {_sm}")
    try:
        from .nodes._c2c_vram_headroom import register_routes as _register_vram_headroom_routes
        _register_vram_headroom_routes()
        print("[C2C] browser VRAM headroom routes registered (/c2c/memory/browser_headroom).")
    except Exception as _vh:
        print(f"[C2C] browser VRAM headroom deferred: {_vh}")
    try:
        from .nodes._c2c_gpu_spill import register_routes as _register_gpu_spill_routes
        if _register_gpu_spill_routes():
            print("[C2C] GPU spill check registered (/c2c/gpu/peak).")
    except Exception as _gs:
        print(f"[C2C] GPU spill check deferred: {_gs}")
    try:
        from .nodes.c2c_video.routes import register_routes as _register_c2c_video_routes
        _register_c2c_video_routes()
        print("[C2C] video loader routes registered (/c2c/video/probe, /c2c/video/preview).")
    except Exception as _cvr:
        print(f"[C2C] video loader routes deferred: {_cvr}")
    try:
        from .nodes.seedvr2_preview import register as _register_seedvr2_preview
        if _register_seedvr2_preview():
            print("[C2C] SeedVR2 preview ready (attaches to the numz SeedVR2 upscaler when it runs).")
    except Exception as _s2p:
        print(f"[C2C] SeedVR2 preview deferred: {_s2p}")
    try:
        from .nodes._c2c_secrets import register_routes as _register_c2c_secrets_routes, backend_name as _c2c_secrets_backend
        _register_c2c_secrets_routes(_ps)
        print(f"[C2C] secrets vault routes registered (/c2c/secrets/*) backend={_c2c_secrets_backend()}.")
    except Exception as _sec:
        print(f"[C2C] secrets vault deferred: {_sec}")
    try:
        from .nodes.style_presets import register_routes as _register_style_presets_routes
        _register_style_presets_routes(_ps)
        print("[C2C] style_presets routes registered.")
    except Exception as _sp:
        print(f"[C2C] style_presets deferred: {_sp}")
    # ── C2C Preset Hub (live aggregator: lexica/civitai/hf/openart/pdexter/issues) ─
    try:
        from .nodes._c2c_preset_hub import register_routes as _register_preset_hub_routes
        _register_preset_hub_routes(_ps)
        print("[C2C] preset hub routes registered (/c2c/presets/*).")
    except Exception as _ph:
        print(f"[C2C] preset hub deferred: {_ph}")
    try:
        from .nodes.mask_matting.integrity_bridge import register_routes as _register_integrity_bridge_routes
        _register_integrity_bridge_routes(_ps)
        print("[C2C] mask_integrity bridge routes registered.")
    except Exception as _ib:
        print(f"[C2C] mask_integrity bridge deferred: {_ib}")
    # ── C2C AI spine (v2.0-dev) ────────────────────────────────────
    try:
        from .c2c_ai.api_routes import register_routes as _register_c2c_ai_routes
        from .c2c_ai.bootstrap import bootstrap as _c2c_ai_bootstrap
        _register_c2c_ai_routes(_ps)
        _c2c_ai_bootstrap()
        print("[C2C AI] spine registered (/c2c/ai/*).")
    except Exception as _ai:
        print(f"[C2C AI] spine deferred: {_ai}")
    # ── C2C prompt library (Gallery sources: lexica today; civitai/openart next) ─
    try:
        from .c2c_ai.prompt_library import register_routes as _register_c2c_prompts_routes
        _register_c2c_prompts_routes(_ps)
        print("[C2C AI] prompt library registered (/c2c/prompts/*).")
    except Exception as _pl:
        print(f"[C2C AI] prompt library deferred: {_pl}")
    # ── C2C dep-conflict checker (Manager integration) ─────────────
    try:
        from .nodes.dep_check_routes import register_routes as _register_depcheck_routes
        _register_depcheck_routes(_ps)
        print("[C2C] depcheck routes registered (/c2c/depcheck/*).")
    except Exception as _dc:
        print(f"[C2C] depcheck routes deferred: {_dc}")
    try:
        from .nodes.completion_clips_routes import register_routes as _register_completion_clips_routes
        _register_completion_clips_routes(_ps)
        print("[C2C] completion clips routes registered (/c2c/completion_fx/*).")
    except Exception as _cc:
        print(f"[C2C] completion clips routes deferred: {_cc}")
    # ── Automation panels (L9.39): Scheduled Queue, Watch Folder, Webhooks. The OmniBar panels shipped long
    # ago but these modules were never imported, so every panel call 404'd. Each loop starts only when a job,
    # watcher or outbound endpoint exists.
    for _c2c_auto_mod, _c2c_auto_label in (("scheduled_queue_routes", "scheduled queue (/c2c/schedule/*)"),
                                            ("watch_folder_routes", "watch folder (/c2c/watchfolder/*)"),
                                            ("webhook_routes", "webhooks (/c2c/webhook/*)")):
        try:
            _c2c_auto = __import__("importlib").import_module(f".nodes.{_c2c_auto_mod}", __name__)
            _c2c_auto.register_routes(_ps)
            print(f"[C2C] {_c2c_auto_label} routes registered.")
        except Exception as _au:
            print(f"[C2C] {_c2c_auto_label} deferred: {_au}")
    try:
        from .nodes._legacy_replacements import register as _register_legacy_replacements
        _n_legacy = _register_legacy_replacements(_ps)
        print(f"[C2C] {_n_legacy} legacy node replacements registered (old saved workflows -> unified nodes).")
    except Exception as _lr:
        print(f"[C2C] legacy replacements deferred: {_lr}")
    print("[MEC] NukeNodeMax routes + hooks registered.")
except Exception as _e:
    print(f"[MEC] NukeNodeMax server hooks deferred: {_e}")

_c2c_fam_part = ", ".join(f"{_lbl} {_n}" for _lbl, _n in C2C_LOAD_SUMMARY["families"])
_c2c_n_failed = len(C2C_LOAD_SUMMARY["failed"])
_c2c_line = (
    f"[C2C] CustomNodePacks: {C2C_LOAD_SUMMARY['total']} nodes loaded "
    f"({_c2c_fam_part}) - {_c2c_n_failed} failed"
)
if C2C_LOAD_SUMMARY["failed"]:
    _c2c_fail_part = "; ".join(
        f"{_f['key']} ({_f['error'][:80]})" for _f in C2C_LOAD_SUMMARY["failed"]
    )
    _c2c_line += f" : {_c2c_fail_part}"
print(_c2c_line)
if C2C_LOAD_SUMMARY["failed"]:
    print(
        "[C2C] CustomNodePacks: the [C2C registry] lines above say how to fix "
        "each failed family."
    )
