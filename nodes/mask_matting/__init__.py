"""
MaskMattingMEC — single-node multi-backend segmentation + matting pipeline.

Architecture
------------
This package provides ONE ComfyUI node ``MaskMattingMEC`` that wraps a
catalog of segmenter and matter backends behind a uniform interface.

Sub-packages:
    * ``segmenters`` – classes that turn (image, prompts) → coarse mask.
    * ``matters``    – classes that turn (image, mask/trimap) → alpha.

Each backend module declares:
    KEY            (str)  unique stable id used in widgets / JSON
    DISPLAY        (str)  human-readable label
    STATUS         (str)  "ready" | "experimental" | "missing-deps"
    MODELS_KEY     (str)  folder_paths key for its weights
    SUPPORTS_MODES (set)  any of {"points","bbox","text","video","auto"}

The main node is intentionally registered in ``node.py`` and exported via
``NODE_CLASS_MAPPINGS`` from this ``__init__.py``.

All weights are looked up through ``folder_paths`` (per project rules) and
auto-downloaded only when the user opts in (``auto_download=True``).
This pack contains ZERO Forbidden-Vision (AGPL) code.
"""
from __future__ import annotations

try:
    from .._c2c_registry import record_failure as _c2c_rec
except Exception:  # pragma: no cover
    _c2c_rec = None  # type: ignore

# The base MaskOpsMEC node — guarded so a failure here (e.g. a missing helper
# module) records a clear diagnostic and lets the rest of the pack load,
# instead of raising out of this package's __init__ and killing every node
# in ComfyUI-CustomNodePacks.
try:
    from .node import MaskOpsMEC
    from .node import NODE_CLASS_MAPPINGS as _MO_MAPPINGS
    from .node import NODE_DISPLAY_NAME_MAPPINGS as _MO_DISPLAY
except Exception as _exc:  # pragma: no cover
    if _c2c_rec is not None:
        _c2c_rec(
            "MaskOpsMEC", _exc,
            hint="A mask_matting helper failed to import. Check that "
                 "nodes/mask_matting/_reanchor.py exists and opencv-python / "
                 "transformers are installed.",
            group="mask_matting",
        )
    else:
        import logging
        logging.getLogger("MEC.MaskMatting").warning(
            "MaskOpsMEC unavailable: %s", _exc
        )
    MaskOpsMEC = None  # type: ignore
    _MO_MAPPINGS, _MO_DISPLAY = {}, {}

try:
    from .temporal_node import (
        MaskTemporalMEC,
        NODE_CLASS_MAPPINGS as _MT_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _MT_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    if _c2c_rec is not None:
        _c2c_rec(
            "MaskTemporalMEC", _exc,
            hint="Install `opencv-python` and `scipy` for temporal mask consistency.",
            group="mask_matting",
        )
    else:
        import logging
        logging.getLogger("MEC.MaskMatting").warning(
            "MaskTemporalMEC unavailable: %s", _exc
        )
    MaskTemporalMEC = None  # type: ignore
    _MT_MAPPINGS, _MT_DISPLAY = {}, {}

try:
    from .refine_node import (
        MaskRefineMEC,
        NODE_CLASS_MAPPINGS as _MR_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _MR_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    if _c2c_rec is not None:
        _c2c_rec(
            "MaskRefineMEC", _exc,
            hint="Install `pydensecrf` (or fallback path) and `scipy` for full mask refine stages.",
            group="mask_matting",
        )
    else:
        import logging
        logging.getLogger("MEC.MaskMatting").warning(
            "MaskRefineMEC unavailable: %s", _exc
        )
    MaskRefineMEC = None  # type: ignore
    _MR_MAPPINGS, _MR_DISPLAY = {}, {}

# L7.114: the Matte viewer's three hidden helper nodes (nodes/c2c_viewer, DEV_ONLY) register with Mask + Matting -
# they exist only for its viewer. Guarded: a helper failure never costs the mask nodes.
try:
    from ..c2c_viewer import (
        NODE_CLASS_MAPPINGS as _VW_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _VW_DISPLAY,
    )
except Exception as _exc:  # pragma: no cover
    if _c2c_rec is not None:
        _c2c_rec("C2CViewerHelpers", _exc, hint="The Mask + Matting viewer cannot load plates or find objects.",
                 group="mask_matting")
    _VW_MAPPINGS, _VW_DISPLAY = {}, {}

# L9.547 S4's MaskOpsStudioMEC was removed by owner order (2026-12-15, decision D-L9.547b): saved graphs migrate to
# MaskOpsMEC (nodes/_legacy_replacements.json; front-end migration in js).

NODE_CLASS_MAPPINGS = {
    **_MO_MAPPINGS, **_MT_MAPPINGS, **_MR_MAPPINGS, **(_VW_MAPPINGS if _MO_MAPPINGS else {}),
}
NODE_DISPLAY_NAME_MAPPINGS = {
    **_MO_DISPLAY, **_MT_DISPLAY, **_MR_DISPLAY, **(_VW_DISPLAY if _MO_MAPPINGS else {}),
}

__all__ = [
    "MaskOpsMEC", "MaskTemporalMEC", "MaskRefineMEC",
    "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS",
    "morph_erode", "morph_dilate", "morph_open", "morph_close", "morph_gradient",
]

from .utils import morph_erode, morph_dilate, morph_open, morph_close, morph_gradient


# The widget-visibility spec, served to the front-end. Guarded: a failure here
# must never take the mask nodes out of the menu, and the front-end already
# falls back to showing every control when the route is unreachable.
try:
    from ._visibility import register_routes as _reg_vis
    _reg_vis()
except Exception as _vis_exc:  # noqa: BLE001
    import logging as _lg
    _lg.getLogger("MEC.MaskMatting").warning(
        "[MEC] mask visibility route not registered: %s", _vis_exc)


# L9.530 d: GET /c2c/maskops/track_health (guarded like the visibility route)
try:
    from ._anchors import register_routes as _reg_anchors
    _reg_anchors()
except Exception as _anc_exc:  # noqa: BLE001
    import logging as _lg
    _lg.getLogger("MEC.MaskMatting").warning("[MEC] track health route not registered: %s", _anc_exc)

# L9.602: GET /c2c/maskops/colour_parts (the colour band matte's part chips; local UI only; guarded likewise)
try:
    from ._colour_band import register_routes as _reg_cparts
    _reg_cparts()
except Exception as _cp_exc:  # noqa: BLE001
    import logging as _lg
    _lg.getLogger("MEC.MaskMatting").warning("[MEC] colour parts route not registered: %s", _cp_exc)

# L9.577: GET /c2c/maskops/clean_plate (the auto clean plate's previews + info; local UI only; guarded likewise)
try:
    from ._clean_plate import register_routes as _reg_cplate
    _reg_cplate()
except Exception as _cpl_exc:  # noqa: BLE001
    import logging as _lg
    _lg.getLogger("MEC.MaskMatting").warning("[MEC] clean plate route not registered: %s", _cpl_exc)

# 1-frame Sapiens2 visual part preview route: POST /c2c/mask_matting/sapiens_preview
try:
    from ._parts_sapiens2 import register_routes as _reg_sap
    _reg_sap()
except Exception as _sap_exc:  # noqa: BLE001
    import logging as _lg
    _lg.getLogger("MEC.MaskMatting").warning("[MEC] sapiens2 preview route not registered: %s", _sap_exc)
