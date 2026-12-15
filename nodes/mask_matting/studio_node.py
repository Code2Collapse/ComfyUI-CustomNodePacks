"""L9.547 S4: MaskOpsStudioMEC ("Mask + Matting Studio").

A preset front for MaskOpsMEC: it fills every MaskOpsMEC input from MaskOpsMEC.INPUT_TYPES() defaults, applies the
Studio preset (only keys MaskOpsMEC really has), then the Studio widgets, passes unique_id through (live event and
GET /c2c/maskops/track_health?id=<studio node id>) and calls MaskOpsMEC.execute. No engine code is copied.

Outputs are mapped by NAME (design Revision 2, R1): mask <- binary_mask, alpha <- alpha, comp_mask <- comp_mask,
foreground <- clean_foreground. No info output (owner decision D-L9.547a). Inputs exposed now: CONTRACT v1 minus the
slices that are not built yet (S1 auto-negatives / strict edits, S5, S8); S3 (temporal_median, edge_snap,
chroma_guard) is exposed and set by the presets.
"""
from __future__ import annotations

from typing import Any, Dict

from .node import MaskOpsMEC

PRESETS = ("Zero-Bleed Clean", "Fast", "Hair Detail", "Custom")

# CONTRACT v1 preset rows; keys MaskOpsMEC does not have (yet) are dropped at call time (see _preset_kwargs)
PRESET_TABLE: Dict[str, Dict[str, Any]] = {
    "Zero-Bleed Clean": {"subject_preset": "custom", "quality_mode": "max_fidelity", "auto_quality": True,
                         "pick_auto_negatives": True, "strict_edits": True,
                         "min_blob_px": 500, "keep_largest_n": 1, "max_hole_px": 200, "temporal_median": "3_frame",
                         "edge_snap": 0.6, "chroma_guard": 0.4, "crop_track_zoom": "auto"},
    "Fast": {"subject_preset": "custom", "quality_mode": "fast", "auto_quality": True,
             "pick_auto_negatives": True, "strict_edits": True,
             "min_blob_px": 0, "keep_largest_n": 0, "max_hole_px": 0, "temporal_median": "off",
             "edge_snap": 0.0, "chroma_guard": 0.0, "crop_track_zoom": "off"},
    "Hair Detail": {"subject_preset": "hair", "quality_mode": "max_fidelity", "auto_quality": True,
                    "pick_auto_negatives": True, "strict_edits": True,
                    "min_blob_px": 200, "keep_largest_n": 0, "max_hole_px": 0, "temporal_median": "3_frame",
                    "edge_snap": 0.3, "chroma_guard": 0.0, "crop_track_zoom": "auto"},
    "Custom": {},
}

STUDIO_MAP = {"mask": "binary_mask", "alpha": "alpha", "comp_mask": "comp_mask", "foreground": "clean_foreground"}
STUDIO_NAMES = ("mask", "alpha", "comp_mask", "foreground")
STUDIO_INDEX = tuple(MaskOpsMEC.RETURN_NAMES.index(STUDIO_MAP[n]) for n in STUDIO_NAMES)
assert tuple(MaskOpsMEC.RETURN_NAMES[i] for i in STUDIO_INDEX) == tuple(STUDIO_MAP[n] for n in STUDIO_NAMES)
assert tuple(MaskOpsMEC.RETURN_TYPES[i] for i in STUDIO_INDEX) == ("MASK", "MASK", "MASK", "IMAGE"), \
    "MaskOpsStudioMEC output map no longer matches MaskOpsMEC.RETURN_TYPES"

# widgets taken from MaskOpsMEC's own spec (same type, options, default, tooltip)
_REQUIRED_FROM_BASE = ("subject_preset", "quality_mode")
_OPTIONAL_FROM_BASE = ("external_mask", "exclude_mask", "text_prompt", "exclude_text", "picks",
                       "min_blob_px", "keep_largest_n", "max_hole_px", "propagate_mode",
                       "temporal_median", "edge_snap", "chroma_guard")   # + L9.547 S3 (appended)


def _base_spec() -> Dict[str, Any]:
    spec = MaskOpsMEC.INPUT_TYPES()
    return {**spec.get("required", {}), **spec.get("optional", {})}


def base_defaults() -> Dict[str, Any]:
    """Every MaskOpsMEC input with a default (COMBO without one = its first option); inputs without = absent."""
    out: Dict[str, Any] = {}
    for name, s in _base_spec().items():
        o = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
        if "default" in o:
            out[name] = o["default"]
        elif isinstance(s[0], (list, tuple)) and s[0]:
            out[name] = s[0][0]
    return out


def _preset_kwargs(preset: str) -> Dict[str, Any]:
    if preset not in PRESET_TABLE:
        raise ValueError(f"preset {preset!r} is not one of {', '.join(PRESETS)}.")
    names = set(_base_spec())
    return {k: v for k, v in PRESET_TABLE[preset].items() if k in names}


class MaskOpsStudioMEC:
    """Mask + Matting Studio: MaskOpsMEC behind a preset, with four clean outputs."""

    CATEGORY = MaskOpsMEC.CATEGORY
    DESCRIPTION = ("Mask + Matting Studio: MaskOpsMEC with presets (Zero-Bleed Clean, Fast, Hair Detail, Custom) "
                   "and four outputs: binary mask, alpha, comp mask and clean foreground.")
    FUNCTION = "execute"
    RETURN_TYPES = ("MASK", "MASK", "MASK", "IMAGE")
    RETURN_NAMES = STUDIO_NAMES
    OUTPUT_TOOLTIPS = (
        "Binary mask (MaskOpsMEC binary_mask: alpha >= edge_threshold, after the anti-speck stack).",
        "Soft alpha matte (MaskOpsMEC alpha).",
        "Comp mask (MaskOpsMEC comp_mask, made after the anti-speck stack).",
        "Clean premultiplied foreground (MaskOpsMEC clean_foreground).",
    )

    @classmethod
    def INPUT_TYPES(cls):
        base = _base_spec()
        req = {"image": base["image"],
               "preset": (list(PRESETS), {
                   "default": "Zero-Bleed Clean",
                   "tooltip": "Zero-Bleed Clean / Fast / Hair Detail set the quality and clean-up controls for you "
                              "(your widget values for those are ignored). Custom = your widget values.",
               })}
        for n in _REQUIRED_FROM_BASE:
            req[n] = base[n]
        opt = {n: base[n] for n in _OPTIONAL_FROM_BASE if n in base}
        return {"required": req, "optional": opt, "hidden": {"unique_id": "UNIQUE_ID"}}

    @staticmethod
    def _kwargs(image, preset, subject_preset, quality_mode, unique_id=None, **widgets) -> Dict[str, Any]:
        kw = base_defaults()
        names = set(_base_spec())                       # every MaskOpsMEC input, with or without a default
        kw.update({k: v for k, v in widgets.items() if k in names})
        kw.update(subject_preset=subject_preset, quality_mode=quality_mode)
        if str(preset) != "Custom":
            kw.update(_preset_kwargs(str(preset)))      # a preset wins over the widgets it sets
        else:
            _preset_kwargs("Custom")
        kw["image"] = image
        kw["unique_id"] = unique_id
        return kw

    @classmethod
    def IS_CHANGED(cls, image=None, preset="Zero-Bleed Clean", subject_preset="custom", quality_mode="balanced",
                   unique_id=None, **widgets):
        return MaskOpsMEC.IS_CHANGED(**cls._kwargs(image, preset, subject_preset, quality_mode, unique_id, **widgets))

    def execute(self, image, preset, subject_preset, quality_mode, unique_id=None, **widgets):
        kw = self._kwargs(image, preset, subject_preset, quality_mode, unique_id, **widgets)
        out = MaskOpsMEC().execute(**kw)
        return tuple(out[i] for i in STUDIO_INDEX)


NODE_CLASS_MAPPINGS = {"MaskOpsStudioMEC": MaskOpsStudioMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"MaskOpsStudioMEC": "Mask + Matting Studio"}
