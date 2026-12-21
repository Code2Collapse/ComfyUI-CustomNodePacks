"""L9.605 S1 - static class lists (design sections 2.3 by_design, 3.3 deny-list). Data only.

Matching is by class_type string and by the defining module's name (``cls.__module__``; ComfyUI loads a custom node
pack under its folder name). The user-editable deny file (``c2c/precision_classes.json``, POST /classes) is S3.
"""
from __future__ import annotations

from typing import Dict, Optional

REGISTRY_VERSION = 1

# 2.3 / 3.3: intentional 8-bit outputs and model-input hints (PACKS class (d)); verdict ``by_design``, no detection.
BY_DESIGN = frozenset({
    "LTXVPreprocess", "ImageQuantize", "ImageColorToMask", "ImageHistogram",
})
DENY = frozenset({
    # KJ (PACKS row 16)
    "BatchCLIPSeg", "SeparateMasks", "ColorToMask",
    # SAM2 (row 26)
    "Sam2Segmentation", "Sam2AutoSegmentation", "Sam2VideoSegmentation", "Sam2VideoSegmentationAddPoints",
    # Impact detector / SEGS (rows 17-18)
    "SimpleDetectorForAnimateDiff", "SAM2VideoDetectorSEGS", "MaskToSEGS_for_AnimateDiff",
    # WanVideoWrapper drawn control (row 28)
    "LandmarksToImage", "FaceMaskFromPoseKeypoints",
    # controlnet_aux enhancer (row 21)
    "HintImageEnchance",
})
DENY_MODULE_PREFIXES = ("comfyui_controlnet_aux", "comfyui-segment-anything-2")

# 2.1.3 loader table (S1 subset: header-only probes; the PyAV probe / VHS / directory rule is S3)
LOADERS = frozenset({"LoadImage", "LoadEXRMEC"})
HDR_SOURCES = frozenset({"LoadEXRMEC"})

_CLASS_CACHE: Dict[type, Optional[str]] = {}


def classify(class_type: str, cls: type) -> Optional[str]:
    """'by_design' | 'deny' | None. Cached per class."""
    if class_type in BY_DESIGN:
        return "by_design"
    if class_type in DENY:
        return "deny"
    try:
        hit = _CLASS_CACHE[cls]
        return hit
    except (KeyError, TypeError):
        pass
    res = None
    try:
        mod = (getattr(cls, "__module__", "") or "").replace("\\", "/").lower()
        head = mod.split(".", 1)[0].rsplit("/", 1)[-1]
        if any(head.startswith(p) for p in DENY_MODULE_PREFIXES):
            res = "deny"
    except Exception:  # noqa: BLE001
        res = None
    try:
        _CLASS_CACHE[cls] = res
    except TypeError:
        pass
    return res
