"""L9.605 class lists (design sections 2.3, 3.2, 3.3) + the user deny file (S3).

Matching is by class_type string and by the defining module's name (``cls.__module__``; ComfyUI loads a custom node
pack under its folder name).

User deny file (S3, design 3.2): ``<user dir>/c2c/precision_classes.json`` =
``{"version": 1, "deny": [class_type...], "undeny": [class_type...]}``. ``deny`` adds classes; ``undeny`` removes a
SHIPPED deny entry (or a module-prefix match) for this user. Written atomically (temp file + ``os.replace``) under a
lock; read once, then kept in memory (a POST /c2c/precision/classes replaces the in-memory copy). ``allow`` (S4) is
shipped data only and is not in this file.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from typing import Dict, Iterable, List, Optional, Tuple

log = logging.getLogger("C2C.PrecisionGuard")

REGISTRY_VERSION = 4          # 1 = S1 static lists; 2 = S3 I/O tables + user deny file; 3 = S4 repair allow-list;
#                               4 = S5 lanczos callers (+ DA3Inference in round 2; branch unreleased, kept at 4)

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

# 2.1.3 header-probe loaders handled in provenance.py (S1). The S3 reader table (VHS, CNP video, KJ) is advisor.READERS.
LOADERS = frozenset({"LoadImage", "LoadEXRMEC"})
HDR_SOURCES = frozenset({"LoadEXRMEC"})

# 2.4 / 4.1 (S5): core classes whose output goes through comfy.utils.lanczos (CORE #19-25, core 0.46.3 READ: every one
# reaches it through comfy.utils.common_upscale). value = the widget that selects the method (lanczos only when it is
# "lanczos"; a linked or missing widget counts as lanczos), None = lanczos is hard-coded (or the method sits in a nested
# dynamic input). While lanczosFloat is on these get the H5 cache-key salt; over-approximation is accepted (design 4.1).
LANCZOS_CALLERS: Dict[str, Optional[str]] = {
    "ImageScale": "upscale_method", "ImageScaleBy": "upscale_method", "ImageScaleToTotalPixels": "upscale_method",
    "ImageScaleToMaxDimension": "upscale_method", "ResizeAndPadImage": "interpolation",
    "ResizeImageMaskNode": "scale_method",
    "FluxKontextImageScale": None, "TextEncodeQwenImage21": None, "ReferenceMultiLatent": None,
    "TextEncodeFibo2": None, "ImageCropToMask": None, "ImageStitch": None,
    "MiniMaxH3ImageToVideo": None, "MiniMaxH3AddGuide": None, "MiniMaxH3ReferenceToVideo": None,
    "MiniMaxH3ImageConditioning": None, "PH3ImageConditioning": None,
    "Trellis2Conditioning": None, "Pixal3DConditioning": None, "Pixal3DMultiViewConditioning": None,
    "TripoSplatPreprocessImage": None, "DA3Inference": None,
    # L9.657: third-party callers of comfy.utils.common_upscale(..., "lanczos") (READ: KJNodes image_nodes.py resize();
    # MaskVidExperiments nodes_subject_crop.py _resize_image). Checked and NOT listed: MiniMaxH3_SubjectCrop / Uncrop
    # (the Suite resamples in float itself, mmx_utils/resample.py) and core CropByBBoxes (hard-coded "area").
    "ImageResizeKJv2": "upscale_method",
    "MVEx_SubjectCrop": None, "MVEx_SubjectCropAdvanced": None, "MVEx_SubjectUncrop": None,
}
# Not listed on purpose: samplers (HiDream-O1 conditioning resizes with lanczos inside model extra_conds at sample
# time). Salting every sampler would re-run sampling on each toggle; instead the H2 node gate (lanczos_float.NODE_ALLOW)
# gives any unlisted node core lanczos, so its output never depends on the flag and its cache never goes stale.


def lanczos_salt(class_type, inputs) -> bool:
    """True when this node may call comfy.utils.lanczos (static, before execution)."""
    if class_type not in LANCZOS_CALLERS:
        return False
    widget = LANCZOS_CALLERS[class_type]
    if widget is None or not isinstance(inputs, dict) or widget not in inputs:
        return True
    v = inputs[widget]
    if isinstance(v, (list, tuple)):                 # linked: [node_id, slot]
        return True
    return v == "lanczos"


USER_FILE_REL = ("c2c", "precision_classes.json")
MAX_ENTRIES = 2000
MAX_NAME = 256

_CLASS_CACHE: Dict[type, Optional[str]] = {}
_USER_LOCK = threading.Lock()
_WRITE_LOCK = threading.Lock()  # serialises the whole read-modify-write of the user file (S3 verify #1)
_USER: Dict[str, frozenset] = {}          # {"deny": frozenset, "undeny": frozenset}; empty dict = not loaded yet


# ── user deny file ───────────────────────────────────────────────────────────────────────────────────────────────
def user_file_path() -> Optional[str]:
    try:
        import folder_paths  # type: ignore
        return os.path.join(folder_paths.get_user_directory(), *USER_FILE_REL)
    except Exception:  # noqa: BLE001 - outside ComfyUI: no user dir, no file
        return None


def _clean(names: Iterable) -> List[str]:
    out = []
    if not isinstance(names, (list, tuple)):  # "deny": "abc" must not become three one-letter entries (S3 verify #4)
        return out
    for n in names:
        if isinstance(n, str) and n.strip() and len(n) <= MAX_NAME:
            out.append(n.strip())
    return sorted(set(out))


def _load_user() -> Dict[str, frozenset]:
    with _USER_LOCK:
        if _USER:
            return dict(_USER)
    deny, undeny = frozenset(), frozenset()
    path = user_file_path()
    if path and os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                deny = frozenset(_clean(data.get("deny"))[:MAX_ENTRIES])
                undeny = frozenset(_clean(data.get("undeny"))[:MAX_ENTRIES])
        except Exception as exc:  # noqa: BLE001 - a broken file is ignored (logged), never fatal
            log.warning("[precision] %s unreadable, ignored: %s", path, exc)
    with _USER_LOCK:
        if not _USER:
            _USER.update(deny=deny, undeny=undeny)
        return dict(_USER)


def _write_atomic(path: str, data: dict) -> None:
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".precision_classes.", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def validate_classes_body(body) -> Tuple[Optional[Tuple[List[str], List[str]]], Optional[Dict[str, str]]]:
    """((deny_add, deny_remove), None) or (None, {"error", "field"})."""
    if not isinstance(body, dict):
        return None, {"error": "body must be a JSON object", "field": ""}
    for k in body:
        if k not in ("deny_add", "deny_remove"):
            return None, {"error": "unknown field", "field": str(k)}
    res = []
    for k in ("deny_add", "deny_remove"):
        v = body.get(k, [])
        if not isinstance(v, list) or len(v) > MAX_ENTRIES:
            return None, {"error": "must be a list of class_type strings", "field": k}
        for n in v:
            if not isinstance(n, str) or not n.strip() or len(n) > MAX_NAME or any(c in n for c in "\r\n\0"):
                return None, {"error": "invalid class_type", "field": k}
        res.append([n.strip() for n in v])
    return (res[0], res[1]), None


def update_user_deny(deny_add: List[str], deny_remove: List[str]) -> Dict[str, frozenset]:
    """Apply a POST /classes change, write the file atomically, swap the in-memory copy. Raises OSError on a write
    failure (the in-memory copy is then unchanged)."""
    with _WRITE_LOCK:
        return _update_user_deny(deny_add, deny_remove)


def _update_user_deny(deny_add: List[str], deny_remove: List[str]) -> Dict[str, frozenset]:
    cur = _load_user()
    deny, undeny = set(cur["deny"]), set(cur["undeny"])
    for n in deny_add:
        deny.add(n)
        undeny.discard(n)
    for n in deny_remove:
        deny.discard(n)
        # undeny also covers a shipped entry and a module-prefix match (e.g. a controlnet_aux class); harmless else
        undeny.add(n)
    if len(deny) > MAX_ENTRIES or len(undeny) > MAX_ENTRIES:
        raise ValueError("too many entries")
    new = {"deny": frozenset(deny), "undeny": frozenset(undeny)}
    path = user_file_path()
    if path:
        _write_atomic(path, {"version": 1, "deny": sorted(deny), "undeny": sorted(undeny)})
    with _USER_LOCK:
        _USER.clear()
        _USER.update(new)
    return new


def reset_user_cache() -> None:
    with _USER_LOCK:
        _USER.clear()


def effective_deny() -> List[str]:
    u = _load_user()
    return sorted((set(DENY) | set(u["deny"])) - set(u["undeny"]))


# ── classification ──────────────────────────────────────────────────────────────────────────────────────────────
def classify(class_type: str, cls: type) -> Optional[str]:
    """'by_design' | 'deny' | None. The module-prefix result is cached per class; the user file is checked first."""
    if class_type in BY_DESIGN:
        return "by_design"
    u = _load_user()
    if class_type in u["deny"]:
        return "deny"
    if class_type in u["undeny"]:
        return None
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
