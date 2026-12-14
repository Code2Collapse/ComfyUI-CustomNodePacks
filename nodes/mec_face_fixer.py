"""
MEC Face Fixer
==============

Single-node face-detail pipeline inspired by Forbidden Vision's "Fixer" and
Impact Pack's FaceDetailer, rebuilt around MEC primitives:

    detect (YOLO11 face .pt or .onnx)
        --> per-face crop with padding
        --> optional AI pre-upscale of small faces
        --> KSampler at the face crop resolution
        --> color-match + lightness-rescue + differential-diffusion blend
        --> wildcard prompt routing per face ([SEP]/[ASC]/[DSC]/[ASC-SIZE]/
            [DSC-SIZE]/[SKIP])

The detection model is the user's responsibility -- we do NOT bundle weights
and we accept any Ultralytics-compatible YOLO model file (.pt, or an .onnx export, which ultralytics runs itself)
located under ``ComfyUI/models/ultralytics/bbox/``. Without ``ultralytics`` (or with face_model = none, or when
nothing is detected) the node uses the ``mask`` input's box, so workflows do not hard-fail. info_json says why
detection did not run ("detection") and where each frame's faces came from ("source": detector / mask / none).

Per-face prompts (L9.39): with the optional ``clip`` input, each face's prompt is encoded and sampled with (one
encode per distinct text). Before, they only replaced a ``text`` metadata key that sampling never reads, so they
had no effect; without ``clip`` that is still the case, and the info output says so.

This implementation is original code; no AGPL-licensed material from
Forbidden Vision is used. Behavioural inspiration only.
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import folder_paths

from ._is_changed_util import hash_args_and_kwargs
from .mec_paint_suite import (
    _gaussian_blur_2d,
    _morph_2d,
    _np_to_bhwc,
    _parse_wildcard_prompt,
    _to_bhwc,
    _to_mask,
    MECContextInpainter,
)
try:                                                   # L9.111: Stop reaches the per-frame loops
    from ._interrupt_check import check as _ic_check
except ImportError:  # loaded by file path (tests / tools)
    try:
        from _interrupt_check import check as _ic_check
    except ImportError:
        def _ic_check() -> None:
            return None
try:                                                       # A28 layout declarations (display only)
    from ._layout_decl import with_layout
except ImportError:  # loaded as a plain file (tests): the same module by path, never an absolute import
    try:
        import importlib.util as _c2c_ilu
        import os as _c2c_os
        _c2c_spec = _c2c_ilu.spec_from_file_location("c2c_layout_by_path", _c2c_os.path.join(
            _c2c_os.path.dirname(_c2c_os.path.abspath(__file__)), '_layout_decl.py'))
        _c2c_mod = _c2c_ilu.module_from_spec(_c2c_spec)
        _c2c_spec.loader.exec_module(_c2c_mod)
        with_layout = _c2c_mod.with_layout
    except Exception:  # pragma: no cover - layout keys are display only: never take the node down
        def with_layout(spec, layout):
            return spec

logger = logging.getLogger("MEC.FaceFixer")

# Try to register a folder for face-detection .pt / .onnx weights so they
# show up in the combo. We mirror Impact Pack's convention so users with an
# existing install don't have to copy files.
try:
    folder_paths.add_model_folder_path(
        "ultralytics_bbox",
        str(folder_paths.models_dir).replace("\\", "/") + "/ultralytics/bbox",
        is_default=False,
    )
except Exception:  # pragma: no cover - older Comfy may differ
    pass


# L7.89: weight-free face finder - OpenCV's Haar cascades ship inside opencv-python (cv2.data, BSD/Intel licence),
# nothing is downloaded. Appended LAST so 'none' stays the default and saved choices keep their meaning.
FACE_MODEL_CLASSICAL = "classical_haar (OpenCV, no weights, approximate)"
_HAAR_CACHE: dict = {}


def _list_face_models() -> List[str]:
    """Return all installed face-detection weights, with a 'none' sentinel and the weight-free finder last."""
    items: List[str] = ["none"]
    for key in ("ultralytics_bbox", "ultralytics", "yolo"):
        try:
            for name in folder_paths.get_filename_list(key):
                if name.lower().endswith((".pt", ".onnx", ".safetensors")):
                    if name not in items:
                        items.append(name)
        except Exception:
            continue
    items.append(FACE_MODEL_CLASSICAL)
    return items


def _haar_dirs() -> List[str]:
    """Folders that may hold OpenCV's cascade files: the pip wheel's cv2.data first, then where source, conda and
    Linux distribution builds put them."""
    import sys
    import cv2
    here = os.path.dirname(os.path.abspath(getattr(cv2, "__file__", None) or __file__))
    dirs = [getattr(getattr(cv2, "data", None), "haarcascades", None), os.path.join(here, "data"),
            os.path.join(os.path.dirname(here), "cv2", "data")]
    for root in (sys.prefix, sys.base_prefix):
        dirs += [os.path.join(root, *p, "haarcascades") for p in (
            ("share", "opencv4"), ("share", "opencv"), ("share", "OpenCV"), ("Library", "etc"), ("etc",))]
    dirs += [f"{r}/share/{n}/haarcascades" for r in ("/usr", "/usr/local", "/opt/homebrew")
             for n in ("opencv4", "opencv", "OpenCV")]
    return [d for d in dict.fromkeys(dirs) if d]


def _load_cascade(name: str):
    """One bundled cascade, parsed from memory: OpenCV's own file reader cannot open a non-ASCII path on Windows."""
    casc = _HAAR_CACHE.get(name)
    if casc is not None:
        return casc
    try:
        import cv2
        dirs = _haar_dirs()
        cv2.CascadeClassifier, cv2.FileStorage  # noqa: B018 - absent in stripped-down builds
    except Exception as exc:  # noqa: BLE001
        raise _DetectorUnavailable(f"classical_haar needs OpenCV with Haar cascade support ({exc}), so faces were "
                                   "not detected. Reinstall opencv-python, or pick another face_model") from None
    problem = ""
    for d in dirs:
        path = os.path.join(d, name)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                store = cv2.FileStorage(fh.read(), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            casc = cv2.CascadeClassifier()
            if casc.read(store.getFirstTopLevelNode()) and not casc.empty():
                _HAAR_CACHE[name] = casc
                return casc
            problem = f"{path} is not a usable cascade file"
        except Exception as exc:  # noqa: BLE001 - try the next folder, report if none works
            problem = f"{path}: {exc}"
    raise _DetectorUnavailable(f"OpenCV's face cascade {name} " + (f"could not be loaded ({problem})" if problem else
                               f"was not found (looked in {', '.join(dirs[:3])} and the system OpenCV folders)") +
                               ", so faces were not detected. Reinstall opencv-python, or pick another face_model")


# The detector's own score does not separate faces from look-alikes (car lights, foliage and cloth score 0.5-0.98),
# so every box gets a second look; a box nothing else agrees with keeps at most this share of its score.
_HAAR_UNCONFIRMED = 0.3


def _votes(casc, gray: np.ndarray, neighbours: int, min_side: int, max_side: int = 0) -> Tuple[int, int]:
    """(objects found, the strongest one's number of agreeing windows)."""
    kw = {"maxSize": (max_side, max_side)} if max_side else {}
    rects, counts = casc.detectMultiScale2(gray, scaleFactor=1.05, minNeighbors=neighbours,
                                           minSize=(min_side, min_side), **kw)
    return len(rects), int(max(np.asarray(counts).reshape(-1), default=0))


def _haar_confirms(gray: np.ndarray, box) -> bool:
    """Does something else in OpenCV's cascade set agree that `box` is a face? The box (plus a quarter around it) is
    scaled so the face is 240 px, then any one of: both alternative frontal cascades agree strongly; two eyes found by
    two eye cascades; the profile cascade agrees strongly. Thresholds were chosen on the labelled local photos in
    docs/evidence/L7.89/fix_round2.md (workspace)."""
    import cv2
    x0, y0, x1, y1 = box[:4]
    H, W = gray.shape
    w = max(1, x1 - x0)
    pad = int(w * 0.25)
    ox, oy = max(0, x0 - pad), max(0, y0 - pad)
    crop = gray[oy:min(H, y1 + pad), ox:min(W, x1 + pad)]
    z = 240.0 / w
    crop = cv2.equalizeHist(cv2.resize(crop, None, fx=z, fy=z,
                                       interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC))
    alt2 = _votes(_load_cascade("haarcascade_frontalface_alt2.xml"), crop, 3, 130)[1]
    if alt2 >= 25 and _votes(_load_cascade("haarcascade_frontalface_alt.xml"), crop, 3, 130)[1] >= 25:
        return True
    fx, fy = int((x0 - ox) * z), int((y0 - oy) * z)
    upper = np.ascontiguousarray(crop[fy + 30:fy + 150, fx:fx + 240])          # where the eyes are in a face box
    if min(upper.shape) >= 30:
        eyes, strength = _votes(_load_cascade("haarcascade_eye.xml"), upper, 4, 30, 90)
        if eyes >= 2:
            again = _votes(_load_cascade("haarcascade_eye_tree_eyeglasses.xml"), upper, 4, 30, 90)[0]
            if again >= 2 or (again == 1 and strength >= 60):
                return True
    profile = _load_cascade("haarcascade_profileface.xml")
    return max(_votes(profile, crop, 3, 130)[1], _votes(profile, cv2.flip(crop, 1), 3, 130)[1]) >= 12


def _detect_faces_haar(image_np: np.ndarray, conf_threshold: float, max_faces: int, notes: Optional[dict] = None
                       ) -> List[Tuple[int, int, int, int, float]]:
    """L7.89: classical frontal + profile face finder (Viola-Jones Haar cascades bundled with OpenCV). APPROXIMATE:
    misses strong tilts / occlusion / small faces and can still take a non-face for one. The score is the cascade's
    level-weight squashed to 0..1 (not a calibrated probability), cut to 30 % when no second check agrees
    (_haar_confirms), so the default confidence drops those boxes and a low one brings them back. ``notes`` (when
    given) gets 'unconfirmed': how many boxes were dropped for that reason."""
    frontal = _load_cascade("haarcascade_frontalface_default.xml")
    profile = _load_cascade("haarcascade_profileface.xml")
    import cv2
    H, W = image_np.shape[:2]
    rgb = (np.asarray(image_np[..., :3], dtype=np.float32) * 255.0).clip(0, 255).astype(np.uint8)
    plain = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(plain)
    min_side = max(24, int(round(min(H, W) * 0.04)))
    found: List[Tuple[int, int, int, int, float]] = []
    for casc, flip in ((frontal, False), (profile, False), (profile, True)):
        g = cv2.flip(gray, 1) if flip else gray
        rects, _levels, weights = casc.detectMultiScale3(g, scaleFactor=1.1, minNeighbors=5,
                                                         minSize=(min_side, min_side), outputRejectLevels=True)
        for (x, y, w, h), wt in zip(np.asarray(rects).reshape(-1, 4), np.asarray(weights).reshape(-1)):
            x0 = int(W - (x + w)) if flip else int(x)
            box = (max(0, x0), max(0, int(y)), min(W, x0 + int(w)), min(H, int(y) + int(h)))
            found.append(box + (float(1.0 / (1.0 + np.exp(-float(wt) / 2.0))),))
    sure: List[Tuple[int, int, int, int, float]] = []
    unsure: List[Tuple[int, int, int, int, float]] = []
    for b in sorted(found, key=lambda b: -b[4]):        # greedy NMS: frontal + profile fire on the same face
        if any(_box_overlap(b, k) >= 0.5 for k in sure):
            continue
        if _haar_confirms(plain, b):                    # a confirmed face is never hidden by an unconfirmed box
            sure.append(b)
        else:
            unsure.append(b[:4] + (b[4] * _HAAR_UNCONFIRMED,))
    keep = list(sure)
    for b in unsure:
        if all(_box_overlap(b, k) < 0.5 for k in keep):
            keep.append(b)
    out = [b for b in keep if b[4] >= float(conf_threshold)]
    out.sort(key=lambda b: -b[4])
    if notes is not None:
        dropped = sum(1 for b in keep if b[4] < float(conf_threshold) <= b[4] / _HAAR_UNCONFIRMED and b not in sure)
        if dropped:
            notes["unconfirmed"] = dropped
    return out[: int(max_faces)] if max_faces > 0 else out


def _box_overlap(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / smaller if smaller > 0 else 0.0     # overlap of the smaller box: a box nested in a face goes too


# ──────────────────────────────────────────────────────────────────────
#  YOLO11 detection (lazy)
# ──────────────────────────────────────────────────────────────────────
_DETECTOR_CACHE: dict = {}


class _DetectorUnavailable(RuntimeError):
    """A22 L9.136: why face detection could not run. The node still falls back to the mask's box (documented), but
    the reason goes into info_json instead of an empty list nobody hears about."""


def _detect_faces_yolo(
    image_np: np.ndarray, model_name: str, conf_threshold: float, max_faces: int, notes: Optional[dict] = None,
) -> List[Tuple[int, int, int, int, float]]:
    """Run face detection. Returns [(x0,y0,x1,y1,score), ...] in pixel coords.

    Caches the detector by model_name. ultralytics loads .pt and .onnx files alike.
    """
    if model_name == "none":
        return []
    if model_name == FACE_MODEL_CLASSICAL:
        return _detect_faces_haar(image_np, conf_threshold, max_faces, notes)
    cache_key = ("ultra", model_name)
    det = _DETECTOR_CACHE.get(cache_key)
    if det is None:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError:
            raise _DetectorUnavailable("ultralytics is not installed (pip install ultralytics), so faces were not "
                                       "detected") from None
        load_error = None
        for key in ("ultralytics_bbox", "ultralytics", "yolo"):
            try:
                abs_path = folder_paths.get_full_path(key, model_name)
            except Exception:
                abs_path = None
            if not abs_path:
                continue
            try:
                det = YOLO(abs_path)
                break
            except Exception as exc:  # noqa: BLE001 - reported below
                load_error = f"could not load {model_name}: {exc}"
        if det is None:
            raise _DetectorUnavailable(load_error or f"{model_name} was not found in models/ultralytics/bbox")
        _DETECTOR_CACHE[cache_key] = det
    H, W = image_np.shape[:2]
    img_u8 = (image_np * 255.0).clip(0, 255).astype(np.uint8)
    try:
        results = det.predict(img_u8, conf=float(conf_threshold), verbose=False)
    except Exception as exc:
        raise _DetectorUnavailable(f"{model_name} failed on this frame: {exc}") from exc
    boxes: List[Tuple[int, int, int, int, float]] = []
    for r in results:
        b = getattr(r, "boxes", None)
        if b is None:
            continue
        for box, score in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy()):
            x0, y0, x1, y1 = box.tolist()
            boxes.append((
                max(0, int(x0)), max(0, int(y0)),
                min(W, int(x1)), min(H, int(y1)),
                float(score),
            ))
    boxes.sort(key=lambda b: -b[4])
    return boxes[: int(max_faces)] if max_faces > 0 else boxes


# ──────────────────────────────────────────────────────────────────────
#  Crop / paste helpers
# ──────────────────────────────────────────────────────────────────────
def _expand_bbox(x0: int, y0: int, x1: int, y1: int, pad: float, W: int, H: int):
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    hw, hh = (x1 - x0) * 0.5 * pad, (y1 - y0) * 0.5 * pad
    return (
        max(0, int(cx - hw)),
        max(0, int(cy - hh)),
        min(W - 1, int(cx + hw)),
        min(H - 1, int(cy + hh)),
    )


def _round_to_multiple(n: int, m: int = 8) -> int:
    return max(m, ((n + m - 1) // m) * m)


# ══════════════════════════════════════════════════════════════════════
#  MECFaceFixer node
# ══════════════════════════════════════════════════════════════════════
# L7.65 P12 (ORDERS 11.4: at most 10 visible controls): the tuning inputs sit in sections. A28 (ORDERS 29,
# docs/audit/A28/PARAM_CNP_B.md): the one layout engine (js/_c2c_node_layout.js) owns them in BOTH renderers, so core's
# "advanced" flag is no longer set (Nodes 2.0 would fold them twice) and js/c2c_mode_widgets.js no longer manages the
# node. Order and defaults are unchanged, so saved workflows load as before.
#   confidence / max_faces: only read by the YOLO detector (_detect_faces_yolo returns [] for face_model "none").
#   face_negative_prompt: only encoded with clip (_cond_for); face_positive_prompt stays shown without clip because its
#   [SKIP] token still leaves a face untouched there (the audit's show-if-clip-linked would hide a control that is read).
_FACE_FIXER_LAYOUT = {
    "confidence": {"c2c_section": "Detection", "c2c_show_if": {"face_model": {"not": ["none"]}}},
    "max_faces": {"c2c_section": "Detection", "c2c_show_if": {"face_model": {"not": ["none"]}}},
    "crop_padding": {"c2c_section": "Detection"},
    "crop_resolution": {"c2c_section": "Detection"},
    **{k: {"c2c_section": "Blend"} for k in ("blend_softness", "mask_dilate", "color_match", "lightness_rescue",
                                             "differential_diffusion")},
    "face_positive_prompt": {"c2c_section": "Face prompts"},
    "face_negative_prompt": {"c2c_section": "Face prompts", "c2c_show_if_linked": ["clip"]},
}


def _with_sections(spec):
    return with_layout(spec, _FACE_FIXER_LAYOUT)


class MECFaceFixer:
    """End-to-end face-detail node: detect → crop → upscale → sample → blend.

    All sampling is done through ``comfy.sample`` so it honours the user's
    selected sampler / scheduler exactly like the built-in KSampler.
    """

    CATEGORY = "C2C/Paint"
    DESCRIPTION = (
        "Auto face detection (YOLO11) + per-face crop + AI pre-upscale + "
        "context-aware sampling + smart blend with wildcard per-face prompts. "
        "Behavioural clone of Forbidden Vision's Fixer with Impact-Pack wildcard syntax. "
        "How-to: docs/face-fixer.md in ComfyUI-CustomNodePacks."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "face_mask", "info_json")
    OUTPUT_TOOLTIPS = (
        "Image with detected faces detailed and blended back over the original.",
        "Combined face-detection mask covering all processed faces.",
        "JSON metadata: per-face bbox, score, prompt, denoise.",
    )
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls):
        try:
            import comfy.samplers
            samplers = comfy.samplers.KSampler.SAMPLERS
            schedulers = comfy.samplers.KSampler.SCHEDULERS
        except Exception:
            samplers = ["euler", "dpmpp_2m"]
            schedulers = ["normal", "karras"]

        return _with_sections({
            "required": {
                "image":     ("IMAGE", {"tooltip": "Source image (single frame or batch; processed independently per frame)."}),
                "model":     ("MODEL", {"tooltip": "Diffusion model to sample with."}),
                "positive":  ("CONDITIONING", {"tooltip": "Base positive conditioning. Wildcards in face_positive_prompt override per face."}),
                "negative":  ("CONDITIONING", {"tooltip": "Base negative conditioning. Wildcards in face_negative_prompt override per face."}),
                "vae":       ("VAE", {"tooltip": "VAE used to encode/decode the per-face crops."}),
                "face_model": (_list_face_models(), {
                    "default": "none",
                    "tooltip": "YOLO11 face-detection .pt/.onnx in ComfyUI/models/ultralytics/bbox/. Choose 'none' to use the optional mask input instead. classical_haar = NO weights: OpenCV's bundled Haar face finder (frontal + profile), APPROXIMATE - misses tilted, small or covered faces (sunglasses) and can take a non-face for a face (look at face_mask before trusting it). Each find is double-checked with the eye / alternative face cascades; unconfirmed ones score below 0.3, so keep confidence at 0.3 or higher. info_json says when it ran.",
                }),
                "confidence":   ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.01, "tooltip": "Minimum detection confidence."}),
                "max_faces":    ("INT", {"default": 8, "min": 0, "max": 32, "step": 1, "tooltip": "Maximum number of faces to process per frame (0 = all)."}),
                "crop_padding": ("FLOAT", {"default": 1.4, "min": 1.0, "max": 3.0, "step": 0.05, "tooltip": "Bbox padding multiplier so the sampler sees context around each face."}),
                "crop_resolution": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 64, "tooltip": "Resize each face crop to this longer-side resolution before sampling."}),
                "denoise":   ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Per-face denoise strength (0.3 = subtle, 0.7 = aggressive reshape)."}),
                "steps":     ("INT", {"default": 20, "min": 1, "max": 100, "tooltip": "Sampling steps per face."}),
                "cfg":       ("FLOAT", {"default": 6.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "CFG scale for face sampling."}),
                "sampler_name": (samplers, {"default": "euler", "tooltip": "Sampler algorithm."}),
                "scheduler":    (schedulers, {"default": "normal", "tooltip": "Sigma schedule."}),
                "seed":      ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "tooltip": "Base seed. Face i of frame f samples with seed + 1000*f + i."}),
                "blend_softness":  ("FLOAT", {"default": 6.0, "min": 0.0, "max": 64.0, "step": 0.5, "tooltip": "Feather radius (px) on the per-face blend mask."}),
                "mask_dilate":     ("INT", {"default": 4, "min": -32, "max": 32, "step": 1, "tooltip": "Dilate (>0) / erode (<0) of the per-face blend mask."}),
                "color_match":     ("BOOLEAN", {"default": True, "tooltip": "Reinhard mean/std colour match per face."}),
                "lightness_rescue": ("BOOLEAN", {"default": True, "tooltip": "Lift the per-face L channel if the sample comes back darker than the original."}),
                "differential_diffusion": ("BOOLEAN", {"default": True, "tooltip": "Weight the blend by |orig - sampled| so unchanged pixels stay sharp."}),
            },
            "optional": {
                "mask":       ("MASK", {"tooltip": "Optional manual face mask. Used directly when face_model='none' or detection finds nothing."}),
                "upscale_model": ("UPSCALE_MODEL", {"tooltip": "Optional UPSCALE_MODEL applied to faces below crop_resolution before sampling."}),
                "face_positive_prompt": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "Per-face positive prompt with wildcards: [SEP] separates faces; [ASC]/[DSC]/[ASC-SIZE]/[DSC-SIZE] order; [SKIP] leaves a face untouched. Needs the clip input to change the sampling.",
                }),
                "face_negative_prompt": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "Same syntax as face_positive_prompt for negatives.",
                }),
                # L9.39: appended last (a socket; saved links keep their slots)
                "clip": ("CLIP", {"tooltip": "Text encoder for face_positive_prompt / face_negative_prompt. Wire "
                                             "the same CLIP as your prompt: each face's prompt is then encoded and "
                                             "sampled. Not connected: every face uses positive / negative."}),
            },
        })

    @classmethod
    def IS_CHANGED(cls, image, model, positive, negative, vae,
                   face_model, confidence, max_faces, crop_padding, crop_resolution,
                   denoise, steps, cfg, sampler_name, scheduler, seed,
                   blend_softness, mask_dilate, color_match, lightness_rescue,
                   differential_diffusion, mask=None, upscale_model=None,
                   face_positive_prompt="", face_negative_prompt="", **kwargs):
        return hash_args_and_kwargs(
            image, model, positive, negative, vae,
            face_model, confidence, max_faces, crop_padding, crop_resolution,
            denoise, steps, cfg, sampler_name, scheduler, seed,
            blend_softness, mask_dilate, color_match, lightness_rescue,
            differential_diffusion, mask, upscale_model,
            face_positive_prompt, face_negative_prompt, **kwargs,
        )

    # ---- detection -------------------------------------------------
    def _detect(self, frame_np: np.ndarray, face_model: str, conf: float, max_faces: int,
                fallback_mask: Optional[np.ndarray], notes: Optional[dict] = None
                ) -> List[Tuple[int, int, int, int, float]]:
        """Detector boxes, else the mask's box. ``notes`` (when given) gets 'source' (detector / mask / none),
        'reason' when the detector could not run, and 'detector' / 'unconfirmed' for classical_haar."""
        notes = notes if notes is not None else {}
        try:
            if face_model == FACE_MODEL_CLASSICAL:
                boxes = _detect_faces_yolo(frame_np, face_model, conf, max_faces, notes)
                notes["detector"] = FACE_MODEL_CLASSICAL     # L7.89: it ran; labelled even when it finds nothing
            else:
                boxes = _detect_faces_yolo(frame_np, face_model, conf, max_faces)
        except _DetectorUnavailable as exc:
            logger.warning("[MECFaceFixer] %s", exc)
            notes["reason"] = str(exc)
            boxes = []
        if boxes:
            notes["source"] = "detector"
            return boxes
        if fallback_mask is not None:
            ys, xs = np.where(fallback_mask > 0.5)
            if ys.size > 0 and xs.size > 0:
                notes["source"] = "mask"
                return [(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), 1.0)]
        notes["source"] = "none"
        return []

    # ---- per-face sampler -----------------------------------------
    def _sample_face(self, model, positive, negative, vae, face_crop: torch.Tensor,
                     denoise: float, steps: int, cfg: float, sampler_name: str,
                     scheduler: str, seed: int) -> torch.Tensor:
        if float(denoise) <= 0.0:
            # A22 L9.136: denoise 0 = leave the face as it is (the full sigma schedule used to run: a full
            # regeneration of every face)
            return face_crop[:, :, :, :3]
        import comfy.sample
        import comfy.samplers
        # VAE-encode crop, run sampler, VAE-decode.
        latent = vae.encode(face_crop[:, :, :, :3])
        sampler = comfy.samplers.sampler_object(sampler_name)
        sigmas = comfy.samplers.calculate_sigmas(
            model.get_model_object("model_sampling"), scheduler, int(steps),
        )
        if 0.0 < float(denoise) < 1.0:
            cut = max(int(round(steps * (1.0 - float(denoise)))), 0)
            sigmas = sigmas[cut:]
        noise = comfy.sample.prepare_noise(latent, int(seed), None)
        out_latent = comfy.sample.sample_custom(
            model, noise, float(cfg), sampler, sigmas,
            positive, negative, latent, seed=int(seed),
        )
        decoded = vae.decode(out_latent)
        return _to_bhwc(decoded)

    # ---- main ------------------------------------------------------
    def execute(self, image, model, positive, negative, vae,
                face_model, confidence, max_faces, crop_padding, crop_resolution,
                denoise, steps, cfg, sampler_name, scheduler, seed,
                blend_softness, mask_dilate, color_match, lightness_rescue,
                differential_diffusion,
                mask=None, upscale_model=None,
                face_positive_prompt: str = "", face_negative_prompt: str = "", clip=None):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("MECFaceFixer expects IMAGE tensor [B,H,W,C]")
        if mask is not None and (
            not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3)
        ):
            raise ValueError("MECFaceFixer mask expects MASK [H,W] or [B,H,W]")

        with torch.no_grad():
            return self._execute_impl(
                image, model, positive, negative, vae,
                face_model, confidence, max_faces, crop_padding, crop_resolution,
                denoise, steps, cfg, sampler_name, scheduler, seed,
                blend_softness, mask_dilate, color_match, lightness_rescue,
                differential_diffusion,
                mask, upscale_model,
                face_positive_prompt, face_negative_prompt, clip,
            )

    def _execute_impl(self, image, model, positive, negative, vae,
                face_model, confidence, max_faces, crop_padding, crop_resolution,
                denoise, steps, cfg, sampler_name, scheduler, seed,
                blend_softness, mask_dilate, color_match, lightness_rescue,
                differential_diffusion,
                mask=None, upscale_model=None,
                face_positive_prompt: str = "", face_negative_prompt: str = "", clip=None):
        import comfy.model_management as mm
        import gc
        import json

        # ── Required-input validation ──
        missing = []
        if model is None:
            missing.append("model")
        if vae is None:
            missing.append("vae")
        if positive is None:
            missing.append("positive")
        if negative is None:
            missing.append("negative")
        if face_model is None:
            missing.append("face_model")
        if missing:
            raise ValueError(
                "MECFaceFixer: required input(s) missing: "
                + ", ".join(missing)
                + ". Connect MODEL, VAE, CONDITIONING and a face-detection "
                "model (e.g. UltralyticsDetectorProvider)."
            )

        try:
            img_b = _to_bhwc(image)
            B, H, W, _ = img_b.shape
            out_b = img_b.clone()
            face_mask_acc = torch.zeros(B, H, W, dtype=torch.float32)
            info: dict = {"frames": []}
            has_face_prompts = bool((face_positive_prompt or "").strip() or (face_negative_prompt or "").strip())
            if has_face_prompts and clip is None:
                info["face_prompts"] = ("not applied: connect the clip input - without it every face is sampled "
                                        "with positive / negative")
            elif has_face_prompts:
                info["face_prompts"] = "encoded per face with the clip input"
            encoded: dict = {}

            def _cond_for(text, base):
                """The face's own conditioning (cached per text); the base one without clip / text."""
                text = (text or "").strip()
                if not text or clip is None:
                    return base
                if text not in encoded:
                    encoded[text] = _encode_text(clip, text)
                return encoded[text]
            mask_np_full = None
            if mask is not None:
                mask_np_full = _to_mask(mask).cpu().numpy()  # (B,H,W) or (1,H,W)

            inp_helper = MECContextInpainter()

            for fi in range(B):
                _ic_check()
                frame = img_b[fi].cpu().numpy()
                fb_mask = None
                if mask_np_full is not None:
                    fb_mask = mask_np_full[fi if mask_np_full.shape[0] == B else 0]
                notes: dict = {}
                boxes = self._detect(frame, face_model, float(confidence), int(max_faces), fb_mask, notes)
                if notes.get("reason"):
                    info.setdefault("detection", notes["reason"])
                if notes.get("detector"):        # L7.89: weight-free boxes are labelled approximate in info_json
                    info.setdefault("detector", notes["detector"])
                if notes.get("unconfirmed"):
                    info["unconfirmed_boxes"] = info.get("unconfirmed_boxes", 0) + int(notes["unconfirmed"])
                # Region sizes for [ASC-SIZE] / [DSC-SIZE].
                region_sizes = [(x1 - x0) * (y1 - y0) for (x0, y0, x1, y1, _s) in boxes]
                # skip="[SKIP]": the parser's default turns a [SKIP] face into an empty prompt, i.e. the base
                # conditioning, so the face was sampled anyway (L7.65 P12).
                pos_prompts = _parse_wildcard_prompt(face_positive_prompt, max(len(boxes), 1), region_sizes or None,
                                                     skip="[SKIP]")
                neg_prompts = _parse_wildcard_prompt(face_negative_prompt, max(len(boxes), 1), region_sizes or None)

                composite = frame.copy()
                frame_faces: List[dict] = []

                for fi_box, ((x0, y0, x1, y1, score), pp, np_) in enumerate(zip(boxes, pos_prompts, neg_prompts)):
                    if pp is not None and "[SKIP]" in pp:
                        frame_faces.append({"bbox": [x0, y0, x1, y1], "skipped": True})
                        continue
                    ex0, ey0, ex1, ey1 = _expand_bbox(x0, y0, x1, y1, float(crop_padding), W, H)
                    crop_h = ey1 - ey0
                    crop_w = ex1 - ex0
                    if crop_h < 8 or crop_w < 8:
                        continue

                    crop_np = composite[ey0:ey1 + 1, ex0:ex1 + 1].copy()
                    crop_t = torch.from_numpy(crop_np).unsqueeze(0).float()  # (1,H,W,C)

                    # Resize / upscale to target sampler resolution.
                    longer = max(crop_h, crop_w)
                    target = int(crop_resolution)
                    if longer < target and upscale_model is not None:
                        try:
                            import comfy_extras.nodes_upscale_model as _um  # type: ignore
                            (crop_t,) = _um.ImageUpscaleWithModel().upscale(upscale_model, crop_t)
                        except Exception as exc:
                            logger.warning("[MECFaceFixer] upscale_model failed: %s", exc)
                    # Force exact target longer-side, multiples of 8.
                    cur_h, cur_w = crop_t.shape[1], crop_t.shape[2]
                    scale = target / max(cur_h, cur_w)
                    th = _round_to_multiple(int(round(cur_h * scale)))
                    tw = _round_to_multiple(int(round(cur_w * scale)))
                    if th != cur_h or tw != cur_w:
                        u = crop_t.permute(0, 3, 1, 2)
                        u = F.interpolate(u, size=(th, tw), mode="bicubic", align_corners=False)
                        crop_t = u.permute(0, 2, 3, 1).clamp(0, 1)

                    # Per-face conditioning: the face's prompt encoded with clip (L9.39); the base one otherwise.
                    pos_face = _cond_for(pp, positive)
                    neg_face = _cond_for(np_, negative)

                    sampled = self._sample_face(
                        model, pos_face, neg_face, vae, crop_t,
                        float(denoise), int(steps), float(cfg),
                        sampler_name, scheduler, int(seed) + fi * 1000 + fi_box,
                    )
                    # Resize sampled back to (crop_h+1, crop_w+1).
                    s = sampled.permute(0, 3, 1, 2)
                    s = F.interpolate(s, size=(crop_h + 1, crop_w + 1), mode="bicubic", align_corners=False)
                    sampled_np = s.permute(0, 2, 3, 1).clamp(0, 1)[0].cpu().numpy()

                    # Build per-face mask: the wired matte's own shape when the box came from it (audit 2026-11-27:
                    # only its bounding box was used and an ellipse painted inside it, so a non-elliptical matte was
                    # partly left unfixed and pixels outside it were changed); else an ellipse in the detection box.
                    if notes.get("source") == "mask" and fb_mask is not None:
                        face_mask_2d = np.clip(np.asarray(fb_mask[ey0:ey1 + 1, ex0:ex1 + 1], dtype=np.float32), 0.0, 1.0)
                    else:
                        face_mask_2d = _ellipse_mask(crop_h + 1, crop_w + 1)
                    if int(mask_dilate) != 0:
                        face_mask_2d = _morph_2d(face_mask_2d, int(mask_dilate))
                    if float(blend_softness) > 0.0:
                        t = torch.from_numpy(face_mask_2d)[None, None].float()
                        face_mask_2d = _gaussian_blur_2d(t, float(blend_softness)).squeeze().numpy()
                    face_mask_2d = np.clip(face_mask_2d, 0.0, 1.0)

                    # Smart blend (uses MECContextInpainter's helpers).
                    if color_match:
                        sampled_np = inp_helper._color_match(crop_np, sampled_np, face_mask_2d)
                    if lightness_rescue:
                        sampled_np = inp_helper._lightness_rescue(crop_np, sampled_np, face_mask_2d)
                    if differential_diffusion:
                        w = inp_helper._differential_weight(crop_np, sampled_np)
                        face_mask_2d = np.clip(face_mask_2d * np.maximum(w, 0.05), 0.0, 1.0)

                    b = face_mask_2d[..., None]
                    blended = sampled_np * b + crop_np * (1.0 - b)
                    composite[ey0:ey1 + 1, ex0:ex1 + 1] = blended

                    # Accumulate global face mask.
                    face_mask_acc[fi, ey0:ey1 + 1, ex0:ex1 + 1] = torch.from_numpy(
                        np.maximum(
                            face_mask_acc[fi, ey0:ey1 + 1, ex0:ex1 + 1].numpy(),
                            face_mask_2d.astype(np.float32),
                        ),
                    )
                    frame_faces.append({
                        "bbox": [x0, y0, x1, y1],
                        "score": float(score),
                        "pos_prompt": pp,
                        "neg_prompt": np_,
                        "prompt_used": bool(clip is not None and ((pp or "").strip() or (np_ or "").strip())),
                        "denoise": float(denoise),
                    })

                out_b[fi] = torch.from_numpy(np.clip(composite, 0.0, 1.0).astype(np.float32))
                info["frames"].append({"frame": fi, "faces": frame_faces, "source": notes.get("source", "none")})

            if info["frames"] and all(f.get("source") == "none" for f in info["frames"]):
                # L9.264 (CNP-NODES-2 audit): with no detector result and no mask the picture came back untouched
                # and nothing said why
                skipped = info.get("unconfirmed_boxes", 0)
                info["warning"] = ("no face was fixed: " + (f"the face detector could not run ({info['detection']}) "
                                   "and no mask is connected" if info.get("detection") else "face_model is 'none' and no mask is connected - pick a "
                                   "face detector or connect a face mask" if face_model == "none" else
                                   "the detector found no face and no mask is connected" +
                                   (f" ({skipped} possible face(s) were not confirmed; a confidence below "
                                    f"{_HAAR_UNCONFIRMED:g} includes them, with false finds)" if skipped else "")))
                logger.warning("[MECFaceFixer] %s", info["warning"])
            return (out_b, face_mask_acc, json.dumps(info))
        finally:
            try:
                mm.soft_empty_cache()
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _ellipse_mask(h: int, w: int) -> np.ndarray:
    """Soft ellipse covering the central 90% of a bbox crop."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    ry, rx = max(cy * 0.9, 1.0), max(cx * 0.9, 1.0)
    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    m = np.clip(1.0 - d, 0.0, 1.0)
    return m.astype(np.float32)


def _encode_text(clip, text: str):
    """CONDITIONING for `text`, the way core's CLIPTextEncode builds it (scheduled encode where available)."""
    tokens = clip.tokenize(text)
    if hasattr(clip, "encode_from_tokens_scheduled"):
        return clip.encode_from_tokens_scheduled(tokens)
    cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
    return [[cond, {"pooled_output": pooled}]]


NODE_CLASS_MAPPINGS = {
    "MECFaceFixer": MECFaceFixer,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MECFaceFixer": "Face Fixer",
}
