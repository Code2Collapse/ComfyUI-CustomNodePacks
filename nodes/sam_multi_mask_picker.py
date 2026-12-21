"""
SamMultiMaskPickerMEC – Interactive multi-mask picker for SAM inference.

Runs SAM inference with point/bbox prompts, returns ALL 3 candidate masks
with IoU scores. A companion JS widget renders thumbnails for interactive
selection via click or keyboard (1/2/3).

Files CREATED: nodes/sam_multi_mask_picker.py, js/sam_multi_mask_picker.js, tests/test_sam_multi_mask_picker.py
Files MODIFIED: __init__.py (import + mapping registration)
Files UNTOUCHED: All other existing node files
"""

from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import gc
import hashlib
import json
import logging
import os
from typing import Optional

import numpy as np
import torch
from ._gpu_oom import is_gpu_oom

try:
    import folder_paths  # type: ignore
except Exception:  # pragma: no cover - only at import-time outside ComfyUI
    folder_paths = None  # type: ignore

try:
    from PIL import Image as _PILImage  # type: ignore
except Exception:  # pragma: no cover
    _PILImage = None  # type: ignore

from .model_manager import (
    MODEL_REGISTRY,
    get_or_load_model,
    scan_model_dir,
)
from .utils import (
    get_sam_predictor,
    sam_predict,
    parse_points_json,
    parse_bbox_input,
)
from ._is_changed_util import hash_args_and_kwargs

logger = logging.getLogger("MEC")


def _get_device() -> str:
    """Detect the best available device without hardcoding 'cuda'."""
    try:                                           # L9.262 (CNP-NODES-1 audit): ComfyUI's device first (--cpu, the chosen GPU); torch's own guess only outside ComfyUI
        import comfy.model_management as _mm
        return str(_mm.get_torch_device())
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


FUSION_MODES = ("off (selected_index)", "union", "intersection", "weighted by score")


def parse_fusion_candidates(text) -> list[int]:
    """'0,1,2' -> sorted unique candidate indices. Empty / not a number / outside 0..2 -> ValueError."""
    valid = "0, 1, 2"
    parts = [p.strip() for p in str(text if text is not None else "").split(",")]
    if not any(parts):
        raise ValueError(f"fusion_candidates is empty; list the candidates to fuse, comma separated, from {valid} "
                         "(e.g. '0,1,2').")
    out = set()
    for p in parts:
        try:
            v = int(p)
        except ValueError:
            raise ValueError(f"fusion_candidates: {p!r} is not a candidate index; use comma-separated indices from "
                             f"{valid} (e.g. '0,2').") from None
        if not 0 <= v <= 2:
            raise ValueError(f"fusion_candidates: {v} is out of range; the valid candidate indices are {valid}.")
        out.add(v)
    return sorted(out)


def _iou_bool(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two boolean masks; both empty = 1.0, one empty = 0.0."""
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum()) / union


def candidate_stability(frame0: np.ndarray, later: list) -> list[float]:
    """Per candidate of frame0 (K,H,W): mean over the later frames' candidate stacks of its best IoU (> 0.5) with
    any candidate on that frame."""
    f0 = np.asarray(frame0, np.float32) > 0.5
    stab = []
    for i in range(f0.shape[0]):
        per_t = []
        for m_t in later:
            mt = np.asarray(m_t, np.float32) > 0.5
            if mt.ndim == 2:
                mt = mt[None]
            if mt.shape[0] == 0:
                mt = np.zeros((1,) + f0.shape[1:], bool)
            per_t.append(max(_iou_bool(f0[i], mt[j]) for j in range(mt.shape[0])))
        stab.append(float(np.mean(per_t)) if per_t else 0.0)
    return stab


def _available_sam_models() -> list[str]:
    """Return list of SAM model names from registry (sam1 family only for this node)."""
    names = []
    for name, reg in MODEL_REGISTRY.items():
        if reg.get("family") in ("sam1", "sam2", "sam_hq"):
            names.append(name)
    if not names:
        names = ["sam_vit_h", "sam_vit_l", "sam_vit_b"]
    return sorted(names)


class SamMultiMaskPickerMEC:
    """Run SAM inference and expose all 3 candidate masks for interactive picking.

    The JS companion widget renders thumbnail previews of each mask candidate
    overlaid on the source image. Users pick via click or keyboard 1/2/3.
    """

    VRAM_TIER = 2
    CATEGORY = "C2C/SAM"
    FUNCTION = "pick_mask"
    RETURN_TYPES = ("MASK", "MASK", "INT", "STRING", "STRING")
    RETURN_NAMES = ("selected_mask", "all_masks", "selected_index", "scores", "info")
    OUTPUT_TOOLTIPS = (
        "Mask chosen by the user (or selected_index input).",
        "Stack of all 3 SAM candidate masks.",
        "Index of the currently picked mask.",
        "Comma-separated SAM confidence scores for each candidate.",
        "JSON summary of prompts, scores, and selection.",
    )
    DESCRIPTION = (
        "Run SAM inference to get 3 candidate masks with confidence scores. "
        "Pick interactively via the JS widget (click thumbnail or press 1/2/3). "
        "Queue the workflow again (Ctrl+Enter) to re-run with new prompts. Works with SAM1, SAM2, and HQ-SAM models."
    )

    @classmethod
    def INPUT_TYPES(cls):
        sam_models = _available_sam_models()
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Input image (B, H, W, C) float32 [0, 1]. First frame used for inference.",
                }),
                "model_name": (sam_models, {
                    "default": sam_models[0] if sam_models else "sam_vit_h",
                    "tooltip": "SAM model variant to use for inference. Larger models = better quality, more VRAM.",
                }),
                "points_json": ("STRING", {
                    "default": '[{"x": 256, "y": 256, "label": 1}]',
                    "multiline": True,
                    "tooltip": (
                        'JSON array of point prompts: [{"x":100,"y":200,"label":1}, ...]. '
                        'label=1=foreground, label=0=background.'
                    ),
                }),
                "bbox_json": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": (
                        'Optional bounding box as JSON: [x1, y1, x2, y2]. '
                        'Leave empty to use only point prompts.'
                    ),
                }),
                "precision": (["fp32", "fp16", "bf16"], {
                    "default": "fp32",
                    "tooltip": "Model precision. fp16/bf16 use less VRAM but may reduce quality on some GPUs.",
                }),
                "selected_index": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 2,
                    "step": 1,
                    "tooltip": "Which of the 3 candidate masks to output (0-2). Updated by JS widget on click/keyboard.",
                }),
            },
            "optional": {
                "sam_model": ("SAM_MODEL", {
                    "tooltip": "Pre-loaded SAM model from SAM Model Loader node. Overrides model_name if connected.",
                }),
                "bbox": ("BBOX", {
                    "tooltip": "Bounding box from BBox node (overrides bbox_json).",
                }),
                # L7.97 (owner 2026-10-12): appended last; off = never download
                "allow_download": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Download model_name if it is not installed (into models/sam2/). Off: an installed "
                               "copy is used wherever it is; without one the node gives a model-free GrabCut mask "
                               "(approximate) and names the model to install.",
                }),
                # L9.172 (spec item 51): appended last, after A28 (APPENDED_AFTER_A28); every default = as before
                "fusion": (list(FUSION_MODES), {
                    "default": FUSION_MODES[0],
                    "tooltip": "off: selected_mask is the picked candidate, as before. union: per-pixel max of the "
                               "candidates in fusion_candidates; intersection: per-pixel min; weighted by score: "
                               "sum(score x mask) / sum(score) (negative scores count as 0; all 0 = plain mean). "
                               "The fused mask replaces selected_mask; selected_index and all_masks are unchanged.",
                }),
                "fusion_candidates": ("STRING", {
                    "default": "0,1,2",
                    "tooltip": "Comma-separated candidate indices (0, 1, 2) that fusion combines; duplicates are "
                               "ignored. Read only when fusion is on.",
                }),
                "temporal_frames": ("INT", {
                    "default": 0, "min": 0, "max": 8, "step": 1,
                    "tooltip": "0 = off. N > 0 on a clip: the same model and prompts also run on frames 1..N, and "
                               "each candidate gets a stability score = mean over those frames of its best IoU "
                               "(masks > 0.5) with any candidate there; listed in info.temporal. A single image "
                               "only gets a note.",
                }),
                "temporal_pick": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "On (with temporal_frames > 0 on a clip): output the most stable candidate (ties -> "
                               "lower index) instead of selected_index - for the outputs, info and the picker.",
                }),
            },
        }

    @classmethod
    def IS_CHANGED(cls, image, model_name, points_json, bbox_json, precision,
                   selected_index, sam_model=None, bbox=None, **kwargs):
        return hash_args_and_kwargs(
            image, model_name, points_json, bbox_json, precision,
            selected_index, sam_model, bbox, **kwargs,
        )

    def pick_mask(
        self,
        image: torch.Tensor,
        model_name: str,
        points_json: str,
        bbox_json: str,
        precision: str,
        selected_index: int,
        sam_model: Optional[dict] = None,
        bbox: Optional[list] = None,
        allow_download: bool = False,
        fusion: str = FUSION_MODES[0],
        fusion_candidates: str = "0,1,2",
        temporal_frames: int = 0,
        temporal_pick: bool = False,
    ):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("SamMultiMaskPickerMEC expects IMAGE tensor [B,H,W,C]")
        # L9.613 (as L9.611 / L9.612): the model-free GrabCut path seeds its colour GMMs by k-means on OpenCV's shared
        # theRNG(); reset it once per run so an identical re-run equals the first run (fresh-thread state).
        try:
            from .mask_matting._classic import reset_cv_rng
            reset_cv_rng()
        except Exception:                                 # no OpenCV: nothing in the run draws from theRNG
            pass
        from ._download_policy import allow_downloads
        with torch.no_grad(), allow_downloads(allow_download):
            return self._pick_mask_impl(
                image, model_name, points_json, bbox_json, precision,
                selected_index, sam_model, bbox,
                fusion, fusion_candidates, temporal_frames, temporal_pick,
            )

    def _pick_mask_impl(
        self,
        image: torch.Tensor,
        model_name: str,
        points_json: str,
        bbox_json: str,
        precision: str,
        selected_index: int,
        sam_model: Optional[dict] = None,
        bbox: Optional[list] = None,
        fusion: str = FUSION_MODES[0],
        fusion_candidates: str = "0,1,2",
        temporal_frames: int = 0,
        temporal_pick: bool = False,
    ):
        B, H, W, C = image.shape

        # L9.172: validate the new options before any model work (cheap, plain-English errors)
        fusion = str(fusion)
        if fusion not in FUSION_MODES:
            raise ValueError(f"fusion must be one of {list(FUSION_MODES)}, got {fusion!r}.")
        fuse_idx = parse_fusion_candidates(fusion_candidates) if fusion != FUSION_MODES[0] else []
        try:
            temporal_frames = int(temporal_frames or 0)
        except (TypeError, ValueError):
            raise ValueError(f"temporal_frames must be a whole number 0-8, got {temporal_frames!r}.") from None
        if not 0 <= temporal_frames <= 8:
            raise ValueError(f"temporal_frames must be from 0 (off) to 8, got {temporal_frames}.")
        temporal_masks: list = []                     # candidate stacks of frames 1..N (temporal scoring)
        temporal_note = ""
        temporal_ran = False

        # Convert first image to numpy uint8 for SAM
        img_np = (np.clip(image[0].cpu().numpy(), 0.0, 1.0) * 255).astype(np.uint8)   # A22 L9.136: no HDR wrap

        # Parse prompts
        points_list = parse_points_json(points_json)
        point_coords, point_labels = None, None
        if points_list:
            coords = [[float(p["x"]), float(p["y"])] for p in points_list]
            labels = [int(p.get("label", 1)) for p in points_list]
            point_coords = np.array(coords, dtype=np.float32)
            point_labels = np.array(labels, dtype=np.int32)

        box_np = parse_bbox_input(bbox_json, bbox)

        # Determine device
        device = _get_device()

        # Load model or use pre-loaded
        model = None
        model_type = None
        model_info = None
        loaded_here = False

        if sam_model is not None:
            model = sam_model["model"]
            model_type = sam_model["model_type"]
            model_info = sam_model
        else:
            loaded_here = True

        masks_np = None
        scores_np = None

        try:
            if loaded_here:
                try:
                    model_obj = get_or_load_model(model_name, precision=precision, device=device)
                except Exception as exc:
                    # L7.97: not installed and no permission to download -> the model-free stand-in, labelled
                    from .mask_matting import _classic
                    if not (_classic.fallback_allowed() and _classic.is_missing_model_error(exc)):
                        raise
                    model_obj = _classic.model_free_sam(model_name, exc)
                    loaded_here = False
                    logger.warning("[MEC] SamMultiMaskPicker: %s - model-free GrabCut mask.", str(exc)[:200])
                if isinstance(model_obj, dict) and model_obj.get("model_free"):
                    model, model_type, model_info = None, "model-free", model_obj
                elif isinstance(model_obj, dict):
                    model = model_obj["model"]
                    model_type = model_obj.get("family", self._detect_model_type(model_name))
                    model_info = model_obj
                else:
                    model = model_obj
                    model_type = self._detect_model_type(model_name)
                    model_info = {
                        "model": model,
                        "model_type": model_type,
                        "device": device,
                        "dtype": torch.float32 if precision == "fp32" else (
                            torch.float16 if precision == "fp16" else torch.bfloat16
                        ),
                    }

            # Build predictor
            with torch.no_grad():
                predictor = get_sam_predictor(model, model_type, img_np)
                if predictor is None:
                    # A22 L9.136: these returned an EMPTY mask (it flowed into inpaint with no error)
                    raise RuntimeError(f"SAM Multi-Mask Picker (MEC): no predictor fits this model ({model_type!r}); "
                                       "load it with SAM Model Loader (MEC) or pick a SAM 1 / SAM 2 model.")

                try:
                    masks_np, scores_np, _ = sam_predict(
                        predictor,
                        model_info,
                        point_coords=point_coords,
                        point_labels=point_labels,
                        box=box_np,
                        multimask_output=True,
                    )
                except Exception as e:
                    if is_gpu_oom(e):                       # L9.555: let OOM (any torch) reach the CPU retry
                        raise
                    raise RuntimeError(f"SAM Multi-Mask Picker (MEC): SAM prediction failed: "
                                       f"{type(e).__name__}: {e}") from e

                # L9.172 temporal scoring: the same model + prompts on frames 1..N, before the model is unloaded
                if temporal_frames > 0 and B > 1 and masks_np is not None:
                    for t in range(1, min(temporal_frames, B - 1) + 1):
                        _ic_check()  # L9.525: Stop button
                        frame_np = (np.clip(image[t].cpu().numpy(), 0.0, 1.0) * 255).astype(np.uint8)
                        pred_t = get_sam_predictor(model, model_type, frame_np)
                        if pred_t is None:
                            raise RuntimeError(f"SAM Multi-Mask Picker (MEC): temporal scoring found no predictor "
                                               f"for frame {t} ({model_type!r}); set temporal_frames to 0.")
                        try:
                            m_t, _s_t, _ = sam_predict(
                                pred_t, model_info, point_coords=point_coords, point_labels=point_labels,
                                box=box_np, multimask_output=True,
                            )
                        except Exception as e:
                            if is_gpu_oom(e):
                                raise
                            raise RuntimeError(f"SAM Multi-Mask Picker (MEC): temporal scoring failed on frame {t}: "
                                               f"{type(e).__name__}: {e}. Set temporal_frames to 0 to skip it.") from e
                        temporal_masks.append(np.asarray(m_t, np.float32))
                    temporal_ran = True

        except RuntimeError as _oom:                        # L9.555: torch 2.14 OOM = AcceleratorError
            if not is_gpu_oom(_oom):
                raise
            logger.warning("[MEC] OOM during SAM inference, retrying on CPU")
            temporal_masks = []
            temporal_ran = False
            if temporal_frames > 0 and B > 1:
                temporal_note = "temporal scoring skipped: out of GPU memory, the CPU retry scores frame 0 only"
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            try:
                if loaded_here:
                    model_obj = get_or_load_model(model_name, precision="fp32", device="cpu")
                    if isinstance(model_obj, dict):
                        model = model_obj["model"]
                        model_type = model_obj.get("family", self._detect_model_type(model_name))
                        model_info = model_obj
                    else:
                        model = model_obj
                        model_type = self._detect_model_type(model_name)
                        model_info = {
                            "model": model,
                            "model_type": model_type,
                            "device": "cpu",
                            "dtype": torch.float32,
                        }
                elif hasattr(model, "to"):
                    model.to("cpu")
                    model_info = dict(model_info) if model_info else {}
                    model_info["device"] = "cpu"
                    model_info["model"] = model

                with torch.no_grad():
                    predictor = get_sam_predictor(model, model_type, img_np)
                    if predictor is None:
                        raise RuntimeError("SAM Multi-Mask Picker (MEC): out of GPU memory, and no predictor fits "
                                           "the model on the CPU either.")

                    masks_np, scores_np, _ = sam_predict(
                        predictor,
                        model_info,
                        point_coords=point_coords,
                        point_labels=point_labels,
                        box=box_np,
                        multimask_output=True,
                    )
            except Exception as e:
                raise RuntimeError(f"SAM Multi-Mask Picker (MEC): out of GPU memory, and the CPU retry failed too: "
                                   f"{type(e).__name__}: {e}") from e

        finally:
            if loaded_here and model is not None:
                if hasattr(model, "cpu"):
                    try:
                        model.cpu()
                    except Exception:
                        pass
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if masks_np is None:
            return self._empty_result(H, W, "No masks generated")

        # Ensure we have exactly 3 masks (pad if fewer)
        num_masks = masks_np.shape[0]
        if num_masks < 3:
            pad_masks = np.zeros((3 - num_masks, H, W), dtype=np.float32)
            masks_np = np.concatenate([masks_np, pad_masks], axis=0)
            pad_scores = np.zeros(3 - num_masks, dtype=np.float32)
            scores_np = np.concatenate([scores_np, pad_scores])
        elif num_masks > 3:
            masks_np = masks_np[:3]
            scores_np = scores_np[:3]

        # Convert to tensors — MASK shape is (B, H, W)
        all_masks_t = torch.from_numpy(masks_np.astype(np.float32))  # (3, H, W)

        # Clamp selected_index
        idx = max(0, min(selected_index, 2))

        # L9.172 temporal scoring: stability per candidate; temporal_pick overrides the index
        temporal_info = None
        if temporal_frames > 0:
            stability = None
            if temporal_ran and temporal_masks:
                stability = [round(s, 4) for s in candidate_stability(masks_np, temporal_masks)]
            elif B <= 1:
                temporal_note = "temporal scoring needs a clip (the image has 1 frame)"
            picked = bool(temporal_pick) and stability is not None
            if picked:
                idx = int(np.argmax(np.asarray(stability)))          # first maximum = lower index on ties
            temporal_info = {"frames_used": len(temporal_masks), "stability": stability,
                             "picked_by_stability": picked}
            if temporal_note:
                temporal_info["note"] = temporal_note

        selected_mask_t = all_masks_t[idx:idx + 1]  # (1, H, W)

        # Build scores string
        scores_list = scores_np.tolist() if hasattr(scores_np, "tolist") else list(scores_np)
        scores_str = json.dumps([round(float(s) * 100, 1) for s in scores_list])

        # L9.172 fusion: the listed candidates fused into selected_mask (selected_index / all_masks unchanged)
        fusion_info = None
        if fusion != FUSION_MODES[0]:
            stack = all_masks_t[fuse_idx]                            # (K, H, W)
            if fusion == "union":
                fused = stack.max(dim=0, keepdim=True).values
            elif fusion == "intersection":
                fused = stack.min(dim=0, keepdim=True).values
            else:
                w = torch.tensor([max(0.0, float(scores_list[i])) for i in fuse_idx], dtype=torch.float32)
                if float(w.sum()) <= 0.0:
                    fused = stack.mean(dim=0, keepdim=True)
                else:
                    fused = (stack * w[:, None, None]).sum(dim=0, keepdim=True) / w.sum()
            selected_mask_t = fused.clamp(0.0, 1.0).contiguous()
            fusion_info = {"mode": fusion, "candidates": fuse_idx,
                           "coverage": round(float(selected_mask_t.mean()), 4)}

        # Build detailed info
        from ._download_policy import sam_model_status
        info = json.dumps({
            "model_name": model_name,
            "model_status": sam_model_status(model_info),
            # L7.98: the model-free stand-in gives one mask (the other slots are the usual empty padding) - and says
            # it is approximate
            **({"model_type": "model-free", "approximate": True, "model_free": model_info.get("fallback_from")}
               if isinstance(model_info, dict) and model_info.get("model_free") else {}),
            "num_masks": 3,
            "scores_pct": [round(float(s) * 100, 1) for s in scores_list],
            "scores_raw": [round(float(s), 6) for s in scores_list],
            "selected_index": idx,
            "image_size": [W, H],
            "num_points": len(points_list) if points_list else 0,
            "has_bbox": box_np is not None,
            "precision": precision,
            "device": device,
            # L9.172: only when the feature is on (a default run keeps the old keys exactly)
            **({"fusion": fusion_info} if fusion_info is not None else {}),
            **({"temporal": temporal_info} if temporal_info is not None else {}),
            # Audit 2026-11-27 (masking.md M-13): the masks come from frame 0 only; say so when a clip came in
            **({"frames_used": f"0 of {B}",
                "frames_note": f"Only frame 0 of the {B} input frames was segmented (temporal_frames only scores "
                               "candidates). Track the mask with Mask + Matting (MaskOpsMEC) or Segment (C2C)."}
               if B > 1 else {}),
        }, indent=2)
        if B > 1:
            logger.warning("[MEC] SamMultiMaskPicker: only frame 0 of %d input frames was segmented.", B)

        # ── Render mask thumbnails for the JS picker ──────────────
        # Without this, the JS widget falls back to a flat red overlay on every
        # thumbnail (it has no access to torch tensors). We save each mask as a
        # grayscale PNG into ComfyUI's temp dir and return them via the ``ui``
        # payload so the JS ``onExecuted`` hook can load and composite them.
        mask_thumb_files: list[dict] = []
        if folder_paths is not None and _PILImage is not None:
            try:
                temp_dir = folder_paths.get_temp_directory()
                os.makedirs(temp_dir, exist_ok=True)
                # Stable name per mask CONTENT, so an unchanged result hits the browser cache. A22 L9.136: it was
                # keyed on the first 16 KB of the image + the prompts, so different masks could reuse a cached name.
                _m = np.asarray(masks_np)
                key_blob = (
                    str(_m.shape).encode()
                    + np.packbits((np.clip(_m, 0.0, 1.0) * 255.0).astype(np.uint8) > 127).tobytes()
                    + model_name.encode()
                )
                digest = hashlib.sha256(key_blob).hexdigest()[:12]
                for i in range(3):
                    mask_arr = (np.clip(masks_np[i], 0.0, 1.0) * 255.0).astype(np.uint8)
                    fname = f"mec_sam_mask_{digest}_{i}.png"
                    fpath = os.path.join(temp_dir, fname)
                    _PILImage.fromarray(mask_arr, mode="L").save(fpath, compress_level=1)
                    mask_thumb_files.append({
                        "filename": fname,
                        "subfolder": "",
                        "type": "temp",
                    })
            except Exception as exc:
                logger.warning("[MEC] failed to write mask thumbnails: %s", exc)
                mask_thumb_files = []

        ui_payload = {
            "mask_thumbs": mask_thumb_files,
            "scores": [scores_str],
            "selected_index": [idx],
        }
        return {
            "ui": ui_payload,
            "result": (selected_mask_t, all_masks_t, idx, scores_str, info),
        }

    @staticmethod
    def _detect_model_type(model_name: str) -> str:
        """Detect SAM family from model name."""
        name_lower = model_name.lower()
        if "sam2" in name_lower or "sam2.1" in name_lower:
            return "sam2"
        if "sam3" in name_lower:
            return "sam3"
        if "hq" in name_lower:
            return "sam_hq"
        # Audit 2026-11-27: this returned "sam_vit_h", a type get_sam_predictor does not know, so every SAM 1 model
        # (vit_h / vit_l / vit_b) stopped with "no predictor fits this model".
        return "sam1"

    @staticmethod
    def _empty_result(H: int, W: int, reason: str):
        """Return empty masks + error info when inference fails."""
        empty_single = torch.zeros(1, H, W, dtype=torch.float32)
        empty_batch = torch.zeros(3, H, W, dtype=torch.float32)
        scores_str = json.dumps([0.0, 0.0, 0.0])
        info = json.dumps({"error": reason, "num_masks": 0, "scores_pct": [0.0, 0.0, 0.0]})
        # Same {"ui", "result"} shape as the success path.
        #
        # This used to return a BARE TUPLE while the success path returned the dict
        # form. Both are valid to ComfyUI, but only the dict form emits an
        # `executed` message carrying a ui payload — so on any SAM failure the JS
        # picker was never told, and kept displaying the thumbnails from the
        # previous successful run next to a now-empty mask. Clearing the thumbs
        # explicitly is what makes a failure visible in the widget.
        return {
            "ui": {"mask_thumbs": [], "scores": [scores_str], "selected_index": [0]},
            "result": (empty_single, empty_batch, 0, scores_str, info),
        }


# A28 (ORDERS 29, docs/audit/A28/PARAM_CNP_A.md "SamMultiMaskPickerMEC"): which controls show when, read by js/_c2c_node_layout.js.
# Display only: every input keeps its name, order, type and default, is saved and reaches the node's function as before.
# model_name / precision / allow_download load a model only while sam_model is not wired (:223-236); the
# picker tiles write selected_index.
try:
    from ._layout_decl import declare_layout, merge, sections
except ImportError:  # pragma: no cover - loaded outside the pack
    declare_layout = None
if declare_layout is not None:
    declare_layout(SamMultiMaskPickerMEC, {
        "model_name": {"c2c_hide_if_linked": ["sam_model"]},
        "precision": {"c2c_hide_if_linked": ["sam_model"]},
        "selected_index": {"c2c_hidden": True},
        "allow_download": {"c2c_section": "Model setup", "c2c_hide_if_linked": ["sam_model"]},
        # L9.172 (appended after A28)
        "fusion_candidates": {"c2c_show_if": {"fusion": {"not": [FUSION_MODES[0]]}}},
        "temporal_frames": {"c2c_section": "Video"},
        "temporal_pick": {"c2c_section": "Video"},
    })

# L9.172 (spec item 51): the inputs appended after A28, in order (read by tests/test_a28_cnp_a_layout.py)
APPENDED_AFTER_A28 = ("fusion", "fusion_candidates", "temporal_frames", "temporal_pick")
