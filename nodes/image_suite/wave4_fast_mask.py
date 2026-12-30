"""
L9.589 Wave 4: Fast Single-Image / Batch Mask Duo (C2C/Mask).

Nodes:
- MaskByNameC2C  ("Mask by Name (C2C)")
- MaskByTouchC2C ("Mask by Touch (C2C)")

Shares CNP's singleton CoreSAM3 handle (checkpoints/sam3.1_multiplex_fp16.safetensors)
with zero duplicate VRAM load, plus HDR-safe cut_out generation and per-frame interrupts.
# PORTED FROM / inspired by ComfyUI-AusBoss (MIT).
"""

from __future__ import annotations

import json
import os
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from ._common import check_interrupt
from ._routes import save_mask_overlay_preview, save_temp_preview
from .wave2_precision_vfx import _gaussian_blur_bchw


def _find_sam3_checkpoint() -> Optional[str]:
    try:
        import folder_paths
        for key in ("checkpoints", "sams", "sam3"):
            try:
                dirs = folder_paths.get_folder_paths(key)
            except Exception:
                continue
            for d in dirs:
                if not os.path.isdir(d):
                    continue
                for fn in sorted(os.listdir(d)):
                    low = fn.lower()
                    if "sam3" in low and low.endswith((".safetensors", ".pt", ".pth")):
                        return os.path.join(d, fn)
    except Exception:
        pass
    try:                                   # L7.89: models/sam3.1 is a folder of this pack, not a ComfyUI folder key
        from ..c2c_viewer.detect import sam_checkpoints
        found = sam_checkpoints()
        return found[0][1] if found else None
    except Exception:
        return None


class _ModelFreeTouch:
    """L7.89: Mask by Touch without SAM 3 weights. GrabCut from the same clicks and boxes, one answer per frame."""

    def __init__(self) -> None:
        from ..mask_matting import _classic
        self._classic = _classic
        self.label = _classic.LABEL_SEGMENT
        _classic.reset_cv_rng()

    def segment_union(self, u8, *, pos, neg, bbox, neg_bbox=None, text=""):
        return self._classic.grabcut_segment(u8, pos, neg, bbox)


def _touch_core(can_seed: bool):
    """SAM 3 when it is installed; else the model-free way, unless the user switched stand-ins off or there is only a
    'not this' click, which gives GrabCut nothing to start from."""
    try:
        return _get_shared_sam3(), ""
    except FileNotFoundError:
        from ..mask_matting._classic import fallback_allowed
        if not (can_seed and fallback_allowed()):
            raise
        core = _ModelFreeTouch()
        return core, core.label


def _get_shared_sam3():
    from ..mask_matting.segmenters import _core_sam3
    path = _find_sam3_checkpoint()
    if not path:
        raise FileNotFoundError(
            "MaskByNameC2C / MaskByTouchC2C: no SAM 3 / SAM 3.1 checkpoint found in models/sam3.1/, models/sam3/, models/sams/ or models/checkpoints/."
        )
    return _core_sam3.get("sam3", path)


def _postprocess_mask(
    mask_hw: np.ndarray,
    expand_px: int = 0,
    feather_px: float = 0.0,
    fill_holes: bool = False,
    invert: bool = False,
) -> np.ndarray:
    m = np.clip(mask_hw.astype(np.float32), 0.0, 1.0)
    if fill_holes and cv2 is not None:
        bw = (m >= 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(bw)
        cv2.drawContours(filled, contours, -1, 1, thickness=-1)
        m = np.maximum(m, filled.astype(np.float32))
    if expand_px != 0 and cv2 is not None:
        k = abs(int(expand_px)) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        if expand_px > 0:
            m = cv2.dilate(m, kernel)
        else:
            m = cv2.erode(m, kernel)
    if feather_px > 0.1:
        mt = torch.from_numpy(m)[None, None]
        m = _gaussian_blur_bchw(mt, float(feather_px))[0, 0].numpy()
    if invert:
        m = 1.0 - m
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def _make_cutout(img_hwc: np.ndarray, mask_hw: np.ndarray, bg_mode: str = "black") -> np.ndarray:
    rgb = img_hwc[:, :, :3].astype(np.float32)
    a = np.clip(mask_hw, 0.0, 1.0)[:, :, None]
    if bg_mode == "transparent_rgba":
        return np.concatenate([rgb, a], axis=2).astype(np.float32)
    if bg_mode == "green":
        bg = np.array([0.0, 1.0, 0.0], dtype=np.float32)[None, None, :]
        return (rgb * a + bg * (1.0 - a)).astype(np.float32)
    if bg_mode == "white":
        return (rgb * a + (1.0 - a)).astype(np.float32)
    return (rgb * a).astype(np.float32)


class MaskByNameC2C:
    """Ultra-fast, minimal-UI 1-box text prompt -> (mask, cut_out, found)
    reusing CNP's shared CoreSAM3 handle (zero extra VRAM load).
    """

    CATEGORY = "C2C/Mask"
    DESCRIPTION = (
        "Type what to mask, such as person or necklace; SAM 3 finds it and returns a mask and a "
        "cut-out."
    )
    FUNCTION = "segment"
    RETURN_TYPES = ("MASK", "IMAGE", "INT")
    RETURN_NAMES = ("mask", "cut_out", "found")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "prompt": ("STRING", {"default": "person", "tooltip": "Comma-separated object names to mask (e.g. 'person', 'jewelry, necklace')."}),
                "threshold": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 0.95, "step": 0.05,
                                        "tooltip": "Detection score cut (SAM 3 match probability): lower finds more "
                                                   "and weaker matches, higher only the confident ones."}),
                "expand_px": ("INT", {"default": 0, "min": -64, "max": 64, "step": 1,
                    "tooltip": "Grows the mask by this many pixels. A negative value shrinks it."}),
                "feather_px": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5,
                    "tooltip": "Softens the mask edge by this many pixels. 0 = a hard edge."}),
                "fill_holes": ("BOOLEAN", {"default": False,
                    "tooltip": "Fills holes that are fully enclosed by the mask."}),
                "invert": ("BOOLEAN", {"default": False,
                    "tooltip": "Swaps the mask: the found object becomes black and the rest white."}),
                "bg_mode": (["black", "transparent_rgba", "green", "white"], {"default": "black",
                    "tooltip": "What the cut-out picture shows outside the mask: black, green, white, or a "
                               "transparent RGBA picture."}),
            },
            "optional": {
                "min_presence": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Ignores a name SAM 3 thinks is not in the picture at all. 0 = off. 0.1 stops false "
                               "matches, such as spaceship on a photo of a camel, but can also drop very small objects."}),
            },
        }

    def segment(
        self,
        images: torch.Tensor,
        prompt: str = "person",
        threshold: float = 0.35,
        expand_px: int = 0,
        feather_px: float = 0.0,
        fill_holes: bool = False,
        invert: bool = False,
        bg_mode: str = "black",
        min_presence: float = 0.0,
    ):
        core = _get_shared_sam3()
        b, h, w, _ = images.shape
        masks: List[np.ndarray] = []
        cutouts: List[np.ndarray] = []
        total_found = 0

        for i in range(b):
            check_interrupt()
            frame = images[i].detach().cpu().numpy().astype(np.float32)
            u8 = np.round(np.clip(frame[:, :, :3], 0.0, 1.0) * 255.0).astype(np.uint8)
            objs = core.detect(u8, text=prompt.strip(), pos=[], neg=[], boxes=[], threshold=float(threshold))  # L9.616
            kept = [o for o in (objs or []) if float(o.get("score", 1.0)) >= float(threshold)
                    and float(o.get("presence", 1.0)) >= float(min_presence)]
            total_found = max(total_found, len(kept))
            union = np.zeros((h, w), dtype=np.float32)
            for o in kept:
                om = o.get("mask")
                if om is not None:
                    union = np.maximum(union, np.asarray(om, dtype=np.float32))
            m = _postprocess_mask(union, expand_px=expand_px, feather_px=feather_px, fill_holes=fill_holes, invert=invert)
            masks.append(m)
            cutouts.append(_make_cutout(frame, m, bg_mode=bg_mode))

        mask_t = torch.from_numpy(np.stack(masks, axis=0)).to(device=images.device, dtype=torch.float32)
        cut_t = torch.from_numpy(np.stack(cutouts, axis=0)).to(device=images.device, dtype=torch.float32)
        ov_ref = save_mask_overlay_preview(images[0], mask_t[0], prefix="c2c_mbn")
        cov = round(float((mask_t[0] >= 0.5).float().mean().item() * 100.0), 2) if mask_t.numel() else 0.0
        return {
            "ui": {"c2c_name_mask": [{"overlay": ov_ref, "found": int(total_found), "coverage_pct": cov, "prompt": prompt}]},
            "result": (mask_t, cut_t, int(total_found)),
        }


class MaskByTouchC2C:
    """Fast interactive click/box masker on single images or batches sharing CoreSAM3.
    Accepts normalized [0..1] or pixel coordinates via points_json / boxes_json.
    """

    CATEGORY = "C2C/Mask"
    DESCRIPTION = ("Click or box an object; SAM 3 returns its mask and a cut-out. Without SAM 3 a "
                   "model-free method gives an approximate mask.")
    FUNCTION = "segment"
    RETURN_TYPES = ("MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("mask", "cut_out", "names")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "points_json": ("STRING", {"default": "[]", "multiline": False, "tooltip": "JSON list of {x, y, label: 1|0} (0..1 normalized or pixel coords)."}),
                "boxes_json": ("STRING", {"default": "[]", "multiline": False, "tooltip": "Optional JSON list of [x1, y1, x2, y2] boxes. Every box is masked and joined; the points work with the first box."}),
                "expand_px": ("INT", {"default": 0, "min": -64, "max": 64, "step": 1,
                    "tooltip": "Grows the mask by this many pixels. A negative value shrinks it."}),
                "feather_px": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5,
                    "tooltip": "Softens the mask edge by this many pixels. 0 = a hard edge."}),
                "fill_holes": ("BOOLEAN", {"default": False,
                    "tooltip": "Fills holes that are fully enclosed by the mask."}),
                "invert": ("BOOLEAN", {"default": False,
                    "tooltip": "Swaps the mask: the found object becomes black and the rest white."}),
                "bg_mode": (["black", "transparent_rgba", "green", "white"], {"default": "black",
                    "tooltip": "What the cut-out picture shows outside the mask: black, green, white, or a "
                               "transparent RGBA picture."}),
            },
        }

    def _parse_prompts(self, points_json: str, boxes_json: str, w: int, h: int):
        """(positive points, negative points, boxes), all in pixels. Unreadable text is an error, not an empty mask."""
        def read(name: str, text: str) -> list:
            try:
                v = json.loads(text) if (text or "").strip() else []
            except ValueError as e:
                raise ValueError(f"Mask by Touch: {name} is not valid JSON ({e}). Clear the field or fix the text.") from None
            if not isinstance(v, list):
                raise ValueError(f"Mask by Touch: {name} must be a list, for example []. It is a {type(v).__name__}.")
            return v

        pos: List[Tuple[float, float]] = []
        neg: List[Tuple[float, float]] = []
        for n, p in enumerate(read("points_json", points_json), 1):
            try:
                if isinstance(p, dict):
                    x, y, lbl = float(p["x"]), float(p["y"]), int(p.get("label", 1))
                else:
                    x, y, lbl = float(p[0]), float(p[1]), int(p[2]) if len(p) >= 3 else 1
            except (KeyError, IndexError, TypeError, ValueError):
                raise ValueError(f"Mask by Touch: point {n} in points_json needs x and y, for example "
                                 '{"x": 0.5, "y": 0.5, "label": 1}.') from None
            (pos if lbl > 0 else neg).append((x * w if 0.0 <= x <= 1.0 else x, y * h if 0.0 <= y <= 1.0 else y))
        boxes: List[Tuple[int, int, int, int]] = []
        for n, b in enumerate(read("boxes_json", boxes_json), 1):
            try:
                x1, y1, x2, y2 = (float(v) for v in b)
            except (TypeError, ValueError):
                raise ValueError(f"Mask by Touch: box {n} in boxes_json needs four numbers [x1, y1, x2, y2].") from None
            if max(x1, y1, x2, y2) <= 1.0:
                x1, x2, y1, y2 = x1 * w, x2 * w, y1 * h, y2 * h
            boxes.append((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))
        return pos, neg, boxes

    def segment(
        self,
        images: torch.Tensor,
        points_json: str = "[]",
        boxes_json: str = "[]",
        expand_px: int = 0,
        feather_px: float = 0.0,
        fill_holes: bool = False,
        invert: bool = False,
        bg_mode: str = "black",
    ):
        b, h, w, _ = images.shape
        pos, neg, boxes = self._parse_prompts(points_json, boxes_json, w, h)
        src_ref = save_temp_preview(images[0], prefix="c2c_mbt_src", max_edge=1024)
        if not pos and not neg and not boxes:
            empty = torch.zeros((b, h, w), dtype=torch.float32, device=images.device)
            if invert:
                empty = 1.0 - empty
            return {
                "ui": {"c2c_touch_preview": [{"src": src_ref, "overlay": src_ref, "width": w, "height": h, "coverage_pct": 0.0, "summary": "click on image to mask"}]},
                "result": (empty, images, "none"),
            }

        core, stand_in = _touch_core(bool(pos or boxes))
        masks: List[np.ndarray] = []
        cutouts: List[np.ndarray] = []
        for i in range(b):
            check_interrupt()
            frame = images[i].detach().cpu().numpy().astype(np.float32)
            u8 = np.round(np.clip(frame[:, :, :3], 0.0, 1.0) * 255.0).astype(np.uint8)
            raw_m, _score = core.segment_union(u8, pos=pos, neg=neg, bbox=boxes[0] if boxes else None, neg_bbox=None, text="")
            for bx in boxes[1:]:          # SAM takes one box per question: ask once per box and join the answers
                check_interrupt()
                more, _score = core.segment_union(u8, pos=[], neg=neg, bbox=bx, neg_bbox=None, text="")
                raw_m = np.maximum(np.asarray(raw_m, dtype=np.float32), np.asarray(more, dtype=np.float32))
            m = _postprocess_mask(np.asarray(raw_m, dtype=np.float32), expand_px=expand_px, feather_px=feather_px, fill_holes=fill_holes, invert=invert)
            masks.append(m)
            cutouts.append(_make_cutout(frame, m, bg_mode=bg_mode))

        mask_t = torch.from_numpy(np.stack(masks, axis=0)).to(device=images.device, dtype=torch.float32)
        cut_t = torch.from_numpy(np.stack(cutouts, axis=0)).to(device=images.device, dtype=torch.float32)
        summary = f"pos:{len(pos)} neg:{len(neg)}" + (" +box" if len(boxes) == 1 else f" +{len(boxes)} boxes" if boxes else "")
        if stand_in:
            summary += f" | {stand_in}"
        ov_ref = save_mask_overlay_preview(images[0], mask_t[0], prefix="c2c_mbt_ov", max_edge=1024)
        cov = round(float((mask_t[0] >= 0.5).float().mean().item() * 100.0), 2) if mask_t.numel() else 0.0
        return {
            "ui": {"c2c_touch_preview": [{"src": src_ref, "overlay": ov_ref, "width": w, "height": h, "coverage_pct": cov, "summary": summary}]},
            "result": (mask_t, cut_t, summary),
        }


NODE_CLASS_MAPPINGS = {
    "MaskByNameC2C": MaskByNameC2C,
    "MaskByTouchC2C": MaskByTouchC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskByNameC2C": "Mask by Name (C2C)",
    "MaskByTouchC2C": "Mask by Touch (C2C)",
}
