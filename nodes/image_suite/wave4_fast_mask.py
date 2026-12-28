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
    return None


def _get_shared_sam3():
    from ..mask_matting.segmenters import _core_sam3
    path = _find_sam3_checkpoint()
    if not path:
        raise FileNotFoundError(
            "MaskByNameC2C / MaskByTouchC2C: no SAM 3 / SAM 3.1 checkpoint found in models/checkpoints/ or models/sams/."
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
            kept = [o for o in (objs or []) if float(o.get("score", 1.0)) >= float(threshold)]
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
    DESCRIPTION = "Click or box an object; SAM 3 returns its mask and a cut-out."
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
                "boxes_json": ("STRING", {"default": "[]", "multiline": False, "tooltip": "Optional JSON list of [x1, y1, x2, y2] boxes."}),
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

    def _parse_prompts(self, points_json: str, boxes_json: str, w: int, h: int) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], Optional[Tuple[int, int, int, int]]]:
        pos: List[Tuple[float, float]] = []
        neg: List[Tuple[float, float]] = []
        try:
            pts = json.loads(points_json or "[]")
            if isinstance(pts, list):
                for p in pts:
                    if isinstance(p, dict):
                        x, y = float(p.get("x", 0)), float(p.get("y", 0))
                        lbl = int(p.get("label", 1))
                    elif isinstance(p, (list, tuple)) and len(p) >= 2:
                        x, y = float(p[0]), float(p[1])
                        lbl = int(p[2]) if len(p) >= 3 else 1
                    else:
                        continue
                    px = x * w if 0.0 <= x <= 1.0 else x
                    py = y * h if 0.0 <= y <= 1.0 else y
                    (pos if lbl > 0 else neg).append((px, py))
        except Exception:
            pass

        bbox = None
        try:
            bxs = json.loads(boxes_json or "[]")
            if isinstance(bxs, list) and bxs:
                b0 = bxs[0]
                if isinstance(b0, (list, tuple)) and len(b0) == 4:
                    x1, y1, x2, y2 = [float(v) for v in b0]
                    if max(x1, y1, x2, y2) <= 1.0:
                        x1, x2 = x1 * w, x2 * w
                        y1, y2 = y1 * h, y2 * h
                    bbox = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
        except Exception:
            pass
        return pos, neg, bbox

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
        pos, neg, bbox = self._parse_prompts(points_json, boxes_json, w, h)
        src_ref = save_temp_preview(images[0], prefix="c2c_mbt_src", max_edge=1024)
        if not pos and not neg and bbox is None:
            empty = torch.zeros((b, h, w), dtype=torch.float32, device=images.device)
            if invert:
                empty = 1.0 - empty
            return {
                "ui": {"c2c_touch_preview": [{"src": src_ref, "overlay": src_ref, "width": w, "height": h, "coverage_pct": 0.0, "summary": "click on image to mask"}]},
                "result": (empty, images, "none"),
            }

        core = _get_shared_sam3()
        masks: List[np.ndarray] = []
        cutouts: List[np.ndarray] = []
        for i in range(b):
            check_interrupt()
            frame = images[i].detach().cpu().numpy().astype(np.float32)
            u8 = np.round(np.clip(frame[:, :, :3], 0.0, 1.0) * 255.0).astype(np.uint8)
            raw_m, _score = core.segment_union(u8, pos=pos, neg=neg, bbox=bbox, neg_bbox=None, text="")
            m = _postprocess_mask(np.asarray(raw_m, dtype=np.float32), expand_px=expand_px, feather_px=feather_px, fill_holes=fill_holes, invert=invert)
            masks.append(m)
            cutouts.append(_make_cutout(frame, m, bg_mode=bg_mode))

        mask_t = torch.from_numpy(np.stack(masks, axis=0)).to(device=images.device, dtype=torch.float32)
        cut_t = torch.from_numpy(np.stack(cutouts, axis=0)).to(device=images.device, dtype=torch.float32)
        summary = f"pos:{len(pos)} neg:{len(neg)}" + (" +box" if bbox else "")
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
