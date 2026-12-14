"""Sharpest Frame + Tracking Proxy (owner 2026-11-30, Varanasi R&D doc A3 + A5).

Segmenters (SeC, SAM, MatAnyone) are seeded on ONE frame; seeding on a motion-blurred frame makes the whole track
jitter. This node scores every frame's sharpness, returns the sharpest frame and its index (wire it to SeC's
annotation_frame_idx), and an unsharp-masked copy of the clip meant ONLY for the tracker - never feed it to the
generator (MiniMax / Wan): it changes the pixels.

Score (reviewed by agy, 2026-11-30): a raw 3x3 Laplacian rewards camera grain (a noisy blurred frame can beat a clean
sharp one) and grows with contrast. So the frame is pre-smoothed (sigma 1.0, below real edge scale, above grain), the
Laplacian variance is taken, and divided by the frame's own luminance variance (contrast / exposure do not win). With
an ROI, only the ROI counts; a frame whose ROI is (nearly) empty cannot win. The proxy's unsharp mask has a noise
threshold (coring), so flat-skin grain is not boosted into tracker jitter.
"""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import torch
try:                                                   # L9.111: Stop reaches the per-frame loops
    from ._interrupt_check import check as _ic_check
except ImportError:  # loaded by file path (tests / tools)
    try:
        from _interrupt_check import check as _ic_check
    except ImportError:
        def _ic_check() -> None:
            return None

PRE_SIGMA = 1.0
MIN_ROI_PX = 16


def sharpness(gray: np.ndarray, roi: np.ndarray | None = None) -> float:
    """Contrast-normalised Laplacian variance of the lightly pre-smoothed frame; -1 when the ROI is (nearly) empty."""
    smooth = cv2.GaussianBlur(gray, (0, 0), PRE_SIGMA)
    lap = cv2.Laplacian(smooth, cv2.CV_32F, ksize=3)
    if roi is not None:
        sel = roi > 0.5
        if sel.sum() < MIN_ROI_PX:
            return -1.0
        lv, gv = float(lap[sel].var()), float(gray[sel].var())
    else:
        lv, gv = float(lap.var()), float(gray.var())
    score = lv / (gv + 1e-6)
    return score if math.isfinite(score) else -1.0


def unsharp(img: np.ndarray, amount: float, radius: float, threshold: float) -> np.ndarray:
    """img float32 [H,W,3] 0..1 -> img + amount * detail, where |detail| <= threshold is ignored (coring)."""
    if amount <= 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), max(0.1, float(radius)))
    detail = img - blur
    if threshold > 0:
        detail = np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0.0)
    return np.clip(img + amount * detail, 0.0, 1.0)


def _roi_batch(roi_mask, n: int, h: int, w: int):
    if roi_mask is None:
        return None
    r = roi_mask.detach().float().cpu()
    if r.ndim == 4 and r.shape[1] == 1:
        r = r[:, 0]
    elif r.ndim == 4 and r.shape[-1] == 1:
        r = r[..., 0]
    if r.ndim == 2:
        r = r.unsqueeze(0)
    if r.ndim != 3:
        raise ValueError(f"roi_mask must be [frames, height, width]; got {tuple(roi_mask.shape)}.")
    if r.shape[0] not in (1, n):
        raise ValueError(f"roi_mask has {r.shape[0]} frames but images has {n}; give both the same count "
                         "(or one mask).")
    if tuple(r.shape[1:]) != (h, w):
        r = torch.nn.functional.interpolate(r.unsqueeze(1), size=(h, w), mode="bilinear",
                                            align_corners=False).squeeze(1)
    return r.numpy()


class SharpestFrameProxyMEC:
    DESCRIPTION = ("Finds the sharpest (least motion-blurred) frame to seed a segmenter on (SeC annotation_frame_idx), "
                   "and makes a sharpened copy of the clip for TRACKING ONLY - never feed it to the generator.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The clip."}),
                "sharpen_amount": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 3.0, "step": 0.05,
                                             "tooltip": "Unsharp-mask strength of the tracking proxy (0 = copy)."}),
                "sharpen_radius": ("FLOAT", {"default": 1.5, "min": 0.3, "max": 8.0, "step": 0.1,
                                             "tooltip": "Blur radius (px) of the unsharp mask."}),
                "skip_edges": ("INT", {"default": 0, "min": 0, "max": 64,
                                       "tooltip": "Ignore this many frames at each end when picking (handles)."}),
            },
            "optional": {
                "roi_mask": ("MASK", {"tooltip": "Score sharpness only inside this mask (e.g. the actor)."}),
                "sharpen_threshold": ("FLOAT", {"default": 0.01, "min": 0.0, "max": 0.2, "step": 0.005,
                                                "tooltip": "Detail below this is not sharpened (keeps grain from "
                                                           "becoming tracker jitter)."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "IMAGE", "STRING")
    RETURN_NAMES = ("tracking_proxy", "best_frame_idx", "best_frame", "sharpness_json")
    OUTPUT_TOOLTIPS = ("A sharpened copy of the clip for the TRACKER only (SeC / SAM / MatAnyone) - never feed it to the generator.",
                       "Index of the sharpest frame - wire it to SeC's annotation_frame_idx.",
                       "That sharpest frame, to draw the seed mask / points on.",
                       "JSON: per-frame sharpness scores, the search range and the pick.")
    FUNCTION = "execute"
    CATEGORY = "MEC/Masking"

    def execute(self, images, sharpen_amount, sharpen_radius, skip_edges, roi_mask=None, sharpen_threshold=0.01):
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if images.ndim != 4 or images.shape[-1] < 3 or images.shape[0] == 0:
            raise ValueError(f"images must be [frames, height, width, 3] with at least one frame; got "
                             f"{tuple(images.shape)}.")
        n, h, w = images.shape[0], images.shape[1], images.shape[2]
        rois = _roi_batch(roi_mask, n, h, w)
        src = images[..., :3].detach().float().cpu()                 # ComfyUI IMAGE contract: CPU float32
        proxy = src.clone() if sharpen_amount <= 0 else torch.empty_like(src)
        scores = []
        for t in range(n):
            _ic_check()
            img = src[t].numpy()
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            roi = None if rois is None else rois[0 if rois.shape[0] == 1 else t]
            scores.append(sharpness(gray, roi))
            if sharpen_amount > 0:
                proxy[t] = torch.from_numpy(unsharp(img, float(sharpen_amount), float(sharpen_radius),
                                                    float(sharpen_threshold)))
        skip = max(0, int(skip_edges))
        lo, hi = skip, n - skip
        if hi <= lo:
            lo, hi = 0, n
        window = scores[lo:hi]
        if max(window) < 0:
            raise ValueError("No frame in the search range shows the ROI (roi_mask is empty there). Check the mask "
                             "or lower skip_edges.")
        best = lo + int(np.argmax(window))
        best_frame = src[best:best + 1].clone()
        report = json.dumps({"best_frame_idx": best, "search_range": [lo, hi - 1],
                             "best_score": round(scores[best], 6),
                             "median_score": round(float(np.median([s for s in scores if s >= 0] or [0])), 6),
                             "scores": [round(s, 6) for s in scores]})
        return (proxy, best, best_frame, report)


NODE_CLASS_MAPPINGS = {"SharpestFrameProxyMEC": SharpestFrameProxyMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"SharpestFrameProxyMEC": "Sharpest Frame + Tracking Proxy"}
