"""
FaceCropProC2C & FaceStitchProC2C — 32-bit Float HDR-Safe Production Face Crop & Stitch-Back.

- Detects faces cleanly across single IMAGE or full [B, H, W, 3] video batches without ONNX CUDA crashes
  (optional mask-guided lock, OpenCV Haar frontal+profile cascade, temporal EMA smoothing, or union-box lock).
- Crops to ANY aspect ratio (1:1, 16:9, 9:16, 4:5, 3:4, 2:3, 4:3, 2.39:1, or exact custom W x H)
  and ANY target resolution snapped to H3's 32px / 16px / even / exact grid.
- Pure 32-bit float separable Lanczos-3 resampling (zero 8-bit truncation, HDR > 1.0 preserved).
- Companion FaceStitchProC2C stitches the edited face back onto the original plate at sub-pixel accuracy
  with 32-bit float feathered blending and optional protect_mask.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


ASPECT_PRESETS = {
    "1:1 (Square)": 1.0,
    "16:9 (Landscape)": 16.0 / 9.0,
    "9:16 (Portrait)": 9.0 / 16.0,
    "4:5 (Editorial)": 4.0 / 5.0,
    "3:4 (Portrait)": 3.0 / 4.0,
    "2:3 (Photo)": 2.0 / 3.0,
    "4:3 (Classic)": 4.0 / 3.0,
    "2.39:1 (Scope)": 2.39,
    "custom_W_x_H": 0.0,
}


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

def _parse_stitch_data(stitch_data: Any, node_name: str, source_node: str) -> Dict[str, Any]:
    """The crop node's stitch_data as a dict, or one clear sentence saying which wire is wrong."""
    try:
        meta = json.loads(stitch_data)
    except (TypeError, ValueError):
        meta = None
    rects = meta.get("rects") if isinstance(meta, dict) else None
    ok = isinstance(rects, list) and rects and all(isinstance(r, (list, tuple)) and len(r) == 4 for r in rects)
    if not ok:
        raise ValueError(
            f"{node_name}: stitch_data does not hold crop positions. "
            f"Connect the stitch_data output of {source_node} to it."
        )
    return meta


def _snap(val: float, grid_snap: str) -> int:
    v = max(2, int(round(float(val))))
    if grid_snap == "multiple_of_32":
        return max(32, int(round(v / 32.0)) * 32)
    if grid_snap == "multiple_of_16":
        return max(16, int(round(v / 16.0)) * 16)
    if grid_snap == "even":
        return max(2, (v + 1) // 2 * 2)
    return max(2, v)


def _lanczos3_weights(in_size: int, out_size: int, device: torch.device) -> torch.Tensor:
    a = 3.0
    scale = in_size / float(out_size)
    fscale = max(scale, 1.0)
    support = a * fscale
    ss = 1.0 / fscale
    w = torch.zeros((out_size, in_size), dtype=torch.float64)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size)
        if xmax <= xmin:
            idx = min(max(int(center), 0), in_size - 1)
            xmin, xmax = idx, idx + 1
        taps = torch.arange(xmin, xmax, dtype=torch.float64)
        x = (taps - center + 0.5) * ss
        ax = x.abs()
        k = torch.where(ax < 1e-12, torch.ones_like(x), torch.zeros_like(x))
        nz = (ax >= 1e-12) & (ax < a)
        px = math.pi * x[nz]
        k[nz] = (torch.sin(px) / px) * (torch.sin(px / a) / (px / a))
        s = float(k.sum())
        w[xx, xmin:xmax] = k / s if abs(s) > 1e-12 else 1.0 / float(xmax - xmin)
    return w.to(device=device, dtype=torch.float32)


def _lanczos_resize_nchw(x: torch.Tensor, out_w: int, out_h: int) -> torch.Tensor:
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if (h, w) == (out_h, out_w):
        return x.float()
    y = x.float()
    if w != out_w:
        wx = _lanczos3_weights(w, out_w, y.device)
        y = torch.einsum("nchw,ow->ncho", y, wx)
    if h != out_h:
        wy = _lanczos3_weights(h, out_h, y.device)
        y = torch.einsum("nchw,oh->ncow", y, wy)
    return y


def _gaussian_blur_2d(m_bhw: torch.Tensor, radius: float) -> torch.Tensor:
    r = float(radius)
    if r <= 0.1:
        return m_bhw
    sigma = max(0.35, r / 2.0)
    ks = max(3, int(math.ceil(sigma * 3.0)) * 2 + 1)
    half = ks // 2
    coords = torch.arange(-half, half + 1, device=m_bhw.device, dtype=torch.float32)
    kern = torch.exp(-0.5 * (coords / sigma) ** 2)
    kern = kern / kern.sum()
    x = m_bhw.unsqueeze(1)
    x = F.pad(x, (half, half, half, half), mode="replicate")
    x = F.conv2d(x, kern.view(1, 1, 1, ks))
    x = F.conv2d(x, kern.view(1, 1, ks, 1))
    return x.squeeze(1).clamp(0.0, 1.0)


def _detect_face_box_np(frame_hwc_f32: np.ndarray, face_index: int = 0) -> Optional[Tuple[float, float, float, float]]:
    """Detect face bbox (x0, y0, x1, y1) using OpenCV Haar frontal + profile cascade (zero ONNX segfault)."""
    h, w = frame_hwc_f32.shape[:2]
    # Downscale for fast detection on 2K/4K frames
    det_scale = min(1.0, 720.0 / max(h, w))
    if det_scale < 0.99:
        dw, dh = max(32, int(round(w * det_scale))), max(32, int(round(h * det_scale)))
        small = cv2.resize(np.clip(frame_hwc_f32, 0.0, 1.0), (dw, dh), interpolation=cv2.INTER_AREA)
    else:
        small = np.clip(frame_hwc_f32, 0.0, 1.0)
        det_scale = 1.0
    gray = np.round((0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]) * 255.0).astype(np.uint8)
    gray = cv2.equalizeHist(gray)

    casc_dir = getattr(cv2.data, "haarcascades", "")
    boxes: List[Tuple[int, int, int, int]] = []
    for fname in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml", "haarcascade_profileface.xml"):
        p = casc_dir + fname
        clf = cv2.CascadeClassifier(p)
        if clf.empty():
            continue
        found = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
        if len(found) > 0:
            boxes = [tuple(int(v) for v in b) for b in found]
            break
    if not boxes:
        return None
    # Sort largest face first
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    bx, by, bw, bh = boxes[min(max(0, int(face_index)), len(boxes) - 1)]
    inv = 1.0 / det_scale
    return (bx * inv, by * inv, (bx + bw) * inv, (by + bh) * inv)


def _box_from_mask_frame(m_hw: torch.Tensor) -> Optional[Tuple[float, float, float, float]]:
    nz = torch.nonzero(m_hw > 0.25, as_tuple=False)
    if nz.numel() == 0:
        return None
    y0 = float(nz[:, 0].min().item())
    y1 = float(nz[:, 0].max().item()) + 1.0
    x0 = float(nz[:, 1].min().item())
    x1 = float(nz[:, 1].max().item()) + 1.0
    return (x0, y0, x1, y1)


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class FaceCropProC2C:
    """32-bit float HDR-safe Face Crop to ANY aspect ratio & resolution with stitch-back metadata."""

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Finds the face in a picture or video and crops around it at a set shape and size. "
        "FaceStitchPro puts the edited crop back."
    )
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("cropped_image", "cropped_mask", "face_mask", "stitch_data")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "The picture or video with the face."}),
                "aspect_ratio": (list(ASPECT_PRESETS.keys()), {"default": "1:1 (Square)",
                    "tooltip": "Shape of the crop. custom_W_x_H uses the two custom sizes below."}),
                "target_size": ("INT", {
                    "default": 1024, "min": 64, "max": 4096, "step": 32,
                    "tooltip": "Long-edge target resolution for preset aspect ratios (ignored when aspect_ratio = custom_W_x_H).",
                }),
                "custom_width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16,
                    "tooltip": "Crop width in pixels. Used when aspect_ratio is custom_W_x_H."}),
                "custom_height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16,
                    "tooltip": "Crop height in pixels. Used when aspect_ratio is custom_W_x_H."}),
                "grid_snap": (["multiple_of_32", "multiple_of_16", "even", "exact"], {"default": "multiple_of_32",
                    "tooltip": "Rounds the crop size to a multiple of 32 or 16 or to an even number, as many "
                               "models need. exact leaves the size alone."}),
                "face_fill_ratio": ("FLOAT", {
                    "default": 0.48, "min": 0.15, "max": 0.90, "step": 0.02,
                    "tooltip": "Fraction of crop height occupied by the detected face (0.75 = tight face, 0.48 = head+neck, 0.28 = bust).",
                }),
                "vertical_offset": ("FLOAT", {
                    "default": -0.06, "min": -0.50, "max": 0.50, "step": 0.02,
                    "tooltip": "Vertical framing shift relative to crop height (- = more headroom, + = more neck/chest).",
                }),
                "horizontal_offset": ("FLOAT", {"default": 0.0, "min": -0.50, "max": 0.50, "step": 0.02,
                    "tooltip": "Moves the crop sideways, as a share of its width. Positive moves it right, so "
                               "the face sits further left."}),
                "face_index": ("INT", {"default": 0, "min": 0, "max": 16, "step": 1,
                                       "tooltip": "0 = largest detected face, 1 = second largest, etc."}),
                "temporal_smooth": ("INT", {
                    "default": 5, "min": 0, "max": 30, "step": 1,
                    "tooltip": "Video: smooths crop box trajectory over N frames (0 = per-frame raw).",
                }),
                "lock_union_box": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Video: use one steady locked crop box covering the face across all frames.",
                }),
                "out_of_bounds_mode": (["shift_inside", "pad_reflect", "pad_edge", "pad_black"], {
                    "default": "shift_inside",
                    "tooltip": "When the crop reaches past the picture: shift_inside moves it back in; the pad "
                               "modes fill the outside with a mirrored picture, the stretched edge or black.",
                }),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional mask cropped identically to image."}),
                "guide_face_mask": ("MASK", {
                    "tooltip": "Optional face mask (e.g. from FacepointsLandmarksC2C or MaskOpsMEC) to guide the exact face box.",
                }),
            },
        }

    def execute(
        self,
        image: torch.Tensor,
        aspect_ratio: str = "1:1 (Square)",
        target_size: int = 1024,
        custom_width: int = 1024,
        custom_height: int = 1024,
        grid_snap: str = "multiple_of_32",
        face_fill_ratio: float = 0.48,
        vertical_offset: float = -0.06,
        horizontal_offset: float = 0.0,
        face_index: int = 0,
        temporal_smooth: int = 5,
        lock_union_box: bool = False,
        out_of_bounds_mode: str = "shift_inside",
        mask: Optional[torch.Tensor] = None,
        guide_face_mask: Optional[torch.Tensor] = None,
    ):
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        # Resolve exact output dimensions
        ar = ASPECT_PRESETS.get(aspect_ratio, 1.0)
        if ar <= 0.0:
            out_w = _snap(custom_width, grid_snap)
            out_h = _snap(custom_height, grid_snap)
            ar = out_w / float(out_h)
        else:
            if ar >= 1.0:
                out_w = _snap(target_size, grid_snap)
                out_h = _snap(target_size / ar, grid_snap)
            else:
                out_h = _snap(target_size, grid_snap)
                out_w = _snap(target_size * ar, grid_snap)
            ar = out_w / float(out_h)

        # Detect face box per frame
        raw_boxes: List[Optional[Tuple[float, float, float, float]]] = []
        for i in range(b):
            box = None
            if guide_face_mask is not None:
                gm = guide_face_mask[min(i, guide_face_mask.shape[0] - 1)] if guide_face_mask.ndim == 3 else guide_face_mask
                box = _box_from_mask_frame(gm)
            if box is None:
                box = _detect_face_box_np(image[i, ..., :3].detach().cpu().float().numpy(), face_index)
            raw_boxes.append(box)

        # Fill missing frames from nearest valid frame (fallback: center square)
        default_side = min(w, h) * 0.5
        fallback = (w * 0.5 - default_side * 0.5, h * 0.5 - default_side * 0.5,
                    w * 0.5 + default_side * 0.5, h * 0.5 + default_side * 0.5)
        valid_idxs = [i for i, bx in enumerate(raw_boxes) if bx is not None]
        boxes: List[Tuple[float, float, float, float]] = []
        for i in range(b):
            if raw_boxes[i] is not None:
                boxes.append(raw_boxes[i])  # type: ignore[arg-type]
            elif valid_idxs:
                nearest = min(valid_idxs, key=lambda j: abs(j - i))
                boxes.append(raw_boxes[nearest])  # type: ignore[arg-type]
            else:
                boxes.append(fallback)

        if lock_union_box and b > 1:
            ux0 = min(bx[0] for bx in boxes)
            uy0 = min(bx[1] for bx in boxes)
            ux1 = max(bx[2] for bx in boxes)
            uy1 = max(bx[3] for bx in boxes)
            boxes = [(ux0, uy0, ux1, uy1)] * b
        elif temporal_smooth > 0 and b > 1:
            r = int(temporal_smooth)
            arr = np.asarray(boxes, dtype=np.float64)
            sm = np.empty_like(arr)
            for i in range(b):
                sm[i] = arr[max(0, i - r) : min(b, i + r + 1)].mean(axis=0)
            boxes = [tuple(float(v) for v in row) for row in sm]

        # Build aspect-locked crop rects (x0, y0, x1, y1) per frame
        rects: List[Tuple[int, int, int, int]] = []
        fill = max(0.10, min(0.95, float(face_fill_ratio)))
        for (fx0, fy0, fx1, fy1) in boxes:
            fcx = 0.5 * (fx0 + fx1)
            fcy = 0.5 * (fy0 + fy1)
            fh = max(16.0, fy1 - fy0)
            fw = max(16.0, fx1 - fx0)
            crop_h = max(fh / fill, (fw / fill) / ar)
            crop_w = crop_h * ar

            if out_of_bounds_mode == "shift_inside":
                if crop_w > w:
                    crop_w = float(w)
                    crop_h = crop_w / ar
                if crop_h > h:
                    crop_h = float(h)
                    crop_w = crop_h * ar

            cx = fcx + float(horizontal_offset) * crop_w
            cy = fcy + float(vertical_offset) * crop_h
            x0 = int(round(cx - crop_w * 0.5))
            y0 = int(round(cy - crop_h * 0.5))
            cw_i = max(4, int(round(crop_w)))
            ch_i = max(4, int(round(crop_h)))

            if out_of_bounds_mode == "shift_inside":
                x0 = max(0, min(w - cw_i, x0))
                y0 = max(0, min(h - ch_i, y0))
            rects.append((x0, y0, x0 + cw_i, y0 + ch_i))

        # Extract & 32-bit float Lanczos resize each frame
        cropped_imgs: List[torch.Tensor] = []
        cropped_masks: List[torch.Tensor] = []
        full_face_mask = torch.zeros((b, h, w), dtype=torch.float32)

        pad_mode = {"pad_reflect": "reflect", "pad_edge": "replicate", "pad_black": "constant"}.get(out_of_bounds_mode, "replicate")

        for i, (x0, y0, x1, y1) in enumerate(rects):
            pl = max(0, -x0)
            pt = max(0, -y0)
            pr = max(0, x1 - w)
            pb = max(0, y1 - h)
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(w, x1), min(h, y1)

            full_face_mask[i, sy0:sy1, sx0:sx1] = 1.0
            patch = image[i : i + 1, sy0:sy1, sx0:sx1, :3].float().movedim(-1, 1)  # [1, 3, ch, cw]
            if pl or pr or pt or pb:
                if pad_mode == "reflect" and (pl >= patch.shape[-1] or pr >= patch.shape[-1] or pt >= patch.shape[-2] or pb >= patch.shape[-2]):
                    patch = F.pad(patch, (pl, pr, pt, pb), mode="replicate")
                else:
                    patch = F.pad(patch, (pl, pr, pt, pb), mode=pad_mode)
            resized = _lanczos_resize_nchw(patch, out_w, out_h).movedim(1, -1)
            cropped_imgs.append(resized)

            if mask is not None:
                m_i = mask[min(i, mask.shape[0] - 1)] if mask.ndim == 3 else mask
                mp = m_i[sy0:sy1, sx0:sx1].float().unsqueeze(0).unsqueeze(0)
                if pl or pr or pt or pb:
                    mp = F.pad(mp, (pl, pr, pt, pb), mode="constant", value=0.0)
                rm = _lanczos_resize_nchw(mp, out_w, out_h).squeeze(1).clamp(0.0, 1.0)
                cropped_masks.append(rm)
            else:
                cropped_masks.append(torch.ones((1, out_h, out_w), dtype=torch.float32))

        stitch = json.dumps({
            "version": 1,
            "orig_w": w, "orig_h": h,
            "out_w": out_w, "out_h": out_h,
            "frames": b,
            "rects": rects,
        })
        return (
            torch.cat(cropped_imgs, dim=0),
            torch.cat(cropped_masks, dim=0),
            full_face_mask,
            stitch,
        )


class FaceStitchProC2C:
    """Stitches an edited face crop from FaceCropProC2C back onto the original 32-bit float plate."""

    CATEGORY = "C2C/Image"
    DESCRIPTION = "Puts an edited face crop back into the original picture or video with a soft seam."
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_image": ("IMAGE", {
                    "tooltip": "The full original picture or video that the face was cropped from."}),
                "edited_face": ("IMAGE", {
                    "tooltip": "The edited crop. It is resized to its place in the original."}),
                "stitch_data": ("STRING", {"forceInput": True,
                    "tooltip": "The stitch_data output of the face crop node."}),
                "feather_px": ("FLOAT", {"default": 16.0, "min": 0.0, "max": 128.0, "step": 1.0,
                    "tooltip": "Softness of the seam, in pixels."}),
                "blend_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How much of the edited face is used. 0 = the original, 1 = the edited face."}),
            },
            "optional": {
                "blend_mask": ("MASK", {"tooltip": "Optional mask in cropped face space (only stitch inside mask)."}),
                "protect_mask": ("MASK", {"tooltip": "Optional full-res protect mask (kept 100% locked to original plate)."}),
            },
        }

    def execute(
        self,
        original_image: torch.Tensor,
        edited_face: torch.Tensor,
        stitch_data: str,
        feather_px: float = 16.0,
        blend_strength: float = 1.0,
        blend_mask: Optional[torch.Tensor] = None,
        protect_mask: Optional[torch.Tensor] = None,
    ):
        meta = _parse_stitch_data(stitch_data, "Face Stitch Back Pro (C2C)", "Face Crop Pro (Any Aspect/Res) (C2C)")
        rects = meta["rects"]
        b, h, w = int(original_image.shape[0]), int(original_image.shape[1]), int(original_image.shape[2])
        out = original_image[..., :3].detach().clone().float()

        for i in range(b):
            _ic_check()  # L9.525: Stop button
            x0, y0, x1, y1 = [int(v) for v in rects[min(i, len(rects) - 1)]]
            cw, ch = max(2, x1 - x0), max(2, y1 - y0)
            ef = edited_face[min(i, edited_face.shape[0] - 1) : min(i, edited_face.shape[0] - 1) + 1, ..., :3].float().movedim(-1, 1)
            ef_rs = _lanczos_resize_nchw(ef, cw, ch).movedim(1, -1)[0]  # [ch, cw, 3]

            if blend_mask is not None:
                bm = blend_mask[min(i, blend_mask.shape[0] - 1)] if blend_mask.ndim == 3 else blend_mask
                bm_rs = _lanczos_resize_nchw(bm.float().unsqueeze(0).unsqueeze(0), cw, ch)[0, 0].clamp(0.0, 1.0)
            else:
                bm_rs = torch.ones((ch, cw), dtype=torch.float32)
                # Inset border slightly so feather falls inside the crop
                ins = max(1, min(int(feather_px), cw // 6, ch // 6))
                if feather_px > 0.5 and cw > 2 * ins and ch > 2 * ins:
                    bm_rs[:ins, :] = 0.0
                    bm_rs[-ins:, :] = 0.0
                    bm_rs[:, :ins] = 0.0
                    bm_rs[:, -ins:] = 0.0

            if feather_px > 0.5:
                bm_rs = _gaussian_blur_2d(bm_rs.unsqueeze(0), float(feather_px))[0]

            # Clip to valid original frame bounds
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(w, x1), min(h, y1)
            px0, py0 = sx0 - x0, sy0 - y0
            px1, py1 = px0 + (sx1 - sx0), py0 + (sy1 - sy0)
            if sx1 <= sx0 or sy1 <= sy0:
                continue

            alpha = (bm_rs[py0:py1, px0:px1] * float(max(0.0, min(1.0, blend_strength)))).clamp(0.0, 1.0)
            if protect_mask is not None:
                pm = protect_mask[min(i, protect_mask.shape[0] - 1)] if protect_mask.ndim == 3 else protect_mask
                alpha = alpha * (1.0 - pm[sy0:sy1, sx0:sx1].float().clamp(0.0, 1.0))

            a3 = alpha.unsqueeze(-1)
            out[i, sy0:sy1, sx0:sx1] = out[i, sy0:sy1, sx0:sx1] * (1.0 - a3) + ef_rs[py0:py1, px0:px1] * a3

        return (out,)


NODE_CLASS_MAPPINGS = {
    "FaceCropProC2C": FaceCropProC2C,
    "FaceStitchProC2C": FaceStitchProC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FaceCropProC2C": "Face Crop Pro (Any Aspect/Res) (C2C)",
    "FaceStitchProC2C": "Face Stitch Back Pro (C2C)",
}
