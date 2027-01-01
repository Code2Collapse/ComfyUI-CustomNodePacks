"""
L9.589 Wave 1: Image IO & Transform Pack (C2C/Image).

Nodes:
- LoadImageC2C          ("Load Image (C2C)")
- SaveImageC2C          ("Save Image (C2C)")
- ImageCropRotatePadC2C ("Image Crop + Rotate + Pad (C2C)")
- ImageResizeC2C        ("Image Resize (C2C)")

# PORTED FROM / inspired by ComfyUI-AusBoss (MIT) — upgraded for HDR float32,
# straight alpha, video batches [B,H,W,C], and ComfyUI STITCHER interop.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from ._common import (
    DIVISIBLE_OPTIONS,
    FILL_MODES,
    INTERP_MODES,
    RESIZE_MODES,
    apply_crop_rotate_pad,
    check_interrupt,
    get_output_dir,
    list_input_images,
    load_image_float32,
    resize_image_batch,
    resolve_image_path,
    save_image_float32,
)
from ._routes import register_routes as _register_image_suite_routes, save_temp_preview

try:
    _register_image_suite_routes()
except Exception:
    pass

SAVE_FORMATS = [
    "PNG (8-bit)",
    "PNG (16-bit)",
    "WebP (lossless)",
    "WebP (lossy)",
    "JPEG",
    "JPEG XL (.jxl)",
    "EXR (16-bit half)",
    "EXR (32-bit float)",
    "TIFF (16-bit)",
]

_FORMAT_EXT = {
    "PNG (8-bit)": ".png",
    "PNG (16-bit)": ".png",
    "WebP (lossless)": ".webp",
    "WebP (lossy)": ".webp",
    "JPEG": ".jpg",
    "JPEG XL (.jxl)": ".jxl",
    "EXR (16-bit half)": ".exr",
    "EXR (32-bit float)": ".exr",
    "TIFF (16-bit)": ".tiff",
}


def _load_mask_file(name: str, w: int, h: int) -> torch.Tensor:
    """Separate mask picture -> MASK [1, H, W] float32 in 0..1, white = selected (L9.653)."""
    try:
        path = resolve_image_path(name)
    except FileNotFoundError:
        raise FileNotFoundError(f"Load Image (C2C): mask_file not found: {name!r}. Put it in ComfyUI's input folder, "
                                "give the full path, or empty the field to use the image's own alpha.") from None
    rgb, _alpha, _meta = load_image_float32(path, keep_hdr_float=True, invert_alpha=False)
    m = torch.nan_to_num(rgb[..., 0], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    mh, mw = int(m.shape[1]), int(m.shape[2])
    if (mh, mw) == (h, w):
        return m
    if abs(mw * h - mh * w) > max(mw, w, mh, h):  # more than about one pixel off the same shape
        raise ValueError(f"Load Image (C2C): mask_file is {mw}x{mh}, the image is {w}x{h}. The mask must have the same "
                         "shape (width : height) as the image, or it would sit in the wrong place.")
    return torch.nn.functional.interpolate(m[:, None], size=(h, w), mode="bilinear", align_corners=False,
                                           antialias=True)[:, 0].clamp(0.0, 1.0)


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from .._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

class LoadImageC2C:
    """Single image + straight-alpha loader (PNG 8/16, WebP, JPG, JXL, TIFF, EXR 16f/32f)
    with optional integrated Crop / Rotate / Pad and reversible STITCHER output.
    """

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Loads a picture (PNG, WebP, JPEG, JPEG XL, TIFF, EXR) with its full bit depth and its alpha "
        "as a mask. It can crop, rotate and pad on load, and the stitcher output undoes that later."
    )
    FUNCTION = "load"
    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT", "STRING", "INT", "INT", "STITCHER")
    RETURN_NAMES = ("image", "mask", "width", "height", "filename", "original_width", "original_height", "stitcher")

    @classmethod
    def INPUT_TYPES(cls):
        files = list_input_images()
        return {
            "required": {
                # No core image_upload widget — UI uses our own upload bar + POST /c2c/media/upload
                "image": (files, {"default": files[0], "tooltip": "Image file from ComfyUI input/ (or upload via the C2C bar)."}),
                "transform_mode": (["none", "crop", "pad", "crop_rotate_pad"], {
                    "default": "none",
                    "tooltip": "Apply optional crop, pad, or full crop + rotate + pad directly on load.",
                }),
                "keep_hdr_float": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Preserve linear float32 values > 1.0 on EXR / 32-bit TIFF instead of clamping to [0, 1].",
                }),
            },
            "optional": {
                "custom_path": ("STRING", {
                    "default": "",
                    "tooltip": "Optional absolute file path (overrides the dropdown when non-empty).",
                    "c2c_section": "Advanced",
                }),
                "invert_alpha": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "ComfyUI LoadImage convention: mask = 1 - alpha (disable for raw alpha matte).",
                    "c2c_section": "Advanced",
                }),
                "crop_x": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1, "c2c_show_if": {"transform_mode": ["crop", "crop_rotate_pad"]},
                    "tooltip": "Left edge of the crop, in pixels from the left of the picture."}),
                "crop_y": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1, "c2c_show_if": {"transform_mode": ["crop", "crop_rotate_pad"]},
                    "tooltip": "Top edge of the crop, in pixels from the top of the picture."}),
                "crop_w": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1, "tooltip": "0 = full remaining width.", "c2c_show_if": {"transform_mode": ["crop", "crop_rotate_pad"]}}),
                "crop_h": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1, "tooltip": "0 = full remaining height.", "c2c_show_if": {"transform_mode": ["crop", "crop_rotate_pad"]}}),
                "rotate_deg": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 0.5, "c2c_show_if": {"transform_mode": ["crop_rotate_pad"]},
                    "tooltip": "Rotation in degrees, after the crop. Positive turns the picture clockwise. The "
                               "picture gets larger so no corner is cut."}),
                "pad_left": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1, "c2c_show_if": {"transform_mode": ["pad", "crop_rotate_pad"]},
                    "tooltip": "Pixels added on the left."}),
                "pad_right": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1, "c2c_show_if": {"transform_mode": ["pad", "crop_rotate_pad"]},
                    "tooltip": "Pixels added on the right."}),
                "pad_top": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1, "c2c_show_if": {"transform_mode": ["pad", "crop_rotate_pad"]},
                    "tooltip": "Pixels added at the top."}),
                "pad_bottom": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1, "c2c_show_if": {"transform_mode": ["pad", "crop_rotate_pad"]},
                    "tooltip": "Pixels added at the bottom."}),
                "fill_mode": (FILL_MODES, {"default": "edge_extend", "c2c_show_if": {"transform_mode": ["pad", "crop_rotate_pad"]},
                    "tooltip": "What fills the added border and the corners opened by a rotation: the stretched "
                               "edge, a mirrored picture, black, white, fill_color or noise."}),
                "fill_color": ("STRING", {"default": "#000000", "c2c_show_if": {"transform_mode": ["pad", "crop_rotate_pad"]},
                    "tooltip": "Hex colour such as #000000. Used when fill_mode is constant_color."}),
                "divisible_by": (DIVISIBLE_OPTIONS, {"default": 1, "c2c_show_if": {"transform_mode": ["crop", "pad", "crop_rotate_pad"]},
                    "tooltip": "Pads the right and bottom until width and height divide by this number. 1 = off."}),
                "mask_file": ("STRING", {
                    "default": "",
                    "tooltip": "Optional mask picture for this image: a file in input/ or a full path (16-bit PNG / TIFF or EXR "
                               "keep their fine steps). White = selected. It replaces the image's own alpha; invert_alpha "
                               "does not change it. Empty = use the alpha as before.",
                    "c2c_section": "Advanced",
                }),
            },
        }

    @classmethod
    def IS_CHANGED(cls, image="", custom_path="", mask_file="", **kwargs):
        try:
            p = resolve_image_path(custom_path.strip() or image)
            st = os.stat(p)
            key = f"{p}:{st.st_mtime_ns}:{st.st_size}"
            if (mask_file or "").strip():
                m = resolve_image_path(mask_file.strip())
                st = os.stat(m)
                key += f"|{m}:{st.st_mtime_ns}:{st.st_size}"
            return hashlib.sha256(key.encode()).hexdigest()
        except Exception:
            return float("nan")

    def load(
        self,
        image: str,
        transform_mode: str = "none",
        keep_hdr_float: bool = True,
        custom_path: str = "",
        invert_alpha: bool = True,
        crop_x: int = 0,
        crop_y: int = 0,
        crop_w: int = 0,
        crop_h: int = 0,
        rotate_deg: float = 0.0,
        pad_left: int = 0,
        pad_right: int = 0,
        pad_top: int = 0,
        pad_bottom: int = 0,
        fill_mode: str = "edge_extend",
        fill_color: str = "#000000",
        divisible_by: int = 1,
        mask_file: str = "",
    ):
        path = resolve_image_path(custom_path.strip() or image)
        img_t, mask_t, meta = load_image_float32(path, keep_hdr_float=keep_hdr_float, invert_alpha=invert_alpha)
        orig_w, orig_h = int(meta["width"]), int(meta["height"])
        if (mask_file or "").strip():
            mask_t = _load_mask_file(mask_file.strip(), orig_w, orig_h)

        if transform_mode == "none":
            out_img, out_mask = img_t, mask_t
            stitcher = {
                "c2c_transform": {
                    "version": 1,
                    "orig_w": orig_w, "orig_h": orig_h,
                    "crop_x": 0, "crop_y": 0, "crop_w": orig_w, "crop_h": orig_h,
                    "rotate_deg": 0.0, "rot_w": orig_w, "rot_h": orig_h,
                    "pad_left": 0, "pad_right": 0, "pad_top": 0, "pad_bottom": 0,
                    "out_w": orig_w, "out_h": orig_h,
                    "original": img_t.detach().cpu(),
                }
            }
        else:
            cx = crop_x if transform_mode in ("crop", "crop_rotate_pad") else 0
            cy = crop_y if transform_mode in ("crop", "crop_rotate_pad") else 0
            cw = crop_w if transform_mode in ("crop", "crop_rotate_pad") else 0
            ch = crop_h if transform_mode in ("crop", "crop_rotate_pad") else 0
            rot = rotate_deg if transform_mode == "crop_rotate_pad" else 0.0
            pl = pad_left if transform_mode in ("pad", "crop_rotate_pad") else 0
            pr = pad_right if transform_mode in ("pad", "crop_rotate_pad") else 0
            pt = pad_top if transform_mode in ("pad", "crop_rotate_pad") else 0
            pb = pad_bottom if transform_mode in ("pad", "crop_rotate_pad") else 0
            out_img, out_mask, stitcher = apply_crop_rotate_pad(
                img_t, mask_t,
                crop_x=cx, crop_y=cy, crop_w=cw, crop_h=ch,
                rotate_deg=rot,
                pad_left=pl, pad_right=pr, pad_top=pt, pad_bottom=pb,
                fill_mode=fill_mode, fill_color=fill_color,
                divisible_by=divisible_by,
                clamp=not keep_hdr_float,
            )

        out_h, out_w = int(out_img.shape[1]), int(out_img.shape[2])
        ui_info = {
            "filename": meta["filename"],
            "width": out_w,
            "height": out_h,
            "original_width": orig_w,
            "original_height": orig_h,
            "has_alpha": meta["has_alpha"],
            "bit_depth": meta["bit_depth"],
            "hdr_peak": meta["hdr_peak"],
        }
        return {
            "ui": {"c2c_load_image": [ui_info]},
            "result": (out_img, out_mask, out_w, out_h, meta["filename"], orig_w, orig_h, stitcher),
        }


#: L9.700: the first choice writes the file as before: colour not multiplied. OpenImageIO stores no mark in an
#: EXR that says so, and a compositing program then shows the edges too bright.
EXR_ALPHA_OUT = ("straight (as before)", "premultiplied")


class SaveImageC2C:
    """Production image saver: PNG 8/16-bit, WebP lossless/lossy, JPEG, JXL, TIFF 16-bit,
    and EXR 16-bit half / 32-bit float with HDR headroom preservation and metadata control.
    """

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Saves pictures as PNG, WebP, JPEG, JPEG XL, TIFF or EXR, up to 32-bit float, with optional "
        "alpha and workflow data."
    )
    FUNCTION = "save"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("file_path", "images")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "The pictures to save, one file each."}),
                "filename_prefix": ("STRING", {"default": "C2C_img", "tooltip": "Filename prefix (supports subfolder/prefix)."}),
                "format": (SAVE_FORMATS, {"default": "PNG (16-bit)",
                    "tooltip": "File type and bit depth. EXR keeps values above 1; the other formats do not."}),
                "quality": ("INT", {"default": 95, "min": 1, "max": 100, "step": 1, "tooltip": "Quality for JPEG, WebP (lossy), and JPEG XL."}),
            },
            "optional": {
                "subfolder": ("STRING", {"default": "", "c2c_section": "Advanced",
                    "tooltip": "Folder inside ComfyUI's output folder. Created when missing. Empty = the output "
                               "folder itself."}),
                "embed_metadata": ("BOOLEAN", {"default": True, "tooltip": "Embed ComfyUI workflow/prompt metadata in PNG.", "c2c_section": "Advanced"}),
                "save_alpha": ("BOOLEAN", {"default": True, "tooltip": "Write alpha channel when mask is wired or image has 4 channels.", "c2c_section": "Advanced"}),
                "mask": ("MASK", {"tooltip": "Optional mask written as straight alpha (white = opaque)."}),
                "clamp_sdr": ("BOOLEAN", {"default": False, "tooltip": "Clamp EXR output to [0, 1] (default False preserves HDR > 1.0).", "c2c_section": "Advanced"}),
                "overwrite": ("BOOLEAN", {"default": False, "tooltip": "Overwrite existing file instead of auto-incrementing counter.", "c2c_section": "Advanced"}),
                "exr_alpha_out": (list(EXR_ALPHA_OUT), {"default": EXR_ALPHA_OUT[0], "c2c_section": "Advanced",
                    "tooltip": "EXR with alpha only. straight: the colour is written as it is; the file cannot say so, so "
                               "Nuke shows edges too bright until a Premult is added. premultiplied: the colour is "
                               "multiplied by alpha, as Nuke and the EXR standard expect. Choose straight when the picture is multiplied already."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    def _next_path(self, out_dir: str, stem: str, ext: str, overwrite: bool, batch_idx: int, batch_len: int) -> str:
        os.makedirs(out_dir, exist_ok=True)
        if overwrite:
            suffix = f"_{batch_idx:05d}" if batch_len > 1 else ""
            return os.path.join(out_dir, f"{stem}{suffix}{ext}")
        pat = re.compile(rf"^{re.escape(stem)}_(\d+){re.escape(ext)}$")
        max_n = 0
        for name in os.listdir(out_dir):
            m = pat.match(name)
            if m:
                max_n = max(max_n, int(m.group(1)))
        return os.path.join(out_dir, f"{stem}_{max_n + 1:05d}{ext}")

    def save(
        self,
        images: torch.Tensor,
        filename_prefix: str = "C2C_img",
        format: str = "PNG (16-bit)",
        quality: int = 95,
        subfolder: str = "",
        embed_metadata: bool = True,
        save_alpha: bool = True,
        mask: Optional[torch.Tensor] = None,
        clamp_sdr: bool = False,
        overwrite: bool = False,
        exr_alpha_out: str = EXR_ALPHA_OUT[0],
        prompt: Any = None,
        extra_pnginfo: Any = None,
    ):
        ext = _FORMAT_EXT.get(format, ".png")
        base_out = get_output_dir()
        prefix_clean = filename_prefix.replace("\\", "/").strip("/") or "C2C_img"
        sub_parts = [p for p in [subfolder.replace("\\", "/").strip("/"), os.path.dirname(prefix_clean)] if p]
        rel_sub = "/".join(sub_parts)
        stem = os.path.basename(prefix_clean) or "C2C_img"
        out_dir = os.path.join(base_out, rel_sub) if rel_sub else base_out

        meta: Optional[Dict[str, Any]] = None
        if embed_metadata:
            meta = {}
            if prompt is not None:
                meta["prompt"] = prompt
            if isinstance(extra_pnginfo, dict):
                meta.update(extra_pnginfo)

        premultiply = exr_alpha_out == EXR_ALPHA_OUT[1]
        warnings = []
        if premultiply and ext != ".exr":
            warnings.append(f"exr_alpha_out does nothing here: {format} is not an EXR.")
        elif premultiply and images.shape[-1] != 4 and (mask is None or not save_alpha):
            warnings.append("exr_alpha_out: no alpha is written, so the colour was not multiplied.")
            premultiply = False

        b = images.shape[0]
        saved_paths = []
        ui_images = []
        hdr_peak = float(images.max().item()) if images.numel() else 0.0

        for i in range(b):
            check_interrupt()
            frame = images[i].detach().cpu().numpy()
            alpha_hw = None
            if save_alpha:
                if mask is not None:
                    mi = min(i, mask.shape[0] - 1)
                    alpha_hw = mask[mi].detach().cpu().numpy()
                elif frame.shape[-1] == 4:
                    alpha_hw = frame[:, :, 3]
            out_path = self._next_path(out_dir, stem, ext, overwrite, i, b)
            save_image_float32(frame, out_path, format, quality=quality, alpha_hw=alpha_hw, metadata=meta, clamp_sdr=clamp_sdr,
                               premultiply=premultiply)
            saved_paths.append(out_path)
            if ext in (".png", ".webp", ".jpg"):
                ui_images.append({
                    "filename": os.path.basename(out_path),
                    "subfolder": rel_sub,
                    "type": "output",
                })

        joined_paths = "\n".join(saved_paths)
        first_path = saved_paths[0] if saved_paths else ""
        size_kb = round(os.path.getsize(first_path) / 1024.0, 1) if first_path and os.path.isfile(first_path) else 0.0
        img_h, img_w = (int(images.shape[1]), int(images.shape[2])) if images.ndim >= 3 else (0, 0)
        return {
            "ui": {
                "images": ui_images,
                "c2c_save_image": [{
                    "file_path": first_path,
                    "filename": os.path.basename(first_path) if first_path else "",
                    "subfolder": rel_sub,
                    "count": len(saved_paths),
                    "format": format,
                    "width": img_w,
                    "height": img_h,
                    "size_kb": size_kb,
                    "hdr_peak": hdr_peak,
                    **({"alpha": EXR_ALPHA_OUT[1]} if premultiply and ext == ".exr" else {}),
                    **({"warnings": warnings} if warnings else {}),
                }],
            },
            "result": (joined_paths, images),
        }


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class ImageCropRotatePadC2C:
    """Float32 / HDR-safe Crop + Rotate + Pad on any [B, H, W, C] image batch,
    returning a reversible STITCHER compatible with InpaintStitchProMEC(undo_transform=True).
    """

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Crops, rotates and pads pictures or video in float precision. The stitcher output lets "
        "Inpaint Stitch Pro put the result back."
    )
    FUNCTION = "transform"
    RETURN_TYPES = ("IMAGE", "MASK", "STITCHER", "IMAGE", "INT", "INT")
    RETURN_NAMES = ("image", "mask", "stitcher", "original", "width", "height")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "crop_x": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1,
                    "tooltip": "Left edge of the crop, in pixels from the left of the picture."}),
                "crop_y": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1,
                    "tooltip": "Top edge of the crop, in pixels from the top of the picture."}),
                "crop_w": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1, "tooltip": "0 = full remaining width."}),
                "crop_h": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1, "tooltip": "0 = full remaining height."}),
                "rotate_deg": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 0.5,
                    "tooltip": "Rotation in degrees, after the crop. Positive turns the picture clockwise. The "
                               "picture gets larger so no corner is cut."}),
                "pad_left": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1,
                    "tooltip": "Pixels added on the left."}),
                "pad_right": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1,
                    "tooltip": "Pixels added on the right."}),
                "pad_top": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1,
                    "tooltip": "Pixels added at the top."}),
                "pad_bottom": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1,
                    "tooltip": "Pixels added at the bottom."}),
                "fill_mode": (FILL_MODES, {"default": "edge_extend",
                    "tooltip": "What fills the added border and the corners opened by a rotation: the stretched "
                               "edge, a mirrored picture, black, white, fill_color or noise."}),
                "fill_color": ("STRING", {"default": "#000000",
                    "tooltip": "Hex colour such as #000000. Used when fill_mode is constant_color."}),
                "divisible_by": (DIVISIBLE_OPTIONS, {"default": 16,
                    "tooltip": "Pads the right and bottom until width and height divide by this number. 1 = off."}),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves 32-bit float HDR > 1.0)."}),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional mask that gets the same crop, rotation and padding."}),
            },
        }

    def transform(
        self,
        images: torch.Tensor,
        crop_x: int = 0,
        crop_y: int = 0,
        crop_w: int = 0,
        crop_h: int = 0,
        rotate_deg: float = 0.0,
        pad_left: int = 0,
        pad_right: int = 0,
        pad_top: int = 0,
        pad_bottom: int = 0,
        fill_mode: str = "edge_extend",
        fill_color: str = "#000000",
        divisible_by: int = 16,
        clamp: bool = True,
        mask: Optional[torch.Tensor] = None,
    ):
        out_img, out_mask, stitcher = apply_crop_rotate_pad(
            images, mask,
            crop_x=crop_x, crop_y=crop_y, crop_w=crop_w, crop_h=crop_h,
            rotate_deg=rotate_deg,
            pad_left=pad_left, pad_right=pad_right, pad_top=pad_top, pad_bottom=pad_bottom,
            fill_mode=fill_mode, fill_color=fill_color,
            divisible_by=divisible_by, clamp=clamp,
        )
        h, w = int(out_img.shape[1]), int(out_img.shape[2])
        orig_h, orig_w = int(images.shape[1]), int(images.shape[2])
        prev = save_temp_preview(images[0], prefix="c2c_crp", max_edge=1024)
        hdr_peak = float(out_img.max().item()) if out_img.numel() else 0.0
        ui_info = {
            "preview": prev,
            "orig_w": orig_w,
            "orig_h": orig_h,
            "out_w": w,
            "out_h": h,
            "hdr_peak": hdr_peak,
        }
        return {"ui": {"c2c_crop_preview": [ui_info]}, "result": (out_img, out_mask, stitcher, images, w, h)}


class ImageResizeC2C:
    """Float32 / HDR-safe batch image + mask resize (fit / cover / exact / megapixels / scale_by)
    with divisible-by grid snapping and Lanczos/bicubic/bilinear/area/nearest interpolation.
    """

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Resizes pictures or video, and a mask with them, in float precision: to fit, cover, an "
        "exact size, a pixel count or a factor."
    )
    FUNCTION = "resize"
    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT")
    RETURN_NAMES = ("image", "mask", "width", "height")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "mode": (RESIZE_MODES, {"default": "fit",
                    "tooltip": "fit: inside width x height, shape kept. cover: fills width x height and crops "
                               "the rest. exact: stretches to width x height. megapixels: to a total size. "
                               "scale_by: by a factor."}),
                "width": ("INT", {"default": 1024, "min": 16, "max": 16384, "step": 1, "c2c_show_if": {"mode": ["fit", "cover", "exact"]},
                    "tooltip": "Target width in pixels."}),
                "height": ("INT", {"default": 1024, "min": 16, "max": 16384, "step": 1, "c2c_show_if": {"mode": ["fit", "cover", "exact"]},
                    "tooltip": "Target height in pixels."}),
                "megapixels": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 64.0, "step": 0.05, "c2c_show_if": {"mode": ["megapixels"]},
                    "tooltip": "Target size in millions of pixels. The shape is kept."}),
                "scale_by": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 16.0, "step": 0.05, "c2c_show_if": {"mode": ["scale_by"]},
                    "tooltip": "Size factor. 2 = twice as wide and high."}),
                "interpolation": (INTERP_MODES, {"default": "lanczos4", "tooltip": "Pure 32-bit float Nuke Reformat filter (lanczos4, lanczos6, keys, mitchell, cubic, simon, rifman, box, impulse)."}),
                "divisible_by": (DIVISIBLE_OPTIONS, {"default": 16,
                    "tooltip": "Rounds width and height to the nearest multiple of this number. 1 = off."}),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves 32-bit float HDR > 1.0)."}),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional mask that is resized the same way."}),
            },
        }

    def resize(
        self,
        images: torch.Tensor,
        mode: str = "fit",
        width: int = 1024,
        height: int = 1024,
        megapixels: float = 1.0,
        scale_by: float = 1.0,
        interpolation: str = "lanczos",
        divisible_by: int = 16,
        clamp: bool = True,
        mask: Optional[torch.Tensor] = None,
    ):
        out_img, out_mask, w, h = resize_image_batch(
            images,
            mode=mode, width=width, height=height,
            megapixels=megapixels, scale_by=scale_by,
            interpolation=interpolation, divisible_by=divisible_by,
            clamp=clamp, mask=mask,
        )
        in_h, in_w = int(images.shape[1]), int(images.shape[2])
        ui_info = {
            "in_w": in_w,
            "in_h": in_h,
            "out_w": int(w),
            "out_h": int(h),
            "mp": round((int(w) * int(h)) / 1_000_000.0, 2),
            "mode": mode,
        }
        return {"ui": {"c2c_resize_info": [ui_info]}, "result": (out_img, out_mask, w, h)}


NODE_CLASS_MAPPINGS = {
    "LoadImageC2C": LoadImageC2C,
    "SaveImageC2C": SaveImageC2C,
    "ImageCropRotatePadC2C": ImageCropRotatePadC2C,
    "ImageResizeC2C": ImageResizeC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageC2C": "Load Image (C2C)",
    "SaveImageC2C": "Save Image (C2C)",
    "ImageCropRotatePadC2C": "Image Crop + Rotate + Pad (C2C)",
    "ImageResizeC2C": "Image Resize (C2C)",
}
