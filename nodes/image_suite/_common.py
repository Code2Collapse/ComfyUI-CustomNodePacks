"""
Shared float32 / HDR-safe helpers for the C2C Image & Fast-Mask Suite (L9.589).

Design invariants:
- Preserve >1.0 linear HDR float32 values when clamp=False (zero silent 8-bit PIL clipping).
- Straight (unassociated) alpha on PNG/TIFF/WebP/EXR read — never silently premultiply RGBA.
- Exact deterministic crop -> rotate -> pad forward and inverse (undo_transform) on [B, H, W, C].
- Per-frame interrupt checks via ComfyUI model_management when available.
- MIT attribution: transform & IO concepts inspired by ComfyUI-AusBoss (MIT).
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from PIL import Image, ImageOps, PngImagePlugin
except Exception:  # pragma: no cover
    Image = None
    ImageOps = None
    PngImagePlugin = None

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

try:
    import OpenImageIO as oiio
except Exception:  # pragma: no cover
    oiio = None

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".exr", ".jxl")
FILL_MODES = ["edge_extend", "reflect", "mirror", "black", "white", "constant_color", "noise"]
RESIZE_MODES = ["fit", "cover", "exact", "megapixels", "scale_by"]
INTERP_MODES = [
    "lanczos4",
    "lanczos6",
    "keys",
    "mitchell",
    "cubic",
    "simon",
    "rifman",
    "box",
    "impulse",
    "lanczos",
    "bicubic",
    "bilinear",
    "area",
    "nearest",
]
DIVISIBLE_OPTIONS = [1, 8, 16, 32, 64]


def check_interrupt() -> None:
    """Cooperate with ComfyUI Cancel / Stop per frame."""
    try:
        import comfy.model_management as mm
        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def get_input_dir() -> str:
    try:
        import folder_paths
        return folder_paths.get_input_directory()
    except Exception:
        return os.getcwd()


def get_output_dir() -> str:
    try:
        import folder_paths
        return folder_paths.get_output_directory()
    except Exception:
        return os.getcwd()


def list_input_images() -> List[str]:
    in_dir = get_input_dir()
    if not os.path.isdir(in_dir):
        return [""]
    found: List[str] = []
    for entry in sorted(os.listdir(in_dir)):
        full = os.path.join(in_dir, entry)
        if os.path.isfile(full) and entry.lower().endswith(IMAGE_EXTENSIONS):
            found.append(entry)
    return found or [""]


def resolve_image_path(name_or_path: str) -> str:
    if not name_or_path:
        raise ValueError("LoadImageC2C: image path is empty.")
    if os.path.isfile(name_or_path):
        return name_or_path
    try:
        import folder_paths
        p = folder_paths.get_annotated_filepath(name_or_path)
        if os.path.isfile(p):
            return p
    except Exception:
        pass
    candidate = os.path.join(get_input_dir(), name_or_path)
    if os.path.isfile(candidate):
        return candidate
    raise FileNotFoundError(f"LoadImageC2C: image not found: {name_or_path!r}")


def parse_hex_color(hex_str: str) -> Tuple[float, float, float]:
    s = str(hex_str or "#000000").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return (0.0, 0.0, 0.0)
    try:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        return (r, g, b)
    except ValueError:
        return (0.0, 0.0, 0.0)


def _snap_divisible(v: int, div: int) -> int:
    div = max(1, int(div or 1))
    v = max(div, int(round(v / div)) * div)
    return v


def load_image_float32(
    path: str,
    keep_hdr_float: bool = True,
    invert_alpha: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Load an image into (rgb [1,H,W,3] float32, mask [1,H,W] float32, meta).

    - Straight alpha is preserved on PNG/TIFF/WebP/EXR (never silently premultiplied).
    - EXR and 32-bit TIFF preserve >1.0 linear HDR values when keep_hdr_float=True.
    - Mask follows ComfyUI convention (1 - alpha) when invert_alpha=True, else alpha.
    """
    ext = os.path.splitext(path)[1].lower()
    arr: Optional[np.ndarray] = None
    bit_depth = 8

    # 1. EXR / 16-bit / 32-bit TIFF: prefer OpenImageIO with unassociated (straight) alpha
    if oiio is not None and ext in (".exr", ".tif", ".tiff", ".png"):
        try:
            cfg = oiio.ImageSpec()
            cfg.attribute("oiio:UnassociatedAlpha", 1)
            inp = oiio.ImageInput.open(path, cfg)
            if inp is not None:
                try:
                    spec = inp.spec()
                    raw = inp.read_image(format="float")
                    if raw is not None:
                        arr = np.asarray(raw, dtype=np.float32)
                        if spec.format == oiio.FLOAT:
                            bit_depth = 32
                        elif spec.format in (oiio.HALF, oiio.UINT16, oiio.INT16):
                            bit_depth = 16
                        else:
                            bit_depth = 8
                finally:
                    inp.close()
        except Exception:
            arr = None

    # 2. Fallback for EXR / 16-bit PNG / TIFF via OpenCV (UNCHANGED keeps 16-bit / float32 & straight alpha)
    if arr is None and cv2 is not None and ext in (".exr", ".tif", ".tiff", ".png"):
        try:
            flags = cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR
            raw = cv2.imread(path, flags)
            if raw is not None:
                if raw.dtype == np.uint16:
                    bit_depth = 16
                    raw = raw.astype(np.float32) / 65535.0
                elif raw.dtype == np.float32 or raw.dtype == np.float16:
                    bit_depth = 32 if raw.dtype == np.float32 else 16
                    raw = raw.astype(np.float32)
                else:
                    bit_depth = 8
                    raw = raw.astype(np.float32) / 255.0
                if raw.ndim == 2:
                    raw = raw[:, :, None]
                elif raw.shape[2] == 3:
                    raw = raw[:, :, ::-1].copy()
                elif raw.shape[2] == 4:
                    raw = raw[:, :, [2, 1, 0, 3]].copy()
                arr = raw
        except Exception:
            arr = None

    # 3. PIL fallback (handles EXIF orientation, WebP, JPEG, JXL with pillow-jxl, PNG, BMP)
    if arr is None:
        if Image is None:
            raise RuntimeError("LoadImageC2C: neither OpenImageIO, OpenCV, nor Pillow could open the image.")
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("I;16", "I;16B", "I;16L"):
                bit_depth = 16
                raw = np.asarray(im, dtype=np.float32) / 65535.0
                arr = raw[:, :, None]
            elif im.mode == "F":
                bit_depth = 32
                arr = np.asarray(im, dtype=np.float32)[:, :, None]
            else:
                has_a = "A" in im.getbands() or ("transparency" in im.info)
                im = im.convert("RGBA" if has_a else "RGB")
                bit_depth = 8
                arr = np.asarray(im, dtype=np.float32) / 255.0

    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, c = arr.shape
    if c == 1:
        rgb = np.repeat(arr, 3, axis=2)
        alpha = None
    elif c == 2:
        rgb = np.repeat(arr[:, :, :1], 3, axis=2)
        alpha = arr[:, :, 1]
    elif c == 3:
        rgb = arr
        alpha = None
    else:
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]

    if not keep_hdr_float:
        rgb = np.clip(rgb, 0.0, 1.0)
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=65504.0, neginf=0.0).astype(np.float32, copy=False)

    has_alpha = alpha is not None
    if alpha is None:
        mask_np = np.zeros((h, w), dtype=np.float32) if invert_alpha else np.ones((h, w), dtype=np.float32)
    else:
        a_clamped = np.clip(np.nan_to_num(alpha, nan=1.0), 0.0, 1.0).astype(np.float32)
        mask_np = (1.0 - a_clamped) if invert_alpha else a_clamped

    hdr_peak = float(rgb.max()) if rgb.size else 0.0
    img_t = torch.from_numpy(np.ascontiguousarray(rgb)).unsqueeze(0)
    mask_t = torch.from_numpy(np.ascontiguousarray(mask_np)).unsqueeze(0)
    meta = {
        "filename": os.path.basename(path),
        "width": w,
        "height": h,
        "has_alpha": has_alpha,
        "bit_depth": bit_depth,
        "hdr_peak": hdr_peak,
    }
    return img_t, mask_t, meta


def _oiio_write(out: Any, out_path: str, spec: Any, pixels: np.ndarray) -> None:
    """Open, write and close ``out``; every step OpenImageIO refuses raises (L9.657: the results were ignored, so a
    failed EXR save looked like a success and a failed PNG open crashed the process in write_image)."""
    def fail(step: str, err: str = "") -> RuntimeError:
        return RuntimeError(f"SaveImageC2C: OpenImageIO could not {step} {out_path}: "
                            f"{err or out.geterror() or 'unknown error'}")

    if not out.open(out_path, spec):
        raise fail("open")
    if not out.write_image(pixels):
        err = out.geterror()
        out.close()
        raise fail("write", err)
    if not out.close():
        raise fail("finish")


def _png_add_text(path: str, metadata: Optional[Dict[str, Any]]) -> None:
    """Insert ``metadata`` as text chunks right after IHDR, encoded as the 8-bit PNG path does (Pillow's PngInfo).
    The pixel chunks are copied as they are."""
    if not metadata or PngImagePlugin is None:
        return
    info = PngImagePlugin.PngInfo()
    for k, v in metadata.items():
        info.add_text(str(k), v if isinstance(v, str) else json.dumps(v))
    with open(path, "rb") as fh:
        raw = fh.read()
    head = 8 + 4 + 4 + 13 + 4                                    # signature + the IHDR chunk (always first, 13 bytes)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(raw[:head])
            for chunk in info.chunks:
                PngImagePlugin.putchunk(fh, chunk[0], chunk[1])
            fh.write(memoryview(raw)[head:])
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def save_image_float32(
    img_hwc: np.ndarray,
    out_path: str,
    fmt: str,
    quality: int = 95,
    alpha_hw: Optional[np.ndarray] = None,
    metadata: Optional[Dict[str, Any]] = None,
    clamp_sdr: bool = False,
    premultiply: bool = False,
) -> str:
    """Save a single HWC float32 image in PNG 8/16, WebP, JPEG, JXL, TIFF 16, or EXR 16f/32f.

    premultiply (EXR with alpha only): multiply the colour by alpha, which is what Nuke and the OpenEXR standard
    expect of the file."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    rgb = np.asarray(img_hwc, dtype=np.float32)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[:, :, None], 3, axis=2)
    elif rgb.shape[2] > 3:
        if alpha_hw is None:
            alpha_hw = rgb[:, :, 3]
        rgb = rgb[:, :, :3]

    if clamp_sdr or not fmt.startswith("EXR"):
        rgb_out = np.clip(rgb, 0.0, 1.0)
    else:
        rgb_out = rgb

    if alpha_hw is not None:
        a = np.clip(np.asarray(alpha_hw, dtype=np.float32), 0.0, 1.0)
        if a.shape != rgb_out.shape[:2]:
            a_t = torch.from_numpy(a)[None, None]
            a = F.interpolate(a_t, size=rgb_out.shape[:2], mode="bilinear", align_corners=False)[0, 0].numpy()
        rgba = np.concatenate([rgb_out, a[:, :, None]], axis=2)
    else:
        rgba = None

    # EXR (16-bit half or 32-bit float)
    if fmt.startswith("EXR"):
        is_half = "16" in fmt
        data = rgba if rgba is not None else rgb_out
        premultiply = premultiply and rgba is not None
        if premultiply:
            data = np.concatenate([rgba[:, :, :3] * rgba[:, :, 3:], rgba[:, :, 3:]], axis=2)
        if oiio is not None:
            spec = oiio.ImageSpec(data.shape[1], data.shape[0], data.shape[2], oiio.HALF if is_half else oiio.FLOAT)
            spec.attribute("compression", "zips")
            if data.shape[2] == 4 and not premultiply:
                spec.attribute("oiio:UnassociatedAlpha", 1)
            out = oiio.ImageOutput.create(out_path)
            if out is None:
                raise RuntimeError(f"SaveImageC2C: OpenImageIO could not create {out_path}")
            _oiio_write(out, out_path, spec, np.ascontiguousarray(data, dtype=np.float32))
            return out_path
        if cv2 is not None:
            bgr = data[:, :, [2, 1, 0, 3]] if data.shape[2] == 4 else data[:, :, ::-1]
            flags = [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF if is_half else cv2.IMWRITE_EXR_TYPE_FLOAT]
            if not cv2.imwrite(out_path, np.ascontiguousarray(bgr, dtype=np.float32), flags):
                raise RuntimeError(f"SaveImageC2C: OpenCV failed writing EXR {out_path}")
            return out_path
        raise RuntimeError("SaveImageC2C: EXR export requires OpenImageIO or OpenCV with EXR support.")

    # PNG 16-bit / TIFF 16-bit
    if fmt in ("PNG (16-bit)", "TIFF (16-bit)"):
        data = rgba if rgba is not None else rgb_out
        u16 = np.round(np.clip(data, 0.0, 1.0) * 65535.0).astype(np.uint16)
        if oiio is not None:
            spec = oiio.ImageSpec(u16.shape[1], u16.shape[0], u16.shape[2], oiio.UINT16)
            if u16.shape[2] == 4:
                spec.attribute("oiio:UnassociatedAlpha", 1)
            out = oiio.ImageOutput.create(out_path)
            if out is not None:
                _oiio_write(out, out_path, spec, np.ascontiguousarray(u16))
                if fmt == "PNG (16-bit)":
                    _png_add_text(out_path, metadata)            # L9.657: the workflow, as the 8-bit PNG carries it
                return out_path
        if cv2 is not None:
            bgr = u16[:, :, [2, 1, 0, 3]] if u16.shape[2] == 4 else u16[:, :, ::-1]
            if not cv2.imwrite(out_path, np.ascontiguousarray(bgr)):
                raise RuntimeError(f"SaveImageC2C: OpenCV failed writing 16-bit {out_path}")
            if fmt == "PNG (16-bit)":
                _png_add_text(out_path, metadata)
            return out_path
        raise RuntimeError(f"SaveImageC2C: {fmt} requires OpenImageIO or OpenCV.")

    # 8-bit formats via Pillow (PNG 8-bit, WebP lossless/lossy, JPEG, JPEG XL)
    if Image is None:
        raise RuntimeError("SaveImageC2C: Pillow is required for 8-bit image export.")
    data = rgba if (rgba is not None and fmt != "JPEG") else rgb_out
    u8 = np.round(np.clip(data, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil_im = Image.fromarray(u8, mode="RGBA" if u8.shape[2] == 4 else "RGB")

    if fmt == "PNG (8-bit)":
        pnginfo = None
        if metadata and PngImagePlugin is not None:
            pnginfo = PngImagePlugin.PngInfo()
            for k, v in metadata.items():
                pnginfo.add_text(str(k), v if isinstance(v, str) else json.dumps(v))
        pil_im.save(out_path, format="PNG", pnginfo=pnginfo, compress_level=4)
    elif fmt == "WebP (lossless)":
        pil_im.save(out_path, format="WEBP", lossless=True, quality=100, exact=True)   # exact: keep the colour under transparent pixels
    elif fmt == "WebP (lossy)":
        pil_im.save(out_path, format="WEBP", lossless=False, quality=int(quality), exact=True)
    elif fmt == "JPEG":
        pil_im.convert("RGB").save(out_path, format="JPEG", quality=int(quality), subsampling=0)
    elif fmt == "JPEG XL (.jxl)":
        try:
            import pillow_jxl  # noqa: F401
        except Exception:
            pass
        try:
            pil_im.save(out_path, format="JXL", quality=int(quality))
        except Exception as exc:
            raise RuntimeError(
                f"SaveImageC2C: JPEG XL export failed ({exc}). Install pillow-jxl-plugin to write .jxl files."
            ) from exc
    else:
        raise ValueError(f"SaveImageC2C: unsupported format {fmt!r}")
    return out_path


def _pad_tensor_bchw(
    x: torch.Tensor,
    pad_l: int,
    pad_r: int,
    pad_t: int,
    pad_b: int,
    fill_mode: str,
    fill_color: Tuple[float, float, float],
    is_mask: bool = False,
) -> torch.Tensor:
    if pad_l == 0 and pad_r == 0 and pad_t == 0 and pad_b == 0:
        return x
    if is_mask:
        return F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="constant", value=1.0)

    b, c, h, w = x.shape
    if fill_mode == "edge_extend":
        return F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="replicate")
    if fill_mode in ("reflect", "mirror"):
        # F.pad reflect requires pad < dim; fall back to replicate safely when pad >= dim
        if pad_l < w and pad_r < w and pad_t < h and pad_b < h:
            return F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="reflect")
        return F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="replicate")
    if fill_mode == "black":
        return F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="constant", value=0.0)
    if fill_mode == "white":
        return F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="constant", value=1.0)
    if fill_mode == "constant_color":
        out = torch.empty((b, c, h + pad_t + pad_b, w + pad_l + pad_r), dtype=x.dtype, device=x.device)
        for ci in range(min(c, 3)):
            out[:, ci] = fill_color[ci]
        if c > 3:
            out[:, 3:] = 1.0
        out[:, :, pad_t:pad_t + h, pad_l:pad_l + w] = x
        return out
    if fill_mode == "noise":
        gen = torch.Generator(device=x.device)
        gen.manual_seed(42)
        out = torch.rand((b, c, h + pad_t + pad_b, w + pad_l + pad_r), dtype=x.dtype, device=x.device, generator=gen)
        out[:, :, pad_t:pad_t + h, pad_l:pad_l + w] = x
        return out
    return F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="replicate")


def _rotate_bchw_exact(
    x: torch.Tensor,
    angle_deg: float,
    fill_mode: str,
    fill_color: Tuple[float, float, float],
    is_mask: bool = False,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Deterministic float32 rotation with exact expanded bounds (no Pillow off-by-1)."""
    if abs(angle_deg) < 1e-6:
        return x, (x.shape[3], x.shape[2])
    b, c, h, w = x.shape
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    new_w = max(1, int(math.ceil(abs(w * cos_a) + abs(h * sin_a))))
    new_h = max(1, int(math.ceil(abs(w * sin_a) + abs(h * cos_a))))

    # Build normalized affine grid mapping output (new_w, new_h) -> input (w, h)
    # Using exact pixel-center coordinate mapping (align_corners=False)
    theta = torch.zeros((b, 2, 3), dtype=torch.float32, device=x.device)
    # Output pixel offset -> input pixel offset:
    # x_in = cos * x_out + sin * y_out; y_in = -sin * x_out + cos * y_out (CCW positive)
    theta[:, 0, 0] = cos_a * (new_w / float(w))
    theta[:, 0, 1] = sin_a * (new_h / float(w))
    theta[:, 1, 0] = -sin_a * (new_w / float(h))
    theta[:, 1, 1] = cos_a * (new_h / float(h))

    grid = F.affine_grid(theta, size=(b, c, new_h, new_w), align_corners=False)
    pad_mode = "border" if (not is_mask and fill_mode == "edge_extend") else ("reflection" if (not is_mask and fill_mode in ("reflect", "mirror")) else "zeros")
    interp = "bilinear" if is_mask else "bicubic"
    out = F.grid_sample(x, grid, mode=interp, padding_mode=pad_mode, align_corners=False)

    if is_mask or fill_mode in ("white", "constant_color"):
        ones = torch.ones((b, 1, h, w), dtype=torch.float32, device=x.device)
        valid = F.grid_sample(ones, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        outside = (valid < 0.999)
        if is_mask:
            out = torch.where(outside, torch.ones_like(out), out)
        elif fill_mode == "white":
            out = torch.where(outside, torch.ones_like(out), out)
        elif fill_mode == "constant_color":
            col = torch.tensor(fill_color[:c], dtype=out.dtype, device=out.device).view(1, min(c, 3), 1, 1)
            out[:, :min(c, 3)] = torch.where(outside, col.expand_as(out[:, :min(c, 3)]), out[:, :min(c, 3)])
    return out, (new_w, new_h)


def apply_crop_rotate_pad(
    images: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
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
    clamp: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Apply exact float32 crop -> rotate -> pad -> divisible snap on [B, H, W, C]."""
    b, orig_h, orig_w, c = images.shape
    cx = max(0, min(int(crop_x), orig_w - 1))
    cy = max(0, min(int(crop_y), orig_h - 1))
    cw = orig_w - cx if int(crop_w) <= 0 else max(1, min(int(crop_w), orig_w - cx))
    ch = orig_h - cy if int(crop_h) <= 0 else max(1, min(int(crop_h), orig_h - cy))

    pl = max(0, int(pad_left))
    pr = max(0, int(pad_right))
    pt = max(0, int(pad_top))
    pb = max(0, int(pad_bottom))
    col = parse_hex_color(fill_color)

    x_bchw = images[:, cy:cy + ch, cx:cx + cw, :].permute(0, 3, 1, 2).contiguous().float()
    if mask is not None:
        m = mask.float()
        if m.ndim == 2:
            m = m.unsqueeze(0)
        if m.shape[0] == 1 and b > 1:
            m = m.expand(b, -1, -1)
        if m.shape[1:] != (orig_h, orig_w):
            m = F.interpolate(m.unsqueeze(1), size=(orig_h, orig_w), mode="bilinear", align_corners=False).squeeze(1)
        m_bchw = m[:, cy:cy + ch, cx:cx + cw].unsqueeze(1).contiguous()
    else:
        m_bchw = torch.zeros((b, 1, ch, cw), dtype=torch.float32, device=images.device)

    # Rotate
    x_rot, (rot_w, rot_h) = _rotate_bchw_exact(x_bchw, float(rotate_deg), fill_mode, col, is_mask=False)
    m_rot, _ = _rotate_bchw_exact(m_bchw, float(rotate_deg), fill_mode, col, is_mask=True)

    # Pad
    x_pad = _pad_tensor_bchw(x_rot, pl, pr, pt, pb, fill_mode, col, is_mask=False)
    m_pad = _pad_tensor_bchw(m_rot, pl, pr, pt, pb, fill_mode, col, is_mask=True)

    # Divisible-by extra bottom/right pad (non-destructive, exact undo)
    cur_h, cur_w = x_pad.shape[2], x_pad.shape[3]
    div = max(1, int(divisible_by or 1))
    extra_r = (div - (cur_w % div)) % div
    extra_b = (div - (cur_h % div)) % div
    if extra_r or extra_b:
        x_pad = _pad_tensor_bchw(x_pad, 0, extra_r, 0, extra_b, fill_mode, col, is_mask=False)
        m_pad = _pad_tensor_bchw(m_pad, 0, extra_r, 0, extra_b, fill_mode, col, is_mask=True)

    out_img = x_pad.permute(0, 2, 3, 1).contiguous()
    if clamp:
        out_img = out_img.clamp(0.0, 1.0)
    out_mask = m_pad.squeeze(1).clamp(0.0, 1.0).contiguous()

    stitcher = {
        "c2c_transform": {
            "version": 1,
            "orig_w": orig_w,
            "orig_h": orig_h,
            "crop_x": cx,
            "crop_y": cy,
            "crop_w": cw,
            "crop_h": ch,
            "rotate_deg": float(rotate_deg),
            "rot_w": rot_w,
            "rot_h": rot_h,
            "pad_left": pl,
            "pad_right": pr + extra_r,
            "pad_top": pt,
            "pad_bottom": pb + extra_b,
            "out_w": int(out_img.shape[2]),
            "out_h": int(out_img.shape[1]),
            "original": images.detach().cpu(),
        }
    }
    return out_img, out_mask, stitcher


def undo_crop_rotate_pad(
    edited: torch.Tensor,
    stitcher: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """Exact inverse of apply_crop_rotate_pad for InpaintStitchProMEC(undo_transform=True)."""
    tr = stitcher.get("c2c_transform") if isinstance(stitcher, dict) else None
    if not isinstance(tr, dict):
        raise ValueError("undo_crop_rotate_pad: stitcher has no 'c2c_transform' metadata.")

    orig: torch.Tensor = tr["original"].to(device=edited.device, dtype=edited.dtype)
    b = edited.shape[0]
    if orig.shape[0] == 1 and b > 1:
        orig = orig.expand(b, -1, -1, -1).clone()
    else:
        orig = orig[:b].clone()

    out_w, out_h = int(tr["out_w"]), int(tr["out_h"])
    x = edited.permute(0, 3, 1, 2).contiguous().float()
    if x.shape[2:] != (out_h, out_w):
        x = F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False)

    pl, pr, pt, pb = int(tr["pad_left"]), int(tr["pad_right"]), int(tr["pad_top"]), int(tr["pad_bottom"])
    rot_h = out_h - pt - pb
    rot_w = out_w - pl - pr
    x_unpad = x[:, :, pt:pt + rot_h, pl:pl + rot_w]

    cw, ch = int(tr["crop_w"]), int(tr["crop_h"])
    angle_deg = float(tr["rotate_deg"])
    if abs(angle_deg) >= 1e-6:
        rad = math.radians(-angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        theta = torch.zeros((b, 2, 3), dtype=torch.float32, device=x.device)
        theta[:, 0, 0] = cos_a * (cw / float(rot_w))
        theta[:, 0, 1] = sin_a * (ch / float(rot_w))
        theta[:, 1, 0] = -sin_a * (cw / float(rot_h))
        theta[:, 1, 1] = cos_a * (ch / float(rot_h))
        grid = F.affine_grid(theta, size=(b, x_unpad.shape[1], ch, cw), align_corners=False)
        x_crop = F.grid_sample(x_unpad, grid, mode="bicubic", padding_mode="border", align_corners=False)
    else:
        x_crop = x_unpad

    cx, cy = int(tr["crop_x"]), int(tr["crop_y"])
    orig_h, orig_w = int(tr["orig_h"]), int(tr["orig_w"])
    orig[:, cy:cy + ch, cx:cx + cw, :] = x_crop.permute(0, 2, 3, 1).to(dtype=orig.dtype)

    blend_mask = torch.zeros((b, orig_h, orig_w), dtype=torch.float32, device=edited.device)
    blend_mask[:, cy:cy + ch, cx:cx + cw] = 1.0
    info = f"undo_transform: restored {cw}x{ch} at ({cx},{cy}) onto {orig_w}x{orig_h} (rot={angle_deg:+.2f} deg)"
    return orig, blend_mask, info


def _nuke_kernel_weights(x: torch.Tensor, filt: str) -> torch.Tensor:
    """Exact Nuke Reformat 1D filter kernels evaluated in pure 32-bit float (preserves HDR > 1.0)."""
    ax = x.abs()
    if filt in ("lanczos4", "lanczos"):
        a = 4.0
        pi_x = ax * math.pi
        sinc = torch.where(ax < 1e-6, torch.ones_like(ax), torch.sin(pi_x) / pi_x.clamp_min(1e-6))
        win = torch.where(ax < 1e-6, torch.ones_like(ax), torch.sin(pi_x / a) / (pi_x / a).clamp_min(1e-6))
        return torch.where(ax < a, sinc * win, torch.zeros_like(ax))
    if filt == "lanczos6":
        a = 6.0
        pi_x = ax * math.pi
        sinc = torch.where(ax < 1e-6, torch.ones_like(ax), torch.sin(pi_x) / pi_x.clamp_min(1e-6))
        win = torch.where(ax < 1e-6, torch.ones_like(ax), torch.sin(pi_x / a) / (pi_x / a).clamp_min(1e-6))
        return torch.where(ax < a, sinc * win, torch.zeros_like(ax))
    if filt in ("keys", "bicubic"):
        # Nuke Keys cubic (Catmull-Rom, a = -0.5)
        w1 = (1.5 * ax - 2.5) * ax * ax + 1.0
        w2 = ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
        return torch.where(ax < 1.0, w1, torch.where(ax < 2.0, w2, torch.zeros_like(ax)))
    if filt == "mitchell":
        # Mitchell-Netravali (B=1/3, C=1/3)
        B, C = 1.0 / 3.0, 1.0 / 3.0
        w1 = ((12.0 - 9.0 * B - 6.0 * C) * ax ** 3 + (-18.0 + 12.0 * B + 6.0 * C) * ax ** 2 + (6.0 - 2.0 * B)) / 6.0
        w2 = ((-B - 6.0 * C) * ax ** 3 + (6.0 * B + 30.0 * C) * ax ** 2 + (-12.0 * B - 48.0 * C) * ax + (8.0 * B + 24.0 * C)) / 6.0
        return torch.where(ax < 1.0, w1, torch.where(ax < 2.0, w2, torch.zeros_like(ax)))
    if filt == "cubic":
        # Nuke Cubic B-spline (B=1, C=0) — zero ringing
        w1 = (3.0 * ax ** 3 - 6.0 * ax ** 2 + 4.0) / 6.0
        w2 = ((2.0 - ax).clamp_min(0.0) ** 3) / 6.0
        return torch.where(ax < 1.0, w1, torch.where(ax < 2.0, w2, torch.zeros_like(ax)))
    if filt == "simon":
        # Nuke Simon (crisp cubic, a = -0.75)
        w1 = (1.25 * ax - 2.25) * ax * ax + 1.0
        w2 = ((-0.75 * ax + 3.75) * ax - 6.0) * ax + 3.0
        return torch.where(ax < 1.0, w1, torch.where(ax < 2.0, w2, torch.zeros_like(ax)))
    if filt == "rifman":
        # Nuke Rifman (a = -1.0)
        w1 = (ax - 2.0) * ax * ax + 1.0
        w2 = ((-ax + 5.0) * ax - 8.0) * ax + 4.0
        return torch.where(ax < 1.0, w1, torch.where(ax < 2.0, w2, torch.zeros_like(ax)))
    if filt in ("box", "area"):
        return (ax <= 0.5).to(ax.dtype)
    if filt in ("triangle", "bilinear"):
        return (1.0 - ax).clamp_min(0.0)
    # impulse / nearest
    return (ax < 0.5).to(ax.dtype)


def _nuke_filter_radius(filt: str) -> float:
    if filt == "lanczos6":
        return 6.0
    if filt in ("lanczos4", "lanczos"):
        return 4.0
    if filt in ("keys", "bicubic", "mitchell", "cubic", "simon", "rifman"):
        return 2.0
    if filt in ("triangle", "bilinear"):
        return 1.0
    return 0.5


def _resample_1d_f32(x: torch.Tensor, dst_len: int, dim: int, filt: str) -> torch.Tensor:
    """Separable 1D Nuke-methodology resampling in pure 32-bit float with exact antialiasing on downscale."""
    src_len = x.shape[dim]
    if src_len == dst_len:
        return x
    device = x.device
    scale = float(dst_len) / float(src_len)
    if filt in ("impulse", "nearest"):
        coords = ((torch.arange(dst_len, device=device, dtype=torch.float32) + 0.5) / scale - 0.5).round().long().clamp(0, src_len - 1)
        return x.index_select(dim, coords)

    inv_scale = max(1.0, 1.0 / scale)  # Nuke antialiasing: widen filter support proportionally on downscale
    base_r = _nuke_filter_radius(filt)
    support = base_r * inv_scale
    k_rad = int(math.ceil(support))

    centers = (torch.arange(dst_len, device=device, dtype=torch.float32) + 0.5) / scale - 0.5  # [dst_len]
    left = torch.floor(centers).long() - k_rad  # [dst_len]
    taps = 2 * k_rad + 2
    offsets = torch.arange(taps, device=device, dtype=torch.long)  # [taps]
    pos = left.unsqueeze(1) + offsets.unsqueeze(0)  # [dst_len, taps]
    # L9.657: weight each tap by its own distance and read the edge pixel for taps outside (edge extension). Clamping
    # before the distance gave every outside tap the edge pixel's weight, smearing the last 4-6 px.
    dist = (pos.float() - centers.unsqueeze(1)) / inv_scale  # [dst_len, taps]
    idx = pos.clamp(0, src_len - 1)
    w = _nuke_kernel_weights(dist, filt)
    w_sum = w.sum(dim=1, keepdim=True)
    w = torch.where(w_sum.abs() > 1e-8, w / w_sum.clamp_min(1e-8), torch.zeros_like(w))  # [dst_len, taps]

    # Build sparse-friendly gather + weighted sum along dim (pure float32, works on GPU & CPU)
    # Move target dim to last, gather [..., dst_len, taps], contract with w
    perm = list(range(x.ndim))
    perm[dim], perm[-1] = perm[-1], perm[dim]
    xt = x.permute(*perm).contiguous()  # [..., src_len]
    orig_prefix = xt.shape[:-1]
    flat = xt.reshape(-1, src_len)  # [N, src_len]
    # Process in chunks to keep peak memory tiny even on 4K video batches
    out_chunks = []
    chunk_n = max(1, min(flat.shape[0], 2048))
    for i0 in range(0, flat.shape[0], chunk_n):
        c_slice = flat[i0:i0 + chunk_n]  # [nc, src_len]
        gathered = c_slice[:, idx]       # [nc, dst_len, taps]
        out_chunks.append((gathered * w.unsqueeze(0)).sum(dim=-1))
    out_flat = torch.cat(out_chunks, dim=0).reshape(*orig_prefix, dst_len)
    return out_flat.permute(*perm).contiguous()


def nuke_resize_bchw(x_bchw: torch.Tensor, target_h: int, target_w: int, filt: str = "lanczos4") -> torch.Tensor:
    """Pure 32-bit float Nuke Reformat 2D separable resampling (zero 8-bit quantization, HDR >1.0 safe)."""
    out = x_bchw.float()
    if out.shape[3] != target_w:
        out = _resample_1d_f32(out, target_w, dim=3, filt=filt)
    if out.shape[2] != target_h:
        out = _resample_1d_f32(out, target_h, dim=2, filt=filt)
    return out


def resize_image_batch(
    images: torch.Tensor,
    mode: str = "fit",
    width: int = 1024,
    height: int = 1024,
    megapixels: float = 1.0,
    scale_by: float = 1.0,
    interpolation: str = "lanczos4",
    divisible_by: int = 16,
    clamp: bool = False,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Pure 32-bit float Nuke-methodology batch resize with fit/cover/exact/megapixels/scale_by & divisible grid."""
    b, src_h, src_w, c = images.shape
    div = max(1, int(divisible_by or 1))
    tw, th = max(1, int(width)), max(1, int(height))

    if mode == "exact":
        out_w, out_h = _snap_divisible(tw, div), _snap_divisible(th, div)
    elif mode == "fit":
        s = min(tw / float(src_w), th / float(src_h))
        out_w, out_h = _snap_divisible(src_w * s, div), _snap_divisible(src_h * s, div)
    elif mode == "cover":
        out_w, out_h = _snap_divisible(tw, div), _snap_divisible(th, div)
    elif mode == "megapixels":
        target_px = max(64.0, float(megapixels) * 1_000_000.0)
        s = math.sqrt(target_px / float(src_w * src_h))
        out_w, out_h = _snap_divisible(src_w * s, div), _snap_divisible(src_h * s, div)
    elif mode == "scale_by":
        s = max(0.01, float(scale_by))
        out_w, out_h = _snap_divisible(src_w * s, div), _snap_divisible(src_h * s, div)
    else:
        raise ValueError(f"ImageResizeC2C: unknown mode {mode!r}")

    work_img = images.float()
    work_mask = mask
    m_filt = "impulse" if interpolation in ("impulse", "nearest") else "keys"
    if work_mask is not None and work_mask.ndim == 2:
        work_mask = work_mask.unsqueeze(0)
    if mode == "cover":
        if work_mask is not None and tuple(work_mask.shape[-2:]) != (src_h, src_w):
            # L9.657: the crop box is in image pixels, so a mask of another size goes to the image's size first
            work_mask = nuke_resize_bchw(work_mask.float().unsqueeze(1), src_h, src_w, filt=m_filt).squeeze(1)
        target_ar = out_w / float(out_h)
        src_ar = src_w / float(src_h)
        if abs(src_ar - target_ar) > 1e-4:
            if src_ar > target_ar:
                new_w = max(1, int(round(src_h * target_ar)))
                x0 = (src_w - new_w) // 2
                work_img = work_img[:, :, x0:x0 + new_w, :]
                if work_mask is not None:
                    work_mask = work_mask[:, :, x0:x0 + new_w]
            else:
                new_h = max(1, int(round(src_w / target_ar)))
                y0 = (src_h - new_h) // 2
                work_img = work_img[:, y0:y0 + new_h, :, :]
                if work_mask is not None:
                    work_mask = work_mask[:, y0:y0 + new_h, :]

    frames_out = []
    for i in range(b):
        check_interrupt()
        x1 = work_img[i:i + 1].permute(0, 3, 1, 2).contiguous()
        frames_out.append(nuke_resize_bchw(x1, out_h, out_w, filt=interpolation).permute(0, 2, 3, 1))
    out_img = torch.cat(frames_out, dim=0).contiguous()

    if clamp:
        out_img = out_img.clamp(0.0, 1.0)

    if work_mask is not None:
        m = work_mask.float()
        if m.shape[0] == 1 and b > 1:
            m = m.expand(b, -1, -1)
        out_mask = nuke_resize_bchw(m.unsqueeze(1), out_h, out_w, filt=m_filt).squeeze(1).clamp(0.0, 1.0).contiguous()
    else:
        out_mask = torch.zeros((b, out_h, out_w), dtype=torch.float32, device=images.device)

    return out_img, out_mask, out_w, out_h
