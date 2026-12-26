"""
MEC Paint Suite
===============

Two nodes that form an interactive paint → fix pipeline inspired by Forbidden
Vision but rebuilt around MEC's mask math:

  1. ``MECAdvancedPaintCanvas``  – interactive canvas + Nuke-style mask math
  2. ``MECContextInpainter``    – crop / inpaint / blend with smart logic

The JS canvas (``js/mec_advanced_paint.js``) writes its drawing into a hidden
``canvas_data`` STRING widget as a base64 PNG.  The Python node decodes that
string into RGBA, optionally composites it on top of ``reference_image``, and
then runs the full Nuke-style mask pipeline (hardness → expansion → blur).
"""
from __future__ import annotations

import base64
import binascii
import io
import logging
import re
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ._is_changed_util import hash_args_and_kwargs
try:                                                   # L9.111: Stop reaches the per-frame loops
    from ._interrupt_check import check as _ic_check
except ImportError:  # loaded by file path (tests / tools)
    try:
        from _interrupt_check import check as _ic_check
    except ImportError:
        def _ic_check() -> None:
            return None

try:                                                   # L9.658: an HDR plate keeps its own value range
    from ._value_range import SDR_RANGE, clamp_rgb, union_range, value_range
except ImportError:  # loaded by file path (tests / tools)
    from _value_range import SDR_RANGE, clamp_rgb, union_range, value_range

logger = logging.getLogger("MEC.Paint")

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore
    _HAS_CV2 = False

try:
    from scipy import ndimage as _ndi  # type: ignore
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _ndi = None  # type: ignore
    _HAS_SCIPY = False

try:  # PIL is part of ComfyUI's runtime — used to decode the JS PNG payload.
    from PIL import Image
    _HAS_PIL = True
except Exception:  # pragma: no cover
    Image = None  # type: ignore
    _HAS_PIL = False

# Comfy core (only imported lazily inside methods that need it so this module
# can still be imported in test contexts).


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  small numeric helpers                                                ║
# ╚══════════════════════════════════════════════════════════════════════╝
def _to_bhwc(img: torch.Tensor, value_bounds=SDR_RANGE) -> torch.Tensor:
    """Accept (H,W,C), (B,H,W,C) or (B,C,H,W) and return (B,H,W,C) float, clamped to ``value_bounds`` (0..1; None = not
    clamped)."""
    if img.dim() == 3:
        img = img.unsqueeze(0)
    if img.dim() != 4:
        raise ValueError(f"image tensor must be 3-D or 4-D, got {tuple(img.shape)}")
    if img.shape[1] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
        img = img.permute(0, 2, 3, 1).contiguous()
    img = img.float()
    return img if value_bounds is None else clamp_rgb(img, value_bounds)


def _to_mask(mask: torch.Tensor) -> torch.Tensor:
    """Coerce any mask-shaped input to (B,H,W) float in [0,1]."""
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    elif mask.dim() == 4:
        if mask.shape[-1] == 1:
            mask = mask[..., 0]
        elif mask.shape[1] == 1:
            mask = mask[:, 0]
        else:
            mask = mask.mean(dim=-1)
    return mask.float().clamp(0.0, 1.0)


def _gaussian_blur_2d(t: torch.Tensor, radius: float) -> torch.Tensor:
    """Separable Gaussian blur on a (B,1,H,W) tensor with float radius (px)."""
    if radius <= 0.0:
        return t
    sigma = max(radius / 2.0, 1e-3)
    ksize = max(3, int(2 * round(3 * sigma) + 1))
    half = ksize // 2
    x = torch.arange(-half, half + 1, dtype=t.dtype, device=t.device)
    g = torch.exp(-(x ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    g_x = g.view(1, 1, 1, ksize)
    g_y = g.view(1, 1, ksize, 1)
    out = F.conv2d(t, g_x, padding=(0, half))
    out = F.conv2d(out, g_y, padding=(half, 0))
    return out


def _morph_2d(mask_2d: np.ndarray, pixels: int) -> np.ndarray:
    """Morphological dilate (>0) / erode (<0) by ``pixels`` pixels.

    Falls back to scipy or a torch maxpool implementation if cv2 is missing.
    Input/output is a float32 ``(H,W)`` array in [0,1].
    """
    if pixels == 0:
        return mask_2d
    radius = abs(int(pixels))
    if _HAS_CV2:
        ksize = 2 * radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        binary = (mask_2d > 0.5).astype(np.uint8) * 255
        if pixels > 0:
            out = cv2.dilate(binary, kernel, iterations=1)
        else:
            out = cv2.erode(binary, kernel, iterations=1)
        return (out.astype(np.float32) / 255.0)
    if _HAS_SCIPY:
        binary = mask_2d > 0.5
        if pixels > 0:
            out = _ndi.binary_dilation(binary, iterations=radius)
        else:
            out = _ndi.binary_erosion(binary, iterations=radius)
        return out.astype(np.float32)
    # last-resort torch maxpool dilation (erosion = invert/dilate/invert)
    t = torch.from_numpy(mask_2d).unsqueeze(0).unsqueeze(0).float()
    if pixels > 0:
        out = F.max_pool2d(t, 2 * radius + 1, stride=1, padding=radius)
    else:
        out = 1.0 - F.max_pool2d(1.0 - t, 2 * radius + 1, stride=1, padding=radius)
    return out.squeeze().numpy()


def _np_to_bhwc(arr: np.ndarray, value_bounds=SDR_RANGE) -> torch.Tensor:
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim == 3:
        arr = arr[None, ...]
    return clamp_rgb(torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32))), value_bounds)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Node 1 — Advanced Paint Canvas                                       ║
# ╚══════════════════════════════════════════════════════════════════════╝
class MECAdvancedPaintCanvas:
    """Interactive paint canvas with Nuke-style procedural mask math.

    The JS widget posts a base64 PNG (RGBA) into the hidden ``canvas_data``
    string widget on every serialise.  Python decodes it, optionally composites
    over ``reference_image``, then derives ``processed_mask`` from the alpha
    channel of the painted strokes through four ordered stages:

      1. **Raw mask**:        ``alpha`` of painted pixels, normalised to [0,1].
      2. **mask_hardness**:   anything brighter than ``(1 - hardness)`` is
         clamped to 1.0 — produces a solid inner core whose width is exactly
         the user-selected hardness fraction of the brush profile.
      3. **mask_expansion**:  morphological dilate / erode in pixels.  Negative
         shrinks, positive grows.  Uses cv2 ellipse kernel when available.
      4. **mask_blur**:       Gaussian blur of ``radius`` px, then linearly
         interpolated against the hard mask by ``mask_blur_strength``
         (0 = hard, 1 = full blur).
    """

    CATEGORY = "C2C/Paint"
    DESCRIPTION = (
        "Interactive paint canvas with procedural mask math: hardness, expansion, and blur stages "
        "are applied in order to the alpha channel of painted strokes."
    )
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("painted_image", "processed_mask")
    OUTPUT_TOOLTIPS = (
        "Painted RGB image (composited over reference_image when supplied).",
        "Processed mask after hardness, expansion, and blur stages.",
    )
    FUNCTION = "execute"

    @classmethod
    def IS_CHANGED(cls, canvas_width, canvas_height, brush_type, brush_color,
                   brush_opacity, brush_hardness, brush_size, mask_hardness,
                   mask_expansion, mask_blur_radius, mask_blur_strength,
                   canvas_data, reference_image=None, **kwargs):
        return hash_args_and_kwargs(
            canvas_width, canvas_height, brush_type, brush_color,
            brush_opacity, brush_hardness, brush_size, mask_hardness,
            mask_expansion, mask_blur_radius, mask_blur_strength,
            canvas_data, reference_image, **kwargs,
        )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "canvas_width":  ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8, "tooltip": "Canvas width in pixels."}),
                "canvas_height": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8, "tooltip": "Canvas height in pixels."}),
                "brush_type":     (["paint", "mask_only"], {"default": "paint", "tooltip": "paint: composite color strokes onto the image. mask_only: build the mask without coloring."}),
                "brush_color":    ("STRING", {"default": "#000000", "tooltip": "Hex color used by the paint brush (ignored in mask_only mode)."}),
                "brush_opacity":  ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Brush stroke opacity (0 = invisible, 1 = fully opaque)."}),
                "brush_hardness": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Brush profile hardness (0 = soft, 1 = hard edge)."}),
                "brush_size":     ("INT",   {"default": 20,  "min": 1,   "max": 500, "step": 1, "tooltip": "Brush diameter in pixels."}),
                "mask_hardness":     ("FLOAT", {"default": 0.5, "min": 0.0,    "max": 1.0,   "step": 0.01, "tooltip": "Threshold for the solid inner core: pixels brighter than (1 - hardness) clamp to 1.0."}),
                "mask_expansion":    ("INT",   {"default": 0,   "min": -100,   "max": 100,   "step": 1, "tooltip": "Morphological dilate (positive) / erode (negative) in pixels."}),
                "mask_blur_radius":  ("FLOAT", {"default": 0.0, "min": 0.0,    "max": 100.0, "step": 0.1, "tooltip": "Gaussian blur radius applied to the mask edge in pixels."}),
                "mask_blur_strength":("FLOAT", {"default": 1.0, "min": 0.0,    "max": 1.0,   "step": 0.01, "tooltip": "Blend factor between the hard mask (0) and the fully-blurred mask (1)."}),
                "canvas_data":    ("STRING", {"multiline": False, "default": "", "tooltip": "Internal base64 PNG payload from the JS canvas widget. Do not edit manually."}),
            },
            "optional": {
                "reference_image": ("IMAGE", {"tooltip": "Optional background image; painted strokes are composited over it when supplied."}),
            },
        }

    # ----- decode the JS payload -------------------------------------
    @staticmethod
    def _decode_canvas(data: str, w: int, h: int) -> np.ndarray:
        """Decode the hidden ``canvas_data`` STRING into an HxWx4 float array.

        Empty / invalid payloads gracefully fall back to a fully-transparent
        canvas so the node never errors during the very first execution before
        the user has painted anything.
        """
        empty = np.zeros((h, w, 4), dtype=np.float32)
        if not data:
            return empty
        # MANUAL bug-fix (Apr 2026): PIL is required for this node. Silently
        # returning an empty canvas hid setup errors. Fail loudly with an
        # actionable message so the user knows to install Pillow.
        if not _HAS_PIL:
            raise RuntimeError(
                "MECAdvancedPaintCanvas requires Pillow (PIL) to decode the "
                "painted canvas. Install it with `pip install Pillow` in your "
                "ComfyUI environment, then restart ComfyUI."
            )
        try:
            payload = data.split(",", 1)[1] if data.startswith("data:") else data
            raw = base64.b64decode(payload)
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert("RGBA")
                if im.size != (w, h):
                    im = im.resize((w, h), Image.BILINEAR)
                arr = np.asarray(im, dtype=np.float32) / 255.0
            return arr
        except (binascii.Error, ValueError, OSError) as exc:
            # MANUAL bug-fix (Apr 2026): narrowed from broad Exception.
            # Covers base64 decode errors, PIL UnidentifiedImageError
            # (subclass of OSError), and corrupt-PNG IO errors.
            logger.warning("[MECAdvancedPaintCanvas] canvas decode failed: %s", exc)
            return empty

    # ----- mask pipeline (Nuke-style) --------------------------------
    @staticmethod
    def _process_mask(alpha: np.ndarray,
                      hardness: float,
                      expansion: int,
                      blur_radius: float,
                      blur_strength: float) -> np.ndarray:
        m = np.clip(alpha.astype(np.float32), 0.0, 1.0)

        # 2 — hardness: any pixel above (1 - hardness) becomes a solid 1.0
        if hardness > 0.0:
            thresh = 1.0 - float(hardness)
            core = (m >= thresh).astype(np.float32)
            m = np.maximum(m, core)

        # 3 — expansion (morph)
        if expansion != 0:
            m = _morph_2d(m, int(expansion))

        # 4 — blur + lerp
        if blur_radius > 0.0 and blur_strength > 0.0:
            t = torch.from_numpy(m)[None, None, ...].float()
            blurred = _gaussian_blur_2d(t, float(blur_radius)).squeeze().numpy()
            m = (1.0 - float(blur_strength)) * m + float(blur_strength) * blurred
        return np.clip(m, 0.0, 1.0)

    # ----- main --------------------------------------------------------
    def execute(self, canvas_width, canvas_height, brush_type, brush_color,
                brush_opacity, brush_hardness, brush_size,
                mask_hardness, mask_expansion, mask_blur_radius,
                mask_blur_strength, canvas_data, reference_image=None):

        if reference_image is not None and (
            not isinstance(reference_image, torch.Tensor)
            or reference_image.ndim != 4
            or reference_image.shape[-1] not in (3, 4)
        ):
            raise ValueError(
                f"MECAdvancedPaintCanvas: reference_image must be IMAGE [B,H,W,C], "
                f"got {tuple(getattr(reference_image, 'shape', ()))}"
            )

        with torch.no_grad():
            return self._execute_impl(
                canvas_width, canvas_height, brush_type, brush_color,
                brush_opacity, brush_hardness, brush_size,
                mask_hardness, mask_expansion, mask_blur_radius,
                mask_blur_strength, canvas_data, reference_image,
            )

    def _execute_impl(self, canvas_width, canvas_height, brush_type, brush_color,
                      brush_opacity, brush_hardness, brush_size,
                      mask_hardness, mask_expansion, mask_blur_radius,
                      mask_blur_strength, canvas_data, reference_image=None):

        w = int(canvas_width)
        h = int(canvas_height)

        rgba = self._decode_canvas(canvas_data, w, h)            # (H,W,4) [0..1]
        rgb = rgba[..., :3]
        alpha = rgba[..., 3]

        # background (reference image or white)
        if reference_image is not None:
            ref = _to_bhwc(reference_image)[0].cpu().numpy()
            if ref.shape[:2] != (h, w):
                ref_t = torch.from_numpy(ref).permute(2, 0, 1).unsqueeze(0)
                ref_t = F.interpolate(ref_t, size=(h, w), mode="bilinear", align_corners=False)
                ref = ref_t.squeeze(0).permute(1, 2, 0).numpy()
            ref = ref[..., :3]
        else:
            ref = np.ones((h, w, 3), dtype=np.float32)

        # painted image: alpha-composite the strokes over the background.  In
        # ``mask_only`` mode the user only wants the mask, so ``painted_image``
        # is identical to the reference (or blank white) image.
        if brush_type == "mask_only":
            painted = ref
        else:
            a = alpha[..., None]
            painted = rgb * a + ref * (1.0 - a)

        proc = self._process_mask(
            alpha,
            float(mask_hardness),
            int(mask_expansion),
            float(mask_blur_radius),
            float(mask_blur_strength),
        )

        painted_t = _np_to_bhwc(painted)
        mask_t = torch.from_numpy(proc.astype(np.float32))[None, ...]
        return (painted_t, mask_t)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Node 2 — Context Inpainter (Fixer)                                  ║
# ╚══════════════════════════════════════════════════════════════════════╝
def _parse_wildcard_prompt(
    prompt: str,
    n_regions: int,
    region_sizes: Optional[List[int]] = None,
    *,
    skip: str = "",
) -> List[str]:
    """Parse Impact-Pack-style per-face wildcard markers.

    Supported markers (Forbidden-Vision compatible):
      * ``[SEP]``                -- segment separator
      * ``[ASC]`` / ``[DSC]``    -- ascending / descending region-index order
      * ``[ASC-SIZE]`` / ``[DSC-SIZE]`` -- order regions by area (small→large
        or large→small). Requires ``region_sizes`` to be supplied.
      * ``[SKIP]``               -- emit ``skip`` for that region (an empty prompt by default; Face Fixer passes
        "[SKIP]" so it can leave that face untouched)

    Missing segments are padded with the last available segment (or the
    entire prompt if no ``[SEP]`` was used).
    """
    if not prompt:
        return [""] * n_regions
    order = "ASC"
    p = prompt
    # Order markers (size-based variants take priority over the plain ones).
    for tok, val in (("[DSC-SIZE]", "DSC-SIZE"),
                     ("[ASC-SIZE]", "ASC-SIZE"),
                     ("[DSC]", "DSC"),
                     ("[ASC]", "ASC")):
        if tok in p:
            order = val
            p = p.replace(tok, "")
    parts = [s.strip() for s in re.split(r"\[SEP\]", p)]
    parts = [s for s in parts if s != ""]
    if not parts:
        return [""] * n_regions

    # Build region-index permutation according to the chosen order.
    if order == "DSC":
        idx_order = list(range(n_regions))[::-1]
    elif order == "ASC-SIZE" and region_sizes is not None and len(region_sizes) >= n_regions:
        idx_order = sorted(range(n_regions), key=lambda i: region_sizes[i])
    elif order == "DSC-SIZE" and region_sizes is not None and len(region_sizes) >= n_regions:
        idx_order = sorted(range(n_regions), key=lambda i: -region_sizes[i])
    else:  # ASC default
        idx_order = list(range(n_regions))

    out: List[str] = [""] * n_regions
    for j, region_idx in enumerate(idx_order):
        seg = parts[j] if j < len(parts) else parts[-1]
        if "[SKIP]" in seg:
            out[region_idx] = skip
        else:
            out[region_idx] = seg
    return out


def _label_regions(mask_2d: np.ndarray) -> Tuple[np.ndarray, int]:
    """Connected-component labelling with cv2 / scipy / pure-python fallback."""
    binary = (mask_2d > 0.5).astype(np.uint8)
    if _HAS_CV2:
        n, labels = cv2.connectedComponents(binary, connectivity=8)
        return labels.astype(np.int32), max(int(n) - 1, 0)
    if _HAS_SCIPY:
        labels, n = _ndi.label(binary)  # type: ignore
        return labels.astype(np.int32), int(n)
    # last-resort: treat the entire mask as one region
    return binary.astype(np.int32), 1 if binary.any() else 0


_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                     [0.2126729, 0.7151522, 0.0721750],
                     [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
_XYZ2RGB = np.linalg.inv(_RGB2XYZ)


def _srgb_to_lab_np(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0..1 [...,3] -> CIE Lab (D65), exact float math (L 0..100)."""
    c = np.clip(rgb[..., :3].astype(np.float64), 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    t = (lin @ _RGB2XYZ.T) / _D65
    d = 6.0 / 29.0
    f = np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4.0 / 29.0)
    return np.stack((116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])), -1)


def _lab_to_srgb_np(lab: np.ndarray) -> np.ndarray:
    """Inverse of _srgb_to_lab_np (unclipped)."""
    fy = (lab[..., 0] + 16.0) / 116.0
    fx, fz = fy + lab[..., 1] / 500.0, fy - lab[..., 2] / 200.0
    f = np.stack((fx, fy, fz), -1)
    d = 6.0 / 29.0
    t = np.where(f > d, f ** 3, 3 * d * d * (f - 4.0 / 29.0)) * _D65
    lin = t @ _XYZ2RGB.T
    lin = np.clip(lin, 0.0, None)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1.0 / 2.4) - 0.055)


class MECContextInpainter:
    """Smart-blend inpainted output back over the original image.

    The math is laid out in the order it runs:

      * **crop_padding** – extends the masked bbox by a multiplier so the
        inpaint sees context.
      * **mask_expansion_blend** – per-blend dilate/erode on the *blend* mask
        only (not the inpaint mask).
      * **blend_softness** – Gaussian feather on that expanded mask.
      * **enable_color_correction** – matches the inpainted region's
        per-channel mean / std to the original region's mean / std (Reinhard).
      * **enable_lightness_rescue** -- CIE LAB L-channel comparison.  If the
        inpainted region is >5 % darker, lerp L upwards by the deficit.
      * **enable_differential_diffusion** – ``|orig − inpaint|`` per pixel is
        used as a soft preservation weight, so unchanged pixels are kept.
      * **sampling_mask_blur*** – additional blur applied to the *output*
        ``debug_mask`` (used when feeding back into another sampler).
    """

    CATEGORY = "C2C/Paint"
    DESCRIPTION = (
        "Blend an inpainted image back over the original (it does not sample): feathered blend mask, colour "
        "match and lightness rescue against the subject inside the mask or the surroundings within crop_padding, "
        "and differential blending. Works on every frame of a batch."
    )
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("blended_image", "debug_mask")
    OUTPUT_TOOLTIPS = (
        "Final composited image with the inpainted region blended back into the original.",
        "Debug mask used for the blend (after expansion and blur).",
    )
    FUNCTION = "execute"

    @classmethod
    def IS_CHANGED(cls, original_image, mask, inpainted_image, crop_padding,
                   blend_softness, mask_expansion_blend, enable_color_correction,
                   enable_lightness_rescue, enable_differential_diffusion,
                   sampling_mask_blur_size, sampling_mask_blur_strength,
                   face_positive_prompt="", face_negative_prompt="", **kwargs):
        return hash_args_and_kwargs(
            original_image, mask, inpainted_image, crop_padding,
            blend_softness, mask_expansion_blend, enable_color_correction,
            enable_lightness_rescue, enable_differential_diffusion,
            sampling_mask_blur_size, sampling_mask_blur_strength,
            face_positive_prompt, face_negative_prompt, **kwargs,
        )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_image":   ("IMAGE", {"tooltip": "Original (un-inpainted) image used as the blend base."}),
                "mask":             ("MASK", {"tooltip": "Mask defining the inpainted region."}),
                "inpainted_image":  ("IMAGE", {"tooltip": "Inpainted image to blend back over the original."}),
                "crop_padding":     ("FLOAT",  {"default": 1.2, "min": 1.0, "max": 2.0, "step": 0.01, "tooltip": "How far around the mask's box (x its size) colour match and lightness rescue look for reference colours when color_reference = around mask."}),
                "blend_softness":   ("FLOAT",  {"default": 8.0, "min": 0.0, "max": 200.0, "step": 0.5, "tooltip": "Gaussian feather radius applied to the blend mask in pixels."}),
                "mask_expansion_blend": ("INT",  {"default": 0, "min": -100, "max": 100, "step": 1, "tooltip": "Per-blend dilate (positive) / erode (negative) of the blend mask in pixels."}),
                "enable_color_correction":     ("BOOLEAN", {"default": True, "tooltip": "Reinhard mean/std color match between original and inpainted regions."}),
                "enable_lightness_rescue":     ("BOOLEAN", {"default": True, "tooltip": "Lift CIE LAB L-channel of the inpaint when it is more than ~5% darker."}),
                "enable_differential_diffusion":("BOOLEAN", {"default": False, "tooltip": "Use |orig - inpaint| as a soft preservation weight to keep unchanged pixels."}),
                "sampling_mask_blur_size":     ("INT",   {"default": 21, "min": 0, "max": 201, "step": 1, "tooltip": "Kernel size (odd) for the additional blur on the output debug mask."}),
                "sampling_mask_blur_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Blend factor for the sampling mask blur applied to debug_mask."}),
            },
            # face_positive_prompt / face_negative_prompt are
            # *informational only* in this node -- they are parsed for
            # wildcards and logged so downstream FaceInpaint nodes can
            # consume them, but this node never samples. Demoted from
            # required to optional + tooltipped so users aren't
            # surprised they have no visible effect here.
            "optional": {
                "face_positive_prompt": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": (
                        "Optional region-attached positive prompt; parsed for "
                        "`{a|b|c}` wildcards per detected mask region and "
                        "logged. Does NOT sample here -- pair with a "
                        "FaceInpaint/KSampler downstream."
                    ),
                }),
                "face_negative_prompt": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "Same as face_positive_prompt but for negatives.",
                }),
                # L9.39: appended (saved workflows keep their widget order). "inside mask" is what the node always
                # did; for object removal the pixels inside the mask are the REMOVED object, so the reference must
                # be the surroundings.
                "color_reference": (["inside mask (same subject)", "around mask (object removal)"], {
                    "default": "inside mask (same subject)",
                    "tooltip": "Where colour match / lightness rescue take their target colours. inside mask = the "
                               "original pixels under the mask (re-rendering the same face or subject). around "
                               "mask = the ring between the mask and its box grown by crop_padding (removing an "
                               "object: match the background, not the thing removed)."}),
            },
        }

    # ---- core math ------------------------------------------------
    @staticmethod
    def _color_match(orig: np.ndarray, fake: np.ndarray, m: np.ndarray, ref: Optional[np.ndarray] = None,
                     value_bounds=SDR_RANGE) -> np.ndarray:
        """Per-channel mean/std match (Reinhard): the inpaint's stats inside the mask moved to the original's stats
        in `ref` (default: the mask itself)."""
        out = fake.copy()
        sel = m > 0.05
        rsel = sel if ref is None else ref > 0.05
        if not sel.any() or not rsel.any():
            return out
        for c in range(3):
            o = orig[..., c][rsel]
            f = fake[..., c][sel]
            mo, so = float(o.mean()), float(o.std() + 1e-6)
            mf, sf = float(f.mean()), float(f.std() + 1e-6)
            out[..., c] = ((fake[..., c] - mf) * (so / sf) + mo).clip(*value_bounds)
        return out

    @staticmethod
    def _lightness_rescue(orig: np.ndarray, fake: np.ndarray, m: np.ndarray, ref: Optional[np.ndarray] = None,
                          value_bounds=SDR_RANGE) -> np.ndarray:
        """Lift L channel of ``fake`` toward ``orig`` (measured in `ref`, default the mask) when it is darker: no lift up to
        5 %, the full difference from 10 %, a linear ramp between (continuous, so video does not pop).
        ``value_bounds`` past 0..1 (an HDR plate, L9.658): Lab is measured and lifted on the 0..1 part, and what lies
        outside it is added back, so highlights and negatives survive."""
        hdr = tuple(value_bounds) != SDR_RANGE
        rsel = (m > 0.05) if ref is None else ref > 0.05
        if not _HAS_CV2:
            # luminance-only fallback (BT.709)
            lo = (orig * np.array([0.2126, 0.7152, 0.0722])).sum(-1)
            lf = (fake * np.array([0.2126, 0.7152, 0.0722])).sum(-1)
            sel = m > 0.05
            if not sel.any() or not rsel.any():
                return fake
            d = float(lo[rsel].mean() - lf[sel].mean())
            knee = min(1.0, max(0.0, (d - 0.05) / 0.05))
            if knee <= 0.0:
                return fake
            return np.clip(fake + d * knee * m[..., None], *value_bounds)
        # audit 2026-11-27: exact float CIE Lab (L 0..100; cv2's float Lab path is itself table-quantised to ~155
        # levels on a 0.2-0.5 ramp, measured) instead of an 8-bit round trip that quantised the WHOLE frame to
        # 256 levels, and a soft knee instead of a hard 5 % switch (darker by 4.9 % = nothing, 5.1 % = the full lift:
        # a frame hovering at the threshold popped on video). Lift = d x ramp from 0 at 5 % to 1 at 10 %.
        lab_o = _srgb_to_lab_np(orig)
        lab_f = _srgb_to_lab_np(fake)
        sel = m > 0.05
        if not sel.any() or not rsel.any():
            return fake
        lo, lf = lab_o[..., 0], lab_f[..., 0]
        d = float(lo[rsel].mean() - lf[sel].mean())
        knee = min(1.0, max(0.0, (d - 5.0) / 5.0))
        if knee <= 0.0:
            return fake
        lab_f[..., 0] = np.clip(lab_f[..., 0] + d * knee * m, 0.0, None if hdr else 100.0)
        out = _lab_to_srgb_np(lab_f)
        if hdr:
            rgb = fake[..., :3]
            out = out + (rgb - np.clip(rgb, 0.0, 1.0))
        return np.clip(out, *value_bounds).astype(np.float32)

    @staticmethod
    def _differential_weight(orig: np.ndarray, fake: np.ndarray) -> np.ndarray:
        """High weight where pixels actually changed, low where they didn't."""
        d = np.abs(fake - orig).max(axis=-1)
        # rescale per-image so the brightest delta is 1
        m = d.max()
        if m > 1e-6:
            d = d / m
        return d.astype(np.float32)

    # ---- main ------------------------------------------------------
    def execute(self, original_image, mask, inpainted_image,
                crop_padding, blend_softness, mask_expansion_blend,
                enable_color_correction, enable_lightness_rescue,
                enable_differential_diffusion,
                sampling_mask_blur_size, sampling_mask_blur_strength,
                face_positive_prompt="", face_negative_prompt="", color_reference="inside mask (same subject)"):
        for name, t, kind in (
            ("original_image", original_image, "IMAGE"),
            ("inpainted_image", inpainted_image, "IMAGE"),
            ("mask", mask, "MASK"),
        ):
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"MECContextInpainter: {name} must be a {kind} tensor")
            if kind == "IMAGE" and (t.ndim != 4 or t.shape[-1] not in (3, 4)):
                raise ValueError(
                    f"MECContextInpainter: {name} must be [B,H,W,C], got {tuple(t.shape)}"
                )
            if kind == "MASK" and t.ndim not in (3, 4):
                raise ValueError(
                    f"MECContextInpainter: {name} must be [B,H,W], got {tuple(t.shape)}"
                )
        with torch.no_grad():
            return self._execute_impl(
                original_image, mask, inpainted_image,
                crop_padding, blend_softness, mask_expansion_blend,
                enable_color_correction, enable_lightness_rescue,
                enable_differential_diffusion,
                sampling_mask_blur_size, sampling_mask_blur_strength,
                face_positive_prompt, face_negative_prompt, color_reference,
            )

    def _execute_impl(self, original_image, mask, inpainted_image,
                      crop_padding, blend_softness, mask_expansion_blend,
                      enable_color_correction, enable_lightness_rescue,
                      enable_differential_diffusion,
                      sampling_mask_blur_size, sampling_mask_blur_strength,
                      face_positive_prompt="", face_negative_prompt="",
                      color_reference="inside mask (same subject)"):
        """Every frame of the batch (L9.39: it blended frame 0 only and dropped the rest); a single image / mask
        is used for every frame."""
        # L9.658: an HDR plate keeps its own range (the whole frame was cut to 0..1); an SDR one is clamped to exactly 0..1
        oi, ii, mm = _to_bhwc(original_image, None), _to_bhwc(inpainted_image, None), _to_mask(mask)
        bounds = union_range(value_range(oi), ii)
        oi, ii = clamp_rgb(oi, bounds), clamp_rgb(ii, bounds)
        B = max(oi.shape[0], ii.shape[0], mm.shape[0])
        pick = lambda t, i: t[i % t.shape[0]:i % t.shape[0] + 1]  # noqa: E731
        outs, dbgs = [], []
        for i in range(B):
            _ic_check()
            o, d = self._blend_frame(pick(oi, i), pick(mm, i), pick(ii, i), crop_padding, blend_softness,
                                     mask_expansion_blend, enable_color_correction, enable_lightness_rescue,
                                     enable_differential_diffusion, sampling_mask_blur_size,
                                     sampling_mask_blur_strength, face_positive_prompt, face_negative_prompt,
                                     color_reference, log_regions=(i == 0), value_bounds=bounds)
            outs.append(o)
            dbgs.append(d)
        return (torch.cat(outs, 0), torch.cat(dbgs, 0))

    def _blend_frame(self, original_image, mask, inpainted_image,
                     crop_padding, blend_softness, mask_expansion_blend,
                     enable_color_correction, enable_lightness_rescue,
                     enable_differential_diffusion,
                     sampling_mask_blur_size, sampling_mask_blur_strength,
                     face_positive_prompt="", face_negative_prompt="",
                     color_reference="inside mask (same subject)", log_regions=True, value_bounds=SDR_RANGE):
        # MANUAL bug-fix (Apr 2026): hard-clamp crop_padding into the
        # documented [1.0, 2.0] range so a stray IPU/widget can't blow
        # up the bbox math. min/max widget bounds are advisory; a JSON
        # import or wildcard could deliver any float.
        try:
            crop_padding = float(crop_padding)
        except (TypeError, ValueError):
            crop_padding = 1.2
        crop_padding = max(1.0, min(2.0, crop_padding))
        orig = _to_bhwc(original_image, value_bounds)[0].cpu().numpy()
        fake = _to_bhwc(inpainted_image, value_bounds)[0].cpu().numpy()
        H, W = orig.shape[:2]
        m = _to_mask(mask)[0].cpu().numpy()
        if m.shape != (H, W):
            m_t = torch.from_numpy(m)[None, None].float()
            m_t = F.interpolate(m_t, size=(H, W), mode="bilinear", align_corners=False)
            m = m_t.squeeze().numpy()

        if fake.shape[:2] != (H, W):
            f_t = torch.from_numpy(fake).permute(2, 0, 1).unsqueeze(0)
            f_t = F.interpolate(f_t, size=(H, W), mode="bilinear", align_corners=False)
            fake = f_t.squeeze(0).permute(1, 2, 0).numpy()

        # ---- crop window with padding: the "around mask" colour reference is the ring between the mask
        # and this window (L9.39 - it was computed and never used) -----------------------------
        ys, xs = np.where(m > 0.05)
        if ys.size > 0 and xs.size > 0:
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            cy = (y0 + y1) * 0.5
            cx = (x0 + x1) * 0.5
            hh = (y1 - y0) * float(crop_padding) * 0.5
            ww = (x1 - x0) * float(crop_padding) * 0.5
            y0 = max(0, int(cy - hh))
            y1 = min(H - 1, int(cy + hh))
            x0 = max(0, int(cx - ww))
            x1 = min(W - 1, int(cx + ww))
        else:
            y0 = 0
            x0 = 0
            y1 = H - 1
            x1 = W - 1

        # ---- region split for wildcard prompts ---------------------------
        labels, n_reg = _label_regions(m)
        # Compute per-region pixel counts so [ASC-SIZE] / [DSC-SIZE] work.
        region_sizes: List[int] = []
        for i in range(1, n_reg + 1):
            region_sizes.append(int((labels == i).sum()))
        pos_prompts = _parse_wildcard_prompt(face_positive_prompt, max(n_reg, 1), region_sizes or None)
        neg_prompts = _parse_wildcard_prompt(face_negative_prompt, max(n_reg, 1), region_sizes or None)
        # We don't actually run a sampler here; we expose the parsed prompts
        # via the node's print output (deterministic, observable in console).
        if n_reg > 0 and log_regions:
            # MANUAL bug-fix (Apr 2026): use logger instead of print so
            # output is consistent with the rest of the suite and can
            # be filtered by users.
            logger.info("[MECContextInpainter] %d mask regions detected.", n_reg)
            for i in range(n_reg):
                logger.info(
                    "  region %d: + %r  - %r",
                    i, pos_prompts[i], neg_prompts[i],
                )

        # ---- colour correction & lightness rescue ------------------------
        out = fake
        ref_m = m                                   # where the TARGET colours come from
        if str(color_reference).startswith("around"):
            ring = np.zeros_like(m)
            ring[y0:y1 + 1, x0:x1 + 1] = 1.0
            ring = ring * (m <= 0.05)
            if ring.sum() >= 16:                    # a mask filling its window has no ring: keep inside
                ref_m = ring
        if enable_color_correction:
            out = self._color_match(orig, out, m, ref=ref_m, value_bounds=value_bounds)
        if enable_lightness_rescue:
            out = self._lightness_rescue(orig, out, m, ref=ref_m, value_bounds=value_bounds)

        # ---- differential diffusion --------------------------------------
        if enable_differential_diffusion:
            w = self._differential_weight(orig, fake)
            blend = np.clip(m * np.maximum(w, 0.05), 0.0, 1.0)
        else:
            blend = m.copy()

        # blend mask: expansion + softness
        if int(mask_expansion_blend) != 0:
            blend = _morph_2d(blend, int(mask_expansion_blend))
        if float(blend_softness) > 0.0:
            t = torch.from_numpy(blend)[None, None].float()
            blend = _gaussian_blur_2d(t, float(blend_softness)).squeeze().numpy()
        blend = np.clip(blend, 0.0, 1.0)

        # final composite
        b = blend[..., None]
        composite = out * b + orig * (1.0 - b)

        # debug mask: optionally blurred sampling mask
        dbg = m
        if int(sampling_mask_blur_size) > 0 and float(sampling_mask_blur_strength) > 0.0:
            t = torch.from_numpy(dbg)[None, None].float()
            blurred = _gaussian_blur_2d(t, float(sampling_mask_blur_size) / 2.0).squeeze().numpy()
            dbg = (1.0 - float(sampling_mask_blur_strength)) * dbg + \
                  float(sampling_mask_blur_strength) * blurred

        return (_np_to_bhwc(composite, value_bounds), torch.from_numpy(dbg.astype(np.float32))[None, ...])


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  ComfyUI registration                                                 ║
# ╚══════════════════════════════════════════════════════════════════════╝
# L7.65 P08: Context Inpainter is Inpaint Stitch Pro in stitch_mode "context blend" (saved workflows migrate, see
# nodes/_legacy_replacements.json); the class stays as that mode's engine, and Face Fixer uses its helpers.
# L7.65 P01: no longer registered - this class is the engine of the Image Mask Editor's 'paint' mode, colour layer (saved workflows
# migrate on load, nodes/_legacy_replacements.json); C2C_LEGACY_MASK_EDITORS=1 registers it again
# (nodes/image_mask_editor/legacy.py).
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
