"""
2D VFX Prep Pro Suite (Rust 32-bit Float Accelerated) — ComfyUI-CustomNodePacks (C2C)

Two dedicated production 2D VFX prep nodes accelerated via c2c_rust_core (PyO3 + Rayon):
  1. VFXCleanPlateProC2C ("VFX Click Clean-Plate Pro (Rust 32f / C2C)")
     - Segment an unwanted element (rig, wire, boom mic, tracking marker, blemish, person)
       via mask OR click point(s) (SAM / CIE-Lab color flood / mask), then reconstruct a clean
       plate by retrieving the nearest clean surrounding pixels + boundary-mirrored texture
       synthesis + Jacobi harmonic diffusion + outer-ring calibrated cinema sensor grain.
     - Also supports temporal_median_bg mode for static/stabilized video clips, and temporal_registered for a
       moving camera (nodes/_plate_register.py).
     - Hard-locks every pixel outside the cleaned mask to 0.00000000 diff!

  2. VFXBeautySkinPrepC2C ("VFX 2D Beauty Skin Soften & Surface Blend Pro (Rust 32f / C2C)")
     - Production Nuke/Flame-style 32-bit float Frequency Separation + Edge-Preserving Bilateral
       Low-Frequency Smoothing + Nearby-Pixel Surface Blending.
     - Smooths blotches, blemishes, harsh shadows, and object/prosthetic seams while preserving
       100% real cinema skin pores and film grain on the high-frequency layer!
     - Optional automatic skin-tone detection + automatic eye/brow/lip protection via landmarks.
     - Strictly inward EDT feather guarantees 0.00000000 pixel bleed outside the active mask.
"""
from __future__ import annotations

import json
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import c2c_rust_core as _c2c_rs
    _HAS_C2C_RUST = True
except Exception:
    _c2c_rs = None
    _HAS_C2C_RUST = False


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

def _interrupt_check() -> None:
    """L9.607 X14: ComfyUI's cancel, checked once per frame (no-op outside ComfyUI)."""
    try:
        import comfy.model_management as mm
    except Exception:  # noqa: BLE001 - outside ComfyUI (tests / tools)
        return
    mm.throw_exception_if_processing_interrupted()


def _native_hdr_ok() -> bool:
    """L9.607 X13: native kernels take preserve_hdr only from PARITY_VERSION 2 on; older wheels clamp to [0, 1], so
    with them a preserve_hdr run uses the float OpenCV path instead."""
    return bool(_HAS_C2C_RUST) and int(getattr(_c2c_rs, "PARITY_VERSION", 0) or 0) >= 2


_PRESERVE_HDR_TIP = ("Keep HDR values above 1.0 inside the processed area (only the lower bound is clamped) and run the "
                     "OpenCV fallback in float. Off (default) = the [0, 1] result it always gave.")
_PRESERVE_HDR_TIP_PLATE = ("Keep HDR values above 1.0 in the filled area: the fill stays inside the value range of the "
                           "known pixels around the hole (per channel) and scales with the input. Off (default) = the [0, 1] "
                           "result it always gave.")


def _native_shapes_ok(im_np: np.ndarray, m_np: np.ndarray) -> bool:
    """L9.607 X15: the native kernels index 3 channels and a mask of the image's H,W without checking; a Rust
    panic is a BaseException no node error handler catches, so any other shape takes the OpenCV path."""
    return im_np.ndim == 3 and int(im_np.shape[2]) == 3 and m_np.ndim == 2 and tuple(m_np.shape) == tuple(im_np.shape[:2])


def _parse_click_points(points_json: str, w: int, h: int) -> List[Tuple[int, int]]:
    s = (points_json or "").strip()
    if not s:
        return []
    try:
        raw = json.loads(s)
    except Exception:
        return []
    pts: List[Tuple[int, int]] = []
    if isinstance(raw, dict):
        raw = raw.get("points", raw.get("pos", []))
    if not isinstance(raw, list):
        return []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            x, y = float(item[0]), float(item[1])
        elif isinstance(item, dict) and "x" in item and "y" in item:
            x, y = float(item["x"]), float(item["y"])
        else:
            continue
        # Support both normalized [0..1] and pixel coordinates
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            x *= w
            y *= h
        pts.append((max(0, min(w - 1, int(round(x)))), max(0, min(h - 1, int(round(y))))))
    return pts


def _segment_clicks_lab_flood(img_f32: np.ndarray, pts: List[Tuple[int, int]], tol_de: float = 18.0, radius_px: int = 160) -> np.ndarray:
    """Fast CIE-Lab flood-fill segmentation around clicked pixel(s) for zero-model instant clean-plate selection."""
    h, w = img_f32.shape[:2]
    lab = cv2.cvtColor(np.clip(img_f32, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
    out = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for cx, cy in pts:
        # Sample 5x5 local median at click point so grain doesn't skew seed color
        y0, y1 = max(0, cy - 2), min(h, cy + 3)
        x0, x1 = max(0, cx - 2), min(w, cx + 3)
        seed = np.median(lab[y0:y1, x0:x1].reshape(-1, 3), axis=0)
        de = np.linalg.norm(lab - seed[None, None, :], axis=-1)
        cand = (de <= float(tol_de)).astype(np.uint8)
        if radius_px > 0:
            cand &= (((xx - cx) ** 2 + (yy - cy) ** 2) <= (radius_px * radius_px)).astype(np.uint8)
        cand[cy, cx] = 1
        # Keep ONLY the connected component touching (cx, cy)!
        n_lbl, labels = cv2.connectedComponents(cand, connectivity=8)
        lbl = labels[cy, cx]
        if lbl > 0:
            out = np.maximum(out, (labels == lbl).astype(np.float32))
    return out


def _segment_clicks_sam_or_flood(
    img_f32: np.ndarray,
    pts: List[Tuple[int, int]],
    mode: str,
    tol_de: float,
    max_radius_px: int,
) -> Tuple[np.ndarray, str]:
    """Try SAM3 single-frame click segmentation when requested & available; cleanly fall back to CIE-Lab flood."""
    if mode.startswith("sam_click"):
        try:
            from .mask_matting.segmenters import _core_sam3
            if _core_sam3.available():
                from PIL import Image
                pil = Image.fromarray(np.clip(img_f32 * 255.0, 0, 255).round().astype(np.uint8))
                m_sam = _core_sam3.segment_points_single(pil, pos_points=pts, neg_points=[])
                if m_sam is not None and float(np.max(m_sam)) > 0.1:
                    return np.asarray(m_sam, dtype=np.float32).clip(0.0, 1.0), "sam3_click"
        except Exception:
            pass
    return _segment_clicks_lab_flood(img_f32, pts, tol_de=tol_de, radius_px=max_radius_px), "lab_click_flood"


def _auto_skin_mask_f32(img_f32: np.ndarray) -> np.ndarray:
    """Inclusive multi-tone skin detector (YCrCb + CIE-Lab, covers fair to deep skin tones)."""
    u8 = np.clip(img_f32 * 255.0, 0, 255).round().astype(np.uint8)
    ycrcb = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    m_ycrcb = (y >= 24) & (cr >= 131) & (cr <= 178) & (cb >= 74) & (cb <= 130)
    lab = cv2.cvtColor(np.clip(img_f32, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
    # Warm dermal chroma (a* > 2, b* > 2) excludes neutral/grey/green/blue backgrounds
    m_lab = (lab[..., 0] >= 12.0) & (lab[..., 1] >= 2.0) & (lab[..., 1] <= 34.0) & (lab[..., 2] >= 2.0) & (lab[..., 2] <= 42.0)
    m = (m_ycrcb & m_lab).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return m.clip(0.0, 1.0)


def _auto_protect_eyes_brows_lips(img_f32: np.ndarray) -> np.ndarray:
    """Protect sharp facial features (eyes, eyebrows, nostrils, lip line) so beauty softening never blurs them."""
    h, w = img_f32.shape[:2]
    prot = np.zeros((h, w), dtype=np.float32)
    try:
        from .vfx_element_replace_pro import _detect_68_on_crop, _get_fp_detector, _park_fp_detector
        det = _get_fp_detector()
        u8 = np.clip(img_f32 * 255.0, 0, 255).round().astype(np.uint8)
        try:
            pts = _detect_68_on_crop(det, u8)
        finally:
            _park_fp_detector()   # L9.648: do not leave the detector resident on the GPU
        if pts is not None and pts.shape == (68, 2):
            ipd = max(12.0, float(np.linalg.norm(pts[42:48].mean(0) - pts[36:42].mean(0))))
            for group in (
                pts[36:42],  # left eye
                pts[42:48],  # right eye
                pts[17:22],  # left brow
                pts[22:27],  # right brow
                pts[48:60],  # lips
            ):
                cv2.fillConvexPoly(prot, cv2.convexHull(group).astype(np.int32), 1.0)
            ke = max(3, int(round(ipd * 0.14)) | 1)
            prot = cv2.dilate(prot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke, ke)))
            prot = cv2.GaussianBlur(prot, (0, 0), max(1.0, ipd * 0.05))
    except Exception:
        pass
    return prot.clip(0.0, 1.0)


def _known_ring(m8: np.ndarray, r: int) -> np.ndarray:
    """L9.607 X13: the unmasked ring of radius r + 2 around the hole - the known pixels Telea (radius r) reads."""
    k = 2 * (int(r) + 2) + 1
    ring = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    return ring & ~(m8 > 0)


def _native_clean_plate_hdr(im_np: np.ndarray, m_np: np.ndarray, smooth_iters: int, texture_strength: float,
                            grain_strength: float, seed: int) -> np.ndarray:
    """L9.607 X13 round 3 (preserve_hdr only): the native clean-plate kernel on a plate normalised per channel to
    the known ring's [min, max] (the ring _python_clean_plate_fallback uses), mapped back and clamped to that range.
    The kernel's texture / grain amplitudes and its 0.06 grain cap are absolute, so on the raw plate they overshoot
    the known range (0.4 / 1.8 plate: 0.22 .. 1.97) and do not scale with the input; on the normalised plate they
    are relative to the ring range (cap = 0.06 x range) and the fill is scale- and offset-equivariant. The Rust ABI
    and the preserve_hdr=False path are unchanged."""
    hole = m_np > 0.5
    m8 = hole.astype(np.uint8) * 255
    r = max(3, min(15, int(smooth_iters) // 3))
    ring = _known_ring(m8, r)
    nch = int(im_np.shape[-1])
    lo = np.zeros(nch, np.float64)
    hi = np.zeros(nch, np.float64)
    for c in range(nch):
        ch = im_np[..., c]
        sel = ring & np.isfinite(ch)
        if not sel.any():
            sel = ~hole & np.isfinite(ch)
        if not sel.any():
            return im_np.copy()
        vals = ch[sel].astype(np.float64)
        lo[c], hi[c] = float(vals.min()), float(vals.max())
    span = hi - lo
    safe = np.where(span > 0.0, span, 1.0)
    src = np.where(np.isfinite(im_np), im_np.astype(np.float64), lo)     # non-finite pixels read as the ring min
    norm = np.ascontiguousarray((src - lo) / safe, dtype=np.float32)
    rs = _c2c_rs.clean_plate_fill_rs(norm, m_np, int(smooth_iters), float(texture_strength), float(grain_strength),
                                     int(seed), preserve_hdr=True)
    back = np.clip(np.asarray(rs, dtype=np.float64) * safe + lo, lo, hi)
    out = im_np.copy()
    out[hole] = back[hole].astype(np.float32)
    return out


def _telea_hdr_channel(ch: np.ndarray, m8: np.ndarray, r: int) -> np.ndarray:
    """L9.607 X13 round 2: Telea fill of one float channel without the float32 Telea path (that one overshoots:
    plate 0.4 / 1.8 gave fills from -1.0 to 3.1 on OpenCV 4.11 and 5.1, and it is not proportional to scale).
    The channel is mapped affinely onto [0, 65535] by the min/max of the known pixels Telea can read (the unmasked
    ring of radius r + 2 around the mask), filled on 16-bit unsigned (supported for 1 channel), mapped back and
    clamped to that ring's [min, max]. The map is affine, so the fill is approximately scale- and offset-equivariant: float32
    rounding of a scaled plate can move a known pixel to the neighbouring 16-bit code, and Telea's gradient term
    extrapolates that into the hole. Observed, not a proven bound: up to 3 codes (3/65535 of the ring's range) over a
    720-case sweep (worst 3.03), 2 codes on a 1 px line through a 0..50 gradient, smooth_iters 45, scale 0.01."""
    hole = m8 > 0
    ring = _known_ring(m8, r) & np.isfinite(ch)
    if not ring.any():
        ring = ~hole & np.isfinite(ch)
        if not ring.any():
            return ch.astype(np.float32, copy=True)
    vals = ch[ring].astype(np.float64)
    lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo
    out = ch.astype(np.float32, copy=True)
    if not span > 0.0:
        out[hole] = np.float32(lo)
        return out
    norm = np.clip((np.nan_to_num(ch.astype(np.float64), nan=lo, posinf=hi, neginf=lo) - lo) / span, 0.0, 1.0)
    u16 = np.round(norm * 65535.0).astype(np.uint16)
    filled = cv2.inpaint(u16, m8, int(r), cv2.INPAINT_TELEA).astype(np.float64) / 65535.0
    out[hole] = np.clip(filled[hole] * span + lo, lo, hi).astype(np.float32)
    return out


def _python_clean_plate_fallback(img_f32: np.ndarray, mask_f32: np.ndarray, smooth_iters: int,
                                 preserve_hdr: bool = False) -> np.ndarray:
    """OpenCV Telea fill inside the mask. Default: the 8-bit fill it always was (values quantised to 1/255 and
    clipped to [0, 1] inside the mask). preserve_hdr (L9.607 X13): Telea per channel on a 16-bit affine map of the
    float plate (_telea_hdr_channel), so HDR values above 1.0, values below 0 and sub-1/255 detail survive and the
    fill stays inside the range of the surrounding known pixels."""
    m8 = (mask_f32 > 0.5).astype(np.uint8) * 255
    r = max(3, min(15, int(smooth_iters // 3)))
    if preserve_hdr:
        inp = np.stack([_telea_hdr_channel(np.ascontiguousarray(img_f32[..., c], dtype=np.float32), m8, r)
                        for c in range(img_f32.shape[-1])], axis=-1).astype(np.float32)
    else:
        u8 = np.clip(img_f32 * 255.0, 0, 255).round().astype(np.uint8)
        inp = cv2.inpaint(u8, m8, r, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    out = img_f32.copy()
    out[mask_f32 > 0.5] = inp[mask_f32 > 0.5]
    return out


def _static_masked_median(frames: np.ndarray, usable: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Median over time of the usable values only. frames [B, H, W, 3], usable bool [B, H, W]. Returns the plate
    [H, W, 3] and which pixels were usable in at least one frame. Works in rows to stay small on 4K clips."""
    b, h, w = usable.shape
    plate, seen = np.zeros((h, w, 3), np.float32), np.zeros((h, w), bool)
    rows = max(1, 256 * 2 ** 20 // (b * w * 3 * 4 * 2))
    for y in range(0, h, rows):
        _interrupt_check()
        v = np.array(frames[:, y:y + rows, :, :3], dtype=np.float32)
        ok = usable[:, y:y + rows] & np.isfinite(v).all(-1)
        v[~ok] = np.inf                                         # sorts behind every real value
        v.sort(axis=0)
        n = ok.sum(0)
        lo, hi = np.maximum(n - 1, 0) // 2, np.minimum(n // 2, b - 1)
        pick = lambda k: np.take_along_axis(v, k[None, ..., None], 0)[0]  # noqa: E731
        m = 0.5 * (pick(lo) + pick(hi))
        m[n == 0] = 0.0
        plate[y:y + rows], seen[y:y + rows] = m, n > 0
    return plate, seen


_FILL_REGISTERED = "temporal_registered (moving camera)"


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class VFXCleanPlateProC2C:
    """
    Production 32-bit Float Click Clean-Plate Pro (Rust Accelerated).

    Removes wires, tracking markers, boom mics, blemishes, logos, or moving objects in 1 click
    by segmenting the target (via wired mask, SAM click, or CIE-Lab click flood) and pulling
    nearest clean surrounding pixels + reflected surface texture + outer-ring cinema grain.
    Outside the cleaned mask stays 100% bit-exact (0.00000000 diff)!
    """

    CATEGORY = "C2C/VFX"
    DESCRIPTION = (
        "Removes wires, markers, blemishes or objects chosen by mask or click. Pixels outside the "
        "area stay exactly as they were."
    )
    FUNCTION = "execute"
    TEMPORAL = True   # the temporal fill modes need the whole clip (never chunked by auto-batching)
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING", "MASK")
    RETURN_NAMES = ("clean_plate", "cleaned_mask", "diff_preview", "report", "unseen_mask")
    OUTPUT_TOOLTIPS = (
        "The picture with the area filled.",
        "The area that was filled.",
        "The change, four times stronger.",
        "What was done, as text.",
        "The part of the filled area that is invented, because no frame showed what is behind the object. With the "
        "fill modes that use only the picture itself that is the whole area.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Source plate image or video batch [B, H, W, 3]."}),
                "fill_mode": ([
                    "nearest_pixel_patch (Rust 32f — wires/markers/blemishes)",
                    "temporal_median_bg (video static/stabilized plate)",
                    "hybrid_telea_texture (large gaps)",
                    _FILL_REGISTERED,
                ], {"default": "nearest_pixel_patch (Rust 32f — wires/markers/blemishes)",
                    "tooltip": "How the removed area is filled. nearest_pixel_patch: from the pixels around it, "
                               "for wires and small marks. temporal_median_bg: from the other frames, for a "
                               "video whose camera does not move (3 frames or more). hybrid_telea_texture: for "
                               "large areas. temporal_registered: from the other frames, for a video whose camera "
                               "moves; the frames are matched to each other first."}),
                "selection_mode": ([
                    "mask_or_click (auto)",
                    "sam_click_segment (1-click SAM3 -> flood fallback)",
                    "lab_click_flood (instant 1-click color region)",
                ], {"default": "mask_or_click (auto)",
                    "tooltip": "How the area is chosen. mask_or_click: the mask, or the clicks when there is no "
                               "mask. The other two add the clicked object with SAM 3, or the clicked colour "
                               "area, to the mask."}),
                "click_points_json": ("STRING", {
                    "default": "",
                    "tooltip": 'Optional click coordinates: [[x, y], ...] in pixels or [0..1] normalized (e.g. "[[640, 420]]").',
                }),
                "click_color_tolerance": ("FLOAT", {
                    "default": 18.0, "min": 2.0, "max": 80.0, "step": 1.0,
                    "tooltip": "CIE-Lab Delta-E tolerance when using 1-click flood segmentation.",
                }),
                "click_max_radius_px": ("INT", {
                    "default": 180, "min": 16, "max": 2048, "step": 8,
                    "tooltip": "Max search radius (px) around each click point so flood never leaks across the frame.",
                }),
                "mask_grow_px": ("INT", {
                    "default": 4, "min": -32, "max": 64, "step": 1,
                    "tooltip": "Grow mask slightly so dark fringe edges of wires/markers are fully cleaned.",
                }),
                "smooth_iters": ("INT", {
                    "default": 28, "min": 4, "max": 128, "step": 4,
                    "tooltip": "Harmonic shading diffusion iterations inside the cleaned region (more = smoother gradients across wider objects).",
                }),
                "texture_strength": ("FLOAT", {
                    "default": 0.68, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Boundary-mirrored high-frequency texture transfer from nearest clean pixels (restores skin pores, cloth weave, concrete).",
                }),
                "grain_strength": ("FLOAT", {
                    "default": 0.85, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Auto outer-ring calibrated cinema sensor grain restored inside the clean plate patch.",
                }),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional mask of object/wire/blemish to clean (combined with click points if both provided)."}),
                "protect_mask": ("MASK", {"tooltip": "Optional protect mask kept 100% bit-exact (never touched by clean-plate fill)."}),
                "inward_feather_px": ("INT", {
                    "default": 0, "min": 0, "max": 64, "step": 1,
                    "tooltip": "Optional strictly inward EDT feather (0 = crisp full fill, 4-16 = soft organic blend on textured skin/cloth).",
                }),
                "preserve_hdr": ("BOOLEAN", {"default": False, "tooltip": _PRESERVE_HDR_TIP_PLATE}),
                # L9.700: appended last, so saved widget values keep their places
                "plate_motion": (["homography", "static"], {"default": "homography",
                    "tooltip": "Only for temporal_registered. homography = the camera pans, turns or zooms, or looks "
                               "at a flat surface; every frame is matched. static = the camera does not move; "
                               "nothing is matched."}),
                "source_frames": ("INT", {"default": 48, "min": 4, "max": 512, "step": 1,
                    "tooltip": "Only for temporal_registered. How many of the nearest other frames may be used for "
                               "each frame. More = more of the background is found, but it takes longer and the "
                               "frames match less well."}),
                "fill_from": (["median (clean)", "nearest frame (keeps grain)"], {"default": "median (clean)",
                    "tooltip": "Only for temporal_registered. median = the middle value of all frames that show the "
                               "place: no grain, no passing people; grain_strength then puts grain from the nearest "
                               "frame back. nearest frame = one frame's own pixels with their grain."}),
                "gain_match": ("BOOLEAN", {"default": True,
                    "tooltip": "Only for temporal_registered. Evens out brightness changes between the frames."}),
                "median_ignores_mask": ("BOOLEAN", {"default": False,
                    "tooltip": "Only for temporal_median_bg. Off = the median counts the object too, as before, so a "
                               "slow object stays visible. On = masked pixels are left out; places that are masked "
                               "in every frame are filled from around and shown in unseen_mask."}),
                "ignore_match_error": ("BOOLEAN", {"default": False,
                    "tooltip": "Only for temporal_registered. Off = the node stops when the frames are more than "
                               "1.5 px apart after matching (things at different depth). On = it goes on; expect "
                               "double edges."}),
            },
        }

    def execute(
        self,
        image: torch.Tensor,
        fill_mode: str = "nearest_pixel_patch (Rust 32f — wires/markers/blemishes)",
        selection_mode: str = "mask_or_click (auto)",
        click_points_json: str = "",
        click_color_tolerance: float = 18.0,
        click_max_radius_px: int = 180,
        mask_grow_px: int = 4,
        smooth_iters: int = 28,
        texture_strength: float = 0.68,
        grain_strength: float = 0.85,
        mask: Optional[torch.Tensor] = None,
        protect_mask: Optional[torch.Tensor] = None,
        inward_feather_px: int = 0,
        preserve_hdr: bool = False,
        plate_motion: str = "homography",
        source_frames: int = 48,
        fill_from: str = "median (clean)",
        gain_match: bool = True,
        median_ignores_mask: bool = False,
        ignore_match_error: bool = False,
    ):
        hdr = bool(preserve_hdr)
        native = _HAS_C2C_RUST and (not hdr or _native_hdr_ok())
        registered = str(fill_mode).startswith("temporal_registered")
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        pts = _parse_click_points(click_points_json, w, h)
        out = image[..., :3].detach().clone().float()
        masks_out = torch.zeros((b, h, w), dtype=torch.float32)
        diffs_out = torch.zeros((b, h, w, 3), dtype=torch.float32)
        seg_used = "wired_mask"
        unseen_out = torch.zeros((b, h, w), dtype=torch.float32)
        objects = None                # the object before protect_mask cut it: a protected object is still no plate
        notes: List[str] = []
        extra = {}
        cut_px = 0

        # Optional temporal median background for static/stabilized video clips
        temporal_bg = None
        if str(fill_mode).startswith("temporal_median") and b >= 3:
            temporal_bg = torch.median(out, dim=0).values.cpu().numpy()

        for i in range(b):
            _interrupt_check()
            im_np = np.ascontiguousarray(out[i].cpu().numpy(), dtype=np.float32)
            m_np = np.zeros((h, w), dtype=np.float32)
            if mask is not None:
                m_t = mask[min(i, mask.shape[0] - 1)] if mask.ndim == 3 else mask
                if tuple(m_t.shape[-2:]) != (h, w):
                    m_t = F.interpolate(m_t[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                m_np = np.maximum(m_np, m_t.detach().cpu().numpy().clip(0.0, 1.0))

            if pts and (mask is None or selection_mode != "mask_or_click (auto)" or float(m_np.max()) < 0.1):
                c_m, seg_used = _segment_clicks_sam_or_flood(
                    im_np, pts, selection_mode, float(click_color_tolerance), int(click_max_radius_px)
                )
                m_np = np.maximum(m_np, c_m)

            if int(mask_grow_px) > 0 and float(m_np.max()) > 0.1:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(mask_grow_px) * 2 + 1, int(mask_grow_px) * 2 + 1))
                m_np = cv2.dilate((m_np > 0.5).astype(np.float32), k)
            elif int(mask_grow_px) < 0 and float(m_np.max()) > 0.1:
                r = -int(mask_grow_px)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
                m_np = cv2.erode((m_np > 0.5).astype(np.float32), k)

            if protect_mask is not None:
                if objects is None:
                    objects = masks_out.clone()
                objects[i] = torch.from_numpy(m_np.copy())
                pm = protect_mask[min(i, protect_mask.shape[0] - 1)] if protect_mask.ndim == 3 else protect_mask
                if tuple(pm.shape[-2:]) != (h, w):
                    pm = F.interpolate(pm[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                m_np = np.clip(m_np * (1.0 - pm.detach().cpu().numpy().clip(0.0, 1.0)), 0.0, 1.0)

            m_np = np.ascontiguousarray(m_np, dtype=np.float32)
            masks_out[i] = torch.from_numpy(m_np)

        if objects is None:
            objects = masks_out
        if (registered or (median_ignores_mask and temporal_bg is not None)) and b > 1:
            if mask is None:
                notes.append("No mask is wired: the clicks select the same place in every frame. A moving object or "
                             "camera needs a mask for every frame.")
            elif mask.ndim == 2 or int(mask.shape[0]) < b:
                notes.append(f"The mask has {1 if mask.ndim == 2 else int(mask.shape[0])} frames and the clip has {b}: "
                             "the last mask was used for the rest.")

        plate = None
        if registered:
            plate = self._match_plate(image, masks_out, objects, str(plate_motion) == "static", int(source_frames),
                                      bool(ignore_match_error), extra, notes)
        elif str(fill_mode).startswith("temporal_median") and b < 3:
            notes.append(f"temporal_median_bg needs 3 frames or more and got {b}: the area was filled from the pixels "
                         "around it.")
        median_seen = None
        if temporal_bg is not None:
            usable = objects.numpy() <= 0.05
            if median_ignores_mask:
                temporal_bg, median_seen = _static_masked_median(image[..., :3].detach().float().cpu().numpy(), usable)
            else:
                median_seen = usable.any(0)

        def fill_around(im_np, m_np, i):
            """The nearest_pixel_patch fill: from the pixels around the hole of this frame."""
            if native and _native_shapes_ok(im_np, m_np) and hdr:
                return _native_clean_plate_hdr(im_np, m_np, int(smooth_iters), float(texture_strength),
                                               float(grain_strength), 1009 + i)
            if native and _native_shapes_ok(im_np, m_np):
                return _c2c_rs.clean_plate_fill_rs(
                    im_np, m_np, int(smooth_iters), float(texture_strength), float(grain_strength), 1009 + i,
                )
            return _python_clean_plate_fallback(im_np, m_np, int(smooth_iters), hdr)

        for i in range(b):
            _interrupt_check()
            m_np = masks_out[i].numpy()
            if float(m_np.max()) <= 0.5:
                continue
            im_np = np.ascontiguousarray(out[i].cpu().numpy(), dtype=np.float32)
            hole = m_np > 0.5
            unseen = hole                                       # no other frame was asked: all of it is invented

            if plate is not None or (temporal_bg is not None and median_ignores_mask):
                res_np = im_np.copy()
                if plate is not None:
                    val, seen = plate.fill(i, hole, plate.sources(i, int(source_frames)),
                                           str(fill_from).startswith("nearest"), bool(gain_match), float(grain_strength))
                    res_np[hole] = val
                    unseen = np.zeros_like(hole)
                    unseen[hole] = ~seen
                else:
                    res_np[hole] = temporal_bg[hole]
                    unseen = hole & ~median_seen
                if unseen.any():
                    res_np[unseen] = im_np[unseen]
                    res_np = np.ascontiguousarray(res_np, dtype=np.float32)
                    res_np = np.array(fill_around(res_np, unseen.astype(np.float32), i), dtype=np.float32)
            elif temporal_bg is not None:
                unseen = hole & ~median_seen
                res_np = im_np.copy()
                # Blend temporal median inside mask with smooth inward feather
                if _HAS_C2C_RUST:
                    feath = _c2c_rs.inward_edt_feather_batch_rs(m_np[None, ...], 8)[0]
                else:
                    feath = (m_np > 0.5).astype(np.float32)
                f3 = feath[..., None]
                res_np = im_np * (1.0 - f3) + temporal_bg * f3
                res_np[m_np <= 0.5] = im_np[m_np <= 0.5]
            elif str(fill_mode).startswith("hybrid_telea"):
                base_t = _python_clean_plate_fallback(im_np, m_np, int(smooth_iters), hdr)
                if native and _native_shapes_ok(im_np, m_np):
                    if hdr:
                        # both halves are clamped to the known ring's range per channel, so is their mix
                        rs_np = _native_clean_plate_hdr(im_np, m_np, int(smooth_iters), float(texture_strength),
                                                        float(grain_strength), 1009 + i)
                        res_np = (base_t * 0.45 + rs_np * 0.55).astype(np.float32)
                    else:
                        rs_np = _c2c_rs.clean_plate_fill_rs(
                            im_np, m_np, int(smooth_iters), float(texture_strength), float(grain_strength), 1009 + i,
                        )
                        res_np = np.clip(base_t * 0.45 + rs_np * 0.55, 0.0, 1.0)
                    res_np[m_np <= 0.5] = im_np[m_np <= 0.5]
                else:
                    res_np = base_t
            else:
                res_np = fill_around(im_np, m_np, i)

            if not hdr and (temporal_bg is None or median_ignores_mask) and unseen.any():
                known = im_np[~hole]
                if known.size and (float(np.nanmax(known)) > 1.0 or float(np.nanmin(known)) < 0.0):
                    cut_px += int(unseen.sum())
            unseen_out[i] = torch.from_numpy(unseen.astype(np.float32))

            if int(inward_feather_px) > 0 and (temporal_bg is None or median_ignores_mask):
                if _HAS_C2C_RUST:
                    feath = _c2c_rs.inward_edt_feather_batch_rs(m_np[None, ...], int(inward_feather_px))[0]
                else:
                    bm = (m_np > 0.5).astype(np.uint8)
                    d = cv2.distanceTransform(bm, cv2.DIST_L2, 5)
                    tt = np.clip(d / float(max(1, int(inward_feather_px))), 0.0, 1.0)
                    feath = (tt * tt * (3.0 - 2.0 * tt)).astype(np.float32)
                f3 = feath[..., None]
                res_np = im_np * (1.0 - f3) + res_np * f3
                res_np[m_np <= 0.5] = im_np[m_np <= 0.5]

            out[i] = torch.from_numpy(res_np)
            diffs_out[i] = torch.from_numpy(np.clip(np.abs(res_np - im_np) * 4.0, 0.0, 1.0))

        if cut_px:
            notes.append(f"preserve_hdr is off and the plate has values outside 0..1: {cut_px} pixels were filled with "
                         "values limited to 0..1. Switch preserve_hdr on to keep the light.")
        if plate is not None:
            total = max(int((masks_out > 0.5).sum()), 1)
            lost = int(unseen_out.sum())
            extra["seen_pct"] = round(100.0 * (total - lost) / total, 2)
            extra["unseen_pct"] = round(100.0 * lost / total, 2)
            if lost:
                notes.append("Pixels that no used frame shows were filled from around and are white in unseen_mask.")
        report = json.dumps({
            "node": "VFXCleanPlateProC2C",
            "backend": "c2c_rust_core_f32" if native else ("opencv_fallback_f32" if hdr else "opencv_fallback"),
            "frames": b,
            "resolution": [w, h],
            "fill_mode": fill_mode,
            "selection_used": seg_used,
            "click_points": pts,
            "mask_coverage_pct": round(float((masks_out > 0.5).float().mean().item()) * 100.0, 3),
            **({"preserve_hdr": True} if hdr else {}),
            **extra,
            **({"notes": notes} if notes else {}),
        }, indent=2)
        return (out, masks_out, diffs_out, report, unseen_out)

    @staticmethod
    def _match_plate(image, masks, objects, static: bool, count: int, go_on: bool, extra: dict, notes: List[str]):
        """temporal_registered: match the frames, check how well they lie on each other, or stop with plain words."""
        from ._plate_register import MAX_ERROR_PX, PlateRegister
        b, h, w = (int(v) for v in masks.shape)
        if b < 2:
            raise ValueError("Clean Plate: temporal_registered takes the background from other frames and needs at "
                             "least 2. This clip has 1 frame. Use nearest_pixel_patch or hybrid_telea_texture.")
        if not bool((masks > 0.5).any()):
            notes.append("The mask is empty in every frame: nothing was filled.")
            return None
        src = image[..., :3].detach()
        plate = PlateRegister(lambda i: np.ascontiguousarray(src[i].cpu().numpy(), dtype=np.float32),
                              lambda i: objects[i].numpy() > 0.05, b, h, w, static, _interrupt_check)
        extra["plate_motion"] = "static" if static else "homography"
        groups = [plate.group.count(g) for g in sorted(set(plate.group))]
        if max(groups) < 2:
            raise ValueError("Clean Plate: no two frames could be matched. Outside the mask there is too little "
                             "detail to hold on to, or every frame is a different shot. If the camera does not "
                             "move, set plate_motion to static; else use nearest_pixel_patch or "
                             "hybrid_telea_texture.")
        if len(groups) > 1:
            notes.append(f"The clip falls into {len(groups)} parts that could not be matched with each other (a cut, "
                         f"or too little detail), with {', '.join(map(str, groups))} frames. Each part was filled "
                         "only from itself.")
        # about 12 frames are checked, each against near and far frames it uses
        with_hole = [i for i in range(b) if float(masks[i].max()) > 0.5]
        worst, checked = (0.0, 0, 0), 0
        for t in with_hole[::max(1, len(with_hole) // 12)]:
            _interrupt_check()
            r = plate.plane_error(t, masks[t].numpy() > 0.5, plate.sources(t, count))
            if r is not None:
                checked += 1
                worst = max(worst, (r[0], t, r[1]))
        if not checked:
            if with_hole:
                notes.append("How well the frames match could not be measured: too little detail near the area. Look "
                             "at the result.")
            return plate
        extra["match_error_px"] = round(worst[0], 3)
        if worst[0] > MAX_ERROR_PX:
            text = (f"near the area, frames {worst[1]} and {worst[2]} (counted from 0) are still {worst[0]:.1f} px apart "
                    f"after matching; the limit is {MAX_ERROR_PX} px")
            if not go_on:
                why = ("The camera moves: set plate_motion to homography." if static else
                       "The usual reason is depth: things near and far do not move together, and one flat plane "
                       "cannot fit both. Lower source_frames so that only close frames are used, or switch "
                       "ignore_match_error on and expect double edges.")
                raise ValueError(f"Clean Plate: {text}. {why}")
            notes.append(f"ignore_match_error is on: {text}. Expect double edges.")
        return plate


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class VFXBeautySkinPrepC2C:
    """
    Production 32-bit Float 2D Beauty Skin Soften & Nearby-Pixel Surface Blend Pro (Rust Accelerated).

    Uses Frequency Separation + Edge-Preserving Bilateral Low-Frequency Smoothing + Nearby-Pixel
    Surface Blending so skin blotches, wrinkles, acne, and object/prosthetic seams smooth out
    naturally while 100% real cinema pores & grain stay razor-sharp!
    """

    CATEGORY = "C2C/VFX"
    DESCRIPTION = (
        "Smooths blotches and uneven skin tone while keeping pores and grain. Eyes, brows and lips "
        "can be protected."
    )
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("beauty_image", "effective_mask", "high_freq_pores", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Source plate image or video batch [B, H, W, 3]."}),
                "mask_source": ([
                    "wired_mask_or_auto_skin",
                    "auto_skin_only (YCrCb+Lab)",
                    "wired_mask_only (exact object/skin region)",
                    "full_frame",
                ], {"default": "wired_mask_or_auto_skin",
                    "tooltip": "Where the smoothing works: your mask or else the detected skin, always the "
                               "detected skin, only your mask, or the whole picture."}),
                "freq_separation_sigma": ("FLOAT", {
                    "default": 3.5, "min": 0.8, "max": 16.0, "step": 0.25,
                    "tooltip": "Scale separating real skin pores (high freq) from blotches/wrinkles/uneven tone (low freq). 2.5-4.5 works best at 1K-2K.",
                }),
                "smooth_radius_px": ("INT", {
                    "default": 9, "min": 2, "max": 24, "step": 1,
                    "tooltip": "Edge-preserving bilateral smoothing radius on low-frequency skin tone.",
                }),
                "edge_preserve_range": ("FLOAT", {
                    "default": 0.08, "min": 0.01, "max": 0.40, "step": 0.01,
                    "tooltip": "Color range threshold (lower = stricter edge lock around nostrils, beard hair, creases).",
                }),
                "pore_preserve": ("FLOAT", {
                    "default": 0.85, "min": 0.0, "max": 1.4, "step": 0.05,
                    "tooltip": "How much real high-frequency skin pore & grain detail to re-inject (0.80-1.00 = zero plastic look!).",
                }),
                "nearby_pixel_blend": ("FLOAT", {
                    "default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Blend uneven skin patches / prosthetic borders / objects smoothly into nearby clean surface tones.",
                }),
                "inward_feather_px": ("INT", {
                    "default": 12, "min": 1, "max": 96, "step": 1,
                    "tooltip": "Strictly inward EDT feather radius (0.00000000 pixel bleed outside effective_mask).",
                }),
                "protect_eyes_and_lips": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Auto-detect eyes, eyebrows, and lips via 68 landmarks and lock them 100% sharp.",
                }),
            },
            "optional": {
                "skin_mask": ("MASK", {"tooltip": "Optional mask of the skin / object area to soften and blend."}),
                "protect_mask": ("MASK", {"tooltip": "Optional protect mask kept 100% bit-exact (e.g. jewelry, hair, eyes)."}),
                "redness_reduce": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "CIE-Lab a* redness / blemish flush neutralization strictly inside effective_mask.",
                }),
                "micro_pore_sharpen": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Subtle dermal micro-pore crispness boost on high-frequency skin layer.",
                }),
                "preserve_hdr": ("BOOLEAN", {"default": False, "tooltip": _PRESERVE_HDR_TIP}),
            },
        }

    def execute(
        self,
        image: torch.Tensor,
        mask_source: str = "wired_mask_or_auto_skin",
        freq_separation_sigma: float = 3.5,
        smooth_radius_px: int = 9,
        edge_preserve_range: float = 0.08,
        pore_preserve: float = 0.85,
        nearby_pixel_blend: float = 0.25,
        inward_feather_px: int = 12,
        protect_eyes_and_lips: bool = True,
        skin_mask: Optional[torch.Tensor] = None,
        protect_mask: Optional[torch.Tensor] = None,
        redness_reduce: float = 0.0,
        micro_pore_sharpen: float = 0.0,
        preserve_hdr: bool = False,
    ):
        hdr = bool(preserve_hdr)
        native = _HAS_C2C_RUST and (not hdr or _native_hdr_ok())
        hi_clip = None if hdr else 1.0
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        out = image[..., :3].detach().clone().float()
        masks_out = torch.zeros((b, h, w), dtype=torch.float32)
        hf_out = torch.full((b, h, w, 3), 0.5, dtype=torch.float32)

        for i in range(b):
            _interrupt_check()
            im_np = np.ascontiguousarray(out[i].cpu().numpy(), dtype=np.float32)
            if mask_source == "full_frame":
                m_np = np.ones((h, w), dtype=np.float32)
            elif mask_source == "auto_skin_only (YCrCb+Lab)":
                m_np = _auto_skin_mask_f32(im_np)
            elif skin_mask is not None:
                m_t = skin_mask[min(i, skin_mask.shape[0] - 1)] if skin_mask.ndim == 3 else skin_mask
                if tuple(m_t.shape[-2:]) != (h, w):
                    m_t = F.interpolate(m_t[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                m_np = m_t.detach().cpu().numpy().clip(0.0, 1.0).astype(np.float32)
            elif mask_source == "wired_mask_or_auto_skin":
                m_np = _auto_skin_mask_f32(im_np)
            else:
                m_np = np.zeros((h, w), dtype=np.float32)

            if bool(protect_eyes_and_lips) and float(m_np.max()) > 0.1:
                prot_auto = _auto_protect_eyes_brows_lips(im_np)
                m_np = np.clip(m_np * (1.0 - prot_auto), 0.0, 1.0)

            if protect_mask is not None:
                pm = protect_mask[min(i, protect_mask.shape[0] - 1)] if protect_mask.ndim == 3 else protect_mask
                if tuple(pm.shape[-2:]) != (h, w):
                    pm = F.interpolate(pm[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                m_np = np.clip(m_np * (1.0 - pm.detach().cpu().numpy().clip(0.0, 1.0)), 0.0, 1.0)

            m_np = np.ascontiguousarray(m_np, dtype=np.float32)
            masks_out[i] = torch.from_numpy(m_np)

            # High-frequency pores preview (centered at 0.5 gray, Nuke/PS Linear Light style)
            low_vis = cv2.GaussianBlur(im_np, (0, 0), max(0.8, float(freq_separation_sigma)))
            hf_out[i] = torch.from_numpy(np.clip(im_np - low_vis + 0.5, 0.0, 1.0))

            if float(m_np.max()) <= 0.5:
                continue

            if native and _native_shapes_ok(im_np, m_np):
                res_np = _c2c_rs.beauty_skin_soften_rs(
                    im_np, m_np,
                    float(freq_separation_sigma), int(smooth_radius_px),
                    float(edge_preserve_range), float(pore_preserve),
                    float(nearby_pixel_blend), int(inward_feather_px),
                    **({"preserve_hdr": True} if hdr else {}),
                )
            else:
                # OpenCV 32-bit float fallback. Not the native algorithm (other bilateral sigmas, cv2 mask-5 distance
                # transform), so the two backends give similar, not identical, results (L9.607 X13 note).
                low_sm = cv2.bilateralFilter(low_vis, int(smooth_radius_px) * 2 + 1, float(edge_preserve_range) * 2.0, float(smooth_radius_px))
                if float(nearby_pixel_blend) > 1e-4:
                    broad = cv2.GaussianBlur(low_sm, (0, 0), max(4.0, float(freq_separation_sigma) * 3.0))
                    low_sm = low_sm * (1.0 - float(nearby_pixel_blend) * 0.55) + broad * (float(nearby_pixel_blend) * 0.55)
                beaut = np.clip(low_sm + (im_np - low_vis) * float(pore_preserve), 0.0, hi_clip)
                bm = (m_np > 0.5).astype(np.uint8)
                dist = cv2.distanceTransform(bm, cv2.DIST_L2, 5)
                tt = np.clip(dist / float(max(1, int(inward_feather_px))), 0.0, 1.0)
                a = (tt * tt * (3.0 - 2.0 * tt))[..., None]
                res_np = im_np * (1.0 - a) + beaut * a
                res_np[m_np <= 0.5] = im_np[m_np <= 0.5]

            if float(redness_reduce) > 1e-4:
                lab = cv2.cvtColor(np.clip(res_np, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
                sel = m_np > 0.5
                if sel.any():
                    a_ch = lab[..., 1]
                    a_med = float(np.median(a_ch[sel]))
                    excess = np.maximum(0.0, a_ch - a_med)
                    lab[..., 1] = a_ch - excess * float(redness_reduce) * 0.65 * (m_np > 0.5).astype(np.float32)
                    red_fix = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB).clip(0.0, 1.0).astype(np.float32)
                    if hdr:  # L9.607 X13: Lab works on [0, 1]; add back what the clip removed so HDR stays HDR
                        red_fix = red_fix + (res_np - np.clip(res_np, 0.0, 1.0)).astype(np.float32)
                    res_np = np.where((m_np > 0.5)[..., None], red_fix, im_np)

            if float(micro_pore_sharpen) > 1e-4:
                hi_p = im_np - low_vis
                res_np = np.clip(res_np + hi_p * (float(micro_pore_sharpen) * 0.35) * (m_np > 0.5).astype(np.float32)[..., None], 0.0, hi_clip)
                res_np[m_np <= 0.5] = im_np[m_np <= 0.5]

            out[i] = torch.from_numpy(res_np)

        report = json.dumps({
            "node": "VFXBeautySkinPrepC2C",
            "backend": "c2c_rust_core_f32" if native else "opencv_fallback",
            "frames": b,
            "resolution": [w, h],
            "mask_source": mask_source,
            "freq_sigma": freq_separation_sigma,
            "pore_preserve": pore_preserve,
            "nearby_pixel_blend": nearby_pixel_blend,
            "mask_coverage_pct": round(float((masks_out > 0.5).float().mean().item()) * 100.0, 3),
            **({"preserve_hdr": True} if hdr else {}),
        }, indent=2)
        return (out, masks_out, hf_out, report)


NODE_CLASS_MAPPINGS = {
    "VFXCleanPlateProC2C": VFXCleanPlateProC2C,
    "VFXBeautySkinPrepC2C": VFXBeautySkinPrepC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VFXCleanPlateProC2C": "VFX Click Clean-Plate Pro (Rust 32f / C2C)",
    "VFXBeautySkinPrepC2C": "VFX 2D Beauty Skin Soften & Surface Blend Pro (Rust 32f / C2C)",
}
