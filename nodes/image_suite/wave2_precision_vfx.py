"""
L9.589 Wave 2: VFX Precision Image Pack (C2C/Image).

Nodes:
- RealignToSourceC2C ("Realign to Source (C2C)")
- KeepDetailC2C      ("Keep Detail (C2C)")
- ColorMatchC2C      ("Color Match (C2C)")
- ImageToolboxC2C    ("Image Toolbox (C2C)")

# PORTED FROM / inspired by ComfyUI-AusBoss (MIT) — upgraded for HDR float32,
# [B,H,W,C] video batches, masked context estimation, and per-frame interrupts.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from ._common import check_interrupt


def _match_batch(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n = max(a.shape[0], b.shape[0])
    if a.shape[0] < n:
        a = a.expand(n, -1, -1, -1) if a.shape[0] == 1 else torch.cat([a, a[-1:].expand(n - a.shape[0], -1, -1, -1)], dim=0)
    if b.shape[0] < n:
        b = b.expand(n, -1, -1, -1) if b.shape[0] == 1 else torch.cat([b, b[-1:].expand(n - b.shape[0], -1, -1, -1)], dim=0)
    return a, b


def _prep_mask(mask: Optional[torch.Tensor], b: int, h: int, w: int, device: torch.device) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    m = mask.to(device=device, dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.shape[0] == 1 and b > 1:
        m = m.expand(b, -1, -1)
    elif m.shape[0] < b:
        m = torch.cat([m, m[-1:].expand(b - m.shape[0], -1, -1)], dim=0)
    if m.shape[1:] != (h, w):
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
    return m.clamp(0.0, 1.0)


def _to_luma_f32(hwc: np.ndarray) -> np.ndarray:
    """Pure 32-bit float Rec.709 luminance (zero 8-bit quantization; HDR-safe log-compressed for ECC)."""
    rgb = np.maximum(hwc[:, :, :3].astype(np.float32, copy=False), 0.0)
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    return np.log1p(luma).astype(np.float32, copy=False)


def _gaussian_blur_bchw(x: torch.Tensor, radius: float) -> torch.Tensor:
    r = max(0.5, float(radius))
    k = max(3, int(round(r * 3.0)) * 2 + 1)
    sigma = max(0.5, r)
    coords = torch.arange(k, dtype=torch.float32, device=x.device) - (k - 1) / 2.0
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d = g1d / g1d.sum()
    c = x.shape[1]
    pad = k // 2
    kx = g1d.view(1, 1, 1, k).expand(c, 1, 1, k)
    ky = g1d.view(1, 1, k, 1).expand(c, 1, k, 1)
    out = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), kx, groups=c)
    out = F.conv2d(F.pad(out, (0, 0, pad, pad), mode="reflect"), ky, groups=c)
    return out


class RealignToSourceC2C:
    """Sub-pixel alignment of AI-edited frames back onto the original source plate
    (eliminates diffusion zoom/shift pixel offset in MiniMax H3 / Flux / Qwen workflows).
    """

    CATEGORY = "C2C/Image"
    FUNCTION = "realign"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "empty_mask", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "edited": ("IMAGE", {"tooltip": "AI-edited image or video batch that drifted from source."}),
                "source": ("IMAGE", {"tooltip": "Original plate to align back onto."}),
                "method": (["ecc_affine", "ecc_euclidean", "ecc_translation", "phase_correlation", "ecc_homography"], {
                    "default": "ecc_affine",
                    "tooltip": "Sub-pixel registration solver. ecc_affine handles shift + zoom + rotation cleanly.",
                }),
                "max_shift_px": ("FLOAT", {"default": 32.0, "min": 1.0, "max": 256.0, "step": 1.0, "tooltip": "Reject outlier warps shifting further than this many pixels."}),
                "border_mode": (["source_fill", "edge_extend", "black"], {
                    "default": "source_fill",
                    "tooltip": "Fill pixels exposed at frame borders after alignment.",
                }),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves HDR > 1.0)."}),
            },
            "optional": {
                "edit_mask": ("MASK", {"tooltip": "Optional mask of the edited subject (excluded from alignment so untouched background anchors the warp)."}),
                "downscale_width": ("INT", {"default": 640, "min": 128, "max": 4096, "step": 64, "c2c_section": "Advanced", "tooltip": "Estimation width for fast registration on 2K/4K plates (warp always runs at full resolution)."}),
                "ecc_iterations": ("INT", {"default": 80, "min": 10, "max": 500, "step": 10, "c2c_section": "Advanced"}),
            },
        }

    def realign(
        self,
        edited: torch.Tensor,
        source: torch.Tensor,
        method: str = "ecc_affine",
        max_shift_px: float = 32.0,
        border_mode: str = "source_fill",
        clamp: bool = False,
        edit_mask: Optional[torch.Tensor] = None,
        downscale_width: int = 640,
        ecc_iterations: int = 80,
    ):
        if cv2 is None:
            raise RuntimeError("RealignToSourceC2C requires OpenCV (cv2).")

        ed_b, src_b = _match_batch(edited.float(), source.float())
        b, h, w, c = src_b.shape
        if ed_b.shape[1:3] != (h, w):
            ed_b = F.interpolate(ed_b.permute(0, 3, 1, 2), size=(h, w), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)

        m_b = _prep_mask(edit_mask, b, h, w, src_b.device)
        out_frames: List[np.ndarray] = []
        empty_masks: List[np.ndarray] = []
        lines: List[str] = []

        scale_est = min(1.0, float(downscale_width) / float(max(1, w)))
        est_w = max(32, int(round(w * scale_est)))
        est_h = max(32, int(round(h * scale_est)))
        inv_sx = float(w) / float(est_w)
        inv_sy = float(h) / float(est_h)

        ecc_map = {
            "ecc_translation": cv2.MOTION_TRANSLATION,
            "ecc_euclidean": cv2.MOTION_EUCLIDEAN,
            "ecc_affine": cv2.MOTION_AFFINE,
            "ecc_homography": cv2.MOTION_HOMOGRAPHY,
        }
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(ecc_iterations), 1e-5)

        for i in range(b):
            check_interrupt()
            ed_np = ed_b[i].detach().cpu().numpy().astype(np.float32)
            src_np = src_b[i].detach().cpu().numpy().astype(np.float32)

            src_g = _to_luma_f32(src_np)
            ed_g = _to_luma_f32(ed_np)
            if scale_est < 0.999:
                src_g_s = cv2.resize(src_g, (est_w, est_h), interpolation=cv2.INTER_AREA)
                ed_g_s = cv2.resize(ed_g, (est_w, est_h), interpolation=cv2.INTER_AREA)
            else:
                src_g_s, ed_g_s = src_g, ed_g

            input_mask = None
            if m_b is not None:
                # 255 where untouched background (edit_mask < 0.5)
                bg = (m_b[i].detach().cpu().numpy() < 0.5).astype(np.uint8) * 255
                if scale_est < 0.999:
                    bg = cv2.resize(bg, (est_w, est_h), interpolation=cv2.INTER_NEAREST)
                if bg.mean() > 10.0:
                    input_mask = bg

            dx = dy = rot_deg = 0.0
            scl = 1.0
            aligned = ed_np
            empty = np.zeros((h, w), dtype=np.float32)
            status = "ok"

            try:
                if method == "phase_correlation":
                    shift, _ = cv2.phaseCorrelate(ed_g_s.astype(np.float32), src_g_s.astype(np.float32))
                    dx, dy = float(shift[0]) * inv_sx, float(shift[1]) * inv_sy
                    if math.hypot(dx, dy) > max_shift_px:
                        status = f"clamped(>{max_shift_px}px)"
                        dx = dy = 0.0
                    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                    bmode = cv2.BORDER_REPLICATE if border_mode == "edge_extend" else cv2.BORDER_CONSTANT
                    aligned = cv2.warpAffine(ed_np, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=bmode)
                    valid = cv2.warpAffine(np.ones((h, w), dtype=np.float32), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                    empty = (valid < 0.99).astype(np.float32)
                else:
                    motion = ecc_map[method]
                    warp = np.eye(3, 3, dtype=np.float32) if motion == cv2.MOTION_HOMOGRAPHY else np.eye(2, 3, dtype=np.float32)
                    # findTransformECC finds warp mapping template (src) -> input (ed); with WARP_INVERSE_MAP we warp ed -> src
                    cv2.findTransformECC(src_g_s, ed_g_s, warp, motion, criteria, input_mask, 5)
                    if motion == cv2.MOTION_HOMOGRAPHY:
                        S = np.diag([1.0 / inv_sx, 1.0 / inv_sy, 1.0]).astype(np.float32)
                        S_inv = np.diag([inv_sx, inv_sy, 1.0]).astype(np.float32)
                        W_full = S_inv @ warp @ S
                        dx, dy = float(-W_full[0, 2]), float(-W_full[1, 2])
                        if math.hypot(dx, dy) <= max_shift_px:
                            bmode = cv2.BORDER_REPLICATE if border_mode == "edge_extend" else cv2.BORDER_CONSTANT
                            aligned = cv2.warpPerspective(ed_np, W_full, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=bmode)
                            valid = cv2.warpPerspective(np.ones((h, w), dtype=np.float32), W_full, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
                            empty = (valid < 0.99).astype(np.float32)
                        else:
                            status = f"rejected(>{max_shift_px}px)"
                    else:
                        W_full = warp.copy()
                        W_full[0, 2] *= inv_sx
                        W_full[1, 2] *= inv_sy
                        W_full[0, 1] *= inv_sx / inv_sy
                        W_full[1, 0] *= inv_sy / inv_sx
                        dx, dy = float(-W_full[0, 2]), float(-W_full[1, 2])
                        scl = float(math.hypot(W_full[0, 0], W_full[1, 0]))
                        rot_deg = float(math.degrees(math.atan2(W_full[1, 0], W_full[0, 0])))
                        if math.hypot(dx, dy) <= max_shift_px:
                            bmode = cv2.BORDER_REPLICATE if border_mode == "edge_extend" else cv2.BORDER_CONSTANT
                            aligned = cv2.warpAffine(ed_np, W_full, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=bmode)
                            valid = cv2.warpAffine(np.ones((h, w), dtype=np.float32), W_full, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
                            empty = (valid < 0.99).astype(np.float32)
                        else:
                            status = f"rejected(>{max_shift_px}px)"
            except Exception as exc:
                status = f"fallback({exc.__class__.__name__})"

            if border_mode == "source_fill" and empty.any():
                aligned = np.where(empty[:, :, None] > 0.5, src_np, aligned)
            if clamp:
                aligned = np.clip(aligned, 0.0, 1.0)
            out_frames.append(aligned.astype(np.float32, copy=False))
            empty_masks.append(empty)
            lines.append(f"f{i:04d}: dx={dx:+.2f}px dy={dy:+.2f}px scale={scl:.4f} rot={rot_deg:+.2f}deg [{status}]")

        out_t = torch.from_numpy(np.stack(out_frames, axis=0)).to(device=edited.device, dtype=torch.float32)
        mask_t = torch.from_numpy(np.stack(empty_masks, axis=0)).to(device=edited.device, dtype=torch.float32)
        return (out_t, mask_t, "\n".join(lines))


class KeepDetailC2C:
    """Frequency-separation / high-pass detail transfer from original plate onto AI-edited output
    (preserves skin pores, fabric weave, hair, and film grain without reintroducing color cast).
    """

    CATEGORY = "C2C/Image"
    FUNCTION = "keep_detail"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "edited": ("IMAGE", {"tooltip": "AI-edited image or video batch."}),
                "source": ("IMAGE", {"tooltip": "Original plate providing high-frequency detail."}),
                "mode": (["gaussian_highpass", "luma_highpass", "wavelet_2band"], {"default": "luma_highpass"}),
                "radius": ("FLOAT", {"default": 4.0, "min": 0.5, "max": 64.0, "step": 0.5, "tooltip": "Spatial detail cutoff radius in pixels (2-5 px for skin pores/grain, 8-16 px for fabric)."}),
                "strength": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 2.0, "step": 0.05}),
                "detail_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.25, "step": 0.005, "tooltip": "Soft-threshold tiny noise below this amplitude so flat skies stay clean."}),
                "linear_light": ("BOOLEAN", {"default": False, "tooltip": "Extract & add high-pass detail in linear light (sRGB^2.2) instead of display space."}),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves HDR > 1.0)."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional mask restricting detail transfer (white = transfer detail)."}),
            },
        }

    def keep_detail(
        self,
        edited: torch.Tensor,
        source: torch.Tensor,
        mode: str = "luma_highpass",
        radius: float = 4.0,
        strength: float = 0.65,
        detail_threshold: float = 0.0,
        linear_light: bool = False,
        clamp: bool = False,
        mask: Optional[torch.Tensor] = None,
    ):
        ed_b, src_b = _match_batch(edited.float(), source.float())
        b, h, w, c = ed_b.shape
        if src_b.shape[1:3] != (h, w):
            src_b = F.interpolate(src_b.permute(0, 3, 1, 2), size=(h, w), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)

        ed_x = ed_b.permute(0, 3, 1, 2).contiguous()
        src_x = src_b.permute(0, 3, 1, 2).contiguous()

        if linear_light:
            ed_work = torch.sign(ed_x) * (ed_x.abs().clamp_min(1e-7) ** 2.2)
            src_work = torch.sign(src_x) * (src_x.abs().clamp_min(1e-7) ** 2.2)
        else:
            ed_work, src_work = ed_x, src_x

        src_low = _gaussian_blur_bchw(src_work, radius)
        ed_low = _gaussian_blur_bchw(ed_work, radius)
        src_hi = src_work - src_low
        ed_hi = ed_work - ed_low

        if mode == "wavelet_2band":
            src_mid = _gaussian_blur_bchw(src_low, radius * 2.0)
            ed_mid = _gaussian_blur_bchw(ed_low, radius * 2.0)
            delta = (src_hi - ed_hi) + 0.5 * ((src_low - src_mid) - (ed_low - ed_mid))
        elif mode == "luma_highpass" and c >= 3:
            w_rgb = torch.tensor([0.2126, 0.7152, 0.0722], device=ed_x.device, dtype=torch.float32).view(1, 3, 1, 1)
            src_l = (src_hi[:, :3] * w_rgb).sum(dim=1, keepdim=True)
            ed_l = (ed_hi[:, :3] * w_rgb).sum(dim=1, keepdim=True)
            delta = (src_l - ed_l).expand_as(ed_work[:, :3])
            if c > 3:
                delta = torch.cat([delta, torch.zeros_like(ed_work[:, 3:])], dim=1)
        else:
            delta = src_hi - ed_hi

        if detail_threshold > 0.0:
            mag = delta.abs()
            delta = torch.sign(delta) * (mag - detail_threshold).clamp_min(0.0)

        out_work = ed_work + float(strength) * delta
        if linear_light:
            out_x = torch.sign(out_work) * (out_work.abs().clamp_min(1e-7) ** (1.0 / 2.2))
        else:
            out_x = out_work

        m_b = _prep_mask(mask, b, h, w, ed_x.device)
        if m_b is not None:
            m4 = m_b.unsqueeze(1)
            out_x = ed_x * (1.0 - m4) + out_x * m4

        out = out_x.permute(0, 2, 3, 1).contiguous()
        if clamp:
            out = out.clamp(0.0, 1.0)
        return (out,)


def _mkl_transfer_np(src_flat: np.ndarray, ref_flat: np.ndarray, apply_flat: np.ndarray) -> np.ndarray:
    """Monge-Kantorovich Linear (MKL) 3x3 optimal-transport color transfer (Pitie & Kokaram)."""
    mu_s = src_flat.mean(axis=0, keepdims=True)
    mu_r = ref_flat.mean(axis=0, keepdims=True)
    cov_s = np.cov((src_flat - mu_s).T) + np.eye(3, dtype=np.float64) * 1e-5
    cov_r = np.cov((ref_flat - mu_r).T) + np.eye(3, dtype=np.float64) * 1e-5

    evals_s, evecs_s = np.linalg.eigh(cov_s)
    evals_s = np.maximum(evals_s, 1e-6)
    sqrt_s = evecs_s @ np.diag(np.sqrt(evals_s)) @ evecs_s.T
    inv_sqrt_s = evecs_s @ np.diag(1.0 / np.sqrt(evals_s)) @ evecs_s.T

    mid = sqrt_s @ cov_r @ sqrt_s
    evals_m, evecs_m = np.linalg.eigh(mid)
    evals_m = np.maximum(evals_m, 1e-6)
    sqrt_mid = evecs_m @ np.diag(np.sqrt(evals_m)) @ evecs_m.T

    T = inv_sqrt_s @ sqrt_mid @ inv_sqrt_s
    return ((apply_flat - mu_s) @ T + mu_r).astype(np.float32)


def _hm_channel(src_ch: np.ndarray, ref_ch: np.ndarray, apply_ch: np.ndarray) -> np.ndarray:
    """Exact per-channel histogram matching via empirical CDF interpolation."""
    s_vals = np.sort(src_ch.ravel())
    r_vals = np.sort(ref_ch.ravel())
    q = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    s_q = np.quantile(s_vals, q)
    r_q = np.quantile(r_vals, q)
    return np.interp(apply_ch, s_q, r_q).astype(np.float32)


class ColorMatchC2C:
    """Production color transfer: Reinhard LAB, MKL optimal transport, Histogram Matching,
    and HDR-safe linear gain/offset with optional masked statistics and highlight protection.
    """

    CATEGORY = "C2C/Image"
    FUNCTION = "match_color"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target": ("IMAGE", {"tooltip": "Image/video to recolor."}),
                "reference": ("IMAGE", {"tooltip": "Reference plate providing the target color grade."}),
                "method": (["mkl", "reinhard_lab", "hm", "linear_gain_offset"], {
                    "default": "mkl",
                    "tooltip": "mkl: optimal 3x3 transport; reinhard_lab: LAB mean/std; hm: histogram match; linear_gain_offset: HDR >1.0 safe.",
                }),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "mask_region": (["all", "inside_mask", "outside_mask"], {
                    "default": "all",
                    "tooltip": "Which pixels to sample for color statistics when mask is connected.",
                }),
                "preserve_highlights": ("BOOLEAN", {"default": True, "tooltip": "Soft-rolloff color shift on specular highlights above 0.85."}),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves HDR > 1.0)."}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    def match_color(
        self,
        target: torch.Tensor,
        reference: torch.Tensor,
        method: str = "mkl",
        strength: float = 1.0,
        mask_region: str = "all",
        preserve_highlights: bool = True,
        clamp: bool = False,
        mask: Optional[torch.Tensor] = None,
    ):
        tgt_b, ref_b = _match_batch(target.float(), reference.float())
        b, h, w, c = tgt_b.shape
        m_b = _prep_mask(mask, b, h, w, tgt_b.device)
        out_frames: List[np.ndarray] = []

        for i in range(b):
            check_interrupt()
            t_np = tgt_b[i].detach().cpu().numpy().astype(np.float32)
            r_np = ref_b[i].detach().cpu().numpy().astype(np.float32)
            t_rgb = t_np[:, :, :3]
            r_rgb = r_np[:, :, :3]

            sel = None
            if m_b is not None and mask_region != "all":
                m_np = m_b[i].detach().cpu().numpy()
                sel = (m_np >= 0.5) if mask_region == "inside_mask" else (m_np < 0.5)
                if sel.sum() < 16:
                    sel = None

            t_sample = t_rgb[sel].reshape(-1, 3) if sel is not None else t_rgb.reshape(-1, 3)
            if sel is not None and r_rgb.shape[:2] == sel.shape:
                r_sample = r_rgb[sel].reshape(-1, 3)
            else:
                r_sample = r_rgb.reshape(-1, 3)

            if method == "linear_gain_offset":
                mu_t = t_sample.mean(axis=0, keepdims=True)
                sd_t = t_sample.std(axis=0, keepdims=True) + 1e-5
                mu_r = r_sample.mean(axis=0, keepdims=True)
                sd_r = r_sample.std(axis=0, keepdims=True) + 1e-5
                matched = ((t_rgb.reshape(-1, 3) - mu_t) * (sd_r / sd_t) + mu_r).reshape(h, w, 3)
            elif method == "mkl":
                matched = _mkl_transfer_np(t_sample.astype(np.float64), r_sample.astype(np.float64), t_rgb.reshape(-1, 3).astype(np.float64)).reshape(h, w, 3)
            elif method == "reinhard_lab" and cv2 is not None:
                t_lab = cv2.cvtColor(np.clip(t_rgb, 0.0, 1.0), cv2.COLOR_RGB2LAB)
                r_lab = cv2.cvtColor(np.clip(r_rgb, 0.0, 1.0), cv2.COLOR_RGB2LAB)
                ts_lab = t_lab[sel].reshape(-1, 3) if sel is not None else t_lab.reshape(-1, 3)
                rs_lab = r_lab[sel].reshape(-1, 3) if (sel is not None and r_lab.shape[:2] == sel.shape) else r_lab.reshape(-1, 3)
                mu_t, sd_t = ts_lab.mean(axis=0), ts_lab.std(axis=0) + 1e-5
                mu_r, sd_r = rs_lab.mean(axis=0), rs_lab.std(axis=0) + 1e-5
                out_lab = (t_lab - mu_t) * (sd_r / sd_t) + mu_r
                matched = cv2.cvtColor(out_lab.astype(np.float32), cv2.COLOR_LAB2RGB)
            elif method == "hm":
                matched = np.stack([
                    _hm_channel(t_sample[:, ch], r_sample[:, ch], t_rgb[:, :, ch]) for ch in range(3)
                ], axis=2)
            else:
                mu_t, sd_t = t_sample.mean(axis=0), t_sample.std(axis=0) + 1e-5
                mu_r, sd_r = r_sample.mean(axis=0), r_sample.std(axis=0) + 1e-5
                matched = (t_rgb - mu_t) * (sd_r / sd_t) + mu_r

            eff_strength = float(strength)
            if preserve_highlights:
                luma = 0.2126 * t_rgb[:, :, 0] + 0.7152 * t_rgb[:, :, 1] + 0.0722 * t_rgb[:, :, 2]
                hi_weight = 1.0 - np.clip((luma - 0.85) / 0.35, 0.0, 1.0)
                w_map = (eff_strength * hi_weight)[:, :, None]
            else:
                w_map = eff_strength

            res_rgb = t_rgb * (1.0 - w_map) + matched * w_map
            if clamp:
                res_rgb = np.clip(res_rgb, 0.0, 1.0)
            if c > 3:
                res_full = np.concatenate([res_rgb, t_np[:, :, 3:]], axis=2)
            else:
                res_full = res_rgb
            out_frames.append(res_full.astype(np.float32, copy=False))

        out_t = torch.from_numpy(np.stack(out_frames, axis=0)).to(device=target.device, dtype=torch.float32)
        return (out_t,)


class ImageToolboxC2C:
    """Compact HDR-safe multi-op image utility (exposure EV, lift/gamma/gain, contrast,
    saturation, sharpen, denoise, flip/rotate-90, and batch split).
    """

    CATEGORY = "C2C/Image"
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "rest")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "exposure_ev": ("FLOAT", {"default": 0.0, "min": -8.0, "max": 8.0, "step": 0.1}),
                "lift": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01}),
                "gamma": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.02}),
                "gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.02}),
                "contrast": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.02}),
                "saturation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.02}),
                "sharpen": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "flip": (["none", "horizontal", "vertical", "both"], {"default": "none"}),
                "rotate_90": (["0", "90", "180", "270"], {"default": "0"}),
                "batch_split_at": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1, "tooltip": "0 = no split. >0 outputs first N frames on 'images' and remaining frames on 'rest'."}),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves HDR > 1.0)."}),
            },
        }

    def process(
        self,
        images: torch.Tensor,
        exposure_ev: float = 0.0,
        lift: float = 0.0,
        gamma: float = 1.0,
        gain: float = 1.0,
        contrast: float = 1.0,
        saturation: float = 1.0,
        sharpen: float = 0.0,
        denoise: float = 0.0,
        flip: str = "none",
        rotate_90: str = "0",
        batch_split_at: int = 0,
        clamp: bool = False,
    ):
        x = images.float()
        rgb = x[:, :, :, :3]

        if abs(exposure_ev) > 1e-6:
            rgb = rgb * (2.0 ** float(exposure_ev))
        if abs(gain - 1.0) > 1e-6 or abs(lift) > 1e-6:
            rgb = rgb * float(gain) + float(lift)
        if abs(gamma - 1.0) > 1e-6:
            inv_g = 1.0 / max(1e-4, float(gamma))
            rgb = torch.sign(rgb) * (rgb.abs().clamp_min(1e-7) ** inv_g)
        if abs(contrast - 1.0) > 1e-6:
            rgb = (rgb - 0.5) * float(contrast) + 0.5
        if abs(saturation - 1.0) > 1e-6:
            luma = 0.2126 * rgb[:, :, :, 0:1] + 0.7152 * rgb[:, :, :, 1:2] + 0.0722 * rgb[:, :, :, 2:3]
            rgb = luma + (rgb - luma) * float(saturation)

        if sharpen > 1e-5 or denoise > 1e-5:
            bchw = rgb.permute(0, 3, 1, 2).contiguous()
            if denoise > 1e-5:
                blurred = _gaussian_blur_bchw(bchw, 1.0 + 2.0 * float(denoise))
                bchw = bchw * (1.0 - float(denoise) * 0.65) + blurred * (float(denoise) * 0.65)
            if sharpen > 1e-5:
                low = _gaussian_blur_bchw(bchw, 1.5)
                bchw = bchw + float(sharpen) * (bchw - low)
            rgb = bchw.permute(0, 2, 3, 1).contiguous()

        out = torch.cat([rgb, x[:, :, :, 3:]], dim=-1) if x.shape[-1] > 3 else rgb

        if flip == "horizontal":
            out = torch.flip(out, dims=[2])
        elif flip == "vertical":
            out = torch.flip(out, dims=[1])
        elif flip == "both":
            out = torch.flip(out, dims=[1, 2])

        k_rot = {"0": 0, "90": 1, "180": 2, "270": 3}.get(str(rotate_90), 0)
        if k_rot:
            out = torch.rot90(out, k=k_rot, dims=[1, 2]).contiguous()

        if clamp:
            out = out.clamp(0.0, 1.0)

        split = int(batch_split_at or 0)
        if split > 0 and split < out.shape[0]:
            return (out[:split].contiguous(), out[split:].contiguous())
        return (out.contiguous(), out[:0].contiguous() if out.shape[0] == 0 else out[-1:].contiguous())


NODE_CLASS_MAPPINGS = {
    "RealignToSourceC2C": RealignToSourceC2C,
    "KeepDetailC2C": KeepDetailC2C,
    "ColorMatchC2C": ColorMatchC2C,
    "ImageToolboxC2C": ImageToolboxC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RealignToSourceC2C": "Realign to Source (C2C)",
    "KeepDetailC2C": "Keep Detail (C2C)",
    "ColorMatchC2C": "Color Match (C2C)",
    "ImageToolboxC2C": "Image Toolbox (C2C)",
}
