"""
LatentMaskOpsC2C — Universal Protect-Aware Latent Mask Ops for any diffusion model
(MiniMax H3 32px/4-5t, Wan 8px/4t, LTX 32px/8t, Flux/SDXL/Qwen 8px/1t, Auto from LATENT).

All math is strictly 32-bit float (zero 8-bit truncation). Preserves subtracted elements
(ornaments, necklaces, eyes, holdouts) at latent token resolution so 32x32 or 8x8 pooling
never smears over subtracted regions, while outputting a matching 32-bit pixel `comp_mask`.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from comfy.nested_tensor import NestedTensor as _NestedTensor
except Exception:
    _NestedTensor = None

H3_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

MODEL_PRESETS = [
    "auto (from LATENT)",
    "MiniMax H3 (32px, 4-5t)",
    "Wan 2.1 / 2.2 (8px, 4t)",
    "LTX-Video / LTX-2 (32px, 8t)",
    "Flux / SDXL / Qwen / SD3 (8px, 1t)",
    "Custom (manual stride)",
]

POOLING_MODES = [
    "protect_priority",
    "soft_coverage",
    "conservative",
    "aggressive",
    "erode_then_coverage",
]

TEMPORAL_MODES = [
    "protect_priority",
    "mean",
    "min",
    "max",
]


def _norm_mask_bhw(mask: torch.Tensor) -> torch.Tensor:
    m = mask.detach().float()
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 4:
        m = m.mean(dim=-1) if m.shape[-1] in (1, 3, 4) else m.mean(dim=1)
    if m.ndim != 3:
        raise ValueError(f"LatentMaskOpsC2C: expected MASK [B,H,W] or [H,W], got {tuple(m.shape)}")
    return m.clamp(0.0, 1.0)


def _morph_2d(m_bhw: torch.Tensor, radius: int) -> torch.Tensor:
    """Exact 32-bit float circular/box dilate (radius > 0) or erode (radius < 0)."""
    r = int(radius)
    if r == 0:
        return m_bhw
    k = 2 * abs(r) + 1
    x = m_bhw.unsqueeze(1)
    if r > 0:
        out = F.max_pool2d(x, kernel_size=k, stride=1, padding=r)
    else:
        out = -F.max_pool2d(-x, kernel_size=k, stride=1, padding=abs(r))
    return out.squeeze(1).clamp(0.0, 1.0)


def _gaussian_blur_2d(m_bhw: torch.Tensor, radius: float) -> torch.Tensor:
    """Separable 32-bit float Gaussian blur (zero 8-bit)."""
    r = float(radius)
    if r <= 0.05:
        return m_bhw
    sigma = max(0.3, r / 2.0)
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


def _detect_interior_holes(m_bhw: torch.Tensor, thresh: float = 0.5) -> torch.Tensor:
    """Find enclosed background islands (holes) inside `mask` (e.g. subtracted ornaments/beads) in 32-bit float."""
    try:
        from scipy import ndimage
        import numpy as np
        arr = (m_bhw.detach().cpu().numpy() >= thresh)
        out = np.zeros_like(arr, dtype=np.float32)
        for b in range(arr.shape[0]):
            filled = ndimage.binary_fill_holes(arr[b])
            holes = filled & (~arr[b])
            out[b] = holes.astype(np.float32)
        return torch.from_numpy(out).to(device=m_bhw.device, dtype=torch.float32)
    except Exception:
        return torch.zeros_like(m_bhw)


def _fill_holes_bhw(m_bhw: torch.Tensor, thresh: float = 0.5) -> torch.Tensor:
    holes = _detect_interior_holes(m_bhw, thresh=thresh)
    return torch.maximum(m_bhw, holes)


def _unpack_latent(latent: Optional[Dict[str, Any]]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], bool]:
    """Return (video_or_img_tensor, audio_tensor_or_none, is_av_nested)."""
    if not isinstance(latent, dict) or "samples" not in latent:
        return None, None, False
    s = latent["samples"]
    if isinstance(s, torch.Tensor):
        return s, None, False
    if hasattr(s, "unbind"):
        parts = list(s.unbind())
        if len(parts) >= 2:
            return parts[0], parts[1], True
        if len(parts) == 1:
            return parts[0], None, False
    if isinstance(s, (list, tuple)) and len(s) >= 2:
        return s[0], s[1], True
    return None, None, False


def _temporal_groups(B: int, target_t: Optional[int], preset: str, custom_t: int) -> List[Tuple[int, int]]:
    """Build [(start_frame, end_frame)] temporal spans for each latent step."""
    if B <= 1:
        return [(0, 1)]
    if target_t is not None and target_t >= 1:
        if target_t == B:
            return [(i, i + 1) for i in range(B)]
        # Check exact H3 5-step pattern
        h3_lens = [H3_FRAME_PER_TOKEN[k % 5] for k in range(target_t)]
        if sum(h3_lens) == B:
            groups, acc = [], 0
            for ln in h3_lens:
                groups.append((acc, acc + ln))
                acc += ln
            return groups
        # Check 1 + stride*(t-1) pattern (Wan 4t / LTX 8t)
        if target_t > 1 and (B - 1) % (target_t - 1) == 0:
            st = (B - 1) // (target_t - 1)
            groups = [(0, 1)]
            acc = 1
            for _ in range(target_t - 1):
                groups.append((acc, min(B, acc + st)))
                acc += st
            return groups
        # General proportional grouping
        groups = []
        for k in range(target_t):
            f0 = int(round(k * B / target_t))
            f1 = max(f0 + 1, int(round((k + 1) * B / target_t)))
            groups.append((min(f0, B - 1), min(f1, B)))
        return groups

    # No target_t from latent: derive from preset
    if "MiniMax H3" in preset:
        groups, acc, k = [], 0, 0
        while acc < B:
            ln = H3_FRAME_PER_TOKEN[k % 5]
            groups.append((acc, min(B, acc + ln)))
            acc += ln
            k += 1
        return groups
    if "Wan" in preset:
        st = 4
    elif "LTX" in preset:
        st = 8
    elif "Flux" in preset:
        return [(i, i + 1) for i in range(B)]
    else:
        st = max(1, int(custom_t))
    if st <= 1:
        return [(i, i + 1) for i in range(B)]
    groups = [(0, 1)]
    acc = 1
    while acc < B:
        groups.append((acc, min(B, acc + st)))
        acc += st
    return groups


def _spatial_pool(m_bhw: torch.Tensor, lh: int, lw: int, mode: str) -> torch.Tensor:
    """Pool [B, H, W] -> [B, lh, lw] in pure 32-bit float."""
    x = m_bhw.unsqueeze(1)
    if (x.shape[2], x.shape[3]) == (lh, lw):
        return m_bhw
    if mode == "max":
        return F.adaptive_max_pool2d(x, (lh, lw)).squeeze(1)
    if mode == "min":
        return (-F.adaptive_max_pool2d(-x, (lh, lw))).squeeze(1)
    # "mean" / area coverage (exact pixel fraction inside each block)
    return F.adaptive_avg_pool2d(x, (lh, lw)).squeeze(1)


def _reduce_temporal(seq_bhw: torch.Tensor, groups: List[Tuple[int, int]], mode: str) -> torch.Tensor:
    """Reduce [B, lh, lw] -> [T, lh, lw] over temporal groups."""
    out = []
    for f0, f1 in groups:
        sl = seq_bhw[f0:f1]
        if sl.shape[0] == 1:
            out.append(sl[0])
        elif mode == "max":
            out.append(sl.max(dim=0).values)
        elif mode == "min":
            out.append(sl.min(dim=0).values)
        else:
            out.append(sl.mean(dim=0))
    return torch.stack(out, dim=0)


def reduce_to_latent_mask(
    mask_bhw: torch.Tensor,
    protect_bhw: Optional[torch.Tensor],
    *,
    lh: int,
    lw: int,
    groups: List[Tuple[int, int]],
    pooling_mode: str = "protect_priority",
    temporal_mode: str = "protect_priority",
    protect_threshold: float = 0.15,
    protect_strength: float = 1.0,
    erode_px: int = 0,
    min_denoise: float = 0.0,
    max_denoise: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Core protect-aware 32-bit float spatial+temporal latent mask reducer.

    Returns (latent_mask [T, lh, lw], protect_latent_mask [T, lh, lw], stats dict).
    """
    m = mask_bhw.float().clamp(0.0, 1.0)
    prot = protect_bhw.float().clamp(0.0, 1.0) if protect_bhw is not None else torch.zeros_like(m)
    has_prot = bool((prot > 1e-4).any())

    if pooling_mode == "erode_then_coverage":
        r = max(1, abs(int(erode_px))) if erode_px != 0 else 4
        m = _morph_2d(m, -r)
        if has_prot:
            m = m * (1.0 - _morph_2d(prot, r))

    # Spatial pooling per frame
    if pooling_mode == "conservative":
        sp_edit = _spatial_pool(m, lh, lw, "min")
        sp_prot = _spatial_pool(prot, lh, lw, "max") if has_prot else torch.zeros_like(sp_edit)
    elif pooling_mode == "aggressive":
        sp_edit = _spatial_pool(m, lh, lw, "max")
        sp_prot = _spatial_pool(prot, lh, lw, "mean") if has_prot else torch.zeros_like(sp_edit)
    elif pooling_mode in ("soft_coverage", "erode_then_coverage"):
        sp_edit = _spatial_pool(m, lh, lw, "mean")
        sp_prot = _spatial_pool(prot, lh, lw, "mean") if has_prot else torch.zeros_like(sp_edit)
    else:
        # protect_priority: full area coverage for edit, plus exact area fraction for protect
        sp_edit_max = _spatial_pool(m, lh, lw, "max")
        sp_edit_avg = _spatial_pool(m, lh, lw, "mean")
        # Pure edit tokens keep strong coverage; border tokens follow smooth area coverage
        sp_edit = torch.where(sp_edit_avg >= 0.85, sp_edit_max, sp_edit_avg)
        sp_prot = _spatial_pool(prot, lh, lw, "mean") if has_prot else torch.zeros_like(sp_edit)

    # Temporal pooling
    t_edit_mode = "mean" if temporal_mode == "protect_priority" else temporal_mode
    t_edit = _reduce_temporal(sp_edit, groups, t_edit_mode)
    t_prot = _reduce_temporal(sp_prot, groups, "max" if temporal_mode in ("protect_priority", "max") else temporal_mode)

    # Apply protect_priority / protect subtraction at latent token level
    p_thr = float(max(0.01, min(0.99, protect_threshold)))
    p_str = float(max(0.0, min(1.0, protect_strength)))
    saved_tokens = 0
    if has_prot and p_str > 0.0:
        if pooling_mode == "protect_priority":
            # Any token where protect_cov >= protect_threshold is locked to (1 - p_str) * 0 (hard 0 at p_str=1.0),
            # while tokens with trace protect_cov < p_thr are softly damped proportionally.
            hard_prot = t_prot >= p_thr
            saved_tokens = int(((t_edit > 0.05) & hard_prot).sum().item())
            soft_damp = (1.0 - p_str * (t_prot / p_thr).clamp(0.0, 1.0)).clamp(0.0, 1.0)
            lat_m = torch.where(hard_prot, t_edit * (1.0 - p_str), t_edit * soft_damp)
        else:
            saved_tokens = int(((t_edit > 0.05) & (t_prot >= p_thr)).sum().item())
            lat_m = (t_edit * (1.0 - p_str * (t_prot / max(p_thr, 1e-4)).clamp(0.0, 1.0))).clamp(0.0, 1.0)
    else:
        lat_m = t_edit.clamp(0.0, 1.0)

    # Remap [0, 1] -> [min_denoise, max_denoise]
    lo = float(max(0.0, min(1.0, min_denoise)))
    hi = float(max(lo, min(1.0, max_denoise)))
    if lo > 0.0 or hi < 1.0:
        lat_m = lo + lat_m * (hi - lo)

    stats = {
        "grid": [int(lat_m.shape[0]), int(lh), int(lw)],
        "pooling_mode": pooling_mode,
        "temporal_mode": temporal_mode,
        "edit_tokens_pct": round(float((lat_m > 0.05).float().mean().item()) * 100.0, 2),
        "protected_tokens_saved": saved_tokens,
        "mean_denoise": round(float(lat_m.mean().item()), 4),
    }
    return lat_m.clamp(0.0, 1.0), t_prot.clamp(0.0, 1.0), stats


class LatentMaskOpsC2C:
    """Universal Protect-Aware Latent Mask Ops (replaces NKD Mask Ops + MVEx latent mask for ANY model)."""

    CATEGORY = "C2C/Masks"
    FUNCTION = "execute"
    RETURN_TYPES = ("LATENT", "MASK", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("latent", "latent_mask", "comp_mask", "protect_latent_mask", "report")
    OUTPUT_TOOLTIPS = (
        "Input LATENT with protect-aware noise_mask attached (supports both standard latents and H3 AV NestedTensor latents).",
        "32-bit float MASK at exact latent grid resolution [T, h, w] (subtracted ornaments protected from 32px/8px bleed).",
        "32-bit float full-resolution pixel compositing mask [B, H, W] (feathered edit mask minus protect_mask).",
        "32-bit float visualization of protected latent tokens [T, h, w] (1.0 = ornament/holdout token locked).",
        "JSON report: latent grid, pooling mode, % active tokens, protected tokens saved from bleed.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK", {"tooltip": "Primary edit / subject mask (B,H,W 16/32-bit float)."}),
                "model_preset": (MODEL_PRESETS, {
                    "default": "auto (from LATENT)",
                    "tooltip": "Target diffusion model grid. 'auto (from LATENT)' reads exact T, h, w from the connected LATENT.",
                }),
                "pooling_mode": (POOLING_MODES, {
                    "default": "protect_priority",
                    "tooltip": "protect_priority = locks tokens overlapping protect_mask to 0 (prevents ornament bleed); "
                               "soft_coverage = exact area % per token; conservative = min pooling (zero bleed); "
                               "aggressive = max pooling; erode_then_coverage = erodes away from protect_mask first.",
                }),
                "temporal_mode": (TEMPORAL_MODES, {
                    "default": "protect_priority",
                    "tooltip": "How frames inside each temporal latent group (4t / 5t / 8t) are combined.",
                }),
                "protect_threshold": ("FLOAT", {
                    "default": 0.15, "min": 0.01, "max": 0.95, "step": 0.01,
                    "tooltip": "Fraction of a latent token (e.g. 0.15 = 15% of a 32x32 block) covered by protect_mask that locks the token.",
                }),
                "protect_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "1.0 = hard-lock protected ornament tokens to 0.0 denoise; 0.5 = 50% damped.",
                }),
                "auto_detect_holes": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "When ON, interior holes cut out of `mask` (e.g. necklaces/beads) are automatically added to protect_mask.",
                }),
                "expand_px": ("INT", {
                    "default": 0, "min": -64, "max": 64, "step": 1,
                    "tooltip": "Pixel-space expand (+) or erode (-) applied before pooling (respects protect_mask).",
                }),
                "feather_px": ("FLOAT", {
                    "default": 4.0, "min": 0.0, "max": 64.0, "step": 0.5,
                    "tooltip": "32-bit float Gaussian feather applied to the pixel-space comp_mask output.",
                }),
                "fill_holes": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Fill interior holes in `mask` before pooling (leave OFF when you want subtracted ornaments preserved!).",
                }),
                "min_denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "max_denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "custom_spatial_stride": ("INT", {"default": 8, "min": 1, "max": 64, "step": 1}),
                "custom_temporal_stride": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1}),
            },
            "optional": {
                "protect_mask": ("MASK", {
                    "tooltip": "Subtracted ornaments / holdout mask (wire MaskOpsMEC.cut_mask here!). Locked out of latent denoise.",
                }),
                "latent": ("LATENT", {
                    "tooltip": "Optional target LATENT (standard or H3 AV NestedTensor). Auto-detects exact T, h, w and attaches noise_mask.",
                }),
            },
        }

    def execute(
        self,
        mask: torch.Tensor,
        model_preset: str = "auto (from LATENT)",
        pooling_mode: str = "protect_priority",
        temporal_mode: str = "protect_priority",
        protect_threshold: float = 0.15,
        protect_strength: float = 1.0,
        auto_detect_holes: bool = True,
        expand_px: int = 0,
        feather_px: float = 4.0,
        fill_holes: bool = False,
        min_denoise: float = 0.0,
        max_denoise: float = 1.0,
        custom_spatial_stride: int = 8,
        custom_temporal_stride: int = 1,
        protect_mask: Optional[torch.Tensor] = None,
        latent: Optional[Dict[str, Any]] = None,
    ):
        m = _norm_mask_bhw(mask)
        B, H, W = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])

        prot = torch.zeros_like(m)
        if protect_mask is not None:
            pm = _norm_mask_bhw(protect_mask)
            if pm.shape[0] == 1 and B > 1:
                pm = pm.expand(B, -1, -1)
            elif pm.shape[0] != B:
                pm = pm[:B] if pm.shape[0] > B else torch.cat([pm, pm[-1:].expand(B - pm.shape[0], -1, -1)], dim=0)
            if tuple(pm.shape[1:]) != (H, W):
                pm = F.interpolate(pm.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
            prot = torch.maximum(prot, pm.to(device=m.device))

        if auto_detect_holes and not fill_holes:
            holes = _detect_interior_holes(m)
            prot = torch.maximum(prot, holes)

        if fill_holes:
            m = _fill_holes_bhw(m)

        # Build pixel-space comp_mask (32-bit float, feathered, with protect_mask hard-subtracted)
        m_work = _morph_2d(m, int(expand_px)) if int(expand_px) != 0 else m
        if bool((prot > 1e-4).any()):
            m_work = (m_work * (1.0 - prot)).clamp(0.0, 1.0)
        comp_mask = _gaussian_blur_2d(m_work, float(feather_px))
        if bool((prot > 1e-4).any()):
            comp_mask = (comp_mask * (1.0 - prot)).clamp(0.0, 1.0)

        # Resolve latent grid dims
        vid_lat, aud_lat, is_av = _unpack_latent(latent)
        target_t: Optional[int] = None
        if vid_lat is not None:
            if vid_lat.ndim == 5:
                _, _, target_t, lh, lw = [int(x) for x in vid_lat.shape]
            elif vid_lat.ndim == 4:
                target_t, lh, lw = int(vid_lat.shape[0]), int(vid_lat.shape[2]), int(vid_lat.shape[3])
            else:
                lh, lw = max(1, H // 8), max(1, W // 8)
        else:
            if "MiniMax H3" in model_preset or "LTX" in model_preset:
                stride = 32
            elif "Custom" in model_preset:
                stride = max(1, int(custom_spatial_stride))
            else:
                stride = 8
            lh, lw = max(1, (H + stride - 1) // stride), max(1, (W + stride - 1) // stride)

        groups = _temporal_groups(B, target_t, model_preset, int(custom_temporal_stride))
        lat_mask, prot_lat_mask, stats = reduce_to_latent_mask(
            m_work, prot,
            lh=lh, lw=lw, groups=groups,
            pooling_mode=str(pooling_mode),
            temporal_mode=str(temporal_mode),
            protect_threshold=float(protect_threshold),
            protect_strength=float(protect_strength),
            erode_px=abs(int(expand_px)) if int(expand_px) < 0 else 4,
            min_denoise=float(min_denoise),
            max_denoise=float(max_denoise),
        )
        stats["preset"] = model_preset
        stats["input_shape"] = [B, H, W]
        stats["auto_detect_holes"] = bool(auto_detect_holes)

        # Attach noise_mask to cloned LATENT if provided
        if isinstance(latent, dict) and "samples" in latent:
            out_latent = {k: v for k, v in latent.items() if k != "noise_mask"}
            if is_av and vid_lat is not None and aud_lat is not None and _NestedTensor is not None:
                v_nm = lat_mask[None, None].to(device=vid_lat.device, dtype=vid_lat.dtype)
                # Preserve existing audio noise_mask if present, else keep audio locked (0.0) or match shape
                existing_nm = latent.get("noise_mask")
                a_nm = None
                if existing_nm is not None and hasattr(existing_nm, "unbind"):
                    ep = list(existing_nm.unbind())
                    if len(ep) >= 2:
                        a_nm = ep[1]
                if a_nm is None:
                    a_nm = torch.zeros((int(aud_lat.shape[0]), 1, int(aud_lat.shape[2]), int(aud_lat.shape[3])),
                                       device=aud_lat.device, dtype=aud_lat.dtype)
                out_latent["noise_mask"] = _NestedTensor((v_nm, a_nm))
                stats["attached_to_latent"] = "H3 AV NestedTensor"
            elif vid_lat is not None:
                if vid_lat.ndim == 5:
                    out_latent["noise_mask"] = lat_mask[None, None].to(device=vid_lat.device, dtype=vid_lat.dtype)
                else:
                    out_latent["noise_mask"] = lat_mask[:, None].to(device=vid_lat.device, dtype=vid_lat.dtype)
                stats["attached_to_latent"] = "standard LATENT"
        else:
            out_latent = {"samples": torch.zeros((1, 4, int(lat_mask.shape[0]), lh, lw), dtype=torch.float32),
                          "noise_mask": lat_mask[None, None]}
            stats["attached_to_latent"] = "placeholder (no LATENT wired)"

        return (out_latent, lat_mask.cpu(), comp_mask.cpu(), prot_lat_mask.cpu(), json.dumps(stats))


NODE_CLASS_MAPPINGS = {
    "LatentMaskOpsC2C": LatentMaskOpsC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LatentMaskOpsC2C": "Latent Mask Ops (C2C)",
}
