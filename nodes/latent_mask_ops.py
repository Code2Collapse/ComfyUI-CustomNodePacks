"""
LatentMaskOpsC2C — Universal NKD-Grade GPU Mask Ops + Protect-Aware Latent Mask Reducer
for ALL video & image diffusion models (MiniMax H3, Wan 2.1/2.2, LTX-Video/LTX-2, Hunyuan,
CogVideoX, Flux, SDXL, Qwen, SD3, or any model via connected VAE + MODEL / LATENT).

Fixed non-destructive 32-bit float GPU pass order (anything at 0 is skipped):
  1. Clean:     Invert -> Black/White Point -> Despeckle -> Fill Holes -> Close Gaps
  2. Stabilize: Temporal Expand -> Temporal Smooth
  3. Shape:     Expand/Contract -> Protect Subtraction -> Blockify / Latent Grid Reduction
  4. Soften:    Feather -> Edge Low/High Band Remap (pure 0 and pure 1 untouched)

Zero 8-bit truncation anywhere. Preserves subtracted ornaments/holdouts (`protect_mask`
or `auto_detect_holes`) at latent token resolution so 32x32 / 8x8 pooling never smears them.
"""
from __future__ import annotations

import contextlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from comfy import model_management as _mm
except Exception:
    _mm = None

try:
    from comfy.nested_tensor import NestedTensor as _NestedTensor
except Exception:
    _NestedTensor = None

H3_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

MODEL_PRESETS = [
    "auto (from VAE/MODEL/LATENT)",
    "MiniMax H3 (32px, 1,4,4,4,4)",
    "Wan 2.1 / 2.2 (8px, 4t)",
    "LTX-Video / LTX-2 (32px, 8t)",
    "HunyuanVideo (8px, 4t)",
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

SMALL_DETAIL_MODES = [
    "subtoken_hybrid (VFX comp)",
    "any_pixel_lock (latent lock)",
    "area_mean (legacy)",
]


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731


# L9.656: pixels per tensor on the compute device at once (16 frames of 1080p). Long clips stay in CPU RAM.
_CHUNK_PIXELS = 33_554_432


def _spans(total: int, unit_pixels: int) -> List[Tuple[int, int]]:
    """Split `total` frames (or rows) of `unit_pixels` pixels each into spans within the pixel budget."""
    n = max(1, _CHUNK_PIXELS // max(1, int(unit_pixels)))
    return [(i, min(total, i + n)) for i in range(0, total, n)]


def _over_rows(fn, m_bhw: torch.Tensor, radius: int, dev: torch.device) -> torch.Tensor:
    """Run a temporal op that needs every frame in row strips: each pixel's time line is independent."""
    B, H, W = (int(x) for x in m_bhw.shape)
    out = torch.empty_like(m_bhw)
    for y0, y1 in _spans(H, B * W):
        out[:, y0:y1] = fn(m_bhw[:, y0:y1].to(dev), radius)
    return out


def _any_protect(prot: Optional[torch.Tensor]) -> bool:
    return prot is not None and any(bool((f > 1e-4).any()) for f in prot)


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
    """Exact 32-bit float GPU dilate (radius > 0) or erode (radius < 0)."""
    r = int(radius)
    if r == 0:
        return m_bhw
    p = abs(r)
    k = 2 * p + 1
    x = m_bhw.unsqueeze(1)
    # L9.656: separable square max pool (row then column pass) = the k x k pool bit for bit, O(k) per pixel.
    if r < 0:
        x = -x
    out = F.max_pool2d(x, kernel_size=(1, k), stride=1, padding=(0, p))
    out = F.max_pool2d(out, kernel_size=(k, 1), stride=1, padding=(p, 0))
    if r < 0:
        out = -out
    return out.squeeze(1).clamp(0.0, 1.0)


def _despeckle_2d(m_bhw: torch.Tensor, radius: int) -> torch.Tensor:
    """Morphological opening (erode then dilate) in 32-bit float: removes isolated specks without growing mask."""
    r = abs(int(radius))
    if r <= 0:
        return m_bhw
    return _morph_2d(_morph_2d(m_bhw, -r), r)


def _close_gaps_2d(m_bhw: torch.Tensor, radius: int) -> torch.Tensor:
    """Morphological closing (dilate then erode) in 32-bit float: bridges cracks/notches without growing mask."""
    r = abs(int(radius))
    if r <= 0:
        return m_bhw
    return _morph_2d(_morph_2d(m_bhw, r), -r)


def _temporal_expand(m_bhw: torch.Tensor, radius: int) -> torch.Tensor:
    """Each frame covers max over [t - r, t + r] in 32-bit float."""
    r = abs(int(radius))
    B = int(m_bhw.shape[0])
    if r <= 0 or B <= 1:
        return m_bhw
    H, W = int(m_bhw.shape[1]), int(m_bhw.shape[2])
    x = m_bhw.reshape(B, H * W).transpose(0, 1).unsqueeze(1)  # [HW, 1, B]
    x = F.pad(x, (r, r), mode="replicate")
    x = F.max_pool1d(x, kernel_size=2 * r + 1, stride=1)
    return x.squeeze(1).transpose(0, 1).reshape(B, H, W).clamp(0.0, 1.0)


def _temporal_smooth(m_bhw: torch.Tensor, radius: int) -> torch.Tensor:
    """Box-average each frame with [t - r, t + r] in 32-bit float to stop flicker."""
    r = abs(int(radius))
    B = int(m_bhw.shape[0])
    if r <= 0 or B <= 1:
        return m_bhw
    H, W = int(m_bhw.shape[1]), int(m_bhw.shape[2])
    x = m_bhw.reshape(B, H * W).transpose(0, 1).unsqueeze(1)  # [HW, 1, B]
    x = F.pad(x, (r, r), mode="replicate")
    x = F.avg_pool1d(x, kernel_size=2 * r + 1, stride=1)
    return x.squeeze(1).transpose(0, 1).reshape(B, H, W).clamp(0.0, 1.0)


@contextlib.contextmanager
def _full_float32_conv():
    """cuDNN may run a float32 convolution in TF32 (10-bit mantissa). Measured on small masks (up to about 160 px, some
    batch sizes): the blur was off by up to 25 steps at 16 bit and changed with the batch. The setting is put back."""
    conv = getattr(torch.backends.cudnn, "conv", None)
    t, name, off = ((conv, "fp32_precision", "ieee") if hasattr(conv, "fp32_precision")          # torch >= 2.9
                    else (torch.backends.cudnn, "allow_tf32", False))
    old = getattr(t, name)
    setattr(t, name, off)
    try:
        yield
    finally:
        setattr(t, name, old)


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
    with _full_float32_conv():
        x = F.conv2d(x, kern.view(1, 1, 1, ks))
        x = F.conv2d(x, kern.view(1, 1, ks, 1))
    return x.squeeze(1).clamp(0.0, 1.0)


def _remap_edge_band(m_bhw: torch.Tensor, edge_low: float, edge_high: float) -> torch.Tensor:
    """NKD-style soft edge band remap: leaves pure 0 and pure 1 untouched while mapping (0, 1) -> [edge_low, edge_high]."""
    lo = float(max(0.0, min(1.0, edge_low)))
    hi = float(max(lo, min(1.0, edge_high)))
    if lo <= 1e-6 and hi >= 1.0 - 1e-6:
        return m_bhw
    soft = (m_bhw > 1e-5) & (m_bhw < 1.0 - 1e-5)
    mapped = lo + m_bhw * (hi - lo)
    return torch.where(soft, mapped, m_bhw).clamp(0.0, 1.0)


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


def _detect_grid_from_vae_model(vae: Any, model: Any) -> Tuple[Optional[int], Optional[int], Optional[Tuple[int, ...]]]:
    """Ask connected ComfyUI VAE & MODEL for exact (spatial_stride, temporal_stride, pattern_or_none).
    Works universally across MiniMax H3, Wan, LTX, Hunyuan, Flux, SDXL, Qwen, SD3."""
    spatial: Optional[int] = None
    temporal: Optional[int] = None
    pattern: Optional[Tuple[int, ...]] = None
    if vae is not None:
        # ComfyUI VAEs expose downscale_ratio (int or callable) and downscale_index_formula
        dr = getattr(vae, "downscale_ratio", None)
        if callable(dr):
            try:
                dr = dr()
            except Exception:
                dr = None
        if isinstance(dr, int) and dr >= 1:
            spatial = dr
        sp = getattr(vae, "spacial_compression_encode", None)
        if callable(sp) and spatial is None:
            try:
                v = sp()
                if isinstance(v, int) and v >= 1:
                    spatial = v
            except Exception:
                pass
        tc = getattr(vae, "temporal_compression_encode", None)
        if callable(tc):
            try:
                v = tc()
                if isinstance(v, int) and v >= 1:
                    temporal = v
            except Exception:
                pass
        # Check for H3 chunked 1,4,4,4,4 VAE
        cls_name = f"{type(vae).__name__} {type(getattr(vae, 'first_stage_model', None)).__name__}".lower()
        if "minimax" in cls_name or "h3" in cls_name:
            spatial = spatial or 16
            pattern = H3_FRAME_PER_TOKEN
    if model is not None:
        inner = getattr(model, "model", model)
        mname = f"{type(inner).__name__} {type(getattr(inner, 'diffusion_model', None)).__name__}".lower()
        # Models with 2x2 patchification over 16px latents (MiniMax H3) operate on 32px tokens!
        if "minimax" in mname or "h3" in mname:
            spatial = max(spatial or 32, 32)
            pattern = H3_FRAME_PER_TOKEN
        elif "ltx" in mname:
            spatial = spatial or 32
            temporal = temporal or 8
        elif "wan" in mname or "hunyuan" in mname:
            spatial = spatial or 8
            temporal = temporal or 4
    return spatial, temporal, pattern


def _vae_time_grid(vae: Any) -> Tuple[Optional[int], Optional[Tuple[int, ...]]]:
    """(frames per latent, pattern) of a wired VAE (L9.660). Core has only temporal_compression_decode()."""
    if vae is None or getattr(vae, "not_video", False):
        return None, None
    if getattr(getattr(vae, "first_stage_model", None), "is_h3", False):  # core's tiny H3 VAE (TAEHV)
        return None, H3_FRAME_PER_TOKEN
    try:
        s = vae.temporal_compression_decode()
    except Exception:
        return None, None
    return (s if isinstance(s, int) and s > 1 else None), None


def _h3_spans(B: int, T: int) -> List[Tuple[int, int]]:
    """Pixel frames [start, end) behind each of T H3 latents; past the end of the mask its last frame repeats."""
    spans, acc = [], 0
    for k in range(T):
        spans.append((min(acc, B - 1), min(acc + H3_FRAME_PER_TOKEN[k % 5], B)))
        acc += H3_FRAME_PER_TOKEN[k % 5]
    return spans


def _h3_grid_t(B: int) -> int:
    """Latent frames of core's empty H3 latent for a length of B: rounded UP to the next 17k+5 frames (L9.660)."""
    return max(0, -((5 - B) // 17)) * 5 + 2


def _h3_latent_t(B: int) -> int:
    """Latent frames core's H3 VAE encodes B pixel frames to: 5 per (padded) 17-frame clip, last 3 dropped."""
    return 1 if B <= 1 else -(-B // 17) * 5 - 3


def _temporal_groups(B: int, target_t: Optional[int], preset: str, custom_t: int,
                     vae_pattern: Optional[Tuple[int, ...]] = None,
                     vae_temporal: Optional[int] = None,
                     is_h3: bool = False) -> List[Tuple[int, int]]:
    """Build [(start_frame, end_frame)] temporal spans for each latent step."""
    if B <= 1:
        return [(0, 1)]
    if target_t is not None and target_t >= 1:
        if target_t == B:
            return [(i, i + 1) for i in range(B)]
        h3_lens = [H3_FRAME_PER_TOKEN[k % 5] for k in range(target_t)]
        if sum(h3_lens) == B:
            groups, acc = [], 0
            for ln in h3_lens:
                groups.append((acc, acc + ln))
                acc += ln
            return groups
        if is_h3 and target_t in (_h3_latent_t(B), _h3_grid_t(B)):
            # L9.656: off-grid length. Latents still cover 1,4,4,4,4 frames from frame 0; the clip is padded with its
            # last frame, and the frames after the last span were dropped by the VAE (they have no latent).
            # L9.660: an empty latent is longer than the clip instead; its extra latents repeat the last mask frame.
            return _h3_spans(B, target_t)
        if target_t > 1 and (B - 1) % (target_t - 1) == 0:
            st = (B - 1) // (target_t - 1)
            groups = [(0, 1)]
            acc = 1
            for _ in range(target_t - 1):
                groups.append((acc, min(B, acc + st)))
                acc += st
            return groups
        groups = []
        for k in range(target_t):
            f0 = int(round(k * B / target_t))
            f1 = max(f0 + 1, int(round((k + 1) * B / target_t)))
            groups.append((min(f0, B - 1), min(f1, B)))
        return groups

    if vae_pattern is not None or "MiniMax H3" in preset:
        pat = vae_pattern or H3_FRAME_PER_TOKEN
        groups, acc, k = [], 0, 0
        while acc < B:
            ln = pat[k % len(pat)]
            groups.append((acc, min(B, acc + ln)))
            acc += ln
            k += 1
        return groups
    if vae_temporal is not None and vae_temporal > 1:
        st = int(vae_temporal)
    elif "Wan" in preset or "Hunyuan" in preset:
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
    small_detail_mode: str = "subtoken_hybrid (VFX comp)",
    protect_threshold: float = 0.15,
    protect_strength: float = 1.0,
    erode_px: int = 0,
    min_denoise: float = 0.0,
    max_denoise: float = 1.0,
    mask_already_eroded: bool = False,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Core protect-aware 32-bit float spatial+temporal latent mask reducer.

    Returns (latent_mask [T, lh, lw], protect_latent_mask [T, lh, lw],
             subtoken_restore_mask [B, H, W], stats dict).

    `device` computes there in frame chunks (default: the mask's device); the full-resolution result stays on the
    mask's device. `mask_already_eroded`: erode_then_coverage only pushes the edit away from the protect mask.
    """
    dev = torch.device(device) if device is not None else mask_bhw.device
    B_px, H_px, W_px = (int(x) for x in mask_bhw.shape)
    spans = _spans(B_px, H_px * W_px)
    has_prot = _any_protect(protect_bhw)
    is_any_pixel_lock = small_detail_mode.startswith("any_pixel_lock")
    is_subtoken_hybrid = small_detail_mode.startswith("subtoken_hybrid")

    erode_r = max(1, abs(int(erode_px))) if erode_px != 0 else 4
    prot_pool_op = "max" if is_any_pixel_lock or pooling_mode == "conservative" else "mean"
    edit_parts: List[torch.Tensor] = []
    prot_parts: List[torch.Tensor] = []
    for f0, f1 in spans:
        m = mask_bhw[f0:f1].to(dev).float().clamp(0.0, 1.0)
        prot = protect_bhw[f0:f1].to(dev).float().clamp(0.0, 1.0) if has_prot else None
        if pooling_mode == "erode_then_coverage":
            if not mask_already_eroded:
                m = _morph_2d(m, -erode_r)
            if has_prot:
                m = m * (1.0 - _morph_2d(prot, erode_r))
        if pooling_mode == "conservative":
            sp = _spatial_pool(m, lh, lw, "min")
        elif pooling_mode == "aggressive":
            sp = _spatial_pool(m, lh, lw, "max")
        elif pooling_mode in ("soft_coverage", "erode_then_coverage"):
            sp = _spatial_pool(m, lh, lw, "mean")
        else:
            sp_max = _spatial_pool(m, lh, lw, "max")
            sp_avg = _spatial_pool(m, lh, lw, "mean")
            sp = torch.where(sp_avg >= 0.85, sp_max, sp_avg)
        edit_parts.append(sp)
        prot_parts.append(_spatial_pool(prot, lh, lw, prot_pool_op) if has_prot else torch.zeros_like(sp))
    sp_edit = torch.cat(edit_parts, dim=0)
    sp_prot = torch.cat(prot_parts, dim=0)

    t_edit_mode = "mean" if temporal_mode == "protect_priority" else temporal_mode
    t_edit = _reduce_temporal(sp_edit, groups, t_edit_mode)
    t_prot = _reduce_temporal(sp_prot, groups, "max" if temporal_mode in ("protect_priority", "max") else temporal_mode)

    p_thr = float(max(0.01, min(0.99, protect_threshold)))
    p_str = float(max(0.0, min(1.0, protect_strength)))
    saved_tokens = 0
    if has_prot and p_str > 0.0:
        if is_any_pixel_lock:
            # Any single protected pixel (even a 4x4 bead) locks its latent token
            hard_prot = t_prot >= 0.01
            saved_tokens = int(((t_edit > 0.05) & hard_prot).sum().item())
            lat_m = torch.where(hard_prot, t_edit * (1.0 - p_str), t_edit)
        elif is_subtoken_hybrid:
            # Large/medium protected areas (>= p_thr) lock their latent tokens;
            # tiny sub-token beads (< p_thr) stay clean in latent (avoiding 32x32 halo blocks)
            # and are restored cleanly at exact 1:1 pixel resolution via comp_mask / subtoken_restore_mask.
            hard_prot = t_prot >= p_thr
            saved_tokens = int(((t_edit > 0.05) & hard_prot).sum().item())
            lat_m = torch.where(hard_prot, t_edit * (1.0 - p_str), t_edit)
        elif pooling_mode == "protect_priority":
            hard_prot = t_prot >= p_thr
            saved_tokens = int(((t_edit > 0.05) & hard_prot).sum().item())
            soft_damp = (1.0 - p_str * (t_prot / p_thr).clamp(0.0, 1.0)).clamp(0.0, 1.0)
            lat_m = torch.where(hard_prot, t_edit * (1.0 - p_str), t_edit * soft_damp)
        else:
            saved_tokens = int(((t_edit > 0.05) & (t_prot >= p_thr)).sum().item())
            lat_m = (t_edit * (1.0 - p_str * (t_prot / max(p_thr, 1e-4)).clamp(0.0, 1.0))).clamp(0.0, 1.0)
    else:
        lat_m = t_edit.clamp(0.0, 1.0)

    lo = float(max(0.0, min(1.0, min_denoise)))
    hi = float(max(lo, min(1.0, max_denoise)))
    if lo > 0.0 or hi < 1.0:
        lat_m = lo + lat_m * (hi - lo)

    # Identify exact full-resolution protected pixels that live inside still-denoised latent tokens
    # (i.e. tiny beads/chains smaller than 1 latent token that MUST be composited back from the plate).
    subtoken_restore = torch.zeros((B_px, H_px, W_px), device=mask_bhw.device, dtype=torch.float32)
    subtoken_px_count = 0
    subtoken_tok_count = 0
    if has_prot:
        # Map per-token lat_m back to [B_px, H_px, W_px] via nearest-neighbor to match exact token cells
        frame_lat = torch.zeros((B_px, lh, lw), device=dev, dtype=torch.float32)
        for tidx, (f0, f1) in enumerate(groups):
            if tidx < int(lat_m.shape[0]):
                frame_lat[f0:f1] = lat_m[tidx].unsqueeze(0)
        for f0, f1 in spans:
            denoised_px = F.interpolate(frame_lat[f0:f1].unsqueeze(1), size=(H_px, W_px), mode="nearest").squeeze(1)
            prot = protect_bhw[f0:f1].to(dev).float().clamp(0.0, 1.0)
            restore = (prot * (denoised_px > 0.05).float()).clamp(0.0, 1.0)
            subtoken_px_count += int((restore > 0.1).sum().item())
            subtoken_restore[f0:f1] = restore
        subtoken_tok_count = int(((t_prot > 1e-4) & (lat_m > 0.05)).sum().item())

    if subtoken_px_count > 0:
        vfx_note = (
            f"{subtoken_px_count} sub-token bead/detail px across {subtoken_tok_count} latent tokens: "
            "comp generated output with original plate using comp_mask (or subtoken_restore_mask) to preserve crisp beads with zero 32px halo."
        )
    elif is_any_pixel_lock and saved_tokens > 0:
        vfx_note = f"any_pixel_lock active: {saved_tokens} latent tokens hard-locked to protect every bead/detail pixel."
    else:
        vfx_note = "All protected regions fit cleanly on the latent grid."

    stats = {
        "grid": [int(lat_m.shape[0]), int(lh), int(lw)],
        "pooling_mode": pooling_mode,
        "temporal_mode": temporal_mode,
        "small_detail_mode": small_detail_mode,
        "edit_tokens_pct": round(float((lat_m > 0.05).float().mean().item()) * 100.0, 2),
        "protected_tokens_saved": saved_tokens,
        "subtoken_protected_pixels": subtoken_px_count,
        "subtoken_tokens_count": subtoken_tok_count,
        "mean_denoise": round(float(lat_m.mean().item()), 4),
        "vfx_note": vfx_note,
    }
    return lat_m.clamp(0.0, 1.0), t_prot.clamp(0.0, 1.0), subtoken_restore, stats


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class LatentMaskOpsC2C:
    """Universal NKD-Grade GPU Mask Ops + Protect-Aware Latent Mask Reducer for ANY video/image diffusion model."""

    CATEGORY = "C2C/Masks"
    DESCRIPTION = (
        "Cleans a mask and converts it to the model's latent grid, so small protected details are "
        "not changed by coarse latent cells. Also returns the full-size mask for the final "
        "composite."
    )
    FUNCTION = "execute"
    RETURN_TYPES = ("LATENT", "MASK", "MASK", "MASK", "STRING", "MASK")
    RETURN_NAMES = ("latent", "latent_mask", "comp_mask", "mask_inverted", "report", "subtoken_restore_mask")
    OUTPUT_TOOLTIPS = (
        "Input LATENT with protect-aware noise_mask attached (supports standard latents & H3 AV NestedTensor latents).",
        "32-bit float MASK at exact latent grid resolution [T, h, w] (subtracted ornaments protected from 32px/8px bleed).",
        "32-bit float full-resolution pixel compositing mask [B, H, W] (NKD-cleaned, feathered, protect_mask hard-subtracted — composite generated over plate with this to keep tiny beads 100% crisp!).",
        "32-bit float inverted pixel compositing mask (1.0 - comp_mask).",
        "JSON report: latent grid, pooling mode, % active tokens, protected tokens saved, and sub-token bead stats.",
        "32-bit float full-resolution MASK [B, H, W] of tiny protected details (beads/chains smaller than 1 latent token) to restore cleanly from the original plate after VAE decode.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK", {"tooltip": "Primary edit / subject mask (B,H,W 16/32-bit float)."}),
                "model_preset": (MODEL_PRESETS, {
                    "default": "auto (from VAE/MODEL/LATENT)",
                    "tooltip": "Target diffusion model grid. Connect vae, model, or latent for automatic grid detection across ANY video/image model.",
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
                # NKD-grade GPU cleanup & shaping (0 = skipped, fixed non-destructive order)
                "invert": ("BOOLEAN", {"default": False, "tooltip": "Swap masked and unmasked before cleanup runs."}),
                "black_point": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                          "tooltip": "Values at or below this become 0.0 (cuts faint segmentation halos)."}),
                "white_point": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                          "tooltip": "Values at or above this become 1.0 (set equal to black_point for hard threshold)."}),
                "despeckle_px": ("INT", {"default": 0, "min": 0, "max": 128, "step": 1,
                                         "tooltip": "Remove isolated specks narrower than ~2x this radius without shrinking real details."}),
                "fill_holes": ("BOOLEAN", {"default": False,
                                           "tooltip": "Fill interior holes in mask (leave OFF when you want subtracted ornaments preserved!)."}),
                "close_gaps_px": ("INT", {"default": 0, "min": 0, "max": 128, "step": 1,
                                          "tooltip": "Bridge narrow cracks/notches without expanding the overall silhouette."}),
                "temporal_expand": ("INT", {"default": 0, "min": 0, "max": 32, "step": 1,
                                            "tooltip": "Video: each frame also covers max of N frames before/after (prevents motion lag)."}),
                "temporal_smooth": ("INT", {"default": 0, "min": 0, "max": 32, "step": 1,
                                            "tooltip": "Video: average mask across N neighbouring frames to stop edge flicker."}),
                "expand_px": ("INT", {"default": 0, "min": -256, "max": 256, "step": 1,
                                      "tooltip": "Expand (+) or contract (-) in pixel space before latent reduction (respects protect_mask)."}),
                "feather_px": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 128.0, "step": 0.5,
                                         "tooltip": "32-bit float Gaussian feather applied last to comp_mask."}),
                "edge_low": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                       "tooltip": "Remap soft feathered edge start (pure 0 and pure 1 stay untouched — great for video models)."}),
                "edge_high": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                        "tooltip": "Remap soft feathered edge end."}),
                # Protect-aware latent controls
                "protect_threshold": ("FLOAT", {
                    "default": 0.15, "min": 0.01, "max": 0.95, "step": 0.01,
                    "tooltip": "Fraction of a latent token (e.g. 0.15 = 15% of a 32x32 block) covered by protect_mask that locks it to 0.0.",
                }),
                "protect_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "1.0 = hard-lock protected ornament tokens to 0.0 denoise; 0.5 = 50% damped.",
                }),
                "auto_detect_holes": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Automatically treat enclosed holes cut out of `mask` (necklaces/beads) as protected regions.",
                }),
                "min_denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Lowest value of the latent mask. Above 0, protected areas change a little too."}),
                "max_denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Highest value of the latent mask. Below 1, the edit area keeps some of the "
                               "original."}),
                "custom_spatial_stride": ("INT", {"default": 8, "min": 1, "max": 64, "step": 1,
                    "tooltip": "Picture pixels per latent pixel. Used only with the Custom preset when no VAE or "
                               "latent gives the size."}),
                "custom_temporal_stride": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1,
                    "tooltip": "Video frames per latent frame. Used only with the Custom preset when no VAE or "
                               "latent gives the length."}),
            },
            "optional": {
                "protect_mask": ("MASK", {
                    "tooltip": "Wire MaskOpsMEC `cut_mask` (subtracted ornaments / holdouts) here! Locked out of latent denoise.",
                }),
                "latent": ("LATENT", {
                    "tooltip": "Optional target LATENT (standard or H3 AV NestedTensor). Auto-detects exact T,h,w and attaches noise_mask.",
                }),
                "vae": ("VAE", {
                    "tooltip": "Optional VAE (just like NKD Mask Ops): auto-reads exact spatial & temporal compression grid for any model.",
                }),
                "model": ("MODEL", {
                    "tooltip": "Optional MODEL (just like NKD Mask Ops): detects 32px token-grid models (MiniMax H3, LTX) automatically.",
                }),
                "small_detail_mode": (SMALL_DETAIL_MODES, {
                    "default": "subtoken_hybrid (VFX comp)",
                    "tooltip": "How to handle tiny protected items (beads/chains smaller than one 32x32 latent token): "
                               "subtoken_hybrid = lets sampler generate clean skin around tiny beads without 32px halos and restores beads at exact 1:1 pixel res via comp_mask / subtoken_restore_mask; "
                               "any_pixel_lock = max-pools protect_mask so even a 2x2 bead locks its entire latent token to 0.0; "
                               "area_mean = legacy area-average pooling.",
                }),
                "bead_feather_px": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 8.0, "step": 0.25,
                    "tooltip": "Sub-pixel optical anti-alias feather (px) on protect_mask edges in comp_mask so restored beads sit naturally on generated skin.",
                }),
                "latent_from_comp_mask": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "ON = reduce the latent_mask from the final feathered + edge-remapped comp_mask (after protect subtraction), so the latent grid matches the pixel mask you see. OFF (default, legacy) = reduce from the unfeathered shaped mask.",
                }),
                "h3_token_grid": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "MiniMax H3 only. ON = build latent_mask on H3's own grid: height/16 x width/16, the same number of latent frames the H3 VAE encodes, and one value per 2x2 latent block (the 32px token the model works in), so nothing blurs into the next token. OFF (default) = the grid used before.",
                }),
            },
        }

    def execute(
        self,
        mask: torch.Tensor,
        model_preset: str = "auto (from VAE/MODEL/LATENT)",
        pooling_mode: str = "protect_priority",
        temporal_mode: str = "protect_priority",
        invert: bool = False,
        black_point: float = 0.0,
        white_point: float = 1.0,
        despeckle_px: int = 0,
        fill_holes: bool = False,
        close_gaps_px: int = 0,
        temporal_expand: int = 0,
        temporal_smooth: int = 0,
        expand_px: int = 0,
        feather_px: float = 4.0,
        edge_low: float = 0.0,
        edge_high: float = 1.0,
        protect_threshold: float = 0.15,
        protect_strength: float = 1.0,
        auto_detect_holes: bool = True,
        min_denoise: float = 0.0,
        max_denoise: float = 1.0,
        custom_spatial_stride: int = 8,
        custom_temporal_stride: int = 1,
        protect_mask: Optional[torch.Tensor] = None,
        latent: Optional[Dict[str, Any]] = None,
        vae: Any = None,
        model: Any = None,
        small_detail_mode: str = "subtoken_hybrid (VFX comp)",
        bead_feather_px: float = 0.5,
        latent_from_comp_mask: bool = False,
        h3_token_grid: bool = False,
    ):
        dev = _mm.get_torch_device() if _mm is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        # L9.656: the clip stays where it is; only frame chunks visit the compute device.
        src = _norm_mask_bhw(mask)
        B, H, W = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
        spans = _spans(B, H * W)
        pm_src = _norm_mask_bhw(protect_mask) if protect_mask is not None else None
        find_holes = bool(auto_detect_holes) and not fill_holes
        bp, wp = float(black_point), float(white_point)

        m_all = torch.empty((B, H, W), dtype=torch.float32)
        prot_all = torch.empty((B, H, W), dtype=torch.float32) if pm_src is not None or find_holes else None
        for f0, f1 in spans:
            m = src[f0:f1].to(dev)
            # 1. Clean: Invert -> Black/White Point -> Despeckle -> Fill Holes -> Close Gaps
            if invert:
                m = 1.0 - m
            if bp > 0.0 or wp < 1.0:
                if wp <= bp + 1e-6:
                    m = (m >= bp).float()
                else:
                    m = ((m - bp) / (wp - bp)).clamp(0.0, 1.0)
            if int(despeckle_px) > 0:
                m = _despeckle_2d(m, int(despeckle_px))

            # Gather protect_mask (explicit + optional auto-detected interior ornament holes)
            if prot_all is not None:
                prot = torch.zeros_like(m)
                if pm_src is not None:
                    # one frame -> every frame; too few -> last frame repeats; too many -> cut
                    idx = torch.arange(f0, f1, device=pm_src.device).clamp_max(int(pm_src.shape[0]) - 1)
                    pm = pm_src.index_select(0, idx).to(dev)
                    if tuple(pm.shape[1:]) != (H, W):
                        pm = F.interpolate(pm.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
                    prot = torch.maximum(prot, pm)
                if find_holes:
                    prot = torch.maximum(prot, _detect_interior_holes(m))
                prot_all[f0:f1] = prot
            if fill_holes:
                m = _fill_holes_bhw(m)
            if int(close_gaps_px) > 0:
                m = _close_gaps_2d(m, int(close_gaps_px))
            m_all[f0:f1] = m
        del src, pm_src

        # 2. Stabilize: Temporal Expand -> Temporal Smooth
        if int(temporal_expand) > 0:
            m_all = _over_rows(_temporal_expand, m_all, int(temporal_expand), dev)
        if int(temporal_smooth) > 0:
            m_all = _over_rows(_temporal_smooth, m_all, int(temporal_smooth), dev)

        # 3. Shape: Expand/Contract + Protect Subtraction + Feather + Edge Band
        has_prot = _any_protect(prot_all)
        comp_mask = torch.empty((B, H, W), dtype=torch.float32)
        for f0, f1 in spans:
            m = m_all[f0:f1].to(dev)
            m_work = _morph_2d(m, int(expand_px)) if int(expand_px) != 0 else m
            prot = prot_all[f0:f1].to(dev) if has_prot else None
            if has_prot:
                m_work = (m_work * (1.0 - prot)).clamp(0.0, 1.0)
            comp = _gaussian_blur_2d(m_work, float(feather_px))
            if has_prot:
                prot_comp = _gaussian_blur_2d(prot, float(bead_feather_px)) if float(bead_feather_px) > 0.05 else prot
                comp = (comp * (1.0 - prot_comp)).clamp(0.0, 1.0)
            comp_mask[f0:f1] = _remap_edge_band(comp, float(edge_low), float(edge_high))
            m_all[f0:f1] = m_work  # from here on m_all is the shaped mask

        # 4. Latent Grid Resolution (auto from LATENT -> VAE+MODEL -> Preset -> Custom)
        vid_lat, aud_lat, is_av = _unpack_latent(latent)
        vae_sp, vae_t, vae_pat = _detect_grid_from_vae_model(vae, model)
        if model_preset.startswith("auto") and vae_t is None and vae_pat is None:  # an explicit preset wins
            vae_t, vae_pat = _vae_time_grid(vae)
        is_h3 = vae_pat is not None or "MiniMax H3" in model_preset or (
            model_preset.startswith("auto") and vid_lat is not None and vid_lat.ndim == 5 and int(vid_lat.shape[1]) == 24)
        h3_grid = bool(h3_token_grid) and is_h3
        target_t: Optional[int] = None
        if vid_lat is not None:
            if vid_lat.ndim == 5:
                _, _, target_t, lh, lw = [int(x) for x in vid_lat.shape]
            elif vid_lat.ndim == 4:
                target_t, lh, lw = int(vid_lat.shape[0]), int(vid_lat.shape[2]), int(vid_lat.shape[3])
            else:
                stride = vae_sp or 8
                lh, lw = max(1, (H + stride - 1) // stride), max(1, (W + stride - 1) // stride)
        elif h3_grid:
            target_t, lh, lw = _h3_latent_t(B), max(1, H // 16), max(1, W // 16)
        else:
            if vae_sp is not None and "Custom" not in model_preset:
                stride = vae_sp
            elif "MiniMax H3" in model_preset or "LTX" in model_preset:
                stride = 32
            elif "Custom" in model_preset:
                stride = max(1, int(custom_spatial_stride))
            else:
                stride = 8
            lh, lw = max(1, (H + stride - 1) // stride), max(1, (W + stride - 1) // stride)

        groups = _temporal_groups(B, target_t, model_preset, int(custom_temporal_stride),
                                  vae_pattern=vae_pat, vae_temporal=vae_t, is_h3=is_h3)
        red_mask, red_prot = (comp_mask if bool(latent_from_comp_mask) else m_all), (prot_all if has_prot else None)
        red_h, red_w = lh, lw
        if h3_grid:
            # One value per 2x2 DiT token. An odd latent side is padded like core does, so token cells stay aligned.
            red_h, red_w = (lh + 1) // 2, (lw + 1) // 2
            pad = (0, round(W / lw) * (lw % 2), 0, round(H / lh) * (lh % 2))
            if any(pad):
                red_mask = F.pad(red_mask, pad, mode="replicate")
                red_prot = F.pad(red_prot, pad, mode="replicate") if red_prot is not None else None
        lat_mask, _prot_lat, subtoken_restore, stats = reduce_to_latent_mask(
            red_mask, red_prot,
            lh=red_h, lw=red_w, groups=groups,
            pooling_mode=str(pooling_mode),
            temporal_mode=str(temporal_mode),
            small_detail_mode=str(small_detail_mode),
            protect_threshold=float(protect_threshold),
            protect_strength=float(protect_strength),
            erode_px=abs(int(expand_px)) if int(expand_px) < 0 else 4,
            min_denoise=float(min_denoise),
            max_denoise=float(max_denoise),
            mask_already_eroded=int(expand_px) < 0,  # L9.656: contracted above, do not erode a second time
            device=dev,
        )
        if h3_grid:
            lat_mask = lat_mask.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)[:, :lh, :lw].contiguous()
            subtoken_restore = subtoken_restore[:, :H, :W].contiguous()
            stats["grid"] = [int(lat_mask.shape[0]), int(lh), int(lw)]
        stats["preset"] = model_preset
        stats["input_shape"] = [B, H, W]
        stats["device"] = str(dev)
        stats["auto_detect_holes"] = bool(auto_detect_holes)
        if bool(latent_from_comp_mask):
            stats["latent_from_comp_mask"] = True
        if h3_grid:
            stats["h3_token_grid"] = True

        if isinstance(latent, dict) and "samples" in latent:
            out_latent = {k: v for k, v in latent.items() if k != "noise_mask"}
            if is_av and vid_lat is not None and aud_lat is not None and _NestedTensor is not None:
                v_nm = lat_mask[None, None].to(device=vid_lat.device, dtype=vid_lat.dtype)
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
                          "noise_mask": lat_mask[None, None].cpu()}
            stats["attached_to_latent"] = "placeholder (no LATENT wired)"

        comp_cpu = comp_mask.cpu()
        return (
            out_latent,
            lat_mask.cpu(),
            comp_cpu,
            (1.0 - comp_cpu).clamp(0.0, 1.0),
            json.dumps(stats),
            subtoken_restore.cpu(),
        )


NODE_CLASS_MAPPINGS = {
    "LatentMaskOpsC2C": LatentMaskOpsC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LatentMaskOpsC2C": "Latent Mask Ops (C2C)",
}
