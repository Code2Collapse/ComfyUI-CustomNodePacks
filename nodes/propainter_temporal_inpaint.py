# FILE: nodes/propainter_temporal_inpaint.py
# FEATURE: P1 — ProPainterTemporalMEC (temporal video inpaint between InpaintCropProMEC and downstream compositor)
# INTEGRATES WITH: nodes/inpaint_suite.py (consumes stitch_data, feeds InpaintStitchProMEC - stitch_mode blend or paste back)
"""
ProPainterTemporalMEC — drop-in temporal inpainter.

Pipeline inside `inpaint_temporal`:
    1. RAFT bidirectional flow on the cropped clip.
    2. Bidirectional consistency check (|fwd + bwd| > thr -> drop).
    3. RecurrentFlowCompleteNet to fill flow holes (no Gaussian blur).
    4. Sliding-window InpaintGenerator pass (subvideo_length).
    5. Per-frame Reinhard / LAB color match (masked).
    6. Boundary blend with stitch_blend_mask_crop (BOUNDARY_SEAM defense).
    7. Inter-frame SSIM check on the filled region (warning only).
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .propainter_bridge import (
    HAS_PROPAINTER,
    ProPainterMissingError,
    from_propainter_video,
    get_device,
    load_models,
    require_propainter,
    to_propainter_mask,
    to_propainter_video,
)
from ._is_changed_util import hash_args_and_kwargs
try:                                                   # L9.111: Stop reaches the per-frame loops
    from ._interrupt_check import check as _ic_check
except ImportError:  # loaded by file path (tests / tools)
    try:
        from _interrupt_check import check as _ic_check
    except ImportError:
        def _ic_check() -> None:
            return None

log = logging.getLogger("MEC.propainter_temporal")


# =====================================================================
# RAFT bidirectional flow with consistency check
# =====================================================================
_RAFT_MIN_SIDE = 128  # L9.466: smallest padded side for which RAFT's 4th pyramid level is >= 2 px


@torch.no_grad()
def _compute_bidirectional_flow(raft, video_bchw: torch.Tensor,
                                iters: int = 20,
                                consistency_thr: float = 1.5,
                                chunk: int = 16,
                                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    video_bchw: (B, C, H, W) in [-1, 1] — RAFT expects [0, 255], we rescale.
    Returns:
        fwd:   (B-1, 2, H, W)
        bwd:   (B-1, 2, H, W)
        valid: (B-1, 1, H, W)  1 where bidirectional flow agrees

    RAFT keeps a 4-level correlation pyramid resident per pair so peak VRAM
    grows linearly with the number of pairs processed in one forward pass.
    On 8 GB cards a 720p video with B=80 frames OOMs immediately. We chunk
    the consecutive pairs in groups of `chunk` and concatenate the results.
    """
    from .propainter_bridge import InputPadder  # vendored
    if InputPadder is None:
        raise RuntimeError("InputPadder unavailable — vendored ProPainter missing at third_party/ProPainter/")

    # RAFT internally normalises by /255; it expects [0,255] floats.
    rgb = ((video_bchw.float() + 1.0) * 127.5).clamp(0.0, 255.0)
    padder = InputPadder(rgb.shape)
    rgb_p = padder.pad(rgb)[0]
    # L9.466: RAFT's 4-level correlation pyramid works at 1/8 then /2 per level; below 128 px the last level is
    # 1 px wide and RAFT/utils/utils.py bilinear_sampler divides by (W-1) = 0 -> NaN flow, which reached
    # torchvision's deform_conv2d as NaN offsets (SIGSEGV on CPU). Replicate-pad up to 128 and crop the flow back.
    ph_, pw_ = rgb_p.shape[-2:]
    grow_h, grow_w = max(0, _RAFT_MIN_SIDE - ph_), max(0, _RAFT_MIN_SIDE - pw_)
    if grow_h or grow_w:
        rgb_p = F.pad(rgb_p, (0, grow_w, 0, grow_h), mode="replicate")
    a_all = rgb_p[:-1]
    b_all = rgb_p[1:]

    fwd_chunks: List[torch.Tensor] = []
    bwd_chunks: List[torch.Tensor] = []
    n_pairs = a_all.shape[0]
    chunk = max(1, int(chunk))
    for s in range(0, n_pairs, chunk):
        _ic_check()  # L9.525: Stop button
        e = min(s + chunk, n_pairs)
        _, fwd_c = raft(a_all[s:e], b_all[s:e], iters=iters, test_mode=True)
        _, bwd_c = raft(b_all[s:e], a_all[s:e], iters=iters, test_mode=True)
        fwd_c, bwd_c = fwd_c[..., :ph_, :pw_], bwd_c[..., :ph_, :pw_]
        fwd_chunks.append(fwd_c)
        bwd_chunks.append(bwd_c)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # never let a non-finite vector through: deform_conv2d's native CPU kernel indexes memory with it
    fwd = torch.nan_to_num(padder.unpad(torch.cat(fwd_chunks, dim=0)), nan=0.0, posinf=0.0, neginf=0.0)
    bwd = torch.nan_to_num(padder.unpad(torch.cat(bwd_chunks, dim=0)), nan=0.0, posinf=0.0, neginf=0.0)

    # Consistency: warp bwd by fwd; |fwd + bwd_warped| should be ~0 if vectors agree.
    H, W = video_bchw.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(H, device=fwd.device, dtype=fwd.dtype),
        torch.arange(W, device=fwd.device, dtype=fwd.dtype),
        indexing="ij",
    )
    grid = torch.stack((xx, yy), dim=0).unsqueeze(0).expand(fwd.shape[0], -1, -1, -1)
    sample = grid + fwd
    sample_norm = torch.stack(
        (2.0 * sample[:, 0] / max(W - 1, 1) - 1.0,
         2.0 * sample[:, 1] / max(H - 1, 1) - 1.0), dim=-1,
    )
    bwd_warped = F.grid_sample(bwd, sample_norm, mode="bilinear",
                               padding_mode="border", align_corners=True)
    diff = (fwd + bwd_warped).pow(2).sum(dim=1, keepdim=True).sqrt()
    valid = (diff < consistency_thr).to(fwd.dtype)
    return fwd, bwd, valid


_PP_MULTIPLE = 8  # L9.469: RFC/InpaintGenerator view feature maps at 1/8 of the frame


def _pad_for_propainter(images: torch.Tensor, masks: torch.Tensor):
    """Pad IMAGE (B,H,W,C) by edge replication and MASK (B,H,W) by zeros, at bottom/right, so H/W are multiples
    of 8 and at least _RAFT_MIN_SIDE. Returns (images, masks, (pad_h, pad_w)); crop outputs to [:H, :W]."""
    H, W = images.shape[1:3]
    th = max(_RAFT_MIN_SIDE, -(-H // _PP_MULTIPLE) * _PP_MULTIPLE)
    tw = max(_RAFT_MIN_SIDE, -(-W // _PP_MULTIPLE) * _PP_MULTIPLE)
    ph, pw = th - H, tw - W
    if ph == 0 and pw == 0:
        return images, masks, (0, 0)
    img = F.pad(images.permute(0, 3, 1, 2).float(), (0, pw, 0, ph), mode="replicate").permute(0, 2, 3, 1)
    msk = F.pad(masks.float(), (0, pw, 0, ph), mode="constant", value=0.0)
    return img.to(images.dtype).contiguous(), msk.to(masks.dtype).contiguous(), (ph, pw)


# =====================================================================
# RFC-based flow hole filling (NO blur)
# =====================================================================
@torch.no_grad()
def _complete_flow(flow_complete_net, fwd: torch.Tensor, bwd: torch.Tensor,
                   masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    fwd, bwd: (B-1, 2, H, W)
    masks:    (B,   1, H, W) — 1 = inpaint region
    Returns completed (1, B-1, 2, H, W) for fwd & bwd.

    RAFT runs in fp32 even when the rest of the bundle is fp16, so cast the
    flow tensors to whatever the RFC weights are before forwarding.
    """
    target_dtype = next(flow_complete_net.parameters()).dtype
    fwd_5 = fwd.to(target_dtype).unsqueeze(0)  # (1, B-1, 2, H, W)
    bwd_5 = bwd.to(target_dtype).unsqueeze(0)
    flows_bi = (fwd_5, bwd_5)
    pred_bi, _ = flow_complete_net.forward_bidirect_flow(
        flows_bi, masks.to(target_dtype).unsqueeze(0)
    )
    return (torch.nan_to_num(pred_bi[0], nan=0.0, posinf=0.0, neginf=0.0),
            torch.nan_to_num(pred_bi[1], nan=0.0, posinf=0.0, neginf=0.0))


# =====================================================================
# InpaintGenerator sliding window
# =====================================================================
@torch.no_grad()
def _inpaint_window(model, frames_in: torch.Tensor, masks_in: torch.Tensor,
                    fwd: torch.Tensor, bwd: torch.Tensor,
                    neighbor_stride: int, ref_stride: int,
                    subvideo_length: int) -> torch.Tensor:
    """
    frames_in: (1, T, C, H, W) [-1, 1]
    masks_in:  (1, T, 1, H, W) {0, 1}
    fwd / bwd: (1, T-1, 2, H, W)
    Returns:    (1, T, C, H, W) [-1, 1]
    """
    _, T, _, H, W = frames_in.shape
    out = frames_in.clone()
    masked = frames_in * (1.0 - masks_in)

    pos = 0
    while pos < T:
        _ic_check()  # L9.525: Stop button
        end = min(pos + subvideo_length, T)
        # Neighbour indices: every neighbor_stride frames inside [pos, end).
        local = list(range(pos, end))
        # Reference frames: globally spaced by ref_stride for long-range context.
        # Exclude any ref that overlaps with the local window — upstream rule.
        refs = [r for r in range(0, T, ref_stride) if r not in local]
        # Upstream ProPainter: forward returns ONLY the first len(local) frames.
        # So indices MUST be local-first, then refs.
        idx = local + refs
        if not idx:
            pos = end
            continue

        idx_t = torch.tensor(idx, device=frames_in.device)
        sub_frames = masked.index_select(1, idx_t)
        sub_masks = masks_in.index_select(1, idx_t)

        # Sub-flows: ProPainter expects (T_local - 1) flows aligned with the
        # consecutive LOCAL frame pairs only.
        if len(local) >= 2:
            local_pair_idx = torch.tensor(local[:-1], device=fwd.device)
            sub_fwd = fwd.index_select(1, local_pair_idx)
            sub_bwd = bwd.index_select(1, local_pair_idx)
        else:
            # Single-frame edge case: fabricate a 1-pair zero flow.
            sub_fwd = fwd[:, :1] * 0
            sub_bwd = bwd[:, :1] * 0

        try:
            # Upstream ProPainter forward signature:
            #   forward(masked_frames, completed_flows, masks_in,
            #           masks_updated, num_local_frames, ...)
            # `completed_flows` is a tuple (fwd_5d, bwd_5d). We pass the same
            # mask for `masks_in` and `masks_updated` (skipping the
            # img_propagation pre-pass; acceptable for short clips).
            target_dtype = next(model.parameters()).dtype
            sub_frames_t = sub_frames.to(target_dtype)
            sub_masks_t = sub_masks.to(target_dtype)
            sub_fwd_t = sub_fwd.to(target_dtype)
            sub_bwd_t = sub_bwd.to(target_dtype)
            log.debug("[propainter] window pos=%d end=%d sub_frames=%s sub_fwd=%s sub_masks=%s len(local)=%d",
                      pos, end, tuple(sub_frames_t.shape), tuple(sub_fwd_t.shape),
                      tuple(sub_masks_t.shape), len(local))
            sub_out = model(
                sub_frames_t,
                (sub_fwd_t, sub_bwd_t),
                sub_masks_t,
                sub_masks_t,
                len(local),
            )
        except TypeError:
            # Some forks accept positional flows.
            sub_out = model(
                sub_frames, sub_fwd, sub_bwd, sub_masks, len(local)
            )

        # Place back only the LOCAL window slots. sub_out has shape
        # (1, len(local), 3, H, W) — its frame index `i` corresponds to local[i].
        for i, src_idx in enumerate(local):
            if pos <= src_idx < end and i < sub_out.shape[1]:
                out[:, src_idx] = sub_out[:, i]

        if end >= T:
            break
        # Advance by subvideo_length minus a neighbour overlap. The overlap must stay below the window length:
        # neighbor_stride >= subvideo_length (the 'fast' remove preset: 10 vs 8) used to step BACKWARDS into
        # negative frame indices and crash ("INDICES element is out of DATA bounds", audit 2026-11-27). A stride
        # that is not shorter than the window now means "no overlap" (larger stride = less overlap, as documented).
        overlap = int(neighbor_stride) if 0 < int(neighbor_stride) < end - pos else 0
        pos = end - overlap

    # Composite: keep original outside mask, ProPainter result inside.
    return frames_in * (1.0 - masks_in) + out * masks_in


# =====================================================================
# Reinhard / LAB-transfer color matching (masked)
# =====================================================================
def _rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """rgb (..., 3) [0,1] -> LAB (..., 3) approximate, fast."""
    r, g, b = rgb.unbind(-1)
    x = 0.412453 * r + 0.357580 * g + 0.180423 * b
    y = 0.212671 * r + 0.715160 * g + 0.072169 * b
    z = 0.019334 * r + 0.119193 * g + 0.950227 * b
    eps = 1e-6
    fx = torch.where(x > 0.008856, x.clamp_min(eps).pow(1.0 / 3.0), 7.787 * x + 16.0 / 116.0)
    fy = torch.where(y > 0.008856, y.clamp_min(eps).pow(1.0 / 3.0), 7.787 * y + 16.0 / 116.0)
    fz = torch.where(z > 0.008856, z.clamp_min(eps).pow(1.0 / 3.0), 7.787 * z + 16.0 / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return torch.stack((L, a, bb), dim=-1)


def _lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    L, a, b = lab.unbind(-1)
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0
    x = torch.where(fx ** 3 > 0.008856, fx ** 3, (fx - 16.0 / 116.0) / 7.787)
    y = torch.where(fy ** 3 > 0.008856, fy ** 3, (fy - 16.0 / 116.0) / 7.787)
    z = torch.where(fz ** 3 > 0.008856, fz ** 3, (fz - 16.0 / 116.0) / 7.787)
    r = 3.240479 * x - 1.537150 * y - 0.498535 * z
    g = -0.969256 * x + 1.875991 * y + 0.041556 * z
    bb = 0.055648 * x - 0.204043 * y + 1.057311 * z
    return torch.stack((r, g, bb), dim=-1).clamp(0.0, 1.0)


def _match_bands(mask: torch.Tensor):
    """Weights for colour statistics: (inner, outer), each (B, H, W, 1).

    inner = the fill just inside the hole edge, outer = the original plate just outside it. Matching the
    fill's inner band to the plate's outer band removes a colour step at the seam. (Before the audit fix of
    2026-11-27 both statistics were taken OUTSIDE the hole, where the composite equals the original, so
    the transfer was the identity and colour_match_mode did nothing.)
    """
    hole = (mask > 0.5).float().unsqueeze(1)  # (B,1,H,W)
    H, W = hole.shape[-2:]
    r = max(2, min(H, W) // 64)
    k = 2 * r + 1
    dil = F.max_pool2d(hole, k, stride=1, padding=r)
    ero = 1.0 - F.max_pool2d(1.0 - hole, k, stride=1, padding=r)
    outer = (dil - hole).clamp(0.0, 1.0)
    inner = (hole - ero).clamp(0.0, 1.0)
    # a hole thinner than the band: use the whole hole
    thin = inner.sum(dim=(1, 2, 3), keepdim=True) < 1
    inner = torch.where(thin, hole, inner)
    return inner.permute(0, 2, 3, 1), outer.permute(0, 2, 3, 1)


def _transfer(tgt: torch.Tensor, ref: torch.Tensor, w_tgt: torch.Tensor, w_ref: torch.Tensor):
    """Reinhard mean/std transfer of tgt (H,W,3) toward ref; None when either region is empty."""
    dt, dr = w_tgt.sum(), w_ref.sum()
    if float(dt) < 1 or float(dr) < 1:
        return None
    r_mean = (ref * w_ref).sum(dim=(0, 1)) / dr
    r_std = (((ref - r_mean) ** 2 * w_ref).sum(dim=(0, 1)) / dr).sqrt() + 1e-6
    t_mean = (tgt * w_tgt).sum(dim=(0, 1)) / dt
    t_std = (((tgt - t_mean) ** 2 * w_tgt).sum(dim=(0, 1)) / dt).sqrt() + 1e-6
    gain = (r_std / t_std).clamp(0.5, 2.0)  # a near-flat band must not blow the fill up
    return (tgt - t_mean) * gain + r_mean


def _color_match(filled: torch.Tensor, original: torch.Tensor,
                 mask: torch.Tensor, mode: str) -> torch.Tensor:
    """
    filled / original: (B, H, W, 3) float [0,1]
    mask:              (B, H, W)    float [0,1] (1 = inpaint region)

    Per frame, the fill's inner edge band is mean/std matched to the original's outer edge band
    (RGB for 'reinhard', LAB for 'lab_transfer'); only pixels inside the mask change.
    """
    if mode not in ("reinhard", "lab_transfer"):
        return filled
    out = filled.clone()
    inner, outer = _match_bands(mask)
    if mode == "reinhard":
        for f in range(out.shape[0]):
            _ic_check()
            shifted = _transfer(out[f], original[f], inner[f], outer[f])
            if shifted is None:
                continue
            inside = mask[f].unsqueeze(-1)
            out[f] = out[f] * (1.0 - inside) + shifted.clamp(0.0, 1.0) * inside
        return out
    ref_lab = _rgb_to_lab(original)
    tgt_lab = _rgb_to_lab(out)
    for f in range(out.shape[0]):
        _ic_check()
        shifted_lab = _transfer(tgt_lab[f], ref_lab[f], inner[f], outer[f])
        if shifted_lab is None:
            continue
        inside = mask[f].unsqueeze(-1)
        out[f] = out[f] * (1.0 - inside) + _lab_to_rgb(shifted_lab) * inside
    return out


# =====================================================================
# Inter-frame SSIM (filled region) — warning only
# =====================================================================
def _ssim_pair(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    """Plain Wang-Bovik SSIM, single window 11x11, masked region only."""
    win = 11
    a = a.permute(2, 0, 1).unsqueeze(0)
    b = b.permute(2, 0, 1).unsqueeze(0)
    k = torch.ones(1, 1, win, win, device=a.device, dtype=a.dtype) / (win * win)
    k = k.expand(3, 1, win, win)
    mu_a = F.conv2d(a, k, padding=win // 2, groups=3)
    mu_b = F.conv2d(b, k, padding=win // 2, groups=3)
    var_a = F.conv2d(a * a, k, padding=win // 2, groups=3) - mu_a ** 2
    var_b = F.conv2d(b * b, k, padding=win // 2, groups=3) - mu_b ** 2
    cov = F.conv2d(a * b, k, padding=win // 2, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / \
               ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    m = mask.unsqueeze(0).unsqueeze(0)
    if m.sum() < 1.0:
        return 1.0
    return float((ssim_map.mean(dim=1, keepdim=True) * m).sum() / (m.sum() * 1 + 1e-6))


def _temporal_ssim_check(filled: torch.Tensor, mask: torch.Tensor) -> List[Tuple[int, int, float]]:
    out: List[Tuple[int, int, float]] = []
    for i in range(filled.shape[0] - 1):
        _ic_check()
        joint = ((mask[i] + mask[i + 1]) > 0.5).to(filled.dtype)
        if joint.sum() < 16:
            continue
        s = _ssim_pair(filled[i], filled[i + 1], joint)
        if s < 0.85:
            out.append((i, i + 1, s))
    return out


# =====================================================================
# Boundary cleanup with stitch_blend_mask_crop
# =====================================================================
def _boundary_blend(filled: torch.Tensor, original_crop: torch.Tensor,
                    blend_mask: torch.Tensor) -> torch.Tensor:
    """
    filled / original_crop: (B, h, w, 3)
    blend_mask:             (B, h, w)  in [0, 1]; 0 outside, 1 deep inside fill
    """
    if blend_mask is None:
        return filled
    bm = blend_mask.to(filled.device).to(filled.dtype).clamp(0.0, 1.0).unsqueeze(-1)
    if bm.shape[1:3] != filled.shape[1:3]:
        bm = F.interpolate(bm.permute(0, 3, 1, 2), size=filled.shape[1:3],
                           mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    return original_crop * (1.0 - bm) + filled * bm


# =====================================================================
# The node
# =====================================================================
class ProPainterTemporalMEC:
    DESCRIPTION = (
        "Temporal video inpaint via ProPainter (RAFT + RFC + InpaintGenerator). "
        "Drop in between InpaintCropProMEC and InpaintStitchProMEC (stitch_mode blend or paste back)."
    )
    CATEGORY = "C2C/Inpaint"
    FUNCTION = "inpaint_temporal"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("inpainted_image", "info")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images":          ("IMAGE",),
                "masks":           ("MASK",),
                "stitch_data":     ("STITCH_DATA",),
                "neighbor_stride": ("INT",     {"default": 5,  "min": 1, "max": 20}),
                "ref_stride":      ("INT",     {"default": 10, "min": 1, "max": 50}),
                "raft_iter":       ("INT",     {"default": 20, "min": 1, "max": 100}),
                "subvideo_length": ("INT",     {"default": 30, "min": 8, "max": 300,
                                                "tooltip": "Frames per InpaintGenerator window. Lower = less VRAM. 8GB cards: 20-30. 12GB: 40-60. 24GB: 80+."}),
                "raft_chunk":      ("INT",     {"default": 16, "min": 1, "max": 64,
                                                "tooltip": "Frame-pairs per RAFT forward pass. Lower if you OOM on flow estimation. 8GB: 8-16. 24GB: 32+."}),
                "use_half":        ("BOOLEAN", {"default": True}),
                "blend_boundary":  ("BOOLEAN", {"default": True}),
                "color_match_mode": (["none", "reinhard", "lab_transfer"],
                                     {"default": "reinhard"}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, images, masks, stitch_data, neighbor_stride, ref_stride,
                   raft_iter, subvideo_length, use_half, blend_boundary,
                   color_match_mode, raft_chunk=16, **kwargs):
        return hash_args_and_kwargs(
            images, masks, stitch_data, neighbor_stride, ref_stride,
            raft_iter, subvideo_length, use_half, blend_boundary,
            color_match_mode, raft_chunk, **kwargs,
        )

    # ---------- main entry ----------
    def inpaint_temporal(self, images: torch.Tensor, masks: torch.Tensor,
                         stitch_data: Dict, neighbor_stride: int, ref_stride: int,
                         raft_iter: int, subvideo_length: int,
                         use_half: bool,
                         blend_boundary: bool, color_match_mode: str,
                         raft_chunk: int = 16):
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError(
                f"ProPainterTemporalMEC expects IMAGE [B,H,W,3], got {tuple(getattr(images, 'shape', ()))}"
            )
        if not isinstance(masks, torch.Tensor) or masks.ndim not in (3, 4):
            raise ValueError(
                f"ProPainterTemporalMEC expects MASK [B,H,W] or [B,H,W,1], got {tuple(getattr(masks, 'shape', ()))}"
            )
        with torch.no_grad():
            return self._inpaint_temporal_impl(
                images, masks, stitch_data, neighbor_stride, ref_stride,
                raft_iter, subvideo_length, use_half, blend_boundary,
                color_match_mode, raft_chunk,
            )

    def _inpaint_temporal_impl(self, images: torch.Tensor, masks: torch.Tensor,
                               stitch_data: Dict, neighbor_stride: int, ref_stride: int,
                               raft_iter: int, subvideo_length: int,
                               use_half: bool,
                               blend_boundary: bool, color_match_mode: str,
                               raft_chunk: int = 16):
        if images.shape[0] < 2:
            raise ValueError(
                f"ProPainterTemporalMEC needs at least 2 frames (got {images.shape[0]}): temporal inpainting "
                "propagates pixels between frames with optical flow. For a single image use a still-image "
                "inpaint node, or feed a clip of 2 frames or more."
            )
        if not HAS_PROPAINTER:
            require_propainter()  # raises ProPainterMissingError with install hint
        # Free any other models (SD checkpoint, VAE, encoders) sitting in VRAM
        # before we load the ProPainter bundle. ProPainter (RAFT + RFC +
        # InpaintGenerator) needs ~4-5GB on its own; on an 8GB card you OOM
        # immediately if a Wan/Flux checkpoint is still resident.
        try:
            import comfy.model_management as _mm  # type: ignore
            _mm.unload_all_models()
            _mm.soft_empty_cache()
        except Exception:
            pass
        import gc as _gc
        _gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        t0 = time.time()
        info_lines: List[str] = []

        B, H, W, C = images.shape
        if masks.dim() == 4:
            masks = masks.squeeze(-1)
        if masks.shape[0] != B:
            # Single-mask broadcast across video.
            masks = masks[:1].expand(B, -1, -1).contiguous()
        info_lines.append(f"frames={B} HxW={H}x{W} subvideo={subvideo_length}")
        # L9.469: RFC / InpaintGenerator reshape on /8 feature maps and RAFT needs >= 128 px, so replicate-pad the
        # frames (zero-pad the mask: padding is known content, never a hole) and crop every output back below.
        orig_images, orig_masks = images, masks
        images, masks, pad_hw = _pad_for_propainter(images, masks)
        if pad_hw != (0, 0):
            info_lines.append(f"padded_to={H + pad_hw[0]}x{W + pad_hw[1]}")

        models = load_models(half=use_half)
        dev = models.device

        try:
            video_pp = to_propainter_video(images, dev, models.half)
            mask_pp = to_propainter_mask(masks, dev, models.half)

            # Flatten the leading (1, B, ...) for RAFT consumption.
            video_bchw = video_pp.squeeze(0)  # (B, C, H, W)
            mask_b1hw = mask_pp.squeeze(0)    # (B, 1, H, W)

            # ---- RAFT bidirectional flow + consistency ----
            fwd, bwd, valid = _compute_bidirectional_flow(
                models.raft, video_bchw, iters=raft_iter, chunk=raft_chunk,
            )
            valid_ratio = float(valid.mean())
            info_lines.append(f"raft_valid={valid_ratio:.3f}")

            # Mask out inconsistent vectors so RFC re-fills them (no blur).
            inconsistent = (1.0 - valid)
            fwd = fwd * valid + 0.0 * inconsistent  # zero where invalid; RFC re-paints
            bwd = bwd * valid + 0.0 * inconsistent

            # ---- Recurrent flow completion ----
            # _complete_flow returns 5D tensors (1, B-1, 2, H, W) already.
            fwd_c, bwd_c = _complete_flow(models.flow_complete, fwd, bwd, mask_b1hw)

            # ---- InpaintGenerator sliding window ----
            filled_pp = _inpaint_window(
                models.inpaint, video_pp, mask_pp, fwd_c, bwd_c,
                neighbor_stride=neighbor_stride,
                ref_stride=ref_stride,
                subvideo_length=subvideo_length,
            )

            filled_bhwc = from_propainter_video(filled_pp)[:, :H, :W, :]  # (B, H, W, C) cpu, padding cropped
            images, masks = orig_images, orig_masks

            # ---- Color match (Reinhard / LAB) ----
            filled_bhwc = _color_match(filled_bhwc, images.cpu(),
                                       masks.cpu(), color_match_mode)
            info_lines.append(f"color_match={color_match_mode}")

            # ---- Boundary blend with stitch_blend_mask_crop ----
            if blend_boundary:
                bm = stitch_data.get("stitch_blend_mask_crop")
                if bm is not None:
                    filled_bhwc = _boundary_blend(filled_bhwc, images.cpu(), bm)
                    info_lines.append("boundary_blend=on")
                else:
                    info_lines.append("boundary_blend=requested_but_missing")

            # ---- Inter-frame SSIM diagnostic ----
            ssim_drops = _temporal_ssim_check(filled_bhwc, masks.cpu())
            if ssim_drops:
                info_lines.append(
                    "TEMPORAL_BLEED warnings: " + ", ".join(
                        f"f{a}->{b}={s:.3f}" for a, b, s in ssim_drops[:8]
                    )
                )
            else:
                info_lines.append("ssim_ok")

        finally:
            # Free intermediate GPU buffers (models stay cached for next run).
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        info_lines.append(f"elapsed={time.time() - t0:.2f}s")
        return (filled_bhwc.contiguous(), " | ".join(info_lines))


NODE_CLASS_MAPPINGS = {"ProPainterTemporalMEC": ProPainterTemporalMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"ProPainterTemporalMEC": "ProPainter Temporal Inpaint"}
