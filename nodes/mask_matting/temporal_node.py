"""MaskTemporalMEC — temporal stabilization + integrity check for mask batches.

This is the third pillar of the mask+matting stack on `main`, sitting between
``MaskOpsMEC`` (which produces per-frame masks) and ``MaskRefineMEC`` (which
cleans them spatially). It addresses two longstanding issues that show up on
video / animation batches:

1.  **Mask drag** — the existing ``_temporal_gaussian_smooth`` Gaussian along
    the batch dimension blurs the mask in time. On fast-moving subjects this
    leaves a smeared trail on every limb edge. We add an optical-flow warp
    mode (RAFT) so each frame's mask is *warped* into the next frame's
    coordinate system before blending — preserves crisp edges, removes
    flicker.

2.  **Silent failures** — when SAM 3 / SAM 3.1 drops out for a frame (text
    prompt mismatch, occlusion, low confidence) the produced mask is just
    blank or wildly different from its neighbours. We compute per-frame
    area / centroid / IoU drift versus the previous frame and emit a JSON
    report + a human-readable warning string. The report is also kept by
    ``integrity_bridge`` (GET /c2c/mask_integrity/recent) for tools.

Modes
-----
* ``none``        — passthrough.
* ``gaussian``    — legacy Gaussian along batch (kept for back-compat).
* ``raft_flow``   — torchvision RAFT-small optical flow, warp prev mask
                    forward, blend with current.
* ``dis_flow``    — L7.89: the same warp + blend with OpenCV DIS optical flow
                    (classical, NO weights, approximate: unreliable on very
                    large motion and motion blur), sampled along the
                    current->previous flow with a forward/backward
                    occlusion check. raft_flow also falls back to it when
                    the RAFT weights are absent or cannot be downloaded
                    (labelled in the log / warning / JSON; C2C setting
                    'Model-free fallbacks' off keeps the old passthrough).

Resource budget
---------------
* RAFT weights (~50 MB) are lazy-loaded on first use and released by
  ``free_vram()`` on errors.
* The model runs in inference_mode + fp16 (when on CUDA) at the input
  resolution.
* Single batch pass: O(B) forward calls, no growth in held state.

License: Apache-2.0 (this file). RAFT weights are torchvision's standard
``Raft_Small_Weights.DEFAULT`` redistributable under torchvision's BSD-3.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .._is_changed_util import hash_args_and_kwargs
from .utils import free_vram

log = logging.getLogger("MEC.MaskTemporal")

# ── lazy RAFT loader (torchvision) ──────────────────────────────────────
_RAFT_MODEL = None
_RAFT_DEV = None


def _load_raft(device: str):
    """Lazy-load RAFT-small. Returns (model, preprocess) or raises."""
    global _RAFT_MODEL, _RAFT_DEV
    if _RAFT_MODEL is not None and _RAFT_DEV == device:
        return _RAFT_MODEL
    try:
        from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "torchvision optical_flow.raft_small unavailable — "
            f"upgrade torchvision (>=0.13) to use raft_flow mode: {exc}"
        )
    weights = Raft_Small_Weights.DEFAULT
    # L9.262 (CNP-NODES-1 audit): the weights were fetched from the internet without the node's download consent
    import os
    import torch
    cached = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(str(weights.url)))
    if not os.path.isfile(cached):
        from .._download_policy import downloads_allowed
        if not downloads_allowed():
            raise RuntimeError(
                "Mask Track (stabilize, raft_flow) needs torchvision's RAFT-small weights (about 4 MB), which are not "
                f"on this machine ({cached}). Turn on allow_download on the node to fetch them once, or pick the "
                "gaussian mode.")
    model = raft_small(weights=weights, progress=False).to(device).eval()
    _RAFT_MODEL = (model, weights.transforms())
    _RAFT_DEV = device
    return _RAFT_MODEL


def _release_raft():
    global _RAFT_MODEL, _RAFT_DEV
    _RAFT_MODEL = None
    _RAFT_DEV = None
    free_vram()


try:
    from .._c2c_memguard import register as _c2c_mem_register
    _c2c_mem_register(
        "cnp.raft",
        _release_raft,
        lambda: _RAFT_MODEL is not None,
    )
except Exception:
    pass


# ── flow helpers ────────────────────────────────────────────────────────
def _warp_mask_by_flow(mask_hw: torch.Tensor, flow_2hw: torch.Tensor) -> torch.Tensor:
    """Warp a (H,W) mask by a (2,H,W) flow field via grid_sample.

    Flow is in pixel units, channel-0 = dx, channel-1 = dy. Output is the
    mask warped *forward* by the flow (i.e. the value at output pixel
    (x,y) is the input mask at (x-dx, y-dy)).
    """
    H, W = mask_hw.shape[-2:]
    device = mask_hw.device
    dtype = mask_hw.dtype
    # Build identity grid in normalized [-1,1] coords.
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    dx = flow_2hw[0].to(device=device, dtype=dtype)
    dy = flow_2hw[1].to(device=device, dtype=dtype)
    src_x = xx - dx
    src_y = yy - dy
    nx = (src_x / max(W - 1, 1)) * 2.0 - 1.0
    ny = (src_y / max(H - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([nx, ny], dim=-1).unsqueeze(0)  # (1,H,W,2)
    inp = mask_hw.view(1, 1, H, W)
    out = F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return out[0, 0].clamp(0, 1)


def _raft_flow_pair(img_a_chw: torch.Tensor, img_b_chw: torch.Tensor, device: str) -> torch.Tensor:
    """Compute optical flow from img_a -> img_b. Returns (2,H,W) on `device`."""
    model, preprocess = _load_raft(device)
    a = img_a_chw.unsqueeze(0).to(device)
    b = img_b_chw.unsqueeze(0).to(device)
    a, b = preprocess(a, b)
    with torch.no_grad():
        flows = model(a, b)
    return flows[-1][0]  # final iteration, drop batch


def _gray_u8(img_chw: torch.Tensor) -> np.ndarray:
    a = img_chw.detach().float().clamp(0, 1).cpu().numpy()
    g = 0.299 * a[0] + 0.587 * a[1] + 0.114 * a[2] if a.shape[0] >= 3 else a[0]
    return np.ascontiguousarray((g * 255.0 + 0.5).astype(np.uint8))


def _dis_warp_mask(mask_hw: torch.Tensor, img_a_chw: torch.Tensor, img_b_chw: torch.Tensor,
                   device: str) -> torch.Tensor:
    """L7.89: move the mask of frame a onto frame b with classical OpenCV DIS optical flow (no weights).

    grid_sample / remap need, at each pixel of b, the place it came from in a: that is the b -> a flow. Where that
    flow and the a -> b flow disagree (the pixel was hidden in a, or it left) the b -> a flow smears the subject into
    a trail behind it; there the a -> b flow gives a second answer and the smaller of the two is kept. Numbers:
    docs/evidence/L7.89/fix_round2.md (workspace)."""
    import cv2

    g_a, g_b = _gray_u8(img_a_chw), _gray_u8(img_b_chw)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)                                  # full resolution: tighter edges than the preset's half
    back = dis.calc(g_b, g_a, None)                        # (H,W,2) float32, b -> a
    fwd = dis.calc(g_a, g_b, None)                         # a -> b
    H, W = g_a.shape
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    src_x, src_y = xx + back[..., 0], yy + back[..., 1]
    m = mask_hw.detach().float().cpu().numpy()
    moved = cv2.remap(m, src_x, src_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    other = cv2.remap(m, xx - fwd[..., 0], yy - fwd[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                      borderValue=0)
    fwd_at_src = cv2.remap(fwd, src_x, src_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    err = ((fwd_at_src + back) ** 2).sum(-1)
    occluded = err > 0.05 * ((fwd_at_src ** 2).sum(-1) + (back ** 2).sum(-1)) + 1.0
    out = np.where(occluded, np.minimum(moved, other), moved)
    return torch.from_numpy(out.astype(np.float32)).to(device).clamp(0, 1)


def _raft_weights_unavailable(exc: BaseException) -> bool:
    """RAFT's weights could not be had: absent without consent, or the download failed (offline, server error, cut
    short). Anything else (out of memory, a bug) is not a reason to swap the method."""
    import http.client
    from . import _classic
    if isinstance(exc, (OSError, http.client.HTTPException)):      # URLError, HTTPError, timeouts, sockets, disk
        return True
    return (_classic.is_missing_model_error(exc) or "not on this machine" in str(exc)
            or "invalid hash value" in str(exc))


def _gaussian_temporal(mask_bhw: torch.Tensor, sigma: float) -> torch.Tensor:
    """1-D Gaussian along the batch (time) axis. Same as legacy
    ``_temporal_gaussian_smooth`` in inpaint_suite, reproduced here so
    this node is self-contained.
    """
    if sigma <= 0 or mask_bhw.shape[0] <= 1:
        return mask_bhw
    k = max(3, int(round(sigma * 4)) | 1)  # odd
    half = k // 2
    coords = torch.arange(-half, half + 1, dtype=mask_bhw.dtype, device=mask_bhw.device)
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    pad = mask_bhw[:1].expand(half, *mask_bhw.shape[1:])
    pad2 = mask_bhw[-1:].expand(half, *mask_bhw.shape[1:])
    padded = torch.cat([pad, mask_bhw, pad2], dim=0)
    out = torch.zeros_like(mask_bhw)
    for i in range(k):
        out = out + padded[i : i + mask_bhw.shape[0]] * g[i]
    return out.clamp(0, 1)


# ── integrity check ─────────────────────────────────────────────────────
def _mask_stats(m_hw: torch.Tensor) -> Tuple[float, Tuple[float, float]]:
    """Return (area_fraction, (cx_norm, cy_norm))."""
    H, W = m_hw.shape[-2:]
    bin_m = (m_hw > 0.5).float()
    area = float(bin_m.sum().item())
    total = float(H * W)
    if area < 1e-6:
        return 0.0, (0.5, 0.5)
    ys, xs = torch.nonzero(bin_m, as_tuple=True)
    cx = float(xs.float().mean().item()) / max(W - 1, 1)
    cy = float(ys.float().mean().item()) / max(H - 1, 1)
    return area / total, (cx, cy)


def _iou(a_hw: torch.Tensor, b_hw: torch.Tensor) -> float:
    a = (a_hw > 0.5).float()
    b = (b_hw > 0.5).float()
    inter = float((a * b).sum().item())
    union = float(((a + b) > 0).float().sum().item())
    return inter / max(union, 1e-6)


def compute_integrity(mask_bhw: torch.Tensor,
                       drop_threshold: float = 0.4,
                       jump_threshold: float = 0.15) -> Dict[str, Any]:
    """Per-frame drift detection.

    * Total mask dropout (area falls to 0) and re-appearance are always
      flagged.
    * area_ratio: frame i's area / frame i-1's area; when the relative
      drop meets or exceeds ``drop_threshold`` the frame is flagged
      (e.g. ``drop_threshold=0.4`` flags any frame whose mask shrank to
      60% or less of the previous frame).
    * centroid_delta: L2 distance in normalised coords; values greater
      than ``jump_threshold`` flag the frame.
    * iou_prev: IoU with the previous binary mask; when both frames
      are non-empty but IoU is below ``1 - drop_threshold`` the
      subject has likely jumped or been re-targeted.

    Returns dict suitable for JSON serialisation + a list of flagged
    frame indices.
    """
    B = mask_bhw.shape[0]
    frames: List[Dict[str, Any]] = []
    flagged: List[int] = []
    prev_area: Optional[float] = None
    prev_cx: Optional[float] = None
    prev_cy: Optional[float] = None
    prev_mask: Optional[torch.Tensor] = None
    for i in range(B):
        _ic_check()  # L9.547: Stop within one frame
        area, (cx, cy) = _mask_stats(mask_bhw[i])
        rec: Dict[str, Any] = {"i": i, "area": round(area, 5),
                                "cx": round(cx, 4), "cy": round(cy, 4)}
        if prev_area is not None:
            ratio = area / max(prev_area, 1e-6)
            cdist = float(((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2) ** 0.5)
            iou = _iou(mask_bhw[i], prev_mask) if prev_mask is not None else 1.0
            rec.update({
                "area_ratio": round(ratio, 4),
                "centroid_delta": round(cdist, 4),
                "iou_prev": round(iou, 4),
            })
            why: List[str] = []
            # Total mask dropout (mask had area, now zero) — always
            # flagged regardless of drop_threshold; this is the single
            # most important integrity event.
            if prev_area > 0 and area <= 0:
                why.append("mask dropout (area=0)")
            # Total mask reappearance after dropout.
            elif prev_area <= 0 and area > 0:
                why.append("mask reappeared after dropout")
            # Partial area drop (relative).  ratio = area / prev_area;
            # a drop of >= drop_threshold means new area is <= (1 - dt) of
            # previous — e.g. dt=0.4 flags any frame where mask shrank to
            # 60% or less of its previous size.
            elif area > 0 and prev_area > 0 and ratio <= (1.0 - drop_threshold):
                why.append(f"area drop to {ratio:.2f}x")
            if cdist > jump_threshold:
                why.append(f"centroid jump {cdist:.2f}")
            # IoU disconnect: when both masks are non-empty but their
            # overlap is below (1 - drop_threshold), the subject has
            # likely jumped or been re-targeted.
            if iou < (1.0 - drop_threshold) and prev_area > 0 and area > 0:
                why.append(f"low IoU {iou:.2f}")
            if why:
                rec["warn"] = "; ".join(why)
                flagged.append(i)
        frames.append(rec)
        prev_area, prev_cx, prev_cy = area, cx, cy
        prev_mask = mask_bhw[i]
    return {
        "B": B,
        "flagged_count": len(flagged),
        "flagged_frames": flagged,
        "frames": frames,
        "drop_threshold": drop_threshold,
        "jump_threshold": jump_threshold,
    }


# ── ComfyUI node ────────────────────────────────────────────────────────
class MaskTemporalMEC:
    CATEGORY = "MaskEditControl/MaskMatting"
    FUNCTION = "run"
    RETURN_TYPES = ("MASK", "STRING", "STRING")
    RETURN_NAMES = ("mask", "integrity_json", "warning")
    DESCRIPTION = (
        "Temporal stabilization + integrity check for video mask batches. "
        "Modes: none/gaussian/raft_flow/dis_flow (no weights, approximate). Emits a per-frame integrity report "
        "(area / centroid / IoU drift) and a human-readable warning string "
        "listing flagged frame indices."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image":  ("IMAGE",),
                "mask":   ("MASK",),
                "temporal_mode": (["none", "gaussian", "raft_flow", "dis_flow"], {"default": "none"}),
                "blend":  ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                      "tooltip": "Mix factor: 1.0 = pure warped-prev, 0.0 = current only."}),
                "sigma":  ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.1,
                                      "tooltip": "Gaussian sigma (gaussian mode only)."}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
                "drop_threshold":  ("FLOAT", {"default": 0.40, "min": 0.0, "max": 1.0, "step": 0.05,
                                              "tooltip": "Area-ratio / IoU below this flags the frame."}),
                "jump_threshold":  ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
                                              "tooltip": "Centroid jump in normalized coords above this flags the frame."}),
            }
        }

    @classmethod
    def IS_CHANGED(cls, image, mask, temporal_mode, blend, sigma, device,
                   drop_threshold, jump_threshold, **kwargs):
        return hash_args_and_kwargs(
            image, mask, temporal_mode, blend, sigma, device,
            drop_threshold, jump_threshold, **kwargs,
        )

    def run(self, image, mask, temporal_mode, blend, sigma, device,
             drop_threshold, jump_threshold):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("MaskTemporalMEC expects IMAGE tensor [B,H,W,C]")
        if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3, 4):
            raise ValueError("MaskTemporalMEC expects MASK tensor [H,W] or [B,H,W]")
        with torch.no_grad():
            return self._run_impl(
                image, mask, temporal_mode, blend, sigma, device,
                drop_threshold, jump_threshold,
            )

    def _run_impl(self, image, mask, temporal_mode, blend, sigma, device,
                  drop_threshold, jump_threshold):
        # Normalize tensor shapes.
        m = mask
        if m.dim() == 4:  # (B,H,W,1)
            m = m.squeeze(-1)
        if m.dim() == 2:
            m = m.unsqueeze(0)
        m = m.float().clamp(0, 1)
        B, H, W = m.shape

        dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"

        raft_note = ""
        fallback_note = ""
        if temporal_mode == "none" or B <= 1:
            out = m
        elif temporal_mode == "gaussian":
            out = _gaussian_temporal(m.to(dev), float(sigma)).to(m.device)
        elif temporal_mode in ("raft_flow", "dis_flow"):
            try:
                img = image
                if img.dim() == 4 and img.shape[-1] in (1, 3):
                    img_bchw = img.permute(0, 3, 1, 2).contiguous()
                else:
                    img_bchw = img
                if img_bchw.shape[1] == 1:
                    img_bchw = img_bchw.repeat(1, 3, 1, 1)

                def _frame(i):
                    """L9.655: frame i on the device, at the mask's size (the whole clip used to be uploaded)."""
                    fr = img_bchw[i:i + 1].float().to(dev)
                    if fr.shape[-2:] != (H, W):             # Ensure spatial alignment.
                        fr = F.interpolate(fr, size=(H, W), mode="bilinear", align_corners=False)
                    return fr[0]
                use_dis = temporal_mode == "dis_flow"
                if not use_dis:
                    try:                       # L7.89: weights unavailable -> classical DIS, said on the node
                        _load_raft(dev)
                    except Exception as exc:  # noqa: BLE001 - only unavailable weights may fall back
                        from . import _classic
                        if not (_classic.fallback_allowed() and _raft_weights_unavailable(exc)):
                            raise
                        use_dis = True
                        fallback_note = ("[raft_flow -> dis_flow] RAFT weights not available, so classical OpenCV DIS "
                                         "optical flow (no weights, APPROXIMATE: unreliable on very fast motion) warped "
                                         f"the masks instead. Why: {' '.join(str(exc).split())[:300]}")
                        log.warning("[MaskTemporal] %s", fallback_note)
                prev, img_a = m[0].to(dev), _frame(0)
                out_frames = [prev.to(m.device)]
                for i in range(1, B):
                    _ic_check()  # L9.525: Stop button
                    img_b = _frame(i)
                    if use_dis:
                        warped = _dis_warp_mask(prev, img_a, img_b, dev)
                    else:
                        flow = _raft_flow_pair(img_a, img_b, dev)
                        warped = _warp_mask_by_flow(prev, flow)
                    fused = float(blend) * warped + (1.0 - float(blend)) * m[i].to(dev)
                    prev, img_a = fused.clamp(0, 1), img_b
                    out_frames.append(prev.to(m.device))
                out = torch.stack(out_frames, dim=0)
            except Exception as exc:
                log.warning("[MaskTemporal] %s failed (%s) — passthrough.", temporal_mode, exc)
                _release_raft()
                out = m
                fallback_note = ""
                # L9.262: say it on the node, not only in the log (e.g. the RAFT weights need allow_download)
                raft_note = f"[{temporal_mode}] not applied, mask passed through unchanged: {exc}"
        else:
            out = m

        report = compute_integrity(out, float(drop_threshold), float(jump_threshold))
        if temporal_mode == "raft_flow" and B > 1:
            # audit 2026-11-27: the passthrough was said only on the warning output; the JSON says it too now
            report["raft_flow_applied"] = not raft_note
            if raft_note:
                report["raft_flow_error"] = raft_note
            if fallback_note:          # L7.89: the flow that really ran, and that it is approximate
                report["flow_engine"] = "opencv_dis (classical, approximate)"
                report["raft_flow_fallback"] = fallback_note
        elif temporal_mode == "dis_flow" and B > 1:
            report["dis_flow_applied"] = not raft_note
            report["flow_engine"] = "opencv_dis (classical, approximate)"
            if raft_note:
                report["dis_flow_error"] = raft_note
        warning = ""
        if report["flagged_count"] > 0:
            flagged_str = ", ".join(str(i) for i in report["flagged_frames"][:32])
            extra = "" if report["flagged_count"] <= 32 else f" (+{report['flagged_count']-32} more)"
            warning = (
                f"[MaskIntegrity] {report['flagged_count']}/{report['B']} "
                f"frames flagged: {flagged_str}{extra}"
            )
            log.warning(warning)
        if raft_note or fallback_note:
            note = raft_note or fallback_note
            warning = f"{note}\n{warning}" if warning else note

        # Release RAFT after the call if we loaded it (resource discipline).
        if temporal_mode == "raft_flow":
            _release_raft()

        # Keep the report in integrity_bridge (GET /c2c/mask_integrity/recent).
        try:
            from .integrity_bridge import publish as _integrity_publish
            extra: Dict[str, Any] = {}
            frames_arr = report.get("frames", [])
            if isinstance(frames_arr, list) and frames_arr:
                extra["area"] = [float(f.get("area", 0.0)) for f in frames_arr]
                extra["centroid_dx"] = [float(f.get("centroid_delta", 0.0)) for f in frames_arr]
                extra["iou_prev"] = [float(f.get("iou_prev", 1.0)) for f in frames_arr]
            _integrity_publish("MaskTemporalMEC", report, extra)
        except Exception:
            log.exception("[MaskTemporal] integrity publish failed")

        return (out, json.dumps(report), warning)


# L7.65 P07: the "stabilize" mode of Mask Track (nodes/mask_tracker_mec.py) runs this class; not registered on its own.
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
