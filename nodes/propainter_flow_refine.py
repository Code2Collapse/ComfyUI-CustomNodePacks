# FILE: nodes/propainter_flow_refine.py
# FEATURE: P2 — FlowRefineMEC (RAFT bidirectional flow + grid_sample warp + consistency mask)
# INTEGRATES WITH: nodes/propainter_bridge.py (RAFT loader)
"""
Standalone RAFT flow node. Takes two IMAGE batches, returns:
    - flow_field   (B, H, W, 2)  U,V in pixel units
    - warped       (B, H, W, C)  frame_a warped toward frame_b
    - consistency  (B, H, W)     1.0 where bidirectional flow agrees
"""
from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn.functional as F

from ._is_changed_util import hash_args_and_kwargs

from .propainter_bridge import (
    HAS_PROPAINTER,
    ProPainterMissingError,
    get_device,
    load_models,  # noqa: F401 - kept importable (tests and older callers patch it)
    load_raft,
    require_propainter,
)
try:                                                   # L9.111: Stop reaches the per-frame loops
    from ._interrupt_check import check as _ic_check
except ImportError:  # loaded by file path (tests / tools)
    try:
        from _interrupt_check import check as _ic_check
    except ImportError:
        def _ic_check() -> None:
            return None

log = logging.getLogger("MEC.flow_refine")

_RAFT_CHUNK = 8  # frame pairs per RAFT forward pass


def _to_raft(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Comfy IMAGE (B,H,W,C) [0,1] -> RAFT input (B,C,H,W) [-1,1].

    ProPainter's RAFT does not normalise its input: the `2 * (image / 255) - 1` lines of the original RAFT are
    commented out in its forward(), and ProPainter itself feeds `frames * 2 - 1`. Fed 0..255 (before 2026-12-31) the
    network ran far outside its range: about 2 px of flow error on a plain 3.7 px pan, instead of about 0.05 px."""
    x = images[..., :3].to(device).permute(0, 3, 1, 2).contiguous()
    return x.clamp(0.0, 1.0) * 2.0 - 1.0


def _grid_from_flow(flow_bchw: torch.Tensor) -> torch.Tensor:
    """flow (B, 2, H, W) -> sampling grid (B, H, W, 2) for grid_sample."""
    B, _, H, W = flow_bchw.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=flow_bchw.device, dtype=flow_bchw.dtype),
        torch.arange(W, device=flow_bchw.device, dtype=flow_bchw.dtype),
        indexing="ij",
    )
    grid = torch.stack((xx, yy), dim=0).unsqueeze(0).expand(B, -1, -1, -1)
    sample = grid + flow_bchw  # absolute pixel coords
    nx = 2.0 * sample[:, 0] / max(W - 1, 1) - 1.0
    ny = 2.0 * sample[:, 1] / max(H - 1, 1) - 1.0
    return torch.stack((nx, ny), dim=-1)


@torch.no_grad()
def _raft_pair(raft, a_b3hw: torch.Tensor, b_b3hw: torch.Tensor,
               iters: int) -> torch.Tensor:
    """Returns flow (B, 2, H, W) without padding artefacts."""
    from .propainter_bridge import InputPadder  # vendored
    if InputPadder is None:
        raise RuntimeError("InputPadder unavailable — vendored ProPainter missing at third_party/ProPainter/")
    # RAFT's coarsest correlation level is one pixel for a side of 120 px or less and its lookup then divides by zero:
    # the whole flow came back NaN. Such a side is padded to 128 first; larger pictures are untouched.
    h, w = int(a_b3hw.shape[-2]), int(a_b3hw.shape[-1])
    ph, pw = (128 - h if h <= 120 else 0), (128 - w if w <= 120 else 0)
    if ph or pw:
        pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
        a_b3hw, b_b3hw = (F.pad(x, pad, mode="replicate") for x in (a_b3hw, b_b3hw))
    padder = InputPadder(a_b3hw.shape)
    ap, bp = padder.pad(a_b3hw, b_b3hw)
    _, flow = raft(ap, bp, iters=iters, test_mode=True)
    flow = padder.unpad(flow)
    return flow[..., ph // 2:ph // 2 + h, pw // 2:pw // 2 + w] if ph or pw else flow


# =====================================================================
# Lucas-Kanade pyramid fallback (cv2-free, pure torch) — used when
# ProPainter / RAFT unavailable so the node still produces flow.
# =====================================================================
@torch.no_grad()
def _lk_pyramid_flow(a: torch.Tensor, b: torch.Tensor, levels: int = 3,
                     win: int = 9, iters: int = 5) -> torch.Tensor:
    """Coarse Lucas-Kanade dense flow. a,b: (B,1,H,W) gray; returns (B,2,H,W)."""
    B, _, H, W = a.shape
    flow = torch.zeros(B, 2, H, W, device=a.device, dtype=a.dtype)
    pyr_a = [a]
    pyr_b = [b]
    for _ in range(levels - 1):
        pyr_a.append(F.avg_pool2d(pyr_a[-1], 2))
        pyr_b.append(F.avg_pool2d(pyr_b[-1], 2))
    flow_lvl = torch.zeros(B, 2, pyr_a[-1].shape[-2], pyr_a[-1].shape[-1],
                           device=a.device, dtype=a.dtype)
    for lvl in reversed(range(levels)):
        if lvl != levels - 1:
            # Upsample to the exact size of this level (odd sizes: avg_pool floors, so x2 can be 1 px short;
            # that crashed every frame whose side is not a multiple of 4, audit 2026-11-27) and rescale each
            # component by its own size ratio.
            h0, w0 = flow_lvl.shape[-2:]
            h1, w1 = pyr_a[lvl].shape[-2:]
            flow_lvl = F.interpolate(flow_lvl, size=(h1, w1), mode="bilinear", align_corners=False)
            flow_lvl = flow_lvl * torch.tensor([w1 / w0, h1 / h0], device=a.device, dtype=a.dtype).view(1, 2, 1, 1)
        ai, bi = pyr_a[lvl], pyr_b[lvl]
        # Spatial gradients (Sobel)
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                          device=a.device, dtype=a.dtype).view(1, 1, 3, 3)
        sy = sx.transpose(2, 3)
        Ix = F.conv2d(ai, sx, padding=1)
        Iy = F.conv2d(ai, sy, padding=1)
        for _ in range(iters):
            warped = F.grid_sample(bi, _grid_from_flow(flow_lvl),
                                   mode="bilinear", padding_mode="border",
                                   align_corners=True)
            It = warped - ai
            kw = torch.ones(1, 1, win, win, device=a.device, dtype=a.dtype)
            Ixx = F.conv2d(Ix * Ix, kw, padding=win // 2)
            Iyy = F.conv2d(Iy * Iy, kw, padding=win // 2)
            Ixy = F.conv2d(Ix * Iy, kw, padding=win // 2)
            Ixt = F.conv2d(Ix * It, kw, padding=win // 2)
            Iyt = F.conv2d(Iy * It, kw, padding=win // 2)
            det = (Ixx * Iyy - Ixy * Ixy).clamp_min(1e-4)
            du = (-Iyy * Ixt + Ixy * Iyt) / det
            dv = (Ixy * Ixt - Ixx * Iyt) / det
            flow_lvl = flow_lvl + torch.cat((du, dv), dim=1)
        if lvl == 0:
            flow = flow_lvl
    return flow


def _rgb_to_gray(x_b3hw: torch.Tensor) -> torch.Tensor:
    w = torch.tensor([0.299, 0.587, 0.114], device=x_b3hw.device,
                     dtype=x_b3hw.dtype).view(1, 3, 1, 1)
    return (x_b3hw[:, :3] * w).sum(dim=1, keepdim=True)     # an RGBA frame: motion is read from the colour


# =====================================================================
# Public functional API (importable by the node and by tests)
# =====================================================================
def _opencv_flow(a_g: torch.Tensor, b_g: torch.Tensor, method: str) -> torch.Tensor:
    """L7.89: weight-free classical dense flow (OpenCV DIS or Farneback), a -> b, per frame on the CPU.

    a_g / b_g: (B, 1, H, W) gray in 0..1. Returns (B, 2, H, W) pixel-unit flow with a(x) ~ b(x + flow(x)).
    Approximate (no learned prior): weak in textureless areas, at large motion and at occlusions.
    """
    import cv2
    import numpy as np

    a8 = (a_g[:, 0].detach().float().cpu().clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).numpy()
    b8 = (b_g[:, 0].detach().float().cpu().clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).numpy()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if method == "dis" else None
    out = []
    for i in range(a8.shape[0]):
        _ic_check()
        if dis is not None:
            f = dis.calc(np.ascontiguousarray(a8[i]), np.ascontiguousarray(b8[i]), None)
        else:
            f = cv2.calcOpticalFlowFarneback(a8[i], b8[i], None, 0.5, 4, 21, 5, 7, 1.5, 0)
        out.append(torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1))
    return torch.stack(out, 0).to(device=a_g.device, dtype=a_g.dtype)


def compute_flow(frame_a: torch.Tensor, frame_b: torch.Tensor,
                 iters: int = 20, consistency_thr: float = 1.5, return_bwd: bool = False,
                 backend: str = "auto"):
    """
    frame_a / frame_b: (B, H, W, C) Comfy IMAGE.
    Returns:
        flow_bhw2     (B, H, W, 2)  pixel-unit U/V, FORWARD flow a -> b: a(x) ~ b(x + flow(x))
        warped_bhwc   (B, H, W, C)  b sampled at x + flow: b pulled onto a's pixel grid (~ a)
        consistency   (B, H, W)     1.0 where fwd/bwd agree
        bwd_bhw2      (B, H, W, 2)  only with return_bwd: flow b -> a, b(x) ~ a(x + bwd(x)) - the flow that moves
                                    a's content to where b has it (L9.196)
    backend: "auto" (default, unchanged: RAFT, else Lucas-Kanade) or the weight-free classical OpenCV backends
             "opencv_dis" / "opencv_farneback" (L7.89; approximate, never loads RAFT).
    """
    if backend not in ("auto", "opencv_dis", "opencv_farneback"):
        raise ValueError(f"unknown flow backend {backend!r}")
    dev = get_device()
    a = frame_a.to(dev)
    b = frame_b.to(dev)
    if a.shape != b.shape:
        raise ValueError(f"frame_a/b shape mismatch: {a.shape} vs {b.shape}")

    raft = None
    if backend != "auto":
        a_g = _rgb_to_gray(a.permute(0, 3, 1, 2).contiguous())
        b_g = _rgb_to_gray(b.permute(0, 3, 1, 2).contiguous())
        method = "dis" if backend == "opencv_dis" else "farneback"
        fwd = _opencv_flow(a_g, b_g, method)
        bwd = _opencv_flow(b_g, a_g, method)
    elif HAS_PROPAINTER:
        # The RAFT code can be present while its weights are not (offline machine, failed download): fall back to
        # LK then too, as the node's description promises, instead of failing the run (found by L2.37).
        # RAFT only: flow never needs the flow-completion / inpaint networks (audit 2026-11-27).
        try:
            raft = load_raft()
        except (FileNotFoundError, ProPainterMissingError) as exc:
            log.warning("[FlowRefineMEC] RAFT weights unavailable (%s) — using LK fallback", exc)
    if backend != "auto":
        pass
    elif raft is not None:
        rdev = next(raft.parameters()).device
        a_pp = _to_raft(a, rdev)
        b_pp = _to_raft(b, rdev)
        # RAFT keeps a correlation volume per pair: run the batch in chunks instead of all frames at once.
        n = int(a_pp.shape[0])
        fwd = torch.cat([_raft_pair(raft, a_pp[i:i + _RAFT_CHUNK], b_pp[i:i + _RAFT_CHUNK], iters=iters)
                         for i in range(0, n, _RAFT_CHUNK)], dim=0)
        bwd = torch.cat([_raft_pair(raft, b_pp[i:i + _RAFT_CHUNK], a_pp[i:i + _RAFT_CHUNK], iters=iters)
                         for i in range(0, n, _RAFT_CHUNK)], dim=0)
    else:
        if not HAS_PROPAINTER:
            log.warning("[FlowRefineMEC] ProPainter unavailable — using LK fallback")
        a_g = _rgb_to_gray(a.permute(0, 3, 1, 2).contiguous())
        b_g = _rgb_to_gray(b.permute(0, 3, 1, 2).contiguous())
        fwd = _lk_pyramid_flow(a_g, b_g, levels=3, win=9, iters=5)
        bwd = _lk_pyramid_flow(b_g, a_g, levels=3, win=9, iters=5)

    grid_fwd = _grid_from_flow(fwd)
    warped = F.grid_sample(b.permute(0, 3, 1, 2), grid_fwd,
                           mode="bilinear", padding_mode="border",
                           align_corners=True)
    warped_bhwc = warped.permute(0, 2, 3, 1).contiguous()

    # Bidirectional consistency: bwd warped by fwd should cancel fwd.
    bwd_warped = F.grid_sample(bwd, grid_fwd, mode="bilinear",
                               padding_mode="border", align_corners=True)
    diff = (fwd + bwd_warped).pow(2).sum(dim=1).sqrt()  # (B, H, W)
    consistency = (diff < consistency_thr).to(fwd.dtype)

    flow_bhw2 = fwd.permute(0, 2, 3, 1).contiguous()
    if return_bwd:
        return flow_bhw2.cpu(), warped_bhwc.cpu(), consistency.cpu(), bwd.permute(0, 2, 3, 1).contiguous().cpu()
    return flow_bhw2.cpu(), warped_bhwc.cpu(), consistency.cpu()


# =====================================================================
# Node
# =====================================================================
class FlowRefineMEC:
    DESCRIPTION = ("RAFT-based dense optical flow with bidirectional consistency "
                   "and grid_sample warping. Falls back to multi-scale LK when "
                   "ProPainter / RAFT isn't installed.")
    CATEGORY = "C2C/VFX"
    FUNCTION = "refine_flow"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("flow_field_rgb", "warped", "consistency")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frame_a":          ("IMAGE",),
                "frame_b":          ("IMAGE",),
                "iters":            ("INT", {"default": 20, "min": 1, "max": 100}),
                "consistency_thr":  ("FLOAT", {"default": 1.5, "min": 0.0, "max": 20.0,
                                               "step": 0.05}),
            },
            "optional": {
                "mask": ("MASK",),  # restricts visualization but flow is dense
            },
        }

    @classmethod
    def IS_CHANGED(cls, frame_a, frame_b, iters, consistency_thr, mask=None, **kwargs):
        return hash_args_and_kwargs(frame_a, frame_b, iters, consistency_thr, mask, **kwargs)

    def refine_flow(self, frame_a, frame_b, iters, consistency_thr, mask=None):
        if not isinstance(frame_a, torch.Tensor) or frame_a.ndim != 4 or frame_a.shape[-1] != 3:
            raise ValueError(
                f"FlowRefineMEC: frame_a must be IMAGE [B,H,W,3], got {tuple(getattr(frame_a, 'shape', ()))}"
            )
        if not isinstance(frame_b, torch.Tensor) or frame_b.ndim != 4 or frame_b.shape[-1] != 3:
            raise ValueError(
                f"FlowRefineMEC: frame_b must be IMAGE [B,H,W,3], got {tuple(getattr(frame_b, 'shape', ()))}"
            )
        if mask is not None and (not isinstance(mask, torch.Tensor) or mask.ndim not in (3, 4)):
            raise ValueError(
                f"FlowRefineMEC: mask must be MASK [B,H,W], got {tuple(getattr(mask, 'shape', ()))}"
            )
        with torch.no_grad():
            return self._refine_flow_impl(frame_a, frame_b, iters, consistency_thr, mask)

    def _refine_flow_impl(self, frame_a, frame_b, iters, consistency_thr, mask=None):
        flow, warped, consistency = compute_flow(
            frame_a, frame_b, iters=iters, consistency_thr=consistency_thr,
        )
        # Pack flow into an IMAGE (B,H,W,3): R=normalised U, G=normalised V, B=magnitude.
        u = flow[..., 0]
        v = flow[..., 1]
        mag = (u * u + v * v).sqrt()
        norm = mag.amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        flow_rgb = torch.stack(
            (
                (u / norm).clamp(-1.0, 1.0) * 0.5 + 0.5,
                (v / norm).clamp(-1.0, 1.0) * 0.5 + 0.5,
                (mag / norm).clamp(0.0, 1.0),
            ),
            dim=-1,
        ).contiguous()
        if mask is not None:
            m = mask.to(consistency.device)
            if m.dim() == 4:
                m = m.squeeze(-1)
            consistency = consistency * m.cpu()
        return (flow_rgb, warped, consistency)


NODE_CLASS_MAPPINGS = {"FlowRefineMEC": FlowRefineMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"FlowRefineMEC": "Flow Refine — RAFT"}
