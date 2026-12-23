"""
MaskFailureExplainerMEC – Diagnose why a mask failed and suggest fixes.

Input: image (B,H,W,C), mask (B,H,W) of unknown quality.
Runs a pure-tensor analysis pipeline:
  1. Brightness: mean luminance per frame. <0.15 = dark scene.
  2. Blur: Laplacian variance of image. <50 = blurry.
  3. Contrast at boundary: std of image pixels at mask edge ring. <0.05 = similar.
  4. Boundary color confusion: mean color distance inside vs outside mask boundary. <0.1 = too similar.
  5. Background complexity: edge density outside mask region. >0.3 = busy background.

Outputs:
  - explanation STRING: real computed values per-frame, specific actionable advice
  - problem_regions_mask MASK: heatmap of detected issues (not zeros)
  - severity_score FLOAT: 0-100 computed from metrics
  - suggested_method STRING: based on which conditions triggered

No models. Pure tensor math. VRAM Tier 1.
"""


from __future__ import annotations

from . import _interrupt_check as _IC
from ._is_changed_util import hash_args_and_kwargs
from ._gpu_oom import is_gpu_oom

import contextlib
import gc
import json
import logging
import time
import torch
import torch.nn.functional as F
try:                                                      # L9.547 perf: exact separable / GPU max pool
    from .mask_matting.utils import max_pool2d_exact
except Exception:                                         # standalone import (tests): same values
    def max_pool2d_exact(x, kernel_size, padding=0):
        return F.max_pool2d(x, kernel_size, 1, padding)

# ── Optional cv2 with torch fallback ──────────────────────────────────
from . import _progress as _PB
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# ── Device helper ─────────────────────────────────────────────────────

def _get_device(tensor: torch.Tensor) -> torch.device:
    """Return the device of the tensor — never hardcode 'cuda'."""
    return tensor.device


# ── Laplacian kernel (3x3 standard) ──────────────────────────────────

_LAPLACIAN_KERNEL = torch.tensor(
    [[0.0, 1.0, 0.0],
     [1.0, -4.0, 1.0],
     [0.0, 1.0, 0.0]], dtype=torch.float32
).unsqueeze(0).unsqueeze(0)  # (1,1,3,3)

_LAP_SCALE = 255.0 * 255.0   # 0-1 luma -> the 8-bit Laplacian-variance scale the blur threshold is written in

# ── Sobel kernels ────────────────────────────────────────────────────

_SOBEL_X = torch.tensor(
    [[-1.0, 0.0, 1.0],
     [-2.0, 0.0, 2.0],
     [-1.0, 0.0, 1.0]], dtype=torch.float32
).unsqueeze(0).unsqueeze(0)

_SOBEL_Y = torch.tensor(
    [[-1.0, -2.0, -1.0],
     [0.0,  0.0,  0.0],
     [1.0,  2.0,  1.0]], dtype=torch.float32
).unsqueeze(0).unsqueeze(0)


# ══════════════════════════════════════════════════════════════════════
#  Analysis functions — pure torch, batch-aware
# ══════════════════════════════════════════════════════════════════════

def _compute_luminance(image: torch.Tensor) -> torch.Tensor:
    """BT.709 luminance from (B,H,W,C) image → (B,H,W)."""
    return 0.2126 * image[:, :, :, 0] + 0.7152 * image[:, :, :, 1] + 0.0722 * image[:, :, :, 2]


def _compute_brightness(image: torch.Tensor) -> torch.Tensor:
    """Per-frame mean brightness. Returns (B,) tensor."""
    luma = _compute_luminance(image)  # (B,H,W)
    return luma.mean(dim=(-2, -1))  # (B,)


def _compute_blur_score_torch(gray: torch.Tensor) -> torch.Tensor:
    """Laplacian variance per frame via conv2d. gray: (B,H,W) → (B,) scores.

    Convention: higher = sharper, on the usual 8-bit scale (the variance of the Laplacian of a 0-255 image).
    Audit 2026-11-27 (c2c_backend_audit "65x blur scale bug"): the 0-1 variance was multiplied by 1000 instead of
    255^2 = 65025, so every score was 65x too small and an ordinary sharp frame (8-bit variance 1604) scored 24.6 -
    under the default blur_threshold 50, i.e. "blurry".
    """
    device = _get_device(gray)
    B, H, W = gray.shape
    if device.type != "cpu":
        # L9.562 review: no cuDNN conv (TF32) on the GPU - the same reflect-padded Laplacian as shifted adds in
        # float64, the variance rounded once to the input dtype
        p = F.pad(gray.double().unsqueeze(1), (1, 1, 1, 1), mode="reflect")[:, 0]
        lap = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4.0 * p[:, 1:-1, 1:-1]
        return (lap.var(dim=(-2, -1)) * _LAP_SCALE).to(gray.dtype)
    kernel = _LAPLACIAN_KERNEL.to(device=device, dtype=gray.dtype)
    # (B,1,H,W) for conv2d
    inp = gray.unsqueeze(1)
    # reflect, not zero padding: zeros drew a hard edge round every frame (a flat grey image scored 984 on the
    # 8-bit scale instead of 0); cv2.Laplacian also reflects at the border
    lap = F.conv2d(F.pad(inp, (1, 1, 1, 1), mode="reflect"), kernel)  # (B,1,H,W)
    lap = lap.squeeze(1)  # (B,H,W)
    # Variance of Laplacian per frame
    var_per_frame = lap.var(dim=(-2, -1))  # (B,)
    return var_per_frame * _LAP_SCALE


def _compute_blur_score_cv2(gray_np):
    """Laplacian variance via cv2 for a single HxW numpy array. Returns float."""
    lap = cv2.Laplacian(gray_np, cv2.CV_64F)
    return float(lap.var()) * _LAP_SCALE


def _laplacian_var64(luma: torch.Tensor) -> torch.Tensor:
    """L9.562: cv2.Laplacian(gray, CV_64F).var() * 255^2 for every frame at once, in float64 on the luma's device:
    the same 3x3 kernel, the same reflect-101 border (torch 'reflect') and the population variance numpy takes.
    Equal to the cv2 numbers up to float64 rounding (~1e-12 relative). luma (B,H,W), H and W >= 2."""
    p = F.pad(luma.double().unsqueeze(1), (1, 1, 1, 1), mode="reflect")[:, 0]
    c = p[:, 1:-1, 1:-1]
    lap = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4.0 * c
    return lap.var(dim=(-2, -1), unbiased=False) * _LAP_SCALE


def _compute_blur_score(image: torch.Tensor, luma: torch.Tensor | None = None) -> torch.Tensor:
    """Blur score per frame. Returns (B,) tensor. Uses cv2 if available, else torch.

    L9.562: on a GPU tensor the cv2 number is computed there for the whole chunk (_laplacian_var64); on the CPU the
    per-frame cv2 loop runs as before (same values bit for bit)."""
    if luma is None:
        luma = _compute_luminance(image)  # (B,H,W)
    if HAS_CV2:
        if luma.device.type != "cpu" and luma.shape[-1] >= 2 and luma.shape[-2] >= 2:
            return _laplacian_var64(luma).to(dtype=image.dtype)
        import numpy as np
        scores = []
        for i in _PB.track(range(luma.shape[0]), luma.shape[0], "MaskFailure"):
            _IC.check()
            gray_np = luma[i].cpu().numpy().astype(np.float64)
            scores.append(_compute_blur_score_cv2(gray_np))
        return torch.tensor(scores, device=_get_device(image), dtype=image.dtype)
    else:
        return _compute_blur_score_torch(luma)


def _or_window(b: torch.Tensor, r: int, dim: int) -> torch.Tensor:
    """OR of ``b`` (bool) over [x - r, x + r] along ``dim``, pixels outside the frame ignored. log2(2r+1) shifted ORs
    (doubling run lengths), whatever r."""
    n = b.shape[dim]
    pad_shape = list(b.shape)
    pad_shape[dim] = r
    z = torch.zeros(pad_shape, dtype=torch.bool, device=b.device)
    g = torch.cat([z, b, z], dim)                       # g[x] covers b[x - r]
    L, c = 2 * r + 1, 1
    N = g.shape[dim]

    def _or_shift(t: torch.Tensor, d: int) -> torch.Tensor:  # t[x] | t[x + d] (False past the end)
        if d >= N:
            return t
        out = t.clone()
        out.narrow(dim, 0, N - d).logical_or_(t.narrow(dim, d, N - d))
        return out

    while c * 2 <= L:
        g = _or_shift(g, c)
        c *= 2
    if c < L:
        g = _or_shift(g, L - c)
    return g.narrow(dim, 0, n)


def _bool_dilate(b: torch.Tensor, r: int) -> torch.Tensor:
    """L9.562: binary dilation of (..., H, W) bool by a (2r+1)^2 square, outside the frame ignored - the same pixels as
    max_pool2d(kernel 2r+1, padding r) on the 0/1 float mask (its padding is -inf), on any device, but on 1-byte
    booleans with ~2 log2(2r+1) whole-array ORs instead of float compares (the CPU max pool was 4.5 s of a 7 s run)."""
    if r <= 0:
        return b.clone()
    return _or_window(_or_window(b, r, -1), r, -2)


def _bool_erode(b: torch.Tensor, r: int) -> torch.Tensor:
    """Binary erosion, outside the frame ignored (= -max_pool2d(-x) with -inf padding, and = a min pool with
    replicate padding)."""
    return ~_bool_dilate(~b, r)


def _get_mask_edge_ring(mask: torch.Tensor, ring_width: int = 5) -> torch.Tensor:
    """Compute a binary edge ring around the mask boundary.

    mask: (B,H,W) → returns (B,H,W) binary ring.
    Dilation minus erosion of the binarised mask (L9.562: as exact boolean ops - the same ring as the max_pool2d pair
    it replaces, bit for bit).
    """
    binary = mask > 0.5
    pad = int(ring_width)
    ring = _bool_dilate(binary, pad) & ~_bool_erode(binary, pad)
    return ring.float()


def _sobel_mag(luma: torch.Tensor) -> torch.Tensor:
    """Sobel gradient magnitude (zero padding) of (B,H,W) luma - the map edge alignment, the torch background
    complexity and the heatmap's busy-background term all use (L9.562: computed once per chunk)."""
    if luma.device.type != "cpu":
        # L9.562 review: no cuDNN conv on the GPU (TF32 / other algorithms moved edge_iou by up to 0.02 against the
        # CPU): the same cross-correlation as explicit shifted adds in float64, rounded once to the luma's dtype
        p = F.pad(luma.double(), (1, 1, 1, 1))
        gx = (p[:, :-2, 2:] - p[:, :-2, :-2]) + 2.0 * (p[:, 1:-1, 2:] - p[:, 1:-1, :-2]) + (p[:, 2:, 2:] - p[:, 2:, :-2])
        gy = (p[:, 2:, :-2] - p[:, :-2, :-2]) + 2.0 * (p[:, 2:, 1:-1] - p[:, :-2, 1:-1]) + (p[:, 2:, 2:] - p[:, :-2, 2:])
        return (gx * gx + gy * gy).sqrt().to(luma.dtype)
    sx = _SOBEL_X.to(device=luma.device, dtype=luma.dtype)
    sy = _SOBEL_Y.to(device=luma.device, dtype=luma.dtype)
    inp = luma.unsqueeze(1)
    gx = F.conv2d(inp, sx, padding=1).squeeze(1)
    gy = F.conv2d(inp, sy, padding=1).squeeze(1)
    return (gx.pow(2) + gy.pow(2)).sqrt()


def _compute_boundary_contrast(image: torch.Tensor, mask: torch.Tensor, ring_width: int = 5,
                               ring: torch.Tensor | None = None, luma: torch.Tensor | None = None) -> torch.Tensor:
    """Std of image pixels at mask edge ring, per frame. Returns (B,).

    L9.562: all frames at once (masked two-pass std, sums accumulated in float64) instead of a per-frame boolean
    gather; equal to the per-frame torch.std up to float32 rounding."""
    if ring is None:
        ring = _get_mask_edge_ring(mask, ring_width=ring_width)  # (B,H,W)
    if luma is None:
        luma = _compute_luminance(image)  # (B,H,W)
    _IC.check()
    sel = ring > 0.5
    w = sel.to(luma.dtype)
    n = sel.sum(dim=(-2, -1))
    mean = luma.mul(w).sum(dim=(-2, -1), dtype=torch.float64) / n.clamp_min(1)
    d = (luma - mean.to(luma.dtype)[:, None, None]) * w
    ss = (d * d).sum(dim=(-2, -1), dtype=torch.float64)
    std = (ss / (n - 1).clamp_min(1)).sqrt()
    std = torch.where(n >= 2, std, torch.zeros_like(std))
    return std.to(device=_get_device(image), dtype=image.dtype)


def _compute_boundary_color_confusion(image: torch.Tensor, mask: torch.Tensor,
                                      ring_width: int = 5, ring: torch.Tensor | None = None) -> torch.Tensor:
    """Mean color distance between inside and outside mask at boundary. Returns (B,).

    At the mask boundary ring, compare mean color on the mask side vs bg side.
    L9.562: all frames at once (masked channel sums in float64); equal to the per-frame means up to float32 rounding.
    """
    if ring is None:
        ring = _get_mask_edge_ring(mask, ring_width=ring_width)  # (B,H,W)
    _IC.check()
    ring_mask = ring > 0.5
    b = mask > 0.5
    inside = ring_mask & b
    outside = ring_mask & (mask <= 0.5)
    ni = inside.sum(dim=(-2, -1))
    no = outside.sum(dim=(-2, -1))
    wi = inside.to(image.dtype)
    wo = outside.to(image.dtype)
    C = image.shape[-1]
    si = torch.stack([image[..., c].mul(wi).sum(dim=(-2, -1), dtype=torch.float64) for c in range(C)], -1)
    so = torch.stack([image[..., c].mul(wo).sum(dim=(-2, -1), dtype=torch.float64) for c in range(C)], -1)
    dist = (si / ni.clamp_min(1)[:, None] - so / no.clamp_min(1)[:, None]).abs().mean(-1)
    dist = torch.where((ni >= 1) & (no >= 1), dist, torch.zeros_like(dist))
    return dist.to(device=_get_device(image), dtype=image.dtype)


def _compute_bg_complexity_torch(image: torch.Tensor, mask: torch.Tensor,
                                 grad_mag: torch.Tensor | None = None) -> torch.Tensor:
    """Edge density in background region via Sobel. Returns (B,) in [0,1]."""
    device = _get_device(image)
    if grad_mag is None:
        grad_mag = _sobel_mag(_compute_luminance(image))  # (B,H,W)
    # Threshold edges at 0.1 to get binary edge map
    edge_binary = grad_mag > 0.1
    bg = mask <= 0.5  # (B,H,W)
    _IC.check()
    # L9.562: counted for all frames at once (integer counts: the same numbers as the per-frame loop)
    bg_pixels = bg.sum(dim=(-2, -1))
    hits = (edge_binary & bg).sum(dim=(-2, -1))
    out = torch.where(bg_pixels >= 1, hits.double() / bg_pixels.clamp_min(1).double(),
                      torch.zeros((), dtype=torch.float64, device=bg_pixels.device))
    return out.to(device=device, dtype=image.dtype)


def _compute_bg_complexity_cv2(image: torch.Tensor, mask: torch.Tensor,
                               luma: torch.Tensor | None = None) -> torch.Tensor:
    """Edge density in background region via cv2 Canny. Returns (B,).

    L9.562: the background mask crosses to the host once per chunk and the hits are counted (integers), not summed as
    float arrays; the 8-bit grey frame is made exactly as before. Same numbers bit for bit."""
    import numpy as np
    if luma is None:
        luma = _compute_luminance(image)  # (B,H,W)
    bg_all = (mask <= 0.5).cpu().numpy()
    luma_np = luma.cpu().numpy()
    B = image.shape[0]
    results = []
    for i in _PB.track(range(B), B, "MaskFailure"):
        _IC.check()
        gray_np = (luma_np[i] * 255).astype(np.uint8)
        edges = cv2.Canny(gray_np, 50, 150)
        bg_np = bg_all[i]
        bg_pixels = np.float32(np.count_nonzero(bg_np))
        if bg_pixels < 1:
            results.append(0.0)
        else:
            results.append(float(np.float32(np.count_nonzero((edges > 0) & bg_np)) / bg_pixels))
    return torch.tensor(results, device=_get_device(image), dtype=image.dtype)


def _compute_bg_complexity(image: torch.Tensor, mask: torch.Tensor, luma: torch.Tensor | None = None,
                           grad_mag: torch.Tensor | None = None) -> torch.Tensor:
    """Background complexity (edge density outside mask). Returns (B,)."""
    if HAS_CV2:
        return _compute_bg_complexity_cv2(image, mask, luma=luma)
    else:
        return _compute_bg_complexity_torch(image, mask, grad_mag=grad_mag)


# ══════════════════════════════════════════════════════════════════════
#  Problem regions heatmap
# ══════════════════════════════════════════════════════════════════════

def _build_problem_heatmap(
    image: torch.Tensor,
    mask: torch.Tensor,
    brightness: torch.Tensor,
    blur: torch.Tensor,
    boundary_contrast: torch.Tensor,
    color_confusion: torch.Tensor,
    bg_complexity: torch.Tensor,
    ring_width: int = 5,
    dark_t: float = 0.15,
    blur_t: float = 50.0,
    ring: torch.Tensor | None = None,
    luma: torch.Tensor | None = None,
    grad_mag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build a (B,H,W) heatmap highlighting problematic regions.

    Combines:
      - Low brightness regions → heatmap where image is dark
      - Blurry regions → high-frequency deficit areas
      - Boundary zone → where contrast/color confusion is bad
      - Complex bg → edge-dense background areas

    L9.562: all frames at once; each per-frame "if" became a per-frame switch (torch.where), and the terms are added
    in the old order, so the map is the same bit for bit (adding 0 where a frame's term was skipped is exact).
    """
    B, H, W, C = image.shape
    device = _get_device(image)
    dt = image.dtype

    if luma is None:
        luma = _compute_luminance(image)  # (B,H,W)
    if ring is None:
        ring = _get_mask_edge_ring(mask, ring_width=ring_width)  # (B,H,W)
    _IC.check()

    def _on(cond: torch.Tensor) -> torch.Tensor:                   # (B,) host/device bool -> (B,1,1) on device
        return cond.to(device=device).view(B, 1, 1)

    # the thresholds are compared in float64, as the old `tensor[i].item() < t` did
    f_dark = _on(brightness.double() < float(dark_t))
    f_ring = _on((boundary_contrast.double() < 0.05) | (color_confusion.double() < 0.1))
    f_bg = _on(bg_complexity.double() > 0.3)
    f_blur = _on(blur.double() < float(blur_t))
    zero = torch.zeros((), device=device, dtype=dt)

    heat = torch.zeros(B, H, W, device=device, dtype=dt)
    # Dark regions contribute where brightness is low
    heat = heat + torch.where(f_dark, (1.0 - luma).clamp(0.0, 1.0) * 0.3, zero)
    # Boundary problems: highlight ring where contrast is low
    heat = heat + torch.where(f_ring, ring * 0.4, zero)
    # Background complexity: highlight edges in bg
    if bool(f_bg.any()):
        edges = grad_mag if grad_mag is not None else _sobel_mag(luma)
        bg_mask = (mask <= 0.5).to(dt)
        heat = heat + torch.where(f_bg, edges * bg_mask * 0.3, zero)
    # If blur is bad, add a uniform low-level heat (blur is global)
    heat = heat + torch.where(f_blur, torch.full((), 0.15, device=device, dtype=dt), zero)
    # Ensure some signal even if no issues detected (baseline from mask edge)
    heat = heat + ring * 0.05
    return heat.clamp(0.0, 1.0)


# ══════════════════════════════════════════════════════════════════════
#  Severity scoring
# ══════════════════════════════════════════════════════════════════════

# MANUAL bug-fix (Apr 2026): severity-score component weights extracted as
# named constants so they can be calibrated against a labeled set without
# editing function bodies. Each weight is the maximum penalty contribution
# for its metric (full 100 = bad image+bad mask combination).
_SEV_W_DARK     = 20.0
_SEV_W_BLUR     = 20.0
_SEV_W_CONTRAST = 20.0
_SEV_W_COLOR    = 20.0
_SEV_W_BG       = 20.0


# ╔══════════════════════════════════════════════════════════════════════
#  Mask-centric quality metrics (v2 — Nov 2026)
#  The image-side metrics (brightness/blur/contrast/color/bg) were tripping
#  the same "blurry → sharpen" branch every time. The metrics below score
#  the MASK ITSELF so the explainer can name the actual defect.
# ╚══════════════════════════════════════════════════════════════════════

# Thresholds — calibrated against the v2-ai-spine smoke fixtures.
_THR_COVERAGE_LO      = 0.001   # below this = effectively empty
_THR_COVERAGE_HI      = 0.95    # above this = over-segmented (mask whole frame)
_THR_FRAGMENTATION    = 3       # > N disconnected components = fragmented
_THR_HOLES_FRACTION   = 0.005   # holes >0.5 % of mask area = holey
_THR_JAGGEDNESS       = 2.5     # perimeter² / (4π·area) > 2.5 = very irregular
_THR_BIMODAL_SOFT     = 0.02    # < 2 % of pixels in mid-alpha = fully binary
_THR_EDGE_IOU         = 0.20    # boundary↔image-gradient IoU below this = misaligned
_THR_TRUNCATION       = 0.20    # >20 % of mask perimeter on frame border = cut off

_SEV_W_COVERAGE       = 14.0
_SEV_W_FRAGMENT       = 12.0
_SEV_W_HOLES          = 10.0
_SEV_W_JAGGED         =  8.0
_SEV_W_BIMODAL        =  8.0
_SEV_W_EDGE_IOU       = 14.0
_SEV_W_TRUNCATION     =  6.0


def _components_count_is_exact() -> bool:
    """L7.55: False when neither cv2 nor scipy is importable; the count then falls back to 1/0 (a guess)."""
    if HAS_CV2:
        return True
    try:
        import scipy.ndimage  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def _connected_components_count(binary_np) -> int:
    """Count 4-connected components in a HxW uint8 binary mask."""
    if HAS_CV2:
        n, _ = cv2.connectedComponents(binary_np, connectivity=4)
        return max(0, int(n) - 1)  # subtract background label
    try:
        from scipy.ndimage import label as _label  # type: ignore
        _, n = _label(binary_np > 0)
        return int(n)
    except Exception:
        return 1 if binary_np.any() else 0


def _holes_fraction(binary_np) -> float:
    """Return (interior-hole area) / (mask area), clamped to [0,1].

    Mask must be HxW uint8 in {0,1}. Critically, the floodFill seed is chosen
    from a *background* pixel on the frame border — seeding at (0,0)
    silently fails whenever the corner happens to lie inside the mask.
    """
    if not HAS_CV2:
        return 0.0
    np = __import__("numpy")
    inv = (binary_np == 0).astype("uint8")
    h, w = inv.shape
    # Locate any background border pixel (mask==0 on row 0 / row h-1 / col 0 / col w-1).
    seed = None
    for x in range(w):
        if inv[0, x]:
            seed = (x, 0); break
        if inv[h - 1, x]:
            seed = (x, h - 1); break
    if seed is None:
        for y in range(h):
            if inv[y, 0]:
                seed = (0, y); break
            if inv[y, w - 1]:
                seed = (w - 1, y); break
    if seed is None:
        # No background on the border at all → the mask either fills the
        # frame or wraps every edge; there is no exterior to flood from, so
        # the concept of "interior holes" is undefined here.
        return 0.0
    # Audit 2026-11-27 (c2c_backend_audit "split-bg hole bug", :473 area): one flood from ONE border pixel left every
    # other border-touching background region (a bar from top to bottom splits the background in two) counted as a
    # "hole" (holes_frac 1.0 for a plain vertical bar). Flood from a background frame around the image instead, which
    # reaches every exterior region at once.
    ff = np.pad(inv, 1, constant_values=1)
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), dtype="uint8"), (0, 0), 2)
    holes = (ff[1:-1, 1:-1] == 1)
    mask_area = float(binary_np.sum())
    if mask_area < 1.0:
        return 0.0
    return min(float(holes.sum()) / mask_area, 1.0)


def _perimeter_pixels(binary_np) -> float:
    """4-connected perimeter (# of mask pixels with at least one bg neighbour)."""
    np = __import__("numpy")
    m = binary_np > 0
    if not m.any():
        return 0.0
    # Shift each direction and find pixels whose neighbour is bg
    up    = np.pad(m, ((1, 0), (0, 0)), mode="constant")[:-1, :]
    down  = np.pad(m, ((0, 1), (0, 0)), mode="constant")[1:, :]
    left  = np.pad(m, ((0, 0), (1, 0)), mode="constant")[:, :-1]
    right = np.pad(m, ((0, 0), (0, 1)), mode="constant")[:, 1:]
    boundary = m & ~(up & down & left & right)
    return float(boundary.sum())


def _compute_mask_quality(image: torch.Tensor, mask: torch.Tensor, grad_mag: torch.Tensor | None = None) -> dict:
    """Compute the mask-centric metric bank. Returns a dict of (B,) tensors.

    L9.562: every per-pixel count runs for all frames at once on the tensors' device (the GPU in a GPU chunk) and
    crosses to the host as integers in one sync; only the two OpenCV counts (components, holes) stay a per-frame loop
    on a uint8 copy of the mask. The integer counts are the old ones exactly, so every value is the same bit for bit
    for the same grad_mag (on the GPU the Sobel map itself may differ from the CPU's by float32 rounding)."""
    import math
    import numpy as np
    device = _get_device(image)
    dtype = image.dtype
    B, H, W = mask.shape
    total = float(H * W)

    # Gradient magnitude for edge-IoU.
    if grad_mag is None:
        grad_mag = _sobel_mag(_compute_luminance(image))
    _IC.check()
    mask_ring = _get_mask_edge_ring(mask, ring_width=2)
    mb = mask > 0.5
    area = mb.sum(dim=(-2, -1))

    # 4-connected perimeter: mask pixels with at least one background neighbour (outside the frame = background)
    pm = F.pad(mb.to(torch.uint8), (1, 1, 1, 1)).bool()
    interior = pm[:, :-2, 1:-1] & pm[:, 2:, 1:-1] & pm[:, 1:-1, :-2] & pm[:, 1:-1, 2:]
    perim = (mb & ~interior).sum(dim=(-2, -1))
    border = (mb[:, 0, :].sum(-1) + mb[:, -1, :].sum(-1) + mb[:, :, 0].sum(-1) + mb[:, :, -1].sum(-1))
    # alpha bimodality: the old ((m > 0.05) & (m < 0.95)).float().mean() - an exact count over N in float32
    # (the division on the CPU: a CUDA divide-by-scalar multiplies by the reciprocal, 1 ulp off - L9.562 review)
    soft_n = ((mask > 0.05) & (mask < 0.95)).sum(dim=(-2, -1))

    # edge alignment: the share of the mask's boundary lying within 2 px of a strong image edge (0..1).
    # Audit 2026-11-27 (c2c_backend_audit "impossible edge_iou cap ~0.02", :473): this was the IoU of the
    # boundary ring with the top 30 % of ALL pixels by gradient, which cannot exceed ring area / 30 % of the frame:
    # a mask lying exactly on the image's only edges scored 0.0046 at 1080p and "edge_misalignment" fired on every
    # mask. A strong edge = gradient above a quarter of the frame's 99th-percentile gradient.
    ring_n = (mask_ring > 0.5).sum(dim=(-2, -1))
    flat = grad_mag.reshape(B, -1)
    p99 = flat.kthvalue(max(1, int(0.99 * flat.shape[1])), dim=1).values
    strong = grad_mag > torch.clamp_min(0.25 * p99, 1e-6)[:, None, None]
    near_edge = _bool_dilate(strong, 2)                       # = max_pool2d(5, padding 2) > 0.5 (exact booleans)
    inner = _bool_erode(mb, 1)                                # = the old 3x3 min pool with replicate padding
    boundary = mb & ~inner                                                                  # frame edge is no boundary
    nb = boundary.sum(dim=(-2, -1))
    hit = (boundary & near_edge).sum(dim=(-2, -1))

    counts = torch.stack([area, perim, border, ring_n, nb, hit]).cpu().tolist()            # one host sync
    soft_l = soft_n.cpu().to(torch.float32) / total
    m_all = mb.cpu().numpy().astype(np.uint8)

    cov_l, frag_l, holes_l, jag_l, eiou_l, trunc_l = [], [], [], [], [], []
    for i in _PB.track(range(B), B, "MaskFailure"):
        _IC.check()
        a_i, p_i, b_i, r_i, nb_i, hit_i = (int(c[i]) for c in counts)
        a_f = float(a_i)
        m_np = m_all[i]
        # 1. coverage
        cov_l.append(a_f / total if total > 0 else 0.0)
        # 2. fragmentation — # of connected components
        frag_l.append(float(_connected_components_count(m_np)))
        # 3. interior holes
        holes_l.append(_holes_fraction(m_np))
        # 4. boundary jaggedness — isoperimetric quotient inverted
        P = float(p_i) if a_f > 4.0 else 0.0
        jag_l.append((P * P) / (4.0 * math.pi * a_f) if a_f > 4.0 else 0.0)
        # 6. edge alignment (see above)
        eiou_l.append((hit_i / nb_i if nb_i > 0 else 0.0) if r_i > 1 else 0.0)
        # 7. truncation — fraction of mask *perimeter* lying on the frame border.
        # Dividing by mask area (the v1 formulation) made thin shapes score
        # tiny and half-frame masks score ~0, missing every real truncation.
        trunc_l.append(min(float(b_i) / P, 1.0) if (a_f > 0 and P > 0.0) else 0.0)

    def _t(vals):
        return torch.tensor(vals, device=device, dtype=dtype)

    return {
        "coverage": _t(cov_l),
        "fragmentation": _t(frag_l),
        "holes_frac": _t(holes_l),
        "jaggedness": _t(jag_l),
        "bimodality": soft_l.to(device=device, dtype=dtype),
        "edge_iou": _t(eiou_l),
        "truncation": _t(trunc_l),
    }


def _mask_quality_findings(mq: dict) -> list[tuple[str, str]]:
    """Translate metric values into (issue_key, advice) pairs (deduped, mean across batch)."""
    out: list[tuple[str, str]] = []
    cov = mq["coverage"].mean().item()
    frag = mq["fragmentation"].mean().item()
    holes = mq["holes_frac"].mean().item()
    jag = mq["jaggedness"].mean().item()
    bim = mq["bimodality"].mean().item()
    eiou = mq["edge_iou"].mean().item()
    trunc = mq["truncation"].mean().item()

    if cov < _THR_COVERAGE_LO:
        out.append((
            "empty_mask",
            "Mask is effectively empty (<0.1% coverage). The segmenter "
            "did not find the subject. Re-prompt with a different point/box "
            "or switch to a text-prompt model (GroundingDINO/Florence2).",
        ))
    elif cov > _THR_COVERAGE_HI:
        out.append((
            "over_segmented",
            "Mask covers >95% of the frame — the segmenter selected the "
            "background. Invert the mask or supply a negative prompt / "
            "background point.",
        ))
    if frag > _THR_FRAGMENTATION:
        out.append((
            "fragmented",
            f"Mask is split into {int(frag)} disconnected components. "
            "Run hole-fill + morphological close in Mask Refiner, or filter "
            "to the largest blob.",
        ))
    if holes > _THR_HOLES_FRACTION and cov > 0.02 and frag < 100:
        out.append((
            "interior_holes",
            f"Mask has interior holes covering {holes*100:.1f}% of its area. "
            "Enable hole_fill in Mask Refiner (subject_class=object) before "
            "matting.",
        ))
    if jag > _THR_JAGGEDNESS:
        out.append((
            "jagged_boundary",
            f"Boundary is highly irregular (isoperimetric quotient "
            f"{jag:.2f} — round shape = 1.0). Apply guided filter + light "
            "feather, or re-run matter with a wider trimap unknown band.",
        ))
    if bim < _THR_BIMODAL_SOFT:
        out.append((
            "fully_binary",
            "Mask is fully binary (no soft alpha). Hair, motion blur and "
            "translucency cannot be preserved — re-run with a matter "
            "(ViTMatte) instead of a hard segmenter.",
        ))
    if eiou < _THR_EDGE_IOU:
        out.append((
            "edge_misalignment",
            f"Mask boundary aligns poorly with image edges (alignment "
            f"{eiou:.2f}). The mask is bleeding into the background — enable "
            "auto_edge_lock in Mask Refiner with the correct subject_class "
            "(face/garment/object).",
        ))
    if trunc > _THR_TRUNCATION:
        out.append((
            "subject_truncated",
            f"{trunc*100:.1f}% of the mask sits on the frame border — the "
            "subject is cut off. Crop / pad the input or accept truncation "
            "in your composite.",
        ))
    return out


def _compute_severity(
    brightness: torch.Tensor,
    blur: torch.Tensor,
    boundary_contrast: torch.Tensor,
    color_confusion: torch.Tensor,
    bg_complexity: torch.Tensor,
    mq: dict | None = None,
    dark_t: float = 0.15,
    blur_t: float = 50.0,
) -> float:
    """Compute a 0-100 severity score (mean across batch).

    Each metric contributes up to its named weight (see ``_SEV_W_*`` above).
    The thresholds (0.15, 50.0, 0.05, 0.1, 0.3) match ``_THRESHOLD_*``
    used in the explanation builder, keeping numerics consistent.
    """
    # Average across batch
    b = brightness.mean().item()
    bl = blur.mean().item()
    bc = boundary_contrast.mean().item()
    cc = color_confusion.mean().item()
    bg = bg_complexity.mean().item()

    score = 0.0
    # Dark scene penalty (only if dark)
    score += _SEV_W_DARK     * max(0.0, 1.0 - min(b / max(dark_t, 1e-6), 1.0))
    # Blur penalty
    score += _SEV_W_BLUR     * max(0.0, 1.0 - min(bl / max(blur_t, 1e-6), 1.0))
    # Low boundary contrast penalty
    score += _SEV_W_CONTRAST * max(0.0, 1.0 - min(bc / 0.05, 1.0))
    # Color confusion penalty
    score += _SEV_W_COLOR    * max(0.0, 1.0 - min(cc / 0.1, 1.0))
    # Background complexity penalty
    score += _SEV_W_BG       * min(bg / 0.3, 1.0)

    # Mask-centric penalties (v2 additions)
    if mq is not None:
        cov = mq["coverage"].mean().item()
        frag = mq["fragmentation"].mean().item()
        holes = mq["holes_frac"].mean().item()
        jag = mq["jaggedness"].mean().item()
        bim = mq["bimodality"].mean().item()
        eiou = mq["edge_iou"].mean().item()
        trunc = mq["truncation"].mean().item()

        # Coverage extremes (empty OR full)
        if cov < _THR_COVERAGE_LO:
            score += _SEV_W_COVERAGE
        elif cov > _THR_COVERAGE_HI:
            score += _SEV_W_COVERAGE * 0.7
        # Fragmentation — saturating ramp
        if frag > _THR_FRAGMENTATION:
            score += _SEV_W_FRAGMENT * min((frag - _THR_FRAGMENTATION) / 6.0, 1.0)
        # Holes — gated by coverage + non-fragmented (noise spam guard)
        if holes > _THR_HOLES_FRACTION and cov > 0.02 and frag < 100:
            score += _SEV_W_HOLES * min(holes / 0.05, 1.0)
        # Jagged boundary
        if jag > _THR_JAGGEDNESS:
            score += _SEV_W_JAGGED * min((jag - _THR_JAGGEDNESS) / 4.0, 1.0)
        # Bimodality (only flag if mask exists)
        if cov > _THR_COVERAGE_LO and bim < _THR_BIMODAL_SOFT:
            score += _SEV_W_BIMODAL
        # Edge alignment (only flag if mask exists)
        if cov > _THR_COVERAGE_LO and eiou < _THR_EDGE_IOU:
            score += _SEV_W_EDGE_IOU * (1.0 - eiou / _THR_EDGE_IOU)
        # Truncation
        if trunc > _THR_TRUNCATION:
            score += _SEV_W_TRUNCATION * min((trunc - _THR_TRUNCATION) / 0.5, 1.0)

    return round(min(max(score, 0.0), 100.0), 2)


# ══════════════════════════════════════════════════════════════════════
#  Explanation + suggested method
# ══════════════════════════════════════════════════════════════════════

_THRESHOLD_DARK = 0.15
_THRESHOLD_BLUR = 50.0
_THRESHOLD_CONTRAST = 0.05
_THRESHOLD_COLOR = 0.1
_THRESHOLD_BG = 0.3


def _build_explanation(
    brightness: torch.Tensor,
    blur: torch.Tensor,
    boundary_contrast: torch.Tensor,
    color_confusion: torch.Tensor,
    bg_complexity: torch.Tensor,
    severity: float,
    B: int, H: int, W: int,
    mq: dict | None = None,
    dark_t: float = 0.15,
    blur_t: float = 50.0,
) -> str:
    """Build a detailed, per-frame explanation string with actionable advice."""
    lines = []
    lines.append(f"[MEC] Mask Failure Analysis — {B} frame(s), {H}x{W}")
    lines.append(f"Overall severity: {severity:.1f}/100")
    lines.append("")

    issues_found = []

    for i in _PB.track(range(B), B, "MaskFailure"):
        _IC.check()
        frame_prefix = f"Frame {i}" if B > 1 else "Image"
        frame_issues = []

        b = brightness[i].item()
        bl = blur[i].item()
        bc = boundary_contrast[i].item()
        cc = color_confusion[i].item()
        bg = bg_complexity[i].item()

        lines.append(f"--- {frame_prefix} ---")
        lines.append(f"  Brightness:         {b:.4f}" + (" ⚠ DARK SCENE" if b < dark_t else " ✓"))
        lines.append(f"  Blur score:         {bl:.2f}" + (" ⚠ BLURRY" if bl < blur_t else " ✓"))
        lines.append(f"  Boundary contrast:  {bc:.4f}" + (" ⚠ LOW CONTRAST" if bc < _THRESHOLD_CONTRAST else " ✓"))
        lines.append(f"  Color confusion:    {cc:.4f}" + (" ⚠ COLORS TOO SIMILAR" if cc < _THRESHOLD_COLOR else " ✓"))
        lines.append(f"  BG complexity:      {bg:.4f}" + (" ⚠ BUSY BACKGROUND" if bg > _THRESHOLD_BG else " ✓"))

        if b < dark_t:
            frame_issues.append("dark_scene")
        if bl < blur_t:
            frame_issues.append("blurry")
        if bc < _THRESHOLD_CONTRAST:
            frame_issues.append("low_boundary_contrast")
        if cc < _THRESHOLD_COLOR:
            frame_issues.append("color_confusion")
        if bg > _THRESHOLD_BG:
            frame_issues.append("busy_background")

        if frame_issues:
            lines.append(f"  Issues: {', '.join(frame_issues)}")
        else:
            lines.append("  No significant issues detected.")

        issues_found.extend(frame_issues)
        lines.append("")

    # Actionable advice
    unique_issues = list(dict.fromkeys(issues_found))

    # ----- v2: mask-centric metrics block -----
    mq_findings: list[tuple[str, str]] = []
    if mq is not None:
        lines.append("--- Mask quality (batch mean) ---")
        lines.append(f"  Coverage:           {mq['coverage'].mean().item()*100:.2f}%")
        _cc_note = "" if _components_count_is_exact() else " (approximate: cv2 and scipy unavailable, 1 = any mask)"
        lines.append(f"  Components:         {mq['fragmentation'].mean().item():.0f}{_cc_note}")
        lines.append(f"  Interior holes:     {mq['holes_frac'].mean().item()*100:.2f}% of mask area")
        lines.append(f"  Boundary jagged:    {mq['jaggedness'].mean().item():.2f} (round=1.00)")
        lines.append(f"  Soft-alpha pixels:  {mq['bimodality'].mean().item()*100:.2f}%")
        lines.append(f"  Edge alignment:     {mq['edge_iou'].mean().item():.2f}")
        lines.append(f"  Frame-border share: {mq['truncation'].mean().item()*100:.2f}% of mask")
        lines.append("")
        mq_findings = _mask_quality_findings(mq)

    if unique_issues or mq_findings:
        lines.append("=== Recommendations ===")
        if "dark_scene" in unique_issues:
            lines.append("• Dark scene: Try boosting image brightness/gamma before masking, or use a model with low-light capability (e.g., SAM2 with auto-point prompts).")
        if "blurry" in unique_issues:
            lines.append("• Blurry image: Apply sharpening before mask generation, or use a matting model (ViTMatte) that handles soft edges.")
        if "low_boundary_contrast" in unique_issues:
            lines.append("• Low boundary contrast: The subject blends with background at the edge. Use trimap-based matting (ViTMatte) or manual boundary refinement.")
        if "color_confusion" in unique_issues:
            lines.append("• Color confusion at boundary: Subject and background have similar colors. Use text-prompt segmentation (GroundingDINO/Florence2) or manual point prompts.")
        if "busy_background" in unique_issues:
            lines.append("• Busy background: High edge density behind subject. Use a model with strong figure-ground separation (RMBG, BiRefNet) or hierarchical SAM2 segmenter.")
        for _, advice in mq_findings:
            lines.append(f"• {advice}")
    else:
        lines.append("=== No significant issues detected ===")
        lines.append("The image+mask combination appears healthy. If masking still fails, consider increasing model resolution or using manual prompts.")

    return "\n".join(lines)


def _suggest_method(
    brightness: torch.Tensor,
    blur: torch.Tensor,
    boundary_contrast: torch.Tensor,
    color_confusion: torch.Tensor,
    bg_complexity: torch.Tensor,
    mq: dict | None = None,
    dark_t: float = 0.15,
    blur_t: float = 50.0,
) -> str:
    """Suggest the best masking method based on which conditions triggered."""
    # Average across batch
    b = brightness.mean().item()
    bl = blur.mean().item()
    bc = boundary_contrast.mean().item()
    cc = color_confusion.mean().item()
    bg = bg_complexity.mean().item()

    suggestions: list[str] = []

    # Mask-centric routing wins over image-centric routing because a defect
    # in the mask itself dictates the next tool, regardless of the image.
    if mq is not None:
        cov   = mq["coverage"].mean().item()
        frag  = mq["fragmentation"].mean().item()
        holes = mq["holes_frac"].mean().item()
        jag   = mq["jaggedness"].mean().item()
        bim   = mq["bimodality"].mean().item()
        eiou  = mq["edge_iou"].mean().item()
        trunc = mq["truncation"].mean().item()

        if cov < _THR_COVERAGE_LO:
            suggestions.append("Re-segment with GroundingDINO + SAM2 text prompt (mask is empty)")
        elif cov > _THR_COVERAGE_HI:
            suggestions.append("Invert mask or supply negative background point (mask covers whole frame)")
        if eiou < _THR_EDGE_IOU and cov > _THR_COVERAGE_LO:
            suggestions.append("Mask Refiner with auto_edge_lock=True, subject_class=face/garment/object (mask is bleeding)")
        if bim < _THR_BIMODAL_SOFT and cov > _THR_COVERAGE_LO:
            suggestions.append("ViTMatte / Matte-Anything for soft alpha (hard mask cannot hold hair / motion blur)")
        if holes > _THR_HOLES_FRACTION:
            suggestions.append("Mask Refiner: enable_hole_fill + morph_close (interior holes detected)")
        if frag > _THR_FRAGMENTATION:
            suggestions.append("Largest-blob filter or morph_close in Mask Refiner (mask is fragmented)")
        if jag > _THR_JAGGEDNESS:
            suggestions.append("Guided filter + light feather in Mask Refiner (jagged boundary)")
        if trunc > _THR_TRUNCATION:
            suggestions.append("Crop/pad input before masking (subject is cut off by frame border)")

    has_dark = b < dark_t
    has_blur = bl < blur_t
    has_low_contrast = bc < _THRESHOLD_CONTRAST
    has_color_confusion = cc < _THRESHOLD_COLOR
    has_busy_bg = bg > _THRESHOLD_BG

    if has_color_confusion or has_low_contrast:
        suggestions.append("ViTMatte (trimap-based matting handles boundary ambiguity)")
    if has_dark:
        suggestions.append("SAM2 with auto-point prompts (robust in low light)")
    if has_blur:
        suggestions.append("ViTMatte (handles soft/blurry edges via alpha matting)")
    if has_busy_bg:
        suggestions.append("RMBG or BiRefNet (strong figure-ground separation)")

    if not suggestions:
        return "auto (no significant issues — any segmentation method should work)"

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for s in suggestions:
        key = s.split("(")[0].strip()
        if key not in seen:
            seen.add(key)
            unique.append(s)

    return " → ".join(unique[:4]) if unique else "auto"


# ══════════════════════════════════════════════════════════════════════
#  L9.174 (A25): temporal failure timeline + corrective-action preview
# ══════════════════════════════════════════════════════════════════════

_ANALYZE_CHUNK = 16          # L9.553: frames per analysis chunk (metrics are per frame; bounds the peak RAM)
# L9.562 (owner 2026-12-16 "use the GPU"): a CPU clip is analysed on ComfyUI's CUDA device, chunked by this VRAM
# budget. Per frame: the full-size upload (image + mask, float32) plus ~24 float32 analysis-size maps (luma, ring,
# Sobel, masks, the float64 Laplacian, the heatmap). C2C_MORPH_GPU=0 (the pack's switch for mask maths on the GPU)
# keeps it on the CPU; an OOM finishes the clip on the CPU with the same numbers.
_ANALYZE_GPU_BYTES = 2 << 30
_PROGRESS_STEPS = 8                   # L9.562 review: chunks a clip is at least split into (progress granularity)
_ANALYZE_GPU_MIN_ELEMS = 1 << 20      # below ~1 MPix in the clip the copies cost more than they save


def _analysis_device(image: torch.Tensor):
    """The CUDA device to analyse a CPU clip on, or None (stay where the tensors are)."""
    import os
    if image.device.type != "cpu" or image.shape[0] * image.shape[1] * image.shape[2] < _ANALYZE_GPU_MIN_ELEMS:
        return None
    if os.environ.get("C2C_MORPH_GPU", "1") == "0" or not torch.cuda.is_available():
        return None
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
    except Exception:  # noqa: BLE001 - outside ComfyUI
        dev = torch.device("cuda")
    return dev if getattr(dev, "type", "") == "cuda" else None


@contextlib.contextmanager
def _no_tf32():
    """L9.562 review: full float32 on CUDA for the analysis (TF32 off for cuDNN conv and cuBLAS matmul), the previous
    settings restored afterwards. torch >= 2.9 has fp32_precision (mixing it with the legacy allow_tf32 flags warns
    and can raise), older torch the allow_tf32 flags. Never fails the analysis."""
    saved = []
    try:
        targets = [getattr(torch.backends.cuda, "matmul", None), getattr(torch.backends.cudnn, "conv", None)]
        if all(t is not None and hasattr(t, "fp32_precision") for t in targets):
            for t in targets:
                saved.append((t, "fp32_precision", t.fp32_precision))
                t.fp32_precision = "ieee"
        else:
            for t in (torch.backends.cudnn, torch.backends.cuda.matmul):
                saved.append((t, "allow_tf32", t.allow_tf32))
                t.allow_tf32 = False
    except Exception:  # noqa: BLE001 - an unknown torch: the GPU path has no conv / matmul left anyway
        pass
    try:
        yield
    finally:
        for t, k, v in reversed(saved):
            try:
                setattr(t, k, v)
            except Exception:  # noqa: BLE001
                pass


def _free_vram_bytes(dev) -> int | None:
    """Free VRAM on ``dev`` incl. torch's own reusable cache (comfy's get_free_memory), None when unknown."""
    try:
        import comfy.model_management as mm
        return int(mm.get_free_memory(dev))
    except Exception:  # noqa: BLE001 - outside ComfyUI
        try:
            return int(torch.cuda.mem_get_info(dev)[0])
        except Exception:  # noqa: BLE001
            return None


_VRAM_MARGIN = 1 << 30        # L9.562 review 2: always leave this much VRAM free for the rest of the graph


def _gpu_chunk_frames(H: int, W: int, aH: int, aW: int, dev=None) -> int:
    """Frames per GPU chunk: _ANALYZE_GPU_BYTES, capped by the VRAM actually free (minus _VRAM_MARGIN) so a busy card
    is never pushed into an OOM or the driver's slow system-memory fallback; 0 = not even one frame fits (use the CPU)."""
    per = H * W * 4 * 4 + aH * aW * 4 * 24
    budget = _ANALYZE_GPU_BYTES
    if dev is not None and getattr(dev, "type", "") == "cuda":
        free = _free_vram_bytes(dev)
        budget = 0 if free is None else min(budget, max(0, free - _VRAM_MARGIN))
    n = int(budget // max(1, per))
    return 0 if n < 1 else min(_ANALYZE_CHUNK, n)


def _analyze_chunk(image_a: torch.Tensor, mask_a: torch.Tensor, rw: int, dark_t: float, blur_t: float):
    """L9.562: every metric of one chunk, sharing the luma, the ring and the Sobel map (the ring was built four times
    per chunk before - 4.5 s of a 7 s CPU run at 8 x 1920^2). Runs on the chunk's device."""
    luma = _compute_luminance(image_a)
    ring = _get_mask_edge_ring(mask_a, ring_width=rw)
    grad = _sobel_mag(luma)
    br = luma.mean(dim=(-2, -1))                                                  # == _compute_brightness
    bl = _compute_blur_score(image_a, luma=luma)
    # A22 L9.136: ring_width / blur_threshold / brightness_threshold reach the metrics
    bc = _compute_boundary_contrast(image_a, mask_a, ring_width=rw, ring=ring, luma=luma)
    cc = _compute_boundary_color_confusion(image_a, mask_a, ring_width=rw, ring=ring)
    bg = _compute_bg_complexity(image_a, mask_a, luma=luma, grad_mag=grad)
    mq = _compute_mask_quality(image_a, mask_a, grad_mag=grad)
    heat = _build_problem_heatmap(image_a, mask_a, br, bl, bc, cc, bg, ring_width=rw, dark_t=dark_t, blur_t=blur_t,
                                  ring=ring, luma=luma, grad_mag=grad)
    return (br, bl, bc, cc, bg), mq, heat, _area_centroid(mask_a)
_CENTROID_JUMP = 0.1          # centroid moved more than 10 % of the image diagonal between frames


def _frame_flags(i, vals, cov, dark_t, blur_t):
    flags = []
    if vals["brightness"] < dark_t:
        flags.append("dark")
    if vals["blur"] < blur_t:
        flags.append("blurry")
    if vals["boundary_contrast"] < _THRESHOLD_CONTRAST:
        flags.append("low_boundary_contrast")
    if vals["color_confusion"] < _THRESHOLD_COLOR:
        flags.append("color_confusion")
    if vals["bg_complexity"] > _THRESHOLD_BG:
        flags.append("busy_background")
    if cov < _THR_COVERAGE_LO:
        flags.append("empty_mask")
    elif cov > _THR_COVERAGE_HI:
        flags.append("over_segmented")
    return flags


def _area_centroid(mask_a: torch.Tensor):
    """Per-frame mask area and centroid (y, x) of the binarised mask, each (B,) float32 (L9.553: one chunk at a time)."""
    _, H, W = mask_a.shape
    binm = (mask_a > 0.5).to(torch.float32)
    areas = binm.sum(dim=(1, 2))
    ys = torch.arange(H, dtype=torch.float32, device=binm.device).view(1, H, 1)
    xs = torch.arange(W, dtype=torch.float32, device=binm.device).view(1, 1, W)
    cy = (binm * ys).sum(dim=(1, 2)) / areas.clamp_min(1.0)
    cx = (binm * xs).sum(dim=(1, 2)) / areas.clamp_min(1.0)
    return areas, cy, cx


def _build_timeline(brightness, blur, boundary_contrast, color_confusion, bg_complexity, mq, mask_a,
                    dark_t, blur_t, area_jump_threshold) -> dict:
    """Per-frame metrics and problem flags (same thresholds as the explanation) plus area / centroid jumps."""
    if isinstance(mask_a, tuple):                     # L9.553: (areas, cy, cx, H, W) from _area_centroid per chunk
        areas, cy, cx, H, W = mask_a
        B = int(areas.shape[0])
    else:
        B, H, W = mask_a.shape
        areas, cy, cx = _area_centroid(mask_a)
    diag = (H * H + W * W) ** 0.5
    frames, problem, counts = [], [], {}
    for i in range(B):
        vals = {"brightness": float(brightness[i]), "blur": float(blur[i]),
                "boundary_contrast": float(boundary_contrast[i]), "color_confusion": float(color_confusion[i]),
                "bg_complexity": float(bg_complexity[i])}
        cov = float(mq["coverage"][i])
        flags = _frame_flags(i, vals, cov, dark_t, blur_t)
        area_change = centroid_shift = None
        if i > 0:
            prev, cur = float(areas[i - 1]), float(areas[i])
            if prev > 0:
                area_change = (cur - prev) / prev
            elif cur > 0:
                area_change = float("inf")
            if prev > 0 and cur > 0:
                centroid_shift = float(((cy[i] - cy[i - 1]) ** 2 + (cx[i] - cx[i - 1]) ** 2) ** 0.5) / diag
        if area_change is not None and abs(area_change) > float(area_jump_threshold):
            flags.append("area_jump")
        if centroid_shift is not None and centroid_shift > _CENTROID_JUMP:
            flags.append("centroid_jump")
        for f in flags:
            counts[f] = counts.get(f, 0) + 1
        if flags:
            problem.append(i)
        frames.append({"frame": i, **{k: round(v, 5) for k, v in vals.items()}, "coverage": round(cov, 6),
                       "area_change": (None if area_change is None else
                                       ("inf" if area_change == float("inf") else round(area_change, 5))),
                       "centroid_shift": None if centroid_shift is None else round(centroid_shift, 5),
                       "flags": flags})
    return {"frames": frames,
            "summary": {"frames": B, "problem_frames": problem, "flag_counts": counts,
                        "area_jump_threshold": float(area_jump_threshold), "centroid_jump_threshold": _CENTROID_JUMP}}


# L9.174 (A25): inputs appended after the A28 audit (tests/test_a28_cnp_a_layout.py leaves them out of the A28 hash)
APPENDED_AFTER_A28 = ("area_jump_threshold", "preview_fix", "fix_radius_px")

FIX_OPS = ("none", "auto", "fill_holes", "remove_specks", "close_gaps", "smooth_edges", "dilate", "erode", "invert")
_AUTO_FIX = (("over_segmented", "invert"), ("interior_holes", "fill_holes"), ("fragmented", "remove_specks"),
             ("jagged_boundary", "smooth_edges"))


def _dilate(m, r):
    return max_pool2d_exact(m.unsqueeze(1), 2 * r + 1, r).squeeze(1)


def _erode(m, r):
    return 1.0 - _dilate(1.0 - m, r)


def _fill_holes_frame(b):
    """b: HxW bool numpy -> holes filled (background not reachable from the border becomes mask)."""
    import numpy as np
    if HAS_CV2:
        inv = (~b).astype("uint8")
        h, w = inv.shape
        ff = np.pad(inv, 1, constant_values=1)            # a background frame around: one flood reaches all exterior
        cv2.floodFill(ff, np.zeros((h + 4, w + 4), dtype="uint8"), (0, 0), 2)
        return b | (ff[1:-1, 1:-1] == 1)
    try:
        from scipy.ndimage import binary_fill_holes  # type: ignore
        return binary_fill_holes(b)
    except Exception:
        t = torch.from_numpy(~b).float()
        reach = torch.zeros_like(t)
        reach[0, :], reach[-1, :], reach[:, 0], reach[:, -1] = t[0, :], t[-1, :], t[:, 0], t[:, -1]
        for _ in range(t.shape[0] + t.shape[1]):
            _IC.check()  # L9.525: Stop button
            nxt = _dilate(reach.unsqueeze(0), 1).squeeze(0) * t
            if torch.equal(nxt, reach):
                break
            reach = nxt
        return b | ~(reach > 0).numpy()


def _remove_specks_frame(b):
    """Keep the largest component and every component >= 1 % of it. None when no labeller is available."""
    import numpy as np
    if HAS_CV2:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(b.astype("uint8"), connectivity=8)
        sizes = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.zeros(0)
    else:
        try:
            from scipy.ndimage import label as _label  # type: ignore
            lab, n0 = _label(b, structure=np.ones((3, 3)))
            n = n0 + 1
            sizes = np.bincount(lab.ravel())[1:]
        except Exception:
            return None
    if len(sizes) == 0:
        return b
    keep = [i + 1 for i, s in enumerate(sizes) if s >= 0.01 * sizes.max()]
    return np.isin(lab, keep)


def _apply_fix(mask, op, r):
    """mask (B,H,W) float -> corrected copy. The input tensor is never modified."""
    m = mask.clone().to(torch.float32)
    if op == "invert":
        return 1.0 - m
    if op == "dilate":
        return _dilate(m, r)
    if op == "erode":
        return _erode(m, r)
    if op == "close_gaps":
        return _erode(_dilate(m, r), r)
    if op == "smooth_edges":
        k = 2 * r + 1
        x = torch.arange(k, dtype=torch.float32) - r
        g = torch.exp(-(x ** 2) / (2 * max(r / 2.0, 0.5) ** 2))
        g = (g / g.sum()).to(m.device)
        y = F.conv2d(F.pad(m.unsqueeze(1), (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), g.view(1, 1, k, 1)).squeeze(1)
        return ((y - 0.5) * 2.0 + 0.5).clamp(0.0, 1.0)       # re-sharpened soft edge, smooth contour
    if op in ("fill_holes", "remove_specks"):
        out = []
        for i in range(m.shape[0]):
            _IC.check()  # L9.525: Stop button
            b = (m[i] > 0.5).cpu().numpy()
            f = _fill_holes_frame(b) if op == "fill_holes" else _remove_specks_frame(b)
            if f is None:
                raise RuntimeError("Mask Failure Explainer: remove_specks needs OpenCV or SciPy to label components; "
                                   "neither is installed.")
            t = torch.from_numpy(f.astype("float32")).to(m.device)
            # keep soft values where the mask was kept; added pixels become 1, removed ones 0
            out.append(torch.where((t > 0.5) & (m[i] > 0.5), m[i], t))
        return torch.stack(out)
    raise ValueError(f"Mask Failure Explainer: unknown preview_fix {op!r}; choose one of {', '.join(FIX_OPS)}")


def _mq_means(mq: dict) -> dict:
    return {k: round(float(v.float().mean()), 6) for k, v in mq.items()}


# ══════════════════════════════════════════════════════════════════════
#  Node class
# ══════════════════════════════════════════════════════════════════════

class MaskFailureExplainerMEC:
    """Diagnose why a mask failed and suggest fixes.

    Runs five pure-tensor analysis metrics on the image+mask pair and
    produces an explanation, a problem-regions heatmap, a severity score,
    and a suggested masking method.
    """

    VRAM_TIER = 1

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Input image(s) — (B,H,W,C) float32 [0,1].",
                }),
                "mask": ("MASK", {
                    "tooltip": "Mask to diagnose — (B,H,W) float32 [0,1]. Can be from any segmentation method.",
                }),
            },
            "optional": {
                "ring_width": ("INT", {
                    "default": 5, "min": 1, "max": 50, "step": 1,
                    "tooltip": "Width in pixels of the boundary ring used for contrast/color analysis.",
                }),
                "blur_threshold": ("FLOAT", {
                    "default": 50.0, "min": 0.0, "max": 1000.0, "step": 1.0,
                    "tooltip": "Laplacian variance threshold below which the image is considered blurry.",
                }),
                "brightness_threshold": ("FLOAT", {
                    "default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Mean brightness threshold below which the scene is considered dark.",
                }),
                # L9.174 (A25), appended: defaults = the behaviour of every saved workflow
                "area_jump_threshold": ("FLOAT", {
                    "default": 0.25, "min": 0.01, "max": 10.0, "step": 0.01,
                    "tooltip": "Timeline: a frame whose mask area changes by more than this fraction of the "
                               "previous frame's area is flagged 'area_jump' (0.25 = 25 %).",
                }),
                "preview_fix": (list(FIX_OPS), {
                    "default": "none",
                    "tooltip": "Corrective-action preview (non-destructive): apply one mask operation and return "
                               "the result as corrected_mask with before/after mask metrics in fix_report. auto "
                               "picks from the findings (holes -> fill_holes, fragments -> remove_specks, jagged "
                               "-> smooth_edges, whole frame -> invert). none: corrected_mask is the analysed mask.",
                }),
                "fix_radius_px": ("INT", {
                    "default": 3, "min": 1, "max": 64, "step": 1,
                    "tooltip": "Radius in pixels for dilate / erode / close_gaps / smooth_edges.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "MASK", "FLOAT", "STRING", "STRING", "MASK", "STRING")
    RETURN_NAMES = ("explanation", "problem_regions_mask", "severity_score", "suggested_method",
                    "timeline_json", "corrected_mask", "fix_report")
    OUTPUT_TOOLTIPS = (
        "Human-readable diagnosis explaining likely failure causes.",
        "Heatmap mask highlighting regions most likely to be problematic.",
        "Overall severity score in [0, 100] (higher means more issues).",
        "Suggested masking method or refinement to try next.",
        "Per-frame metrics and problem flags (dark, blurry, low boundary contrast, colour confusion, busy "
        "background, empty / whole-frame mask, area and centroid jumps) plus the list of problem frames, as JSON.",
        "The mask after the preview_fix operation (the analysed mask unchanged when preview_fix is none).",
        "Which fix was applied and why, with the mask metrics before and after, as JSON.",
    )
    FUNCTION = "analyze"
    CATEGORY = "C2C/Diagnostics"
    DESCRIPTION = (
        "Diagnose why a mask might be failing. Analyzes brightness, blur, "
        "boundary contrast, color confusion, and background complexity. "
        "Outputs a detailed explanation, problem heatmap, severity score, "
        "and suggested masking method."
    )

    @classmethod
    def IS_CHANGED(cls, image, mask, ring_width=5, blur_threshold=50.0,
                   brightness_threshold=0.15, **kwargs):
        return hash_args_and_kwargs(
            image, mask, ring_width, blur_threshold, brightness_threshold, **kwargs,
        )

    def analyze(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        ring_width: int = 5,
        blur_threshold: float = 50.0,
        brightness_threshold: float = 0.15,
        area_jump_threshold: float = 0.25,
        preview_fix: str = "none",
        fix_radius_px: int = 3,
    ) -> tuple:
        if preview_fix not in FIX_OPS:
            raise ValueError(f"MaskFailureExplainerMEC: unknown preview_fix {preview_fix!r}; choose one of "
                             f"{', '.join(FIX_OPS)}")
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("MaskFailureExplainerMEC expects IMAGE tensor [B,H,W,C]")
        if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
            raise ValueError("MaskFailureExplainerMEC expects MASK tensor [H,W] or [B,H,W]")

        with torch.no_grad():
            # L9.562 review: the analyse loop is the slow part - it owns the whole bar (later phases are quick and
            # only clamp at 100 %); with the default 8-slot split it got 12.5 % and close() jumped to 100
            with _PB.session("MaskFailure", expected_phases=1):
                return self._analyze_impl(image, mask, ring_width, blur_threshold,
                                          brightness_threshold, area_jump_threshold, preview_fix,
                                          int(fix_radius_px))

    def _analyze_impl(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        ring_width: int = 5,
        blur_threshold: float = 50.0,
        brightness_threshold: float = 0.15,
        area_jump_threshold: float = 0.25,
        preview_fix: str = "none",
        fix_radius_px: int = 3,
    ) -> tuple:
        """L9.593: one progress session (ONE terminal bar) per analysis, also for MaskOps / the ONYX engine, which call
        this directly: without it every _PB.track below (the analyse loop and the per-frame helpers, once per chunk)
        printed its own "MaskFailure" tqdm bar - 20 for a 6-frame clip (measured). Inside a caller's session this is
        a no-op view of it."""
        with _PB.session("MaskFailure", expected_phases=1):
            return self._analyze_body(image, mask, ring_width, blur_threshold, brightness_threshold,
                                      area_jump_threshold, preview_fix, fix_radius_px)

    def _analyze_body(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        ring_width: int = 5,
        blur_threshold: float = 50.0,
        brightness_threshold: float = 0.15,
        area_jump_threshold: float = 0.25,
        preview_fix: str = "none",
        fix_radius_px: int = 3,
    ) -> tuple:
        try:
            B, H, W, C = image.shape

            # Ensure mask matches image spatial dims
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            if mask.shape[0] != B:
                # Broadcast single mask to batch
                if mask.shape[0] == 1:
                    mask = mask.expand(B, -1, -1)
                else:
                    raise ValueError(
                        f"[MEC] Mask batch size {mask.shape[0]} does not match "
                        f"image batch size {B}."
                    )
            if mask.shape[1] != H or mask.shape[2] != W:
                mask = F.interpolate(
                    mask.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
                ).squeeze(1)

            # Move kernels to same device as image
            device = _get_device(image)
            mask = mask.to(device=device, dtype=image.dtype)

            # Downsample very large inputs for the heavy analytical kernels.
            # The metrics are scale-invariant in spirit; the heatmap is upsampled back.
            ANALYZE_MAX_EDGE = 2048
            long_edge = max(H, W)
            if long_edge > ANALYZE_MAX_EDGE:
                scale = ANALYZE_MAX_EDGE / float(long_edge)
                aH = max(1, int(round(H * scale)))
                aW = max(1, int(round(W * scale)))
            else:
                aH, aW = H, W

            def _analysis_inputs(img, msk):
                if (aH, aW) == (H, W):
                    return img, msk
                return (F.interpolate(img.permute(0, 3, 1, 2), size=(aH, aW), mode="bilinear",
                                      align_corners=False).permute(0, 2, 3, 1).contiguous(),
                        F.interpolate(msk.unsqueeze(1), size=(aH, aW), mode="bilinear",
                                      align_corners=False).squeeze(1))

            # L9.553: every metric and the heatmap are per frame, so they run _ANALYZE_CHUNK frames at a time (same
            # numbers; the whole-clip pass held ~2x the clip in temporaries: +12.5 GB at 96 frames of 1920^2)
            rw, dark_t, blur_t = int(ring_width), float(brightness_threshold), float(blur_threshold)
            cols = {k: [] for k in ("brightness", "blur", "boundary_contrast", "color_confusion", "bg_complexity")}
            mq_parts, ac_parts = [], []
            heatmap = None
            # L9.562: a CPU clip runs on the GPU in VRAM-budgeted chunks (results come back to the clip's device);
            # an OOM finishes the clip on the CPU. One progress step per chunk, Stop checked per chunk and per frame.
            gdev = _analysis_device(image)
            step = _gpu_chunk_frames(H, W, aH, aW, gdev) if gdev is not None else _ANALYZE_CHUNK
            if gdev is not None and step < 1:                  # not one frame fits in the free VRAM: the CPU
                gdev, step = None, _ANALYZE_CHUNK
            # L9.562 review: at least ~_PROGRESS_STEPS chunks, so a short clip moves the bar while it is analysed
            # (every metric is per frame: the chunk size never changes a number)
            cpu_step = max(1, min(_ANALYZE_CHUNK, -(-B // _PROGRESS_STEPS)))
            step = max(1, min(step, -(-B // _PROGRESS_STEPS)))
            t_start = time.perf_counter()
            n_gpu = n_cpu = 0
            s0 = 0

            def _one_chunk(s0, s1, on):
                if on is not None:
                    image_c, mask_c = image[s0:s1].to(on), mask[s0:s1].to(on)
                else:
                    image_c, mask_c = image[s0:s1], mask[s0:s1]
                image_a, mask_a = _analysis_inputs(image_c, mask_c)
                metrics, mq_c, heat, ac = _analyze_chunk(image_a, mask_a, rw, dark_t, blur_t)
                if on is not None:                             # back to the clip's device; the upsample on the CPU
                    metrics = tuple(v.to(device) for v in metrics)
                    mq_c = {k: v.to(device) for k, v in mq_c.items()}
                    heat = heat.to(device)
                    ac = tuple(v.to(device) for v in ac)
                # Upsample heatmap to match the original image size if we downsampled.
                if heat.shape[-2:] != (H, W):
                    heat = F.interpolate(heat.unsqueeze(1), size=(H, W), mode="bilinear",
                                         align_corners=False).squeeze(1)
                return metrics, mq_c, heat, ac

            # L9.562 review: one progress step per FRAME (a chunk is analysed when the loop reaches its first frame,
            # the bar then walks over its frames), and an OOM fallback stays inside the same loop and bar
            for i in _PB.track(range(B), B, "MaskFailure: analyse"):
                if i != s0:
                    continue
                _IC.check()
                while True:
                    s1 = min(B, s0 + (step if gdev is not None else cpu_step))
                    try:
                        if gdev is not None:
                            with _no_tf32():
                                metrics, mq_c, heat, ac = _one_chunk(s0, s1, gdev)
                            n_gpu += 1
                        else:
                            metrics, mq_c, heat, ac = _one_chunk(s0, s1, None)
                            n_cpu += 1
                        break
                    except RuntimeError as exc:
                        if gdev is None or not is_gpu_oom(exc):
                            raise
                        logging.getLogger(__name__).warning(
                            "[MaskFailure] GPU out of memory at frames %d-%d: finishing on the CPU", s0, s1 - 1)
                        gdev = None
                    # after the except block: its traceback (holding the failed chunk's tensors) is gone, so the
                    # cache really empties (L9.562 review 2)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                for k, v in zip(cols, metrics):
                    cols[k].append(v)
                mq_parts.append(mq_c)
                if heatmap is None:
                    heatmap = torch.empty((B, H, W), dtype=heat.dtype, device=heat.device)
                heatmap[s0:s1] = heat
                ac_parts.append(ac)
                del heat
                s0 = s1
            logging.getLogger(__name__).info(
                "[MaskFailure] analysed %d frames (%dx%d): %d chunk(s) on GPU, %d on CPU in %.2f s", B, aW, aH,
                n_gpu, n_cpu, time.perf_counter() - t_start)
            brightness, blur, boundary_contrast, color_confusion, bg_complexity = (torch.cat(cols[k]) for k in cols)
            mq = {k: torch.cat([p[k] for p in mq_parts]) for k in mq_parts[0]}
            area_centroid = tuple(torch.cat([p[i] for p in ac_parts]) for i in range(3)) + (aH, aW)

            # ── Severity score ────────────────────────────────────────
            severity = _compute_severity(
                brightness, blur, boundary_contrast, color_confusion, bg_complexity,
                mq=mq, dark_t=dark_t, blur_t=blur_t,
            )

            # ── Explanation string ────────────────────────────────────
            explanation = _build_explanation(
                brightness, blur, boundary_contrast, color_confusion,
                bg_complexity, severity, B, H, W, mq=mq, dark_t=dark_t, blur_t=blur_t,
            )

            # ── Suggested method ──────────────────────────────────────
            method = _suggest_method(
                brightness, blur, boundary_contrast, color_confusion, bg_complexity,
                mq=mq, dark_t=dark_t, blur_t=blur_t,
            )

            # ── L9.174: temporal timeline + corrective-action preview ──
            timeline = _build_timeline(brightness, blur, boundary_contrast, color_confusion, bg_complexity, mq,
                                       area_centroid, dark_t, blur_t, area_jump_threshold)
            if preview_fix == "none":
                corrected = mask.clone()
                fix = {"requested": "none", "applied": "none", "reason": "no fix requested"}
            else:
                findings = [k for k, _ in _mask_quality_findings(mq)]
                if preview_fix == "auto":
                    op, reason = "none", ("no finding has an automatic mask fix" if findings else "no mask defect "
                                          "found")
                    for key, cand in _AUTO_FIX:
                        if key in findings:
                            op, reason = cand, f"finding '{key}'"
                            break
                else:
                    op, reason = preview_fix, "requested"
                corrected = mask.clone() if op == "none" else _apply_fix(mask, op, int(fix_radius_px))
                fix = {"requested": preview_fix, "applied": op, "reason": reason, "findings": findings,
                       "radius_px": int(fix_radius_px), "before": _mq_means(mq)}
                if op != "none":
                    image_a, _ = _analysis_inputs(image, mask[:1])
                    corr_a = corrected if tuple(corrected.shape[-2:]) == (aH, aW) else F.interpolate(
                        corrected.unsqueeze(1), size=(aH, aW), mode="bilinear",
                        align_corners=False).squeeze(1)
                    mq_after = _compute_mask_quality(image_a, corr_a.to(device=device, dtype=image_a.dtype))
                    fix["after"] = _mq_means(mq_after)
                    fix["findings_after"] = [k for k, _ in _mask_quality_findings(mq_after)]
            return (explanation, heatmap, severity, method, json.dumps(timeline, indent=1),
                    corrected.to(torch.float32), json.dumps(fix, indent=1))

        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# A28 (ORDERS 29, docs/audit/A28/PARAM_CNP_A.md "MaskFailureExplainerMEC"): which controls show when, read by js/_c2c_node_layout.js.
# Display only: every input keeps its name, order, type and default, is saved and reaches the node's function as before.
try:
    from ._layout_decl import declare_layout, merge, sections
except ImportError:  # pragma: no cover - loaded outside the pack
    declare_layout = None
if declare_layout is not None:
    declare_layout(MaskFailureExplainerMEC, sections(Thresholds=["ring_width", "blur_threshold",
                                                                 "brightness_threshold"]))
