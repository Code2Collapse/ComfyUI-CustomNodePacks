"""L9.550 (owner idea 2026-12-15): colour-model band matte for motion-blurred edges.

A motion-blurred (or out-of-focus) edge pixel is a linear mix of the subject's colour F and the background's colour B:
C = a*F + (1-a)*B. Where both colours are known nearby, the alpha is the projection

    a = (C - B) . (F - B) / |F - B|^2            (clamped to 0..1)

F and B are LOCAL means: the average colour of the confident subject pixels (alpha > FG_CONF, trimap foreground) and of
the confident background pixels (alpha < BG_CONF, trimap background) near each band pixel, taken with a normalised box
filter, so a subject with skin and gold ornaments gets the colour of the part next to each edge pixel. Each band pixel
uses the SMALLEST window (RADII, up to ``radius``) holding MIN_COUNT known pixels of both: measured on synthetic
motion blur with a true alpha, one large window blurred the colours of a mild edge (worse than the matter) and one
small window could not reach across a wide band.

The solve only replaces the matter's alpha inside the trimap's unknown band, and only where F and B differ enough to
be told apart: the weight rises from 0 at |F - B| = MIN_SEP to 1 at 2 * MIN_SEP (RGB distance, 0..1 scale), so in a
low-contrast edge the matter's alpha is kept.

MOTION GATE: on a clip the weight is also scaled by the plate's local motion (DIS optical flow, px per frame): 0 below
MOTION_LO, 1 above MOTION_HI. Measured on the owner shot (2026-12-16): ungated, the solve made a near-static chest
edge (brown beads on brown skin) dotted and jagged - the projection follows texture where nothing is blurred. A single
still has no motion to measure and is solved ungated. Off (the default) = the matter's alpha unchanged.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
try:                                                      # L9.547 perf: exact separable / GPU max pool
    from .utils import max_pool2d_exact
except Exception:                                         # standalone import (tests): same values
    def max_pool2d_exact(x, kernel_size, padding=0):
        return F.max_pool2d(x, kernel_size, 1, padding)

try:  # Stop button (no-op outside ComfyUI)
    from .._interrupt_check import check as _ic_check
except Exception:  # noqa: BLE001
    def _ic_check() -> None:
        return None

FG_CONF = 0.98          # alpha above this (in the trimap foreground) = a known subject colour
BG_CONF = 0.02          # alpha below this (in the trimap background) = a known background colour
MIN_SEP = 0.08          # |F - B| (RGB, 0..1) below this: colours too close, the matter's alpha is kept
MIN_COUNT = 4.0         # known pixels needed inside the window to trust a local mean
MOTION_LO = 1.5         # px / frame: below this an edge is treated as still (no solve)
MOTION_HI = 3.0         # px / frame: from this the solve has full weight
MOTION_SPREAD = 4       # px: the moving region is grown by this much (a blurred edge pixel can sit beside the flow)
RADII = (4, 8, 16, 32, 64, 128)   # windows tried per band pixel, smallest first (capped at the radius argument)


def _box_sum(x: torch.Tensor, r: int) -> torch.Tensor:
    """Sum over the (2r+1)^2 window around each pixel, zeros outside the frame. x (C,H,W). Integral image (cumulative
    sums in float64): O(1) per pixel whatever r. The avg_pool2d it replaces cost O(r^2) per pixel - the viewer QC at
    r = 80 spent ~83 s of CPU on 17 frames (measured 2026-12-16, py-spy) and ~14 min on the owner's loaded box."""
    k = 2 * r + 1
    c = F.pad(x.double(), (r + 1, r, 0, 0)).cumsum(-1)            # columns
    s = c[..., k:] - c[..., :-k]
    c = F.pad(s, (0, 0, r + 1, r)).cumsum(-2)                     # rows
    return (c[..., k:, :] - c[..., :-k, :]).to(x.dtype)


def _box_mean(x: torch.Tensor, w: torch.Tensor, r: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalised box filter: (sum of x*w, sum of w) over a (2r+1)^2 window. x (C,H,W), w (1,H,W)."""
    return _box_sum(x * w, r), _box_sum(w, r)


def _work_device(t: torch.Tensor) -> torch.device:
    """ComfyUI's GPU for a CPU frame (results go back to the caller's device); the tensor's own device otherwise or
    without CUDA. C2C_COLOUR_BAND_GPU=0 keeps it where it is."""
    import os
    if t.device.type != "cpu" or os.environ.get("C2C_COLOUR_BAND_GPU", "1") == "0" or not torch.cuda.is_available():
        return t.device
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
    except Exception:  # noqa: BLE001 - outside ComfyUI
        dev = torch.device("cuda")
    return dev if getattr(dev, "type", "") == "cuda" else t.device


def motion_weight(mag_hw: torch.Tensor) -> torch.Tensor:
    """0..1 per pixel from the flow magnitude (px / frame), grown by MOTION_SPREAD."""
    k = 2 * MOTION_SPREAD + 1
    m = max_pool2d_exact(mag_hw.float()[None, None], k, MOTION_SPREAD)[0, 0]
    return ((m - MOTION_LO) / (MOTION_HI - MOTION_LO)).clamp(0, 1)


def predict(img_hw3: torch.Tensor, alpha_hw: torch.Tensor, trimap_hw: torch.Tensor, radius: int,
            device: Optional[torch.device] = None):
    """The colour-model alpha of the band: returns (a_cm, w, unk) - a_cm (H,W) the projection of each pixel onto its
    local subject / background colours, w (H,W) 0..1 how far those colours are apart (0 = not solvable: too close or
    no known pixels in reach), unk (H,W) bool the trimap's unknown band. None when the band is empty. Used by
    solve_frame and by the viewer QC's colour agreement (L9.552). Runs on the GPU when there is one; the results come
    back on alpha_hw's device. L9.565: device (keyword, default None = _work_device(alpha_hw), unchanged) forces the
    working device for this one call - the viewer QC's OOM retry passes the CPU here instead of flipping the
    process-global C2C_COLOUR_BAND_GPU switch (not thread-safe)."""
    home = alpha_hw.device
    dev = _work_device(alpha_hw) if device is None else torch.device(device)
    C = img_hw3[..., :3].to(dev).permute(2, 0, 1).float()             # (3,H,W)
    a = alpha_hw.to(dev).float()
    trimap_hw = trimap_hw.to(dev)
    unk = (trimap_hw > 0.25) & (trimap_hw < 0.75)
    if not bool(unk.any()):
        return None
    fgk = ((a > FG_CONF) & (trimap_hw >= 0.75)).float()[None]
    bgk = ((a < BG_CONF) & (trimap_hw <= 0.25)).float()[None]
    rmax = max(1, int(radius))
    radii = [r for r in RADII if r < rmax] + [rmax]
    Fm = torch.zeros_like(C)
    Bm = torch.zeros_like(C)
    found = torch.zeros_like(a, dtype=torch.bool)
    for r in radii:                                   # smallest window with enough known pixels of both, per pixel
        _ic_check()
        f_num, f_cnt = _box_mean(C, fgk, r)
        b_num, b_cnt = _box_mean(C, bgk, r)
        ok = (f_cnt[0] >= MIN_COUNT) & (b_cnt[0] >= MIN_COUNT) & ~found & unk
        if bool(ok.any()):
            Fm = torch.where(ok[None], f_num / f_cnt.clamp_min(1e-6), Fm)
            Bm = torch.where(ok[None], b_num / b_cnt.clamp_min(1e-6), Bm)
            found |= ok
        if bool((found | ~unk).all()):
            break
    d = Fm - Bm
    den = (d * d).sum(0)
    sep = den.sqrt()
    w = ((sep - MIN_SEP) / MIN_SEP).clamp(0, 1) * (found & unk).float()
    # the pixel's own colour, unsmoothed: a 3x3 mean helped a noisy 12 px blur but cost 3.6x on sharp edges (measured)
    a_cm = (((C - Bm) * d).sum(0) / den.clamp_min(1e-8)).clamp(0, 1)
    return a_cm.to(home), w.to(home), unk.to(home)


def solve_frame(img_hw3: torch.Tensor, alpha_hw: torch.Tensor, trimap_hw: torch.Tensor, radius: int,
                gate_hw: "torch.Tensor | None" = None) -> Tuple[torch.Tensor, Dict[str, float]]:
    """One frame of one object. img (H,W,3) 0..1, alpha (H,W), trimap (H,W) with 0 / 0.5 / 1. Returns the new alpha
    and the share of band pixels that were solved."""
    p = predict(img_hw3, alpha_hw, trimap_hw, radius)
    if p is None:
        return alpha_hw, {"band_px": 0, "solved_share": 0.0}
    a_cm, w, unk = p
    a = alpha_hw.float()
    if gate_hw is not None:
        w = w * gate_hw.to(w.device)
    out = torch.where(w > 0, w * a_cm + (1 - w) * a, a).to(alpha_hw.dtype)
    n_band = int(unk.sum())
    return out, {"band_px": n_band, "solved_share": float((w > 0).sum()) / max(n_band, 1)}


def colour_band_matte(img_bhwc: torch.Tensor, alpha_o: torch.Tensor, trimaps: torch.Tensor, radius: int,
                      motion=None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Per object (O,B,H,W) and frame: solve the band alpha from local subject / background colours (see the module
    doc). Returns the new alpha (same shape and dtype) and a small report for info."""
    O, B = int(alpha_o.shape[0]), int(alpha_o.shape[1])
    out = alpha_o.clone()
    shares = []
    gates = [motion_weight(torch.as_tensor(m)) for m in motion] if motion is not None else None
    for o in range(O):
        for t in range(B):
            _ic_check()
            img = img_bhwc[t].to(alpha_o.device)
            out[o, t], st = solve_frame(img, alpha_o[o, t], trimaps[o, t].to(alpha_o.device), radius,
                                        gates[t] if gates is not None else None)
            shares.append(st["solved_share"])
    return out, {"radius_px": int(radius), "min_separation": MIN_SEP,
                 "motion_gate": ({"lo_px": MOTION_LO, "hi_px": MOTION_HI} if motion is not None else
                                 "off (single frame: no motion to measure)"),
                 "solved_share_mean": round(sum(shares) / max(len(shares), 1), 4)}
