"""Two-engine video mask cross-check (owner 2026-11-30, L9.376): SeC and SAM 3 track the same object from the same
anchor frame; this module compares their masks frame by frame.

Honest scope: no segmenter - nor two of them - is right on every frame. What this gives is that a wrong frame is
never silent: where both engines agree the mask is kept (soft average), where they disagree the frame is FLAGGED and
the worst one is suggested as the next anchor / correction frame. Pure tensor maths, no model code here.
"""
from __future__ import annotations

import torch

DEFAULT_THRESHOLD = 0.85


def frame_iou(a: torch.Tensor, b: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    """[B,H,W] x2 -> IoU per frame. Two empty masks agree (IoU 1): the object is absent in both."""
    ha, hb = a > thr, b > thr
    inter = (ha & hb).flatten(1).sum(1).float()
    union = (ha | hb).flatten(1).sum(1).float()
    return torch.where(union > 0, inter / union.clamp_min(1.0), torch.ones_like(union))


def cross_check(a: torch.Tensor, b: torch.Tensor, threshold: float = DEFAULT_THRESHOLD,
                anchor: int | None = None) -> dict:
    """-> {"mask": fused [B,H,W], "iou": [B] list, "flagged": [frame...], "suggested_anchor": int | None,
    "agreement": mean IoU}. Agreed frames: the mean of both soft masks. Flagged frames: the mask of the engine that
    stays closer to its neighbour frames (temporal consistency), so a one-engine drop-out does not win."""
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"both engines must give [frames, height, width] masks of the same size; got "
                         f"{tuple(a.shape)} and {tuple(b.shape)}.")
    a, b = a.float().clamp(0, 1), b.float().clamp(0, 1)
    iou = frame_iou(a, b)
    n = a.shape[0]
    fused = (a + b) / 2
    flagged = [t for t in range(n) if float(iou[t]) < threshold and t != anchor]

    def steadiness(m: torch.Tensor, t: int) -> float:
        nb = [s for s in (t - 1, t + 1) if 0 <= s < n]
        return sum(float(frame_iou(m[t:t + 1], m[s:s + 1])[0]) for s in nb) / max(1, len(nb))

    for t in flagged:
        fused[t] = a[t] if steadiness(a, t) >= steadiness(b, t) else b[t]
    worst = min(flagged, key=lambda t: float(iou[t])) if flagged else None
    return {"mask": fused, "iou": [round(float(v), 4) for v in iou], "flagged": flagged,
            "suggested_anchor": worst, "agreement": round(float(iou.mean()), 4)}


def sec_against(primary_mask, sec_cls, image, *, init_kwargs, segment_kwargs, anchor=None, threshold=0.85):
    """ONYX path (owner 2026-11-30): run SeC on the same clip + prompts and compare it with the pipeline's own
    SAM 3.1 mask. REPORT ONLY - ONYX matted from its own mask, so swapping the mask afterwards would desync the
    matte. Returns (report_or_None, reason)."""
    if sec_cls is None or getattr(sec_cls, "STATUS", "") != "ready":
        return None, "cross_check: skipped (SeC not installed)"
    try:
        out = sec_cls(**init_kwargs).segment(image, **segment_kwargs)
    except Exception as exc:                       # a missing model surfaces at segment time
        return None, f"cross_check: skipped (SeC failed: {type(exc).__name__}: {exc})"
    sec_mask = out.get("mask") if isinstance(out, dict) else None
    pm = primary_mask
    if sec_mask is None or pm is None or tuple(sec_mask.shape[-2:]) != tuple(pm.shape[-2:]) \
            or sec_mask.shape[0] != pm.shape[0]:
        return None, "cross_check: skipped (SeC gave no clip-length mask)"
    xr = cross_check(pm.float().cpu().reshape(sec_mask.shape), sec_mask.float().cpu(), threshold=threshold,
                     anchor=anchor)
    rep = {k: v for k, v in xr.items() if k != "mask"}
    rep["applied"] = False
    flagged = rep["flagged"]
    return rep, (f"cross_check (onyx, report only): agreement {rep['agreement']:.2f}, flagged frames "
                 f"{flagged[:12]}{'...' if len(flagged) > 12 else ''}, suggested re-anchor {rep['suggested_anchor']}")
