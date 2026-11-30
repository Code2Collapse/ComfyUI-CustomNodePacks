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
