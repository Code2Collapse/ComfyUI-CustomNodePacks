"""L9.429 masking wave 2 (owner 2026-12-03): two opt-in fusions for the Mask + Matting cascade, plus the licence
labels the backend lists and the info report show. Written for this pack (Apache-2.0); the boundary-band idea is the
one ComfyUI-AusBoss (MIT) uses for its fine edges - its outline logic is not copied, this band is a plain
grow / shrink of the segmenter's mask.

SAM-box crop     The segmenter runs on a padded crop around the union of the positive box(es) and positive points,
                 its prompts shifted into the crop; the mask is pasted back into a full-size zero mask at exactly the
                 crop's position (no resampling: the crop is a slice of the image and the paste a slice assignment,
                 so a pixel of the crop is the same pixel of the frame). A small subject far from the camera gets the
                 model's full input resolution.
Boundary band    Inside the segmenter's mask shrunk by `width` px the alpha is 1, outside the mask grown by `width`
                 px it is 0 - both from the segmenter. Only the band between them takes the matter's alpha. The
                 matter refines the edge; it can no longer add a second object or eat a hole in the subject.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
try:                                                      # L9.547 perf: exact separable / GPU max pool
    from .utils import max_pool2d_exact
except Exception:                                         # standalone import (tests): same values
    def max_pool2d_exact(x, kernel_size, padding=0):
        return F.max_pool2d(x, kernel_size, 1, padding)

CROP_CHOICES = ("off", "on")
BAND_CHOICES = ("off", "on")


# ── licence labels ────────────────────────────────────────────────────────────────────────────────────────────────

#: The short licence tag in the dropdown (L9.443): "NON-COMMERCIAL (S-Lab)" cut the closed combo at the default node
#: width ("matanyone2 [missing-deps, NON-COMM..."). The full licence stays in the tooltip and the info report
#: (licence_notes, cls.LICENCE).
NC_TAG = "NC"


def short_licence(lic: str) -> str:
    """The dropdown tag for a LICENCE_BADGE: any NON-COMMERCIAL licence reads "NC"; anything else as written."""
    s = str(lic or "").strip()
    return NC_TAG if s.upper().startswith("NON-COMMERCIAL") else s


def badge(cls) -> str:
    """The label shown after a backend key in the dropdown, e.g. "  [NC, opt-in]" or "  [missing-deps, NC]"
    (L9.443: was "  [NON-COMMERCIAL (Bria), opt-in]"; L9.440: "manual download" before that). An old saved value
    with any of these badges still loads - node._strip_badge drops whatever follows the key. STATUS other than ready
    keeps its old badge text first, so "  [missing-deps]" still reads as before."""
    parts: List[str] = []
    status = getattr(cls, "STATUS", "ready")
    if status != "ready":
        parts.append(str(status))
    lic = getattr(cls, "LICENCE_BADGE", "")
    if lic:
        parts.append(short_licence(lic))
        if getattr(cls, "OPT_IN", False):
            parts.append("opt-in")
    return f"  [{', '.join(parts)}]" if parts else ""


def licence_notes(seg_cls, mat_cls) -> List[str]:
    """The licence lines the info report carries for the chosen backends (non-commercial ones only)."""
    out: List[str] = []
    for cls in (seg_cls, mat_cls):
        if cls is not None and getattr(cls, "LICENCE_BADGE", "") and getattr(cls, "LICENCE", ""):
            line = f"{cls.KEY}: {cls.LICENCE}"
            if line not in out:
                out.append(line)
    return out


# ── SAM-box crop ──────────────────────────────────────────────────────────────────────────────────────────────────

def crop_region(box: Optional[Sequence[float]], points: Sequence[Tuple[float, float]], width: int, height: int,
                pad: float) -> Optional[Tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) in whole pixels, x1/y1 exclusive: the union of the positive box and the positive points,
    grown by `pad` x its own size on each side (at least 8 px), clipped to the frame. None when there is nothing to
    crop around, or when the crop would be the whole frame anyway."""
    xs: List[float] = []
    ys: List[float] = []
    if box is not None and len(box) >= 4:
        xs += [float(box[0]), float(box[2])]
        ys += [float(box[1]), float(box[3])]
    for p in points or ():
        xs.append(float(p[0]))
        ys.append(float(p[1]))
    if not xs:
        return None
    ux0, ux1, uy0, uy1 = min(xs), max(xs), min(ys), max(ys)
    px = max(8.0, float(pad) * max(1.0, ux1 - ux0))
    py = max(8.0, float(pad) * max(1.0, uy1 - uy0))
    x0 = max(0, int(math.floor(ux0 - px)))
    y0 = max(0, int(math.floor(uy0 - py)))
    x1 = min(int(width), int(math.ceil(ux1 + px)) + 1)
    y1 = min(int(height), int(math.ceil(uy1 + py)) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    if (x0, y0, x1, y1) == (0, 0, int(width), int(height)):
        return None
    return x0, y0, x1, y1


def _shift_pts(pts, x0, y0, w, h, keep_outside: bool):
    out = []
    for p in pts or ():
        x, y = float(p[0]) - x0, float(p[1]) - y0
        if keep_outside or (0 <= x < w and 0 <= y < h):
            out.append((x, y))
    return out


def _shift_box(box, x0, y0, w, h):
    if box is None:
        return None
    bx0, by0 = max(0, int(box[0]) - x0), max(0, int(box[1]) - y0)
    bx1, by1 = min(w, int(box[2]) - x0), min(h, int(box[3]) - y0)
    if bx1 <= bx0 or by1 <= by0:
        return None
    return (bx0, by0, bx1, by1)


def paste(crop_mask: torch.Tensor, region: Tuple[int, int, int, int], height: int, width: int) -> torch.Tensor:
    """A (B,h,w) crop mask back into a (B,H,W) zero mask at the crop's exact position."""
    x0, y0, x1, y1 = region
    m = crop_mask if crop_mask.ndim == 3 else crop_mask.unsqueeze(0)
    if tuple(m.shape[-2:]) != (y1 - y0, x1 - x0):           # a backend that answered at another size
        m = F.interpolate(m.float().unsqueeze(1), size=(y1 - y0, x1 - x0), mode="bilinear",
                          align_corners=False).squeeze(1)
    full = torch.zeros((m.shape[0], int(height), int(width)), dtype=m.dtype, device=m.device)
    full[:, y0:y1, x0:x1] = m
    return full


class BoxCropSegmenter:
    """Wraps a segmenter instance: ``segment`` runs on the crop and pastes back. Everything else is the inner one."""

    def __init__(self, inner: Any, region: Tuple[int, int, int, int], frame_hw: Optional[Tuple[int, int]] = None):
        self._inner = inner
        self.region = region
        self.frame_hw = frame_hw        # the size the region was made for; another size (multiscale) runs uncropped

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        if name in ("_inner", "region", "frame_hw"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    def segment(self, image_bhwc: torch.Tensor, **kw) -> Dict[str, Any]:
        x0, y0, x1, y1 = self.region
        H, W = int(image_bhwc.shape[1]), int(image_bhwc.shape[2])
        if self.frame_hw is not None and (H, W) != tuple(self.frame_hw):
            return self._inner.segment(image_bhwc, **kw)
        cw, ch = x1 - x0, y1 - y0
        kw = dict(kw)
        kw["positive_points"] = _shift_pts(kw.get("positive_points"), x0, y0, cw, ch, keep_outside=True)
        kw["negative_points"] = _shift_pts(kw.get("negative_points"), x0, y0, cw, ch, keep_outside=False)
        kw["bbox"] = _shift_box(kw.get("bbox"), x0, y0, cw, ch)
        kw["neg_bbox"] = _shift_box(kw.get("neg_bbox"), x0, y0, cw, ch)
        out = dict(self._inner.segment(image_bhwc[:, y0:y1, x0:x1, :], **kw))
        out["mask"] = paste(out["mask"].float(), self.region, H, W)
        om = out.get("object_masks")
        if isinstance(om, torch.Tensor) and om.ndim >= 2:
            out["object_masks"] = paste(om.float(), self.region, H, W)
        if out.get("object_boxes"):
            out["object_boxes"] = [[b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0] + list(b[4:])
                                   for b in out["object_boxes"]]
        info = dict(out.get("info") or {})
        info["box_crop"] = [x0, y0, x1, y1]
        out["info"] = info
        return out


# ── boundary band ─────────────────────────────────────────────────────────────────────────────────────────────────

def _grow(m: torch.Tensor, r: int) -> torch.Tensor:
    return max_pool2d_exact(m.unsqueeze(1), 2 * r + 1, r).squeeze(1)


def band_fuse(seg_mask: torch.Tensor, matter_alpha: torch.Tensor, width: int,
              threshold: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    """(alpha, band): 1 inside the mask shrunk by `width`, 0 outside it grown by `width`, the matter's alpha in the
    band between. `band` (B,H,W, 1 where the matter's alpha is used) is returned for the report and the tests."""
    r = max(1, int(width))
    m = (seg_mask.float() >= float(threshold)).float()
    a = matter_alpha.float().to(m.device)
    core = 1.0 - _grow(1.0 - m, r)            # erosion
    reach = _grow(m, r)                       # dilation
    band = (reach - core).clamp(0.0, 1.0)
    fused = torch.maximum(torch.minimum(a, reach), core)
    return fused.clamp(0.0, 1.0), band
