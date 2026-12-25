"""Sectional Split Mask (owner 2026-11-30, Varanasi R&D doc A1 / A2 / A4).

One body mask, two kinds of "don't touch" masks, two outputs - the split the doc asks for:
  latent_regen_mask  = blockify( dilate( pos * (1 - neg_large) ) )
      Only LARGE regions (untouched lower dhoti, a foreground actor, an untouched head) are cut from what the model
      regenerates. Thin beads / threads are NOT cut here: a 4-10 px hole vanishes on the VAE x patch grid, or, if the
      grid is strict, freezes whole torso blocks. The result is snapped to that grid (a block is on when at least
      `block_coverage` of it is on), so what you see is what the sampler gets.
  pixel_comp_mask    = feather( pos * (1 - max(neg_large, neg_fine)) )
      Everything that must keep its ORIGINAL pixels (unmoved jewellery, dhoti, the other actor) is cut at full pixel
      resolution with a small feather, holes NOT filled - wire it to the uncrop / final composite.
  holdout_mask       = max(neg_large, neg_fine)   (what stays original)
Moved geometry (beads on a torso that changed shape) cannot be pasted back - see the doc's A4 scenario 2.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

def _batch(m, like: torch.Tensor | None = None) -> torch.Tensor | None:
    if m is None:
        return None
    m = m.detach().float().cpu()
    if m.ndim == 4 and m.shape[1] == 1:
        m = m[:, 0]
    elif m.ndim == 4 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.ndim != 3:
        raise ValueError(f"A mask must be [frames, height, width]; got {tuple(m.shape)}.")
    if like is not None:
        if m.shape[0] not in (1, like.shape[0]):
            raise ValueError(f"A mask has {m.shape[0]} frames but pos_mask has {like.shape[0]}; give the same count "
                             "(or a single frame).")
        if m.shape[0] == 1 and like.shape[0] > 1:
            m = m.expand(like.shape[0], -1, -1)
        if tuple(m.shape[1:]) != tuple(like.shape[1:]):
            m = F.interpolate(m.unsqueeze(1), size=tuple(like.shape[1:]), mode="bilinear",
                              align_corners=False).squeeze(1)
    return m.clamp(0.0, 1.0)


def blockify(m: torch.Tensor, stride: int, coverage: float) -> torch.Tensor:
    """[B,H,W] -> same size, every stride x stride block all-on when its mean >= coverage, else all-off."""
    if stride <= 1:
        return m
    b, h, w = m.shape
    ph, pw = (-h) % stride, (-w) % stride
    x = F.pad(m.unsqueeze(1), (0, pw, 0, ph))
    valid = F.pad(torch.ones(1, 1, h, w), (0, pw, 0, ph))
    # agy review: normalise by the VALID pixels of each block, so a partial edge block (1080 % 32 = 24) is not
    # diluted by the padding; coverage 0 means "any pixel on", never "the whole frame"
    pooled = F.avg_pool2d(x, stride) / F.avg_pool2d(valid, stride).clamp_min(1e-6)
    on = (pooled > 0.0).float() if coverage <= 0 else (pooled >= coverage).float()
    up = F.interpolate(on, scale_factor=stride, mode="nearest")
    return up[:, 0, :h, :w]


def _dilate(m: torch.Tensor, px: int) -> torch.Tensor:
    if px <= 0:
        return m
    k = 2 * px + 1
    return F.max_pool2d(m.unsqueeze(1), k, stride=1, padding=px)[:, 0]


def _feather(m: torch.Tensor, px: float) -> torch.Tensor:
    if px <= 0:
        return m
    out = []
    for f in m.numpy():
        _ic_check()  # L9.525: Stop button
        out.append(cv2.GaussianBlur(f.astype(np.float32), (0, 0), max(0.1, px / 2.0)))
    return torch.from_numpy(np.stack(out)).clamp(0.0, 1.0)


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class SectionalSplitMaskMEC:
    DESCRIPTION = ("Body mask + 'don't touch' masks -> a patch-aligned LATENT regen mask (cuts only large regions) and "
                   "a feathered PIXEL composite mask (cuts beads, threads, dhoti, the other actor at full resolution).")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pos_mask": ("MASK", {"tooltip": "What should be regenerated (the body)."}),
                "latent_dilate": ("INT", {"default": 16, "min": 0, "max": 128,
                                          "tooltip": "Grow the latent mask so muscles can change shape (px)."}),
                "patch_stride": ("INT", {"default": 32, "min": 1, "max": 64,
                                         "tooltip": "VAE stride x model patch in pixels (16 or 32 for most video "
                                                    "models; 1 = no snapping)."}),
                "block_coverage": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01,
                                             "tooltip": "A grid block is regenerated when at least this share of it "
                                                        "is in the mask (doc: 0.05)."}),
                "comp_feather": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 32.0, "step": 0.5,
                                           "tooltip": "Feather of the pixel composite mask (px; doc: 2-4)."}),
            },
            "optional": {
                "neg_large": ("MASK", {"tooltip": "LARGE regions that stay original: lower dhoti, the foreground "
                                                  "actor, an untouched head. Cut from both outputs."}),
                "neg_fine": ("MASK", {"tooltip": "THIN details that stay original where they did not move: beads, "
                                                 "threads, jewellery. Cut from the pixel composite only."}),
            },
        }

    RETURN_TYPES = ("MASK", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("latent_regen_mask", "pixel_comp_mask", "holdout_mask", "report")
    OUTPUT_TOOLTIPS = ("Mask for the model's regeneration (latent): body grown, large regions cut, snapped to the patch grid.",
                       "Mask for the final composite / uncrop: body minus every protected region, feathered on the body side only.",
                       "Everything that keeps its original pixels (large + fine regions).",
                       "JSON: areas of each mask and how much of the fine detail sits on the body.")
    FUNCTION = "execute"
    CATEGORY = "MEC/Masking"

    def execute(self, pos_mask, latent_dilate, patch_stride, block_coverage, comp_feather, neg_large=None,
                neg_fine=None):
        pos = _batch(pos_mask)
        nl = _batch(neg_large, pos)
        nf = _batch(neg_fine, pos)
        zero = torch.zeros_like(pos)
        nl = zero if nl is None else nl
        nf = zero if nf is None else nf
        stride = int(patch_stride)
        # agy review: grow the body FIRST, then cut the large regions, then snap; any grid block that touches a
        # large region (e.g. the actor in front) is dropped whole, so the result stays on the grid and that actor
        # is never regenerated
        latent = blockify(_dilate(pos, int(latent_dilate)) * (1.0 - nl), stride, float(block_coverage))
        latent = latent * (1.0 - blockify((nl > 0.05).float(), stride, 0.0))
        holdout = torch.maximum(nl, nf)
        # agy review: the feather stays on the BODY side - protected pixels keep exactly 0 (no generated pixels leak
        # into beads or the other actor)
        pixel = _feather(pos * (1.0 - holdout), float(comp_feather)) * (1.0 - holdout)
        nf_sum = float(nf.sum())
        fine_in_body = float((nf * pos).sum()) / nf_sum if nf_sum > 0 else 0.0
        report = json.dumps({"frames": int(pos.shape[0]), "patch_stride": int(patch_stride),
                             "latent_area": round(float(latent.mean()), 4),
                             "pixel_area": round(float(pixel.mean()), 4),
                             "neg_fine_share_inside_body": round(fine_in_body, 4),
                             "note": "neg_fine is kept original in the composite only; if those details MOVED with "
                                     "the body, regenerate them instead (doc A4 scenario 2)."})
        return (latent.contiguous(), pixel.contiguous(), holdout.contiguous(), report)


NODE_CLASS_MAPPINGS = {"SectionalSplitMaskMEC": SectionalSplitMaskMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"SectionalSplitMaskMEC": "Sectional Split Mask (Latent / Comp)"}
