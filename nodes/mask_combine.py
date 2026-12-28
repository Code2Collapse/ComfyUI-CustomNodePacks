"""Mask Combine (C2C): any number of masks into one (owner request 2026-11-27).

The mask inputs grow: connect the last empty socket and a new one appears (core Autogrow, so it works in the classic
canvas, Nodes 2.0 and inside subgraphs, and saved workflows keep their links). Core caps one Autogrow group at 100
inputs; chain a second Mask Combine for more.

Every operation keeps soft alpha (no thresholding) and stays in 0..1. Inputs are combined in socket order, which matters
only for subtract and difference.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from comfy_api.latest import io

MAX_MASKS = 100          # core Autogrow limit (comfy_api io.Autogrow._MaxNames)
PREFIX = "mask_"

OPERATIONS = {
    "union (max)": "Keep the strongest value at each pixel. The usual way to merge selections.",
    "add (clamped)": "Sum all masks, clipped at 1. Soft edges build up where masks overlap.",
    "subtract (first minus rest)": "Start from the first mask and cut every other mask out of it: "
                                   "first x (1 - rest) for each, so soft holdouts give soft holes.",
    "intersect (min)": "Keep only what every mask covers (the weakest value at each pixel).",
    "multiply": "Product of all masks. Like intersect, but soft values darken each other.",
    "screen": "1 - (1 - a)(1 - b)...: a soft union that brightens overlaps without hard clipping.",
    "difference": "Absolute difference, chained in socket order (|a - b|, then against c...). Shows where masks disagree.",
    "average": "Mean of all masks.",
    # L7.66 (owner D0.48): the operations of the former Mask Composite Advanced node, appended so saved values keep
    "subtract (plain a - b)": "First minus every other mask, clipped at 0. Unlike the other subtract, two half-grey edges "
                              "cancel out completely (0.5 - 0.5 = 0).",
    "xor (hard)": "Areas covered by an odd number of masks. Each mask is cut at 0.5 first, so the result has hard edges.",
    "blend": "Cross-fade from the first mask to the next by blend_factor (chained in socket order).",
}
SIZE_MODES = ("resize to first mask", "error")


def _as_bhw(m: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(m, torch.Tensor):
        raise ValueError(f"Mask Combine: {name} is not a mask.")
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 4 and m.shape[1] == 1:
        m = m[:, 0]
    elif m.ndim != 3:
        raise ValueError(f"Mask Combine: {name} has shape {tuple(m.shape)}; a mask is [frames, height, width].")
    return m.float()


def ordered_masks(masks: dict | None) -> list[tuple[str, torch.Tensor]]:
    """Connected masks in socket order (mask_0, mask_1, ... mask_10: numeric, not text order)."""
    def idx(name: str) -> int:
        try:
            return int(name.removeprefix(PREFIX))
        except ValueError:
            return 1 << 30
    return [(n, masks[n]) for n in sorted(masks or {}, key=idx) if masks[n] is not None]


def conform(items: list[tuple[str, torch.Tensor]], size_mode: str) -> tuple[list[torch.Tensor], list[str]]:
    """Bring every mask to the first mask's size, device and frame count. Single-frame masks repeat over the clip."""
    notes: list[str] = []
    first = _as_bhw(items[0][1], items[0][0])
    dev, (h, w) = first.device, first.shape[-2:]
    out = [first]
    frames = max(_as_bhw(m, n).shape[0] for n, m in items)
    for name, m in items[1:]:
        m = _as_bhw(m, name).to(dev)
        if m.shape[-2:] != (h, w):
            if size_mode == "error":
                raise ValueError(f"Mask Combine: {name} is {m.shape[-1]}x{m.shape[-2]} but {items[0][0]} is {w}x{h}. "
                                 f"Resize it first, or set size_mismatch to 'resize to first mask'.")
            notes.append(f"{name} resized {m.shape[-1]}x{m.shape[-2]} -> {w}x{h}")
            m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False)[:, 0].clamp(0, 1)
        out.append(m)
    for i, (m, (name, _)) in enumerate(zip(out, items)):
        if m.shape[0] == frames:
            continue
        if m.shape[0] != 1:
            sizes = ", ".join(f"{n}={_as_bhw(t, n).shape[0]}" for n, t in items)
            raise ValueError(f"Mask Combine: the masks have different frame counts ({sizes}). Masks with one frame "
                             f"are repeated over the clip; any other count must match.")
        out[i] = m.expand(frames, -1, -1)
    return out, notes


def combine(ms: list[torch.Tensor], operation: str, blend_factor: float = 0.5) -> torch.Tensor:
    """Running in-place reduction: peak memory is the result plus at most 1 frame temporary, whatever the mask count
    or resolution (avoids allocating full-clip float32 copies on 158x4K video)."""
    if operation not in OPERATIONS:
        raise ValueError(f"Mask Combine: unknown operation {operation!r}; choose one of {', '.join(OPERATIONS)}.")
    if len(ms) == 1 and operation not in ("screen", "xor (hard)"):      # L9.607 X23: screen = 1-(1-m), not bit-equal to m in float32
        m0 = ms[0]
        if m0.dtype == torch.float32 and m0.is_contiguous():
            # Fast check: avoid cloning a multi-GB single-mask passthrough when already in [0, 1]
            if m0.numel() == 0 or (float(m0.min()) >= 0.0 and float(m0.max()) <= 1.0):
                return m0
        return m0.float().clamp(0.0, 1.0).contiguous()
    frames = max(m.shape[0] for m in ms)
    r = ms[0].expand(frames, -1, -1).float().clone() if ms[0].shape[0] != frames else ms[0].float().clone()
    if operation == "screen":
        r.clamp_(0.0, 1.0).neg_().add_(1.0)                          # in-place: r holds prod(1 - m)
    elif operation == "xor (hard)":
        r = (r > 0.5).float()
    for m in ms[1:]:
        if operation == "union (max)":
            torch.maximum(r, m, out=r)
        elif operation in ("add (clamped)", "average"):
            r.add_(m)
        elif operation in ("subtract (first minus rest)", "screen"):
            # Frame-by-frame in-place: 1 frame temporary (~40 MB) instead of full 158-frame temporary (~13 GB)!
            for fi in range(r.shape[0]):
                inv = m[fi].clamp(0.0, 1.0)
                inv.neg_().add_(1.0)
                r[fi].mul_(inv)
        elif operation == "intersect (min)":
            torch.minimum(r, m, out=r)
        elif operation == "multiply":
            r.mul_(m)
        elif operation == "difference":
            r.sub_(m).abs_()
        elif operation == "subtract (plain a - b)":
            r.sub_(m).clamp_(min=0.0)
        elif operation == "xor (hard)":
            for fi in range(r.shape[0]):
                r[fi].sub_((m[fi] > 0.5).float()).abs_()
        elif operation == "blend":
            r.mul_(1 - blend_factor)
            for fi in range(r.shape[0]):
                r[fi].add_(m[fi] * blend_factor)
    if operation == "average":
        r.div_(len(ms))
    elif operation == "screen":
        r.neg_().add_(1.0)
    return r.clamp_(0.0, 1.0).contiguous()


class MaskCombineMEC(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MaskCombineMEC",
            display_name="Mask Combine (C2C)",
            category="MEC/Mask",
            search_aliases=["combine masks", "merge masks", "mask union", "add masks", "mask math", "multi mask"],
            description="Combine any number of masks into one. Connect a mask to the last empty socket and another "
                        "socket appears (up to 100; chain a second node for more). Soft edges are kept.",
            inputs=[
                io.Autogrow.Input("masks", template=io.Autogrow.TemplatePrefix(
                    io.Mask.Input("mask", optional=True,
                                  tooltip="A mask to combine. Masks are used in socket order (it matters for subtract "
                                          "and difference). Empty sockets are skipped."),
                    prefix=PREFIX, min=2, max=MAX_MASKS),
                    tooltip="The masks to combine: a new socket appears each time you connect the last one "
                            "(up to 100)."),
                io.Combo.Input("operation", options=list(OPERATIONS), default="union (max)",
                               tooltip="\n".join(f"{k}: {v}" for k, v in OPERATIONS.items())),
                io.Combo.Input("size_mismatch", options=list(SIZE_MODES), default=SIZE_MODES[0],
                               tooltip="Masks whose size differs from the first connected mask: resize them to it "
                                       "(bilinear, soft) or stop with an error."),
                io.Boolean.Input("invert_result", default=False, tooltip="Output 1 - result."),
                # L7.66: appended and optional, so saved workflows keep their values
                io.Float.Input("blend_factor", default=0.5, min=0.0, max=1.0, step=0.01, optional=True,
                               tooltip="blend only: 0 = all of the first mask, 1 = all of the last one.",
                               extra_dict={"c2c_show_if": {"operation": ["blend"]}}),
                io.Boolean.Input("invert_first", default=False, optional=True,
                                 tooltip="Invert the first connected mask before combining."),
                io.Boolean.Input("invert_others", default=False, optional=True,
                                 tooltip="Invert every mask after the first before combining."),
                io.Float.Input("threshold", default=0.0, min=0.0, max=1.0, step=0.01, optional=True,
                               tooltip="Make the combined mask hard: values at or above this become 1, the rest 0. "
                                       "0 = keep soft edges. Applied before invert_result."),
            ],
            outputs=[
                io.Mask.Output("mask", tooltip="The combined mask, 0..1, the size of the first connected mask."),
                io.Int.Output("mask_count", tooltip="How many masks were connected and combined."),
            ],
        )

    @classmethod
    def execute(cls, masks: io.Autogrow.Type = None, operation: str = "union (max)",
                size_mismatch: str = SIZE_MODES[0], invert_result: bool = False, blend_factor: float = 0.5,
                invert_first: bool = False, invert_others: bool = False, threshold: float = 0.0) -> io.NodeOutput:
        items = ordered_masks(masks)
        if not items:
            raise ValueError("Mask Combine: no mask is connected. Connect at least one mask.")
        ms, notes = conform(items, size_mismatch)
        if invert_first or invert_others:
            ms = [1.0 - m if (invert_others if i else invert_first) else m for i, m in enumerate(ms)]
        out = combine(ms, operation, blend_factor)
        if threshold > 0:
            out = (out >= threshold).float()
        if invert_result:
            out = 1.0 - out
        if notes:
            import logging
            logging.getLogger("MEC").info("[Mask Combine] %s", "; ".join(notes))
        return io.NodeOutput(out, len(ms))


NODE_CLASS_MAPPINGS = {"MaskCombineMEC": MaskCombineMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"MaskCombineMEC": "Mask Combine (C2C)"}
