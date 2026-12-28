"""
Pixaroma Pro & Olm DragCrop Suite (C2C) — Workflow Productivity + 32-bit Float Interactive Crop.

Nodes:
  1. GroupSwitchDashboardC2C  ("Group Switch Dashboard (Pixaroma/C2C)")
  2. PromptLibraryC2C         ("Prompt Library & Batch Each (Pixaroma/C2C)")
  3. RichNoteC2C              ("Rich Note & Checklist (Pixaroma/C2C)")
  4. OlmDragCropC2C           ("Interactive Drag Crop Pro (Olm/C2C)")
"""
from __future__ import annotations

import json
import random
from typing import Any, List, Optional

import torch


# ── 1. GroupSwitchDashboardC2C ─────────────────────────────────────────────────────────────────

try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

class GroupSwitchDashboardC2C:
    """Canvas Group Mute / Bypass / Solo Dashboard with named Workflow Scene Presets."""

    CATEGORY = "C2C/Workflow"
    DESCRIPTION = (
        "Switches the workflow's groups on, off or solo from one panel, and saves the combinations "
        "as scenes."
    )
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("scenes_json",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scenes_json": ("STRING", {
                    "default": "{}",
                    "multiline": False,
                    "tooltip": "Saved workflow group scene presets (managed interactively by the dashboard UI).",
                }),
            },
        }

    def execute(self, scenes_json: str = "{}"):
        return (scenes_json or "{}",)


# ── 2. PromptLibraryC2C ────────────────────────────────────────────────────────────────────────

STYLE_PRESETS = {
    "None": "",
    "Cinematic VFX Film": "shot on ARRI Alexa 65, anamorphic lens, natural film grain, theatrical lighting, photorealistic VFX plate",
    "Raw 35mm Photo": "candid 35mm Kodak Portra 400 photograph, natural skin pores, authentic lens falloff, unretouched",
    "Editorial Studio": "high-end studio lighting, crisp micro-contrast, medium format Hasselblad, clean color separation",
    "Dark Moody Noir": "low-key chiaroscuro lighting, deep obsidian shadows, subtle rim light, atmospheric haze",
    "Hyperreal Macro": "100mm macro lens, razor-sharp micro-texture, natural specular highlights, shallow depth of field",
}


class PromptLibraryC2C:
    """Reusable Prompt Library + Pixaroma-style Prompt Each sequential batch runner + Style Mixer."""

    CATEGORY = "C2C/Text"
    DESCRIPTION = (
        "Keeps a list of prompts and sends out one, a random one or all of them, with a style, "
        "prefix and suffix."
    )
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("prompt", "prompt_joined", "count")
    OUTPUT_IS_LIST = (True, False, False)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompts_text": ("STRING", {
                    "default": "# One prompt per line (# lines are comments)\nA cinematic close-up portrait in dramatic rim light\nA wide establishing shot at golden hour",
                    "multiline": True,
                    "tooltip": "Your prompts, one per line. Lines that start with # are ignored.",
                }),
                "mode": (["batch_each (list)", "single_by_index", "random_pick", "join_all"], {
                    "default": "batch_each (list)",
                    "tooltip": "batch_each emits each line sequentially as a ComfyUI list; single_by_index picks line #index; random_pick uses seed.",
                }),
                "index": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1,
                    "tooltip": "Which prompt to use, counted from 0. After the last one it starts again at the "
                               "first."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**53 - 1, "control_after_generate": True,
                    "tooltip": "Seed for the random pick. The other modes ignore it."}),
                "style_preset": (list(STYLE_PRESETS.keys()), {"default": "None",
                    "tooltip": "A ready-made style text added after the prompt. None adds nothing."}),
                "prefix": ("STRING", {"default": "", "multiline": False,
                    "tooltip": "Text placed before every prompt."}),
                "suffix": ("STRING", {"default": "", "multiline": False,
                    "tooltip": "Text placed after every prompt."}),
                "separator": ("STRING", {"default": ", ", "multiline": False,
                    "tooltip": "Text put between prefix, prompt, style and suffix."}),
            },
        }

    def execute(
        self,
        prompts_text: str,
        mode: str = "batch_each (list)",
        index: int = 0,
        seed: int = 42,
        style_preset: str = "None",
        prefix: str = "",
        suffix: str = "",
        separator: str = ", ",
    ):
        raw_lines = [
            ln.strip()
            for ln in (prompts_text or "").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not raw_lines:
            raw_lines = [""]

        style = STYLE_PRESETS.get(style_preset, "").strip()
        pref = prefix.strip()
        suff = suffix.strip()
        sep = separator if separator is not None else ", "

        def decorate(p: str) -> str:
            parts = [x for x in (pref, p, style, suff) if x]
            return sep.join(parts)

        decorated = [decorate(p) for p in raw_lines]
        joined = "\n".join(decorated)

        if mode == "single_by_index":
            picked = decorated[int(index) % len(decorated)]
            return ([picked], joined, len(decorated))
        if mode == "random_pick":
            rng = random.Random(int(seed))
            picked = rng.choice(decorated)
            return ([picked], joined, len(decorated))
        if mode == "join_all":
            return ([sep.join(decorated)], joined, len(decorated))
        # batch_each (list)
        return (decorated, joined, len(decorated))


# ── 3. RichNoteC2C ─────────────────────────────────────────────────────────────────────────────

class RichNoteC2C:
    """Markdown-rendered Canvas Note with interactive checklists & clickable action links."""

    CATEGORY = "C2C/Workflow"
    DESCRIPTION = "A note card for the workflow, written in Markdown. Its text is also an output."
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "title": ("STRING", {"default": "Shot Notes", "multiline": False,
                    "tooltip": "Title of the note."}),
                "accent": (["violet", "crimson", "emerald", "amber", "cyan"], {"default": "violet",
                    "tooltip": "Accent colour of the note card."}),
                "markdown": ("STRING", {
                    "default": "## Checklist\n- [ ] Check 32-bit plate levels\n- [ ] Verify `protect_mask` beads\n- [x] Export review clip",
                    "multiline": True,
                    "tooltip": "The note's text, in Markdown. It is also the node's output.",
                }),
            },
        }

    def execute(self, title: str = "Shot Notes", accent: str = "violet", markdown: str = ""):
        return (markdown or "",)


# ── 4. OlmDragCropC2C (32-bit float HDR-safe Interactive Crop) ─────────────────────────────────

def _snap_crop_dim(val: int, grid_snap: str, max_val: int) -> int:
    v = max(2, int(val))
    if grid_snap == "multiple_of_32":
        v = max(32, (v // 32) * 32)
    elif grid_snap == "multiple_of_16":
        v = max(16, (v // 16) * 16)
    elif grid_snap == "even":
        v = max(2, (v // 2) * 2)
    return min(max_val, max(2, v))


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class OlmDragCropC2C:
    """32-bit float HDR-safe interactive drag/resize crop node with H3 32px grid snap & lossless crop_json."""

    CATEGORY = "C2C/Image"
    DESCRIPTION = "Crops a picture or video with a box you drag on the node."
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "crop_mask", "crop_json")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "x_norm": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 0.99, "step": 0.005,
                    "tooltip": "Left edge of the crop, as a share of the picture's width (0 to 1)."}),
                "y_norm": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 0.99, "step": 0.005,
                    "tooltip": "Top edge of the crop, as a share of the picture's height (0 to 1)."}),
                "w_norm": ("FLOAT", {"default": 0.8, "min": 0.02, "max": 1.0, "step": 0.005,
                    "tooltip": "Width of the crop, as a share of the picture's width."}),
                "h_norm": ("FLOAT", {"default": 0.8, "min": 0.02, "max": 1.0, "step": 0.005,
                    "tooltip": "Height of the crop, as a share of the picture's height."}),
                "aspect_lock": (["free", "16:9", "9:16", "1:1", "4:5", "2.39:1"], {"default": "free",
                    "tooltip": "Keeps the crop in this shape. free = any shape."}),
                "grid_snap": (["multiple_of_32", "multiple_of_16", "even", "exact"], {"default": "multiple_of_32",
                    "tooltip": "Rounds the crop size to a multiple of 32 or 16 or to an even number, as many "
                               "models need. exact leaves the size alone."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional MASK cropped identically to image."}),
            },
        }

    def execute(
        self,
        image: torch.Tensor,
        x_norm: float = 0.1,
        y_norm: float = 0.1,
        w_norm: float = 0.8,
        h_norm: float = 0.8,
        aspect_lock: str = "free",
        grid_snap: str = "multiple_of_32",
        mask: Optional[torch.Tensor] = None,
    ):
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        x0 = max(0, min(w - 2, int(round(float(x_norm) * w))))
        y0 = max(0, min(h - 2, int(round(float(y_norm) * h))))
        cw = _snap_crop_dim(int(round(float(w_norm) * w)), grid_snap, w - x0)
        ch = _snap_crop_dim(int(round(float(h_norm) * h)), grid_snap, h - y0)

        if aspect_lock != "free":
            ratios = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:5": 4 / 5, "2.39:1": 2.39}
            ar = ratios.get(aspect_lock, 1.0)
            target_h = int(round(cw / ar))
            if y0 + target_h <= h:
                ch = _snap_crop_dim(target_h, grid_snap, h - y0)
            else:
                cw = _snap_crop_dim(int(round(ch * ar)), grid_snap, w - x0)

        x1 = min(w, x0 + cw)
        y1 = min(h, y0 + ch)
        cropped = image[:, y0:y1, x0:x1, :].contiguous()

        if mask is not None:
            m = mask.detach().float()
            if m.ndim == 2:
                m = m.unsqueeze(0)
            if m.shape[0] == 1 and b > 1:
                m = m.expand(b, -1, -1)
            cropped_mask = m[:b, y0:y1, x0:x1].contiguous()
        else:
            cropped_mask = torch.ones((b, y1 - y0, x1 - x0), dtype=torch.float32)

        crop_mask = torch.zeros((b, h, w), dtype=torch.float32)
        crop_mask[:, y0:y1, x0:x1] = 1.0

        info = json.dumps(
            {
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "crop_w": x1 - x0, "crop_h": y1 - y0,
                "orig_w": w, "orig_h": h,
                "aspect_lock": aspect_lock, "grid_snap": grid_snap,
            },
            indent=2,
        )
        return (cropped, cropped_mask, crop_mask, info)


NODE_CLASS_MAPPINGS = {
    "GroupSwitchDashboardC2C": GroupSwitchDashboardC2C,
    "PromptLibraryC2C": PromptLibraryC2C,
    "RichNoteC2C": RichNoteC2C,
    "OlmDragCropC2C": OlmDragCropC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GroupSwitchDashboardC2C": "Group Switch Dashboard (Pixaroma/C2C)",
    "PromptLibraryC2C": "Prompt Library & Batch Each (Pixaroma/C2C)",
    "RichNoteC2C": "Rich Note & Checklist (Pixaroma/C2C)",
    "OlmDragCropC2C": "Interactive Drag Crop Pro (Olm/C2C)",
}
