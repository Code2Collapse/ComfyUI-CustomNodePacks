"""LoRA Inspect (LoRAInspectorMEC), L9.467 slice 2: the model-level LoRA report as a node.

Weights only, CPU, nothing is generated. The maths and the key mapping live in ``_lora_stats`` (core
``comfy.lora.model_lora_keys_unet`` / ``model_lora_keys_clip`` + ``load_lora``, never re-implemented). This node builds
the key map from the MODEL / CLIP actually connected (their real ``model_lora_keys_*`` path, so architecture-specific
maps for Flux / Wan / LTX / H3 work without a header) and returns the report as markdown, JSON and a verdict word.

Image / video A/B metrics are the next slice; they run in the owner's conda env "comfyui" (weights + extra packages
live there, never in comfy_env).
"""
from __future__ import annotations

import json
import logging
import os

try:
    from . import _lora_stats as LS
except ImportError:  # plain-file load (tests)
    import importlib.util as _ilu
    _s = _ilu.spec_from_file_location("c2c_lora_stats_by_path", os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "_lora_stats.py"))
    LS = _ilu.module_from_spec(_s)
    _s.loader.exec_module(LS)

logger = logging.getLogger("MEC.LoRAInspect")

V_NO_KEY_SOURCE = "NO_KEY_SOURCE"
_NO_LORAS = "(no LoRA files found)"

# A28: no conditional controls (four inputs, all relevant in every run), so no layout declaration is needed.


def _lora_list() -> list[str]:
    try:
        import folder_paths
        names = list(folder_paths.get_filename_list("loras"))
    except Exception:
        names = []
    return names or [_NO_LORAS]


def _lora_path(lora_name: str) -> str:
    import folder_paths
    p = folder_paths.get_full_path("loras", lora_name)
    if not p or not os.path.isfile(p):
        raise FileNotFoundError(f"LoRA Inspect: '{lora_name}' is not in the loras folder (refresh the node list or "
                                f"pick another file).")
    return p


def _shapes(sd: dict) -> dict:
    return {k: tuple(getattr(v, "shape", ())) for k, v in sd.items()}


class _DictWeights:
    """safe_open-like view (get_tensor) over a live state dict: base weights without reading the file again."""

    def __init__(self, sd: dict):
        self._sd = sd

    def get_tensor(self, name):
        return self._sd[name]


class LoRAInspectorMEC:
    """LoRA Inspect: does a LoRA file reach the model, and how large is the change it makes?"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora_name": (_lora_list(), {"tooltip": "LoRA file from the loras folder. Only the file is read: "
                              "nothing is applied to the model."}),
            },
            "optional": {
                "model": ("MODEL", {"tooltip": "The diffusion model the LoRA is meant for. Its own key map decides "
                          "which LoRA keys ComfyUI would apply (same code as Load LoRA)."}),
                "clip": ("CLIP", {"tooltip": "The text encoder. Connect it when the LoRA has text-encoder keys, "
                         "otherwise those keys are reported as unmatched."}),
                "base_weights": ("BOOLEAN", {"default": False, "tooltip": "Also compare each change with the base "
                                 "weight it modifies (relative change, read from the connected model / clip). "
                                 "Slower on large models."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("report", "report_json", "verdict")
    OUTPUT_TOOLTIPS = (
        "Markdown report: unmatched keys first, then the verdict, per-block and top modules by ||dW||.",
        "The full report as JSON (schema c2c.lora_report/1), per module.",
        "One word: OK, UNMATCHED_KEYS, PARTIAL_MATCH, NO_MEASURABLE_EFFECT, UNSUPPORTED_FORMAT_ONLY, "
        "ERROR_SHAPE_MISMATCH, ERROR_NONFINITE, or NO_KEY_SOURCE (connect model or clip).",
    )
    FUNCTION = "inspect"
    CATEGORY = "C2C/ModelAnalysis"
    DESCRIPTION = ("Model-level LoRA report, weights only: which LoRA keys the connected model / clip would really "
                   "apply (unmatched keys first), the size and rank of each change, per block, and a verdict. "
                   "Nothing is generated; it does not say whether the result looks better.")

    @classmethod
    def IS_CHANGED(cls, lora_name=None, **kwargs):
        # Real fingerprint of the file (name + size + mtime); MODEL / CLIP changes are hashed by core.
        try:
            st = os.stat(_lora_path(lora_name))
            return f"{lora_name}|{st.st_size}|{st.st_mtime_ns}"
        except Exception:
            return f"{lora_name}|missing"

    def inspect(self, lora_name, model=None, clip=None, base_weights=False):
        if lora_name == _NO_LORAS:
            raise FileNotFoundError("LoRA Inspect: the loras folder is empty. Put a .safetensors LoRA in "
                                    "models/loras and refresh.")
        path = _lora_path(lora_name)
        import safetensors.torch
        lora_sd = safetensors.torch.load_file(path, device="cpu")

        key_map: dict = {}
        shapes: dict = {}
        live: dict = {}
        import comfy.lora as cl
        if model is not None:
            inner = getattr(model, "model", model)
            cl.model_lora_keys_unet(inner, key_map)
            sd = inner.state_dict()
            shapes.update(_shapes(sd))
            live.update(sd)
        if clip is not None:
            inner = getattr(clip, "cond_stage_model", clip)
            cl.model_lora_keys_clip(inner, key_map)
            sd = inner.state_dict()
            shapes.update(_shapes(sd))
            live.update(sd)
        orig = {k: k for k in shapes}
        ctx = LS._Ctx(shapes=shapes, orig_names=orig, base_weights=_DictWeights(live) if base_weights and live
                      else None)
        rep = LS.analyze_lora(lora_sd, key_map, ctx, lora_name=lora_name)
        if model is None and clip is None:
            rep["verdict"] = V_NO_KEY_SOURCE
            rep["note"] = ("No model or clip connected: no key map, so every key shows as unmatched. Connect the "
                           "MODEL (and CLIP for text-encoder keys) the LoRA is meant for.")
        md = LS.to_markdown(rep)
        if "note" in rep:
            md = f"**{rep['verdict']}**: {rep['note']}\n\n" + md
        return (md, json.dumps(rep, indent=2, default=str), rep["verdict"])


NODE_CLASS_MAPPINGS = {"LoRAInspectorMEC": LoRAInspectorMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"LoRAInspectorMEC": "LoRA Inspect"}
