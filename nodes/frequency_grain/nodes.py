# PORTED FROM: ComfyUI-NKD-Basic-Tools by Nekodificador (MIT)
# https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools @ 613fd3c (2026-09-20, the latest upstream commit
# when this was ported, MIT). Upstream moved to GPL-3.0 on 2026-10-29: never re-sync from a later revision
# into this Apache-2.0 pack (A24 licence audit R8).
"""MEC Frequency separation and film grain nodes — torch-native, batch-correct."""
from __future__ import annotations

import torch
from .._gpu_oom import is_gpu_oom

from .._is_changed_util import hash_args_and_kwargs
from ._ops import build_report, film_grain, frequency_combine, frequency_separate
try:                                                       # A28 layout declarations (display only)
    from .._layout_decl import with_layout
except ImportError:  # loaded as a plain file (tests): the same module by path, never an absolute import
    try:
        import importlib.util as _c2c_ilu
        import os as _c2c_os
        _c2c_spec = _c2c_ilu.spec_from_file_location("c2c_layout_by_path", _c2c_os.path.join(
            _c2c_os.path.dirname(_c2c_os.path.abspath(__file__)), '..', '_layout_decl.py'))
        _c2c_mod = _c2c_ilu.module_from_spec(_c2c_spec)
        _c2c_spec.loader.exec_module(_c2c_mod)
        with_layout = _c2c_mod.with_layout
    except Exception:  # pragma: no cover - layout keys are display only: never take the node down
        def with_layout(spec, layout):
            return spec

_CATEGORY = "MEC/Frequency"

_CLAMP_TOOLTIP = (
    "Output is clamped to 0..1 on the IMAGE socket — values above 1.0 are clipped; "
    "this is an 8-bit-range IMAGE, not a scene-linear plate."
)

_METHOD_TOOLTIP = (
    "How the base is smoothed. Guided keeps edges clean without the halo Gaussian "
    "leaves; Rolling Guidance erases texture by size while keeping shapes; Median "
    "is for spot blemishes (radius capped internally)."
)

_RADIUS_TOOLTIP = (
    "Detail scale. Larger = coarser base, more goes into the detail layer. "
    "Median mode caps the effective radius at 7 — see the report for what ran."
)

_EDGE_TOOLTIP = (
    "How strongly edges are protected (Guided / Rolling Guidance). "
    "Lower = sharper edges kept."
)

_MODE_TOOLTIP = (
    "How detail is encoded. Divide (ratio) is lighting-invariant — best for "
    "transferring detail between differently-lit images. Negative ratios are "
    "discarded on Combine before recombine."
)

_DETAIL_TOOLTIP = (
    "Luminance keeps detail achromatic so a Divide recombine never touches color. "
    "RGB carries chromatic detail too."
)

_LINEAR_TOOLTIP = (
    "Process in linear light (correct). Turn off to work in gamma like classic "
    "Photoshop. Must match between Separate and Combine."
)

_MASK_SEP_TOOLTIP = (
    "Optional — attenuate the detail layer outside the mask on high_frequency_masked."
)

_LF_TOOLTIP = (
    "Base image the detail lands on (e.g. the relit result). Leaves Separate in "
    "display space when linear=True; Combine re-linearises it."
)

_MASK_COMB_TOOLTIP = (
    "Optional — apply the detail only inside the mask (feathered by its values)."
)

_FEATHER_TOOLTIP = "Soften the mask edge before applying detail."

_STRENGTH_TOOLTIP = (
    "Attenuate (<1) or boost (>1) the transferred detail. 0.0 restores the base only."
)


PREVIEW_MAX_SIDE = 640


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from .._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

def _preview_ui(image, hf, lf, mode, method, radius, detail, linear):
    """L9.39 (row 15: the live preview was dropped): the first frame's input, base and detail as small temp PNGs
    plus the settings that made them. The node's preview widget shows these, and recomputes a Gaussian
    approximation live while radius / mode change; a failure here never fails the run."""
    try:
        import os
        import uuid

        import folder_paths  # type: ignore
        from PIL import Image
        from .._c2c_preview_encode import preview_frames, target_size
        H, W = int(image.shape[1]), int(image.shape[2])
        size = target_size(W, H, PREVIEW_MAX_SIDE)[::-1]          # (h, w), the same rounding as before

        # L9.169: only the FIRST frame is shown - slice before any arithmetic (hf + 0.5 on the whole batch was a
        # full-batch float copy: +647 MB for 60 x 720p), then the shared encoder (area downscale, rounded uint8).
        hf1 = hf[:1, ..., :3]
        hf_vis = hf1 * 0.5 if mode == "Divide" else hf1 + 0.5   # ratio ~1 / difference ~0 -> mid grey
        out_dir = folder_paths.get_temp_directory()
        os.makedirs(out_dir, exist_ok=True)
        tag = uuid.uuid4().hex[:10]
        files = []
        for kind, t in (("input", image[:1]), ("base", lf[:1]), ("detail", hf_vis)):
            frames, why = preview_frames(t[..., :3], long_edge=PREVIEW_MAX_SIDE)
            if frames is None:
                raise RuntimeError(why)
            name = f"c2c_freq_{tag}_{kind}.png"
            Image.fromarray(frames[0]).save(os.path.join(out_dir, name), compress_level=1)
            files.append({"filename": name, "subfolder": "", "type": "temp", "kind": kind})
        return {"c2c_freq": files, "c2c_freq_settings": [{
            "method": method, "radius": radius, "mode": mode, "detail": detail, "linear": linear,
            "source_width": W, "preview_width": size[1]}]}
    except Exception:  # noqa: BLE001 - a preview never breaks the node
        return {}


# A28 (docs/audit/A28/PARAM_CNP_B.md, Frequency): edge_threshold is the eps of the edge-aware filters only
# (_ops.low_frequency_nchw: Guided / Rolling Guidance); mask_feather only acts on a wired mask. Display only.
_SEPARATE_LAYOUT = {"edge_threshold": {"c2c_show_if": {"method": ["Guided", "Rolling Guidance"]}}}
_COMBINE_LAYOUT = {"mask_feather": {"c2c_show_if_linked": ["mask"]}}


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class FrequencySeparateMEC:
    @classmethod
    def INPUT_TYPES(cls):
        return with_layout({
            "required": {
                "image": ("IMAGE", {
                    "tooltip": (
                        "Split into a soft base (low frequency) and a fine detail layer "
                        "(high frequency). Pair with Frequency Combine to transfer texture."
                    ),
                }),
                "method": (["Gaussian", "Guided", "Rolling Guidance", "Median"], {
                    "default": "Guided",
                    "tooltip": _METHOD_TOOLTIP,
                }),
                "radius": ("INT", {
                    "default": 8, "min": 1, "max": 128, "step": 1,
                    "tooltip": _RADIUS_TOOLTIP,
                }),
                "edge_threshold": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": _EDGE_TOOLTIP,
                }),
                "mode": (["Divide", "Subtract"], {
                    "default": "Divide",
                    "tooltip": _MODE_TOOLTIP,
                }),
                "detail": (["Luminance", "RGB"], {
                    "default": "Luminance",
                    "tooltip": _DETAIL_TOOLTIP,
                }),
                "linear": ("BOOLEAN", {
                    "default": True,
                    "tooltip": _LINEAR_TOOLTIP,
                }),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": _MASK_SEP_TOOLTIP}),
            },
        }, _SEPARATE_LAYOUT)

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("high_frequency", "low_frequency", "high_frequency_masked", "report")
    OUTPUT_TOOLTIPS = ("The fine detail layer (no detail = 1.0 in Divide mode, 0.0 in Subtract). Wire to Frequency Combine.",
                       "The soft base layer with the detail removed.",
                       "The detail layer kept only inside the mask (neutral elsewhere); same as high_frequency without a mask.",
                       "What ran: method, radius, mode and any notes, as text.")
    FUNCTION = "execute"
    CATEGORY = _CATEGORY
    DESCRIPTION = (
        "Split an image into low-frequency base and high-frequency detail. "
        "HF leaves in working space; LF leaves in display space when linear=True."
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    def execute(
        self,
        image,
        method,
        radius,
        edge_threshold,
        mode,
        detail,
        linear,
        mask=None,
    ):
        with torch.no_grad():
            hf, lf, hf_masked, notes = frequency_separate(
                image, method, int(radius), float(edge_threshold),
                mode, detail, bool(linear), mask=mask,
            )
            rep = build_report("Frequency Separate (MEC)", image.shape[0], notes)
            ui = _preview_ui(image, hf, lf, mode, method, int(radius), detail, bool(linear))
            return {"ui": ui, "result": (hf.clone(), lf.clone(), hf_masked.clone(), rep)}


class FrequencyCombineMEC:
    @classmethod
    def INPUT_TYPES(cls):
        return with_layout({
            "required": {
                "high_frequency": ("IMAGE", {
                    "tooltip": "Detail layer from Frequency Separate (mode/linear must match).",
                }),
                "low_frequency": ("IMAGE", {
                    "tooltip": _LF_TOOLTIP,
                }),
                "mode": (["Divide", "Subtract"], {
                    "default": "Divide",
                    "tooltip": "Must match the Separate that made the HF.",
                }),
                "linear": ("BOOLEAN", {
                    "default": True,
                    "tooltip": _LINEAR_TOOLTIP,
                }),
                "detail_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01,
                    "tooltip": _STRENGTH_TOOLTIP,
                }),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": _MASK_COMB_TOOLTIP}),
                "mask_feather": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 64.0, "step": 1.0,
                    "tooltip": _FEATHER_TOOLTIP,
                }),
            },
        }, _COMBINE_LAYOUT)

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    OUTPUT_TOOLTIPS = ("The base with the detail layer merged back on.",
                       "What ran and any notes, as text.")
    FUNCTION = "execute"
    CATEGORY = _CATEGORY
    DESCRIPTION = (
        "Merge a high-frequency detail layer onto a low-frequency base. "
        f"{_CLAMP_TOOLTIP}"
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    def execute(
        self,
        high_frequency,
        low_frequency,
        mode,
        linear,
        detail_strength,
        mask=None,
        mask_feather=0.0,
    ):
        with torch.no_grad():
            out, notes = frequency_combine(
                high_frequency, low_frequency, mode, bool(linear),
                float(detail_strength), mask=mask, mask_feather=float(mask_feather),
            )
            rep = build_report("Frequency Combine (MEC)", low_frequency.shape[0], notes)
            return out.clone(), rep


class FilmGrainMEC:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": (
                        "Lightroom / Camera Raw-style film grain: Amount, Size, Roughness. "
                        "Monochrome by default; raise Color for dye-cloud colour grain."
                    ),
                }),
                "amount": ("FLOAT", {
                    "default": 25.0, "min": 0.0, "max": 100.0, "step": 0.5,
                    "tooltip": "How much grain shows through (Lightroom Amount).",
                }),
                "size": ("FLOAT", {
                    "default": 25.0, "min": 0.0, "max": 100.0, "step": 0.5,
                    "tooltip": "Grain size — bigger = coarser; noise is generated at reduced resolution then upscaled.",
                }),
                "roughness": ("FLOAT", {
                    "default": 50.0, "min": 0.0, "max": 100.0, "step": 0.5,
                    "tooltip": (
                        "Irregularity of the grain: blends a fine and a coarse field, like Lightroom."
                    ),
                }),
                "color": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 100.0, "step": 1.0,
                    "tooltip": "0 = clean monochrome grain. Raise for coloured dye-cloud grain.",
                }),
                "animate": ("BOOLEAN", {
                    "default": True,
                    "tooltip": (
                        "Fresh grain on every frame of the batch — real film shimmer. "
                        "Off = the same static grain on all frames."
                    ),
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xFFFFFFFFFFFFFFFF,
                    "control_after_generate": True,
                    "tooltip": "Same seed, same grain.",
                }),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": (
                        "Optional — confine the grain to the mask, feathered by its values "
                        "(soft edges blend in)."
                    ),
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    OUTPUT_TOOLTIPS = ("The image with grain added (inside the mask only when one is wired).",
                       "Settings used, the device, and any fallback (e.g. computed on the CPU after a GPU out-of-memory).")
    FUNCTION = "execute"
    CATEGORY = _CATEGORY
    DESCRIPTION = "Lightroom-style film grain with per-frame animation for video batches."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    def execute(
        self,
        image,
        amount,
        size,
        roughness,
        color,
        animate,
        seed,
        mask=None,
    ):
        with torch.no_grad():
            # L9.196: ComfyUI's own device (honours --cpu / the chosen GPU) instead of a hard-coded "cuda"; only an
            # out-of-memory retries on the CPU - and says so - any other error is raised (it used to be retried
            # silently, hiding real bugs)
            try:
                import comfy.model_management as mm
                device = mm.get_torch_device()
            except Exception:  # noqa: BLE001 - outside ComfyUI
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            try:
                out, notes = film_grain(
                    image, float(amount), float(size), float(roughness), float(color),
                    int(seed), bool(animate), mask=mask, device=device,
                )
            except RuntimeError as exc:                     # L9.555: torch 2.14 OOM = AcceleratorError
                if not is_gpu_oom(exc):
                    raise
                out, notes = film_grain(
                    image, float(amount), float(size), float(roughness), float(color),
                    int(seed), bool(animate), mask=mask, device=torch.device("cpu"),
                )
                notes = list(notes or []) + [f"out of GPU memory on {device}: computed on the CPU instead"]
            rep = build_report("Film Grain (MEC)", image.shape[0], notes)
            return out.clone(), rep


NODE_CLASS_MAPPINGS = {
    "FrequencySeparateMEC": FrequencySeparateMEC,
    "FrequencyCombineMEC": FrequencyCombineMEC,
    "FilmGrainMEC": FilmGrainMEC,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FrequencySeparateMEC": "Frequency Separate (MEC)",
    "FrequencyCombineMEC": "Frequency Combine (MEC)",
    "FilmGrainMEC": "Film Grain (MEC)",
}
