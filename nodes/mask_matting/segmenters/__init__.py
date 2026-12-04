"""Base classes and registry for segmenter backends."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger("MEC.MaskMatting.Segmenters")


class BaseSegmenter:
    """Abstract segmenter. Subclasses implement ``segment``."""

    KEY: str = "base"
    DISPLAY: str = "Base"
    STATUS: str = "experimental"          # "ready" | "experimental" | "missing-deps"
    MODELS_KEY: str = ""
    SUPPORTS_MODES: set = set()           # {"points", "bbox", "text", "video", "auto"}

    #: The widgets this backend actually READS.
    #:
    #: This is the single source of truth behind "pick a model and only its
    #: parameters appear". The node derives its visibility spec from the
    #: registry and hands that to the front-end, so the Python that validates
    #: and the JS that hides cannot drift - and the two failures that drift
    #: produces are both bad: a control that is visible and silently ignored,
    #: or one that is hidden and still required.
    #:
    #: None means "has not said", and the honest answer there is to show
    #: everything - hiding a control that might matter is worse than showing
    #: one that does not. An empty tuple is a real declaration: "this backend
    #: reads no extra widgets", which shows the core only. The two are
    #: different claims and must not collapse into one.
    PARAMS: tuple | None = None

    #: True when the backend needs the whole clip rather than a frame, so the
    #: node can refuse to hand it a single image instead of failing deep
    #: inside a tracker.
    NEEDS_VIDEO: bool = False

    def __init__(self, model_name: str = "", device: str = "cuda",
                 precision: str = "fp16", attention: str = "auto",
                 offload: str = "none"):
        self.model_name = model_name
        self.device = device
        self.precision = precision
        self.attention = attention
        self.offload = offload
        self._model: Any = None

    def is_available(self) -> bool:
        return self.STATUS == "ready"

    def load(self) -> None:
        raise NotImplementedError

    def unload(self) -> None:
        self._model = None

    def segment(
        self,
        image_bhwc: torch.Tensor,
        *,
        mode: str = "auto",
        positive_points: Optional[List[Tuple[float, float]]] = None,
        negative_points: Optional[List[Tuple[float, float]]] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        neg_bbox: Optional[Tuple[int, int, int, int]] = None,
        text_prompt: str = "",
        frame_annotation: int = 0,
        object_id: int = 0,
        max_frames: int = 0,
        memory_size: int = 8,
        start_frame: int = 0,
        end_frame: int = -1,
        individual_objects: bool = False,
        tracking_direction: str = "forward",
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Return dict with at least:
            ``mask`` (B,H,W) torch.Tensor in [0,1]
            ``score`` float in [0,1]
            ``info`` dict
        """
        raise NotImplementedError


# ──────────────────────────────────────────────────────────────────────
# Registry
# ──────────────────────────────────────────────────────────────────────
_REGISTRY: Dict[str, type] = {}


def register(cls: type) -> type:
    _REGISTRY[cls.KEY] = cls
    return cls


def all_segmenters() -> Dict[str, type]:
    return dict(_REGISTRY)


def get_segmenter_cls(key: str) -> Optional[type]:
    return _REGISTRY.get(key)


def list_keys(installed_only: bool = False) -> List[str]:
    keys: List[str] = []
    for k, cls in _REGISTRY.items():
        # L9.429: opt-in backends (non-commercial, opt-in) are never offered to automatic routing
        if installed_only and (cls.STATUS != "ready" or getattr(cls, "OPT_IN", False)):
            continue
        keys.append(k)
    return keys


# Eager import each backend so they self-register. Wrapped in try so a
# broken optional dep can't take down the whole pack, but every failure
# is forwarded to the C2C registry so the user can see exactly what is
# missing (instead of nodes silently disappearing — the #1 cause of the
# "everything is a stub" perception per ideas_summary.md §2.1).
_HINT_BY_MODULE = {
    "sam3_backend":         "SAM 3 runs on ComfyUI's own SAM 3 (ComfyUI 0.39+) or the `sam3` package; weights in models/sam3/.",
    "sam31_backend":        "SAM 3.1 runs on ComfyUI's own SAM 3 (ComfyUI 0.39+; the Comfy-Org file sam3.1_multiplex_fp16.safetensors in models/sam3.1) or on its library in ComfyUI-CustomNodePacks/third_party/sam3_lib.",
    "salient_backend":      "Install `transformers` (for BiRefNet/U2-Net) and download salient-object weights to models/saliency/.",
    "experimental_backend": "Experimental backend — enable explicitly via the node widget; safe to ignore otherwise.",
    "video_backend":        "Cutie video propagation is unavailable; install its dependencies, or use SeC, which tracks a concept rather than an appearance and survives occlusion.",
    "locate_anything_backend": "Install `transformers` (for LocateAnything-3B) — open-vocabulary grounding segmenter.",
    "classic_backend":      "Model-free GrabCut segmenter (OpenCV only) - should always load; report it if not.",
    "wave2_backends":       "FeyNoBg / MultiMatte (pip nobg), Finegrain Box Segmenter (pip refiners), RMBG-3.0 / "
                            "VRMBG-3.0 (Bria, non-commercial; auto_download fetches them) - see "
                            "docs/research/l9429_model_licences_2026-12-04.md.",
}


def _import_all() -> None:
    from importlib import import_module
    try:
        from ..._c2c_registry import record_failure
    except Exception:
        record_failure = None  # type: ignore
    # SAM1 and SAM2 are deliberately absent: SAM3 supersedes both on every
    # axis this pack uses, including the text prompts SAM2 never had, and a
    # superseded backend is not free — it is another row in the dropdown and
    # another thing that gets picked by accident and blamed for a bad matte.
    for mod in ("sam3_backend", "sam31_backend",
                "salient_backend", "experimental_backend",
                "video_backend", "locate_anything_backend",
                "wave2_backends", "classic_backend"):   # model-free classic stays LAST (test_mask_model_free)
        try:
            import_module(f".{mod}", package=__name__)
        except Exception as exc:
            if record_failure is not None:
                record_failure(
                    f"segmenter:{mod}",
                    exc,
                    hint=_HINT_BY_MODULE.get(mod),
                    group="mask_matting/segmenters",
                )
            else:
                logger.warning("[MaskMatting] segmenter %s import skipped: %s", mod, exc)


_import_all()
