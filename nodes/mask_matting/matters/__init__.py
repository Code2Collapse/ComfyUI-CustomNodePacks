"""Base class + registry for matter (alpha-refinement) backends."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger("MEC.MaskMatting.Matters")


class BaseMatter:

    #: Widgets this matter reads. Same contract as the segmenter's PARAMS:
    #: None means "has not said" (show everything), () is a real "reads
    #: nothing extra".
    PARAMS: tuple | None = None

    #: True when the matter is temporally aware (carries state between
    #: frames). A per-frame matter on video flickers, and that is the
    #: single most common complaint about an otherwise good matte.
    TEMPORAL: bool = False
    KEY: str = "base"
    DISPLAY: str = "Base"
    STATUS: str = "experimental"
    MODELS_KEY: str = ""
    NEEDS_TRIMAP: bool = False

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
        """L9.655: let go of the model (the segmenters have the same call). The next load() reads it again."""
        inner, self._model = self._model, None
        if hasattr(self, "_processor"):          # MatAnyone's processor holds the network
            self._processor = None
        if isinstance(inner, torch.nn.Module):   # also covers TorchScript
            return
        fn = getattr(inner, "unload", None)      # a matter that delegates to a segmenter
        if callable(fn):
            fn()

    def matte(
        self,
        image_bhwc: torch.Tensor,
        coarse_mask: torch.Tensor,
        *,
        trimap: Optional[torch.Tensor] = None,
        edge_radius: int = 4,
        memory_size: int = 8,
    ) -> Dict[str, Any]:
        """Returns dict with ``alpha`` (B,H,W) and ``info``."""
        raise NotImplementedError


_REGISTRY: Dict[str, type] = {}


def register(cls):
    _REGISTRY[cls.KEY] = cls
    return cls


def all_matters() -> Dict[str, type]:
    return dict(_REGISTRY)


def get_matter_cls(key: str):
    return _REGISTRY.get(key)


def list_keys(installed_only: bool = False):
    out = []
    for k, cls in _REGISTRY.items():
        # L9.429: opt-in matters (non-commercial, opt-in) are never offered to automatic routing
        if installed_only and (cls.STATUS != "ready" or getattr(cls, "OPT_IN", False)):
            continue
        out.append(k)
    return out


_HINT_BY_MODULE = {
    "guided_filter_backend":  "Model-free guided-filter matter (OpenCV/torch only) - should always load; report it if not.",
    "vitmatte_backend":       "Install `transformers` and download ViTMatte weights to models/vitmatte/.",
    "rvm_backend":            "Install `torchvision` and download Robust Video Matting weights to models/rvm/.",
    "bgmattingv2_backend":    "Install `torchvision` and put a BackgroundMattingV2 torchscript_*.pth (GitHub release v1.0.0) in models/bgmattingv2/.",
    "matanyone_backend":      "Install MatAnyone runtime and place weights under models/matanyone/.",
    "salient_matter_backend": "Install `transformers` (BiRefNet/U2-Net) for salient-object matting.",
    "wave2_matters":          "FeyNoBg / MultiMatte (pip nobg), MatAnyone 2 (pip matanyone2), RMBG-3.0 / VRMBG-3.0 "
                              "(Bria, non-commercial; auto_download fetches them).",
}


def _import_all() -> None:
    from importlib import import_module
    try:
        from ..._c2c_registry import record_failure
    except Exception:
        record_failure = None  # type: ignore
    for mod in ("vitmatte_backend", "rvm_backend",
                "bgmattingv2_backend", "matanyone_backend",
                "salient_matter_backend", "wave2_matters", "guided_filter_backend"):   # guided_filter stays LAST
        try:
            import_module(f".{mod}", package=__name__)
        except Exception as exc:
            if record_failure is not None:
                record_failure(
                    f"matter:{mod}",
                    exc,
                    hint=_HINT_BY_MODULE.get(mod),
                    group="mask_matting/matters",
                )
            else:
                logger.warning("[MaskMatting] matter %s import skipped: %s", mod, exc)


_import_all()
