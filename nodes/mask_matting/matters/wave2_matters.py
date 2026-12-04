"""L9.429 masking wave 2: FeyNoBg, RMBG-3.0 and VRMBG-3.0 as matters (soft alpha from the model, gated by the coarse
mask grown by edge_radius - the same convention as the BiRefNet / RMBG-2.0 matters). Licences and download rules:
see ../segmenters/wave2_backends.py and docs/research/l9429_model_licences_2026-12-04.md (workspace root)."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from ..utils import to_bhwc, to_mask
from . import BaseMatter, register


def _have(mod: str) -> bool:
    try:
        from importlib.util import find_spec
        return find_spec(mod) is not None
    except Exception:  # noqa: BLE001
        return False


class _Wave2Matter(BaseMatter):
    NEEDS_TRIMAP = False
    PARAMS = ()
    OPT_IN = False
    LICENCE = ""
    LICENCE_BADGE = ""
    _SEG_KEY = ""

    def _seg_cls(self):
        from ..segmenters import wave2_backends as wb
        return {c.KEY: c for c in (wb.FeyNoBgSegmenter, wb.RMBG3Segmenter, wb.VRMBG3Segmenter)}[self._SEG_KEY]

    def load(self) -> None:
        if self._model is not None:
            return
        seg = self._seg_cls()(model_name=self.model_name, device=self.device, precision=self.precision,
                              attention=self.attention, offload=self.offload)
        seg.load()
        self._model = seg

    @torch.no_grad()
    def matte(self, image_bhwc: torch.Tensor, coarse_mask: Optional[torch.Tensor], *,
              trimap: Optional[torch.Tensor] = None, edge_radius: int = 4, memory_size: int = 8,
              **_ignored) -> Dict[str, Any]:
        self.load()
        alpha = self._model.segment(to_bhwc(image_bhwc))["mask"].float().clamp(0.0, 1.0)
        if coarse_mask is not None:
            m = to_mask(coarse_mask).float()
            if m.shape == alpha.shape:
                r = max(1, int(edge_radius))
                grow = F.max_pool2d(m.unsqueeze(1), 2 * r + 1, 1, r).squeeze(1)
                alpha = torch.minimum(alpha, grow.to(alpha.device))
        info = {"backend": self.KEY, "frames": int(alpha.shape[0])}
        if self.LICENCE:
            info["licence"] = self.LICENCE
        return {"alpha": alpha, "info": info}


@register
class FeyNoBgMatter(_Wave2Matter):
    KEY = "feynobg"
    DISPLAY = "FeyNoBg (matter / soft alpha, Apache-2.0; needs nobg)"
    MODELS_KEY = "feynobg"
    _SEG_KEY = "feynobg"
    LICENCE = "Apache-2.0 (https://huggingface.co/feyninc/FeyNobg)"
    STATUS = "ready" if _have("nobg") else "missing-deps"


@register
class RMBG3Matter(_Wave2Matter):
    KEY = "rmbg3"
    DISPLAY = "RMBG-3.0 (Bria matter) - NON-COMMERCIAL, manual download"
    MODELS_KEY = ""
    STATUS = "ready"
    OPT_IN = True
    LICENCE_BADGE = "NON-COMMERCIAL (Bria)"
    LICENCE = ("NON-COMMERCIAL: RMBG-3.0 weights are CC BY-NC 4.0 (Bria AI), https://huggingface.co/briaai/RMBG-3.0-Comfy"
               " - commercial use needs a licence from Bria.")
    _SEG_KEY = "rmbg3"


@register
class VRMBG3Matter(_Wave2Matter):
    KEY = "vrmbg3"
    DISPLAY = "VRMBG-3.0 (Bria video matter) - NON-COMMERCIAL, manual download"
    MODELS_KEY = ""
    STATUS = "ready" if _have("transformers") else "missing-deps"
    OPT_IN = True
    TEMPORAL = True
    LICENCE_BADGE = "NON-COMMERCIAL (Bria)"
    LICENCE = ("NON-COMMERCIAL: VRMBG-3.0 is under Bria's own licence (bria-vrmbg-3.0, gated, "
               "https://huggingface.co/briaai/VRMBG-3.0) - commercial use needs a licence from Bria.")
    _SEG_KEY = "vrmbg3"
