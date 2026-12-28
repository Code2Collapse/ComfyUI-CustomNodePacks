"""L9.429 masking wave 2: FeyNoBg, RMBG-3.0 and VRMBG-3.0 as matters (soft alpha from the model, gated by the coarse
mask grown by edge_radius - the same convention as the BiRefNet / RMBG-2.0 matters). Licences and download rules:
see ../segmenters/wave2_backends.py and docs/research/l9429_model_licences_2026-12-04.md (workspace root).

L9.429 wave 3 (owner D0.46, 2026-12-04): MultiMatte as a matter (its box prompt = the coarse mask's box, padded, on
each frame; L9.437) and MatAnyone 2 (``matanyone2``, appended - the old ``matanyone`` key keeps meaning MatAnyone 1;
L9.438). Both follow auto_download; the Bria ones too (L9.440)."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from ..utils import max_pool2d_exact, to_bhwc, to_mask
from . import BaseMatter, register
try:
    from ..._interrupt_check import check as _ic_check  # L9.525 Stop button
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None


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
        return {c.KEY: c for c in (wb.FeyNoBgSegmenter, wb.RMBG3Segmenter, wb.VRMBG3Segmenter,
                                   wb.MultiMatteSegmenter)}[self._SEG_KEY]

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
                grow = max_pool2d_exact(m.unsqueeze(1), 2 * r + 1, r).squeeze(1)  # L9.647 separable, bit-identical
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
    DISPLAY = "RMBG-3.0 (Bria matter) - NON-COMMERCIAL (auto_download fetches it)"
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
    DISPLAY = "VRMBG-3.0 (Bria video matter) - NON-COMMERCIAL, gated (auto_download needs your HF token)"
    MODELS_KEY = ""
    STATUS = "ready" if _have("transformers") else "missing-deps"
    OPT_IN = True
    TEMPORAL = True
    LICENCE_BADGE = "NON-COMMERCIAL (Bria)"
    LICENCE = ("NON-COMMERCIAL: VRMBG-3.0 is under Bria's own licence (bria-vrmbg-3.0, gated, "
               "https://huggingface.co/briaai/VRMBG-3.0) - commercial use needs a licence from Bria.")
    _SEG_KEY = "vrmbg3"


#: MultiMatte's box around the coarse mask is grown by this share of the box on each side.
MULTIMATTE_BOX_PAD = 0.08


@register
class MultiMatteMatter(_Wave2Matter):
    """MultiMatte (feyninc/multimatte) on the edges of a coarse mask: each frame's box prompt is the coarse mask's
    bounding box grown by MULTIMATTE_BOX_PAD, so it mattes the object the segmenter found (not the frame's main
    subject); the alpha is then kept inside the coarse mask grown by edge_radius, as the other wave-2 matters."""
    KEY = "multimatte"
    DISPLAY = "MultiMatte (matter: soft alpha in the coarse mask's box; needs nobg)"
    MODELS_KEY = "multimatte"
    _SEG_KEY = "multimatte"
    STATUS = "ready" if _have("nobg") else "missing-deps"
    LICENCE = ("Apache-2.0 on the card (https://huggingface.co/feyninc/multimatte), a merged LoRA fine-tune of SAM 3: "
               "Meta's SAM License likely still governs the weights")

    @staticmethod
    def box_of(m_hw: torch.Tensor, pad: float = MULTIMATTE_BOX_PAD):
        ys, xs = torch.nonzero(m_hw > 0.5, as_tuple=True)
        if ys.numel() == 0:
            return None
        H, W = int(m_hw.shape[0]), int(m_hw.shape[1])
        x0, x1, y0, y1 = float(xs.min()), float(xs.max()) + 1, float(ys.min()), float(ys.max()) + 1
        px, py = (x1 - x0) * pad, (y1 - y0) * pad
        return (max(0.0, x0 - px), max(0.0, y0 - py), min(float(W), x1 + px), min(float(H), y1 + py))

    @torch.no_grad()
    def matte(self, image_bhwc: torch.Tensor, coarse_mask: Optional[torch.Tensor], *,
              trimap: Optional[torch.Tensor] = None, edge_radius: int = 4, memory_size: int = 8,
              **_ignored) -> Dict[str, Any]:
        self.load()
        img = to_bhwc(image_bhwc)
        B, H, W = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
        m = to_mask(coarse_mask).float() if coarse_mask is not None else None
        out = torch.zeros((B, H, W), dtype=torch.float32)
        boxed = 0
        for i in range(B):
            _ic_check()
            box = self.box_of(m[min(i, m.shape[0] - 1)]) if m is not None and tuple(m.shape[-2:]) == (H, W) else None
            boxed += box is not None
            out[i] = self._model.segment(img[i:i + 1], bbox=box)["mask"][0].float().clamp(0.0, 1.0)
        if m is not None and m.shape == out.shape:
            r = max(1, int(edge_radius))
            grow = max_pool2d_exact(m.unsqueeze(1), 2 * r + 1, r).squeeze(1)  # L9.647 separable, bit-identical
            out = torch.minimum(out, grow.to(out.device))
        return {"alpha": out, "info": {"backend": self.KEY, "frames": B, "box_prompted_frames": int(boxed),
                                       "licence": self.LICENCE}}


@register
class MatAnyone2Matter(BaseMatter):
    """MatAnyone 2 (pq-yang/MatAnyone2) - video matting with a memory bank, seeded by the first frame's coarse mask.
    Runs the same loader and warm-up loop as the SeC + MatAnyone2 backend (model_manager "matanyone2": the GitHub
    release asset v1.0.0 matanyone2.pth into models/matanyone2, downloaded only with auto_download). Needs the
    `matanyone2` package (pip install git+https://github.com/pq-yang/MatAnyone2.git - never installed by this pack).
    S-Lab License 1.0: NON-COMMERCIAL (information only, owner D0.46)."""
    KEY = "matanyone2"
    DISPLAY = "MatAnyone 2 (video matting, S-Lab NON-COMMERCIAL; needs the matanyone2 package)"
    MODELS_KEY = "matanyone2"
    PARAMS = ("warmup_frames",)
    TEMPORAL = True
    NEEDS_TRIMAP = False
    STATUS = "ready" if _have("matanyone2") else "missing-deps"
    LICENCE_BADGE = "NON-COMMERCIAL (S-Lab)"
    LICENCE = ("NON-COMMERCIAL: MatAnyone 2 is under the S-Lab License 1.0 "
               "(https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt)")
    WARMUP = 5

    def load(self) -> None:
        if self._model is not None:
            return
        if not _have("matanyone2"):
            raise ImportError("MatAnyone 2 needs the Python package 'matanyone2' (S-Lab License, non-commercial): pip "
                              "install git+https://github.com/pq-yang/MatAnyone2.git into ComfyUI's Python (check it "
                              "does not replace torch), then restart ComfyUI.")
        from ...sec_matanyone_pipeline import SeCMatAnyonePipelineMEC
        self._model = SeCMatAnyonePipelineMEC()

    def unload(self) -> None:
        super().unload()
        from ...model_manager import clear_cache      # L9.655: the network lives in the model manager's cache
        clear_cache("matanyone2")

    @torch.no_grad()
    def matte(self, image_bhwc: torch.Tensor, coarse_mask: Optional[torch.Tensor], *,
              trimap: Optional[torch.Tensor] = None, edge_radius: int = 4, memory_size: int = 8,
              **_ignored) -> Dict[str, Any]:
        if coarse_mask is None:
            raise RuntimeError("MatAnyone 2 needs a coarse mask on the first frame to start from.")
        self.load()
        img = to_bhwc(image_bhwc).float()
        B, H, W = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
        m = to_mask(coarse_mask).float()
        if tuple(m.shape[-2:]) != (H, W):
            m = F.interpolate(m[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        if m.shape[0] != B:
            m = m[:1].expand(B, H, W)
        dev = self.device if str(self.device).startswith("cuda") and torch.cuda.is_available() else "cpu"
        alpha = self._model._run_matanyone2(img, m.to(dev), self.WARMUP, B, H, W, dev)
        alpha = alpha.float()
        if alpha.ndim == 2:
            alpha = alpha[None]
        if tuple(alpha.shape[-2:]) != (H, W):
            alpha = F.interpolate(alpha[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        alpha = alpha.reshape(B, H, W).clamp(0.0, 1.0)
        failed = list(getattr(self._model, "_matting_failed", []) or [])
        info = {"backend": self.KEY, "frames": B, "warmup": self.WARMUP, "licence": self.LICENCE}
        if failed:
            info["frames_failed"] = [i for i, _ in failed]
        return {"alpha": alpha.cpu(), "info": info}
