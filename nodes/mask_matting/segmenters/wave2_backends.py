"""L9.429 masking wave 2 (owner 2026-12-03): four more segmenter backends for Mask + Matting (MaskOpsMEC).

Licences were checked on the model cards / LICENSE files on 2026-12-04 and recorded in
docs/research/l9429_model_licences_2026-12-04.md (workspace root):

* feynobg        FeyNoBg (feyninc/FeyNobg)                       Apache-2.0 weights, `nobg` library Apache-2.0
* finegrain_box  Finegrain Box Segmenter (finegrain/finegrain-box-segmenter)  MIT weights, `refiners` library MIT
* rmbg3          RMBG-3.0 (briaai/RMBG-3.0-Comfy)                CC BY-NC 4.0 - NON-COMMERCIAL, manual download only
* vrmbg3         VRMBG-3.0 (briaai/VRMBG-3.0, gated)             Bria licence "bria-vrmbg-3.0" - NON-COMMERCIAL,
                                                                 manual download only

The two Bria models are OPT-IN: never picked by auto / auto_best, never downloaded (not even with auto_download on),
and labelled NON-COMMERCIAL in the dropdown, the tooltip and the info report. All code here is written for this pack
(Apache-2.0); RMBG-3.0's runner is ported from ComfyUI-AusBoss (MIT, see ../_rmbg3.py). VRMBG-3.0's input contract
(6 channels: the frame + the previous frame times its alpha, 1024 px, ImageNet normalisation, logits) is NOT
VERIFIED against its gated model card - it is the interface ComfyUI-RMBG (GPL-3.0) calls it with; no code was taken
from there.

Nothing is downloaded by these classes unless the node's auto_download is on - and never for the Bria models. A
missing package or file raises ImportError / FileNotFoundError with a "put file X in folder Y from URL Z" message;
the node turns that into its model-free fallback with the message in info (or shows it as the error when fallbacks
are off).
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from ..utils import backend_first_root, free_vram, interruptible_range
from . import BaseSegmenter, register

logger = logging.getLogger("MEC.MaskMatting.Wave2")

NON_COMMERCIAL_BRIA = "NON-COMMERCIAL (Bria)"


def _have(mod: str) -> bool:
    try:
        from importlib.util import find_spec
        return find_spec(mod) is not None
    except Exception:  # noqa: BLE001
        return False


def _to_pil(img_hwc: torch.Tensor):
    from PIL import Image
    arr = (img_hwc[..., :3].detach().float().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _as_hw(x, h: int, w: int) -> torch.Tensor:
    """A PIL image / numpy array / tensor matte -> float (H,W) 0..1 at the frame's size."""
    if hasattr(x, "convert") and hasattr(x, "size"):                     # PIL
        x = np.asarray(x.convert("L"), dtype=np.float32) / 255.0
    t = torch.as_tensor(np.asarray(x.detach().cpu() if isinstance(x, torch.Tensor) else x), dtype=torch.float32)
    while t.ndim > 2:
        t = t[0]
    if t.max() > 1.0 + 1e-3:
        t = t / 255.0
    if tuple(t.shape) != (h, w):
        t = F.interpolate(t[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    return t.clamp(0.0, 1.0)


class _Wave2Base(BaseSegmenter):
    """Shared plumbing: per-frame alpha via ``_alpha_one(frame_1hwc) -> (H,W)``."""

    SUPPORTS_MODES = {"auto"}
    PARAMS = ()
    SOFT_ALPHA = True
    #: Opt-in backends are never chosen by auto / auto_best / list_keys(installed_only=True).
    OPT_IN = False
    LICENCE = ""
    LICENCE_BADGE = ""

    def _alpha_one(self, frame_1hwc: torch.Tensor, **kw) -> torch.Tensor:
        raise NotImplementedError

    def _begin(self) -> None:
        """Called once per segment() call before the frames (VRMBG resets its temporal state here)."""

    def segment(self, image_bhwc: torch.Tensor, **kwargs) -> Dict[str, Any]:
        try:
            self.load()
            self._begin()
            B, H, W = int(image_bhwc.shape[0]), int(image_bhwc.shape[1]), int(image_bhwc.shape[2])
            out = torch.empty((B, H, W), dtype=torch.float32)
            for i in interruptible_range(B, label=f"{self.KEY} frame"):
                out[i] = _as_hw(self._alpha_one(image_bhwc[i:i + 1], **kwargs), H, W)
            info = {"backend": self.KEY, "frames": B}
            if self.LICENCE:
                info["licence"] = self.LICENCE
            return {"mask": out, "score": float(out.mean()), "info": info}
        finally:
            free_vram(unload_models=False)


# ──────────────────────────────────────────────────────────────────────
# FeyNoBg - BiRefNet-based background removal, Apache-2.0 (feyninc/FeyNobg), via the `nobg` library (Apache-2.0).
# ──────────────────────────────────────────────────────────────────────
@register
class FeyNoBgSegmenter(_Wave2Base):
    KEY = "feynobg"
    DISPLAY = "FeyNoBg (soft alpha, Apache-2.0; needs pip package nobg)"
    MODELS_KEY = "feynobg"
    STATUS = "ready" if _have("nobg") else "missing-deps"
    LICENCE = "Apache-2.0 (https://huggingface.co/feyninc/FeyNobg; library https://github.com/feyninc/nobg)"
    REPO = "feyninc/FeyNobg"

    def load(self) -> None:
        if self._model is not None:
            return
        if not _have("nobg"):
            raise ImportError("FeyNoBg needs the Python package 'nobg' (Apache-2.0, https://pypi.org/project/nobg/): "
                              "pip install \"nobg>=0.2.5\" into ComfyUI's Python (check it does not replace torch), "
                              "then restart ComfyUI.")
        from ...model_manager import resolve_transformers_repo
        from ..utils import _BACKEND_FOLDERS
        path = resolve_transformers_repo(self.REPO, _BACKEND_FOLDERS.get(self.MODELS_KEY, "FeyNoBg"),
                                         widget="auto_download")
        from nobg import AutoModel, AutoProcessor  # type: ignore
        model = AutoModel.from_pretrained(path).eval()
        try:
            model = model.to(self.device)
        except Exception:  # noqa: BLE001
            pass
        self._model = (model, AutoProcessor.from_pretrained(path))

    @torch.no_grad()
    def _alpha_one(self, frame_1hwc, **kw):
        model, processor = self._model
        pil = _to_pil(frame_1hwc[0])
        inputs = processor(pil, return_tensors="pt")
        pv = inputs["pixel_values"]
        try:
            pv = pv.to(next(model.parameters()).device)
        except Exception:  # noqa: BLE001
            pass
        outputs = model(pixel_values=pv)
        return processor.post_process_alpha_matting(outputs, target_sizes=[(pil.height, pil.width)])[0]


# ──────────────────────────────────────────────────────────────────────
# Finegrain Box Segmenter - box-prompted MVANet, MIT (finegrain/finegrain-box-segmenter), via `refiners` (MIT).
# ──────────────────────────────────────────────────────────────────────
@register
class FinegrainBoxSegmenter(_Wave2Base):
    KEY = "finegrain_box"
    DISPLAY = "Finegrain Box Segmenter (box prompt, MIT; needs pip package refiners)"
    MODELS_KEY = "finegrain"
    SUPPORTS_MODES = {"bbox", "auto"}
    PARAMS = ("bbox",)
    STATUS = "ready" if _have("refiners") else "missing-deps"
    LICENCE = "MIT (https://huggingface.co/finegrain/finegrain-box-segmenter; library https://github.com/finegrain-ai/refiners)"
    REPO = "finegrain/finegrain-box-segmenter"
    FILE = "model.safetensors"

    def weights_path(self) -> str:
        folder = os.path.join(backend_first_root(self.MODELS_KEY), "finegrain-box-segmenter")
        path = os.path.join(folder, self.FILE)
        if os.path.isfile(path):
            return path
        from ..._download_policy import ModelNotDownloaded, downloads_allowed
        if not downloads_allowed():
            raise ModelNotDownloaded(self.REPO, target=folder, source=f"https://huggingface.co/{self.REPO}",
                                     widget="auto_download", file_name=self.FILE)
        from huggingface_hub import hf_hub_download
        os.makedirs(folder, exist_ok=True)
        return hf_hub_download(repo_id=self.REPO, filename=self.FILE, revision="v0.1", local_dir=folder)

    def load(self) -> None:
        if self._model is not None:
            return
        if not _have("refiners"):
            raise ImportError("Finegrain Box Segmenter needs the Python package 'refiners' (MIT, "
                              "https://github.com/finegrain-ai/refiners): pip install refiners into ComfyUI's Python "
                              "(check it does not replace torch), then restart ComfyUI.")
        path = self.weights_path()
        from refiners.solutions import BoxSegmenter  # type: ignore
        self._model = BoxSegmenter(weights=path, device=self.device)

    def _alpha_one(self, frame_1hwc, bbox=None, **kw):
        box = None
        if bbox is not None:
            x0, y0, x1, y1 = (int(round(float(v))) for v in bbox[:4])
            if x1 > x0 and y1 > y0:
                box = (x0, y0, x1, y1)
        return self._model(_to_pil(frame_1hwc[0]), box_prompt=box)


# ──────────────────────────────────────────────────────────────────────
# RMBG-3.0 (Bria) - NON-COMMERCIAL, manual download, on ComfyUI's FIBO 2.0 nodes (../_rmbg3.py).
# ──────────────────────────────────────────────────────────────────────
@register
class RMBG3Segmenter(_Wave2Base):
    KEY = "rmbg3"
    DISPLAY = "RMBG-3.0 (Bria) - NON-COMMERCIAL, manual download, ComfyUI 0.43+"
    MODELS_KEY = ""                 # its three files live in ComfyUI's own folders (diffusion_models / text_encoders / vae)
    STATUS = "ready"                # core nodes + files are checked at load, with a plain-English message
    OPT_IN = True
    LICENCE_BADGE = NON_COMMERCIAL_BRIA
    LICENCE = ("NON-COMMERCIAL: RMBG-3.0 weights are CC BY-NC 4.0 (Bria AI), https://huggingface.co/briaai/RMBG-3.0-Comfy"
               " - commercial use needs a licence from Bria.")

    def load(self) -> None:
        if self._model is not None:
            return
        from .. import _rmbg3
        _rmbg3.check_ready()
        self._model = _rmbg3

    def _alpha_one(self, frame_1hwc, **kw):
        return self._model.matte_one(frame_1hwc)


# ──────────────────────────────────────────────────────────────────────
# VRMBG-3.0 (Bria) - temporal video matting, NON-COMMERCIAL, gated, manual download.
# ──────────────────────────────────────────────────────────────────────
VRMBG_FILES = ("config.json", "model.py", "vrmbg3_config.py", "model.safetensors")
VRMBG_PAGE = "https://huggingface.co/briaai/VRMBG-3.0"
_VRMBG_SIZE = 1024
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def vrmbg_folder() -> str:
    return os.path.join(backend_first_root("rmbg"), "VRMBG-3.0")


@register
class VRMBG3Segmenter(_Wave2Base):
    KEY = "vrmbg3"
    DISPLAY = "VRMBG-3.0 (Bria video matting) - NON-COMMERCIAL, manual download"
    MODELS_KEY = ""
    STATUS = "ready" if _have("transformers") else "missing-deps"
    OPT_IN = True
    LICENCE_BADGE = NON_COMMERCIAL_BRIA
    LICENCE = ("NON-COMMERCIAL: VRMBG-3.0 is under Bria's own licence (bria-vrmbg-3.0, gated, "
               "https://huggingface.co/briaai/VRMBG-3.0) - commercial use needs a licence from Bria.")
    #: Carries the previous frame between frames (steadier edges on video).
    TEMPORAL = True

    def load(self) -> None:
        if self._model is not None:
            return
        folder = vrmbg_folder()
        missing = [f for f in VRMBG_FILES if not os.path.isfile(os.path.join(folder, f))]
        if missing:
            raise FileNotFoundError(
                f"VRMBG-3.0 is a manual download (non-commercial, Bria; gated - accept its licence on {VRMBG_PAGE} "
                f"first). Missing: {', '.join(missing)}. Put {', '.join(VRMBG_FILES)} into the folder {folder}, then "
                "run again. It is never downloaded automatically.")
        from transformers import AutoModelForImageSegmentation
        m = AutoModelForImageSegmentation.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
        m = m.eval()
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            m = m.half()
        self._model = m.to(self.device)

    def _begin(self) -> None:
        self._prev = None

    @torch.no_grad()
    def _alpha_one(self, frame_1hwc, **kw):
        m = self._model
        try:
            p = next(m.parameters())
            dev, dt = p.device, p.dtype
        except Exception:  # noqa: BLE001
            dev, dt = torch.device("cpu"), torch.float32
        h, w = int(frame_1hwc.shape[1]), int(frame_1hwc.shape[2])
        x = frame_1hwc[..., :3].float().movedim(-1, 1).to(dev)
        x = F.interpolate(x, size=(_VRMBG_SIZE, _VRMBG_SIZE), mode="bilinear", align_corners=False)
        mean = torch.tensor(_MEAN, device=dev).view(1, 3, 1, 1)
        std = torch.tensor(_STD, device=dev).view(1, 3, 1, 1)
        cur = ((x - mean) / std).to(dt)
        if self._prev is None:
            prior = torch.zeros_like(cur)
        else:
            prior = (self._prev[0] * self._prev[1]).to(dt)
        out = m(torch.cat([cur, prior], dim=1))
        if isinstance(out, (list, tuple)):
            out = out[-1]
        alpha = out.float().sigmoid()[:, :1]
        self._prev = (cur, alpha.to(dt))
        return F.interpolate(alpha, size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu()


__all__: List[str] = ["FeyNoBgSegmenter", "FinegrainBoxSegmenter", "RMBG3Segmenter", "VRMBG3Segmenter",
                      "NON_COMMERCIAL_BRIA", "vrmbg_folder"]
