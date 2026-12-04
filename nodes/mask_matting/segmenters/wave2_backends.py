"""L9.429 masking wave 2 (owner 2026-12-03): four more segmenter backends for Mask + Matting (MaskOpsMEC).

Licences were checked on the model cards / LICENSE files on 2026-12-04 and recorded in
docs/research/l9429_model_licences_2026-12-04.md (workspace root):

* feynobg        FeyNoBg (feyninc/FeyNobg)                       Apache-2.0 weights, `nobg` library Apache-2.0
* finegrain_box  Finegrain Box Segmenter (finegrain/finegrain-box-segmenter)  MIT weights, `refiners` library MIT
* rmbg3          RMBG-3.0 (briaai/RMBG-3.0-Comfy)                CC BY-NC 4.0 - NON-COMMERCIAL, opt-in
* vrmbg3         VRMBG-3.0 (briaai/VRMBG-3.0, gated)             Bria licence "bria-vrmbg-3.0" - NON-COMMERCIAL,
                                                                 opt-in, gated (HF token)
* multimatte     MultiMatte (feyninc/multimatte)                 Apache-2.0 card; SAM 3 derivative (SAM License)

The two Bria models are OPT-IN: never picked by auto / auto_best, and labelled NON-COMMERCIAL in the dropdown, the
tooltip and the info report (information only - owner decision D0.46, 2026-12-04: the owner works non-commercially).

L9.429 wave 3 / L9.437-L9.440 (owner D0.46, 2026-12-04): every backend here follows the node's auto_download switch,
the Bria ones included (the "never downloaded" rule of 2026-12-03 is withdrawn). Downloads go into ComfyUI's model
folders only, from a PINNED revision (``PINNED``, checked on the Hugging Face API 2026-12-04), never pip. A gated repo
(VRMBG-3.0) needs the user's own Hugging Face token from the environment (HF_TOKEN / HUGGING_FACE_HUB_TOKEN) or the
token `huggingface-cli login` saved; the token is passed to the hub call only - never stored, printed or logged.
MultiMatte (feyninc/multimatte, Apache-2.0 card; a merged LoRA fine-tune of SAM 3, so Meta's SAM License likely
governs the weights - owner accepted, D0.46) runs through the `nobg` library like FeyNoBg. All code here is written for this pack
(Apache-2.0); RMBG-3.0's runner is ported from ComfyUI-AusBoss (MIT, see ../_rmbg3.py). VRMBG-3.0's input contract
(6 channels: the frame + the previous frame times its alpha, 1024 px, ImageNet normalisation, logits) is NOT
VERIFIED against its gated model card - it is the interface ComfyUI-RMBG (GPL-3.0) calls it with; no code was taken
from there.

Nothing is downloaded by these classes unless the node's auto_download is on. A missing package or file raises
ImportError / FileNotFoundError with a "put file X in folder Y from URL Z, or tick auto_download" message; the node
turns that into its model-free fallback with the message in info (or shows it as the error when fallbacks are off).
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


# ── pinned downloads (L9.440) ─────────────────────────────────────────────────────────────────────────────────────
#: repo -> the revision (commit sha) downloads are pinned to. Read from https://huggingface.co/api/models/<repo>
#: (field "sha") on 2026-12-04.
PINNED = {
    "briaai/RMBG-3.0-Comfy": "63880aa074782b09e7ae17184960dfd6de70ab85",
    "briaai/VRMBG-3.0": "59716e19a6cc97f91311edea190938219c097b76",
    "feyninc/multimatte": "748169829565838e710d21d136364ec94dd2094f",
}
#: repos whose files are behind an accept-the-licence gate on Hugging Face (a token of an account that accepted it)
GATED = {"briaai/VRMBG-3.0"}


def hf_token():
    """The user's own Hugging Face token (env HF_TOKEN / HUGGING_FACE_HUB_TOKEN, else the one huggingface-cli login
    saved), or None. Handed to the hub call only; never stored, printed or logged."""
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    try:
        from huggingface_hub import get_token
        return get_token() or None
    except Exception:  # noqa: BLE001
        return None


def fetch_pinned(repo: str, files, dest_dir: str, *, what: str, page: str = "") -> List[str]:
    """Download ``files`` (repo paths) of ``repo`` at its PINNED revision into ``dest_dir`` (flat: each file under its
    own base name). Only with the node's auto_download; a gated repo needs the user's token. Returns the paths."""
    from ..._download_policy import ModelNotDownloaded, downloads_allowed
    page = page or f"https://huggingface.co/{repo}"
    rev = PINNED[repo]
    targets = [os.path.join(dest_dir, os.path.basename(f)) for f in files]
    todo = [(f, t) for f, t in zip(files, targets) if not os.path.isfile(t)]
    if not todo:
        return targets
    if not downloads_allowed():
        raise ModelNotDownloaded(what, target=dest_dir, source=page, widget="auto_download",
                                 file_name=", ".join(os.path.basename(f) for f, _ in todo))
    token = None
    if repo in GATED:
        token = hf_token()
        if not token:
            raise FileNotFoundError(
                f"{what} is a gated download: accept its licence on {page} with your Hugging Face account, then give "
                "ComfyUI your token (set HF_TOKEN in ComfyUI's environment, or run `huggingface-cli login` once) and "
                f"run again - or put {', '.join(os.path.basename(f) for f, _ in todo)} into {dest_dir} by hand.")
    from huggingface_hub import hf_hub_download
    os.makedirs(dest_dir, exist_ok=True)
    stage = os.path.join(dest_dir, ".c2c_download")
    for f, t in todo:
        logger.info("[MaskOps] downloading %s %s@%s into %s", what, f, rev[:10], dest_dir)
        try:
            got = hf_hub_download(repo_id=repo, filename=f, revision=rev, local_dir=stage, token=token)
        except Exception as exc:  # noqa: BLE001 - say what to do; never echo the token (the hub errors do not hold it)
            name = type(exc).__name__
            if "Gated" in name or "401" in str(exc) or "403" in str(exc):
                raise FileNotFoundError(
                    f"{what}: Hugging Face refused the download ({name}). Accept the licence on {page} with the "
                    "account whose token ComfyUI uses (HF_TOKEN or huggingface-cli login), then run again.") from None
            raise FileNotFoundError(f"{what}: downloading {f} from {page} failed ({name}: {str(exc)[:200]}). Check "
                                    f"the connection, or put the file into {dest_dir} by hand.") from None
        os.replace(got, t)
    try:                                               # the staging folder, if it is empty now (never a tree delete)
        for root, dirs, _files in os.walk(stage, topdown=False):
            for d in dirs:
                try:
                    os.rmdir(os.path.join(root, d))
                except OSError:
                    pass
        os.rmdir(stage)
    except OSError:
        pass
    return targets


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
# RMBG-3.0 (Bria) - NON-COMMERCIAL, opt-in, on ComfyUI's FIBO 2.0 nodes (../_rmbg3.py).
# ──────────────────────────────────────────────────────────────────────
@register
class RMBG3Segmenter(_Wave2Base):
    KEY = "rmbg3"
    DISPLAY = "RMBG-3.0 (Bria) - NON-COMMERCIAL, ComfyUI 0.43+ (auto_download fetches its 3 files)"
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
        try:
            _rmbg3.check_ready()
        except FileNotFoundError:
            _rmbg3.download_missing()                 # L9.440: only with auto_download; else the plain message
            _rmbg3.check_ready()
        self._model = _rmbg3

    def _alpha_one(self, frame_1hwc, **kw):
        return self._model.matte_one(frame_1hwc)


# ──────────────────────────────────────────────────────────────────────
# VRMBG-3.0 (Bria) - temporal video matting, NON-COMMERCIAL, gated (auto_download with the user's HF token).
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
    DISPLAY = "VRMBG-3.0 (Bria video matting) - NON-COMMERCIAL, gated (auto_download needs your HF token)"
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
            from ..._download_policy import downloads_allowed
            if not downloads_allowed():
                raise FileNotFoundError(
                    f"VRMBG-3.0 is not installed (non-commercial, Bria; gated - accept its licence on {VRMBG_PAGE} "
                    f"first). Missing: {', '.join(missing)}. Tick auto_download (with your Hugging Face token in "
                    f"HF_TOKEN or from huggingface-cli login), or put {', '.join(VRMBG_FILES)} into the folder "
                    f"{folder}, then run again.")
            fetch_pinned("briaai/VRMBG-3.0", list(missing), folder, what="VRMBG-3.0", page=VRMBG_PAGE)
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


# ──────────────────────────────────────────────────────────────────────
# MultiMatte (L9.437) - text / box promptable soft matting, a SAM 3 fine-tune, via `nobg` (Apache-2.0).
# Usage per the model card + nobg src/nobg/utils.py predict (commit 3caa128): predict(processor, image, prompt, boxes,
# return_type="alpha") -> (H, W) matte in [0, 1]; boxes for one image = [[x1, y1, x2, y2], ...] in pixels.
# NOT VERIFIED with the real library (nobg is not installed here); tests use a stub with that signature.
# ──────────────────────────────────────────────────────────────────────
MULTIMATTE_REPO = "feyninc/multimatte"
MULTIMATTE_FILES = ("config.json", "model.safetensors", "processor_config.json", "tokenizer.json",
                    "tokenizer_config.json")


def multimatte_folder() -> str:
    return backend_first_root("multimatte")


@register
class MultiMatteSegmenter(_Wave2Base):
    KEY = "multimatte"
    DISPLAY = "MultiMatte (name it -> soft alpha; SAM 3 fine-tune; needs pip package nobg)"
    MODELS_KEY = "multimatte"
    SUPPORTS_MODES = {"text", "bbox", "auto"}
    PARAMS = ("text", "bbox")
    STATUS = "ready" if _have("nobg") else "missing-deps"
    LICENCE = ("Apache-2.0 on the card (https://huggingface.co/feyninc/multimatte), a merged LoRA fine-tune of SAM 3: "
               "Meta's SAM License (https://github.com/facebookresearch/sam3/blob/main/LICENSE) likely still governs "
               "the weights")
    REPO = MULTIMATTE_REPO

    def weights_folder(self) -> str:
        folder = multimatte_folder()
        fetch_pinned(self.REPO, list(MULTIMATTE_FILES), folder, what="MultiMatte")
        return folder

    def load(self) -> None:
        if self._model is not None:
            return
        if not _have("nobg"):
            raise ImportError("MultiMatte needs the Python package 'nobg' (Apache-2.0, https://pypi.org/project/nobg/):"
                              " pip install \"nobg>=0.3.1\" into ComfyUI's Python (check it does not replace torch), "
                              "then restart ComfyUI.")
        folder = self.weights_folder()
        from nobg import AutoModel, AutoProcessor  # type: ignore
        model = AutoModel.from_pretrained(folder).eval()
        try:
            model = model.to(self.device)
        except Exception:  # noqa: BLE001
            pass
        self._model = (model, AutoProcessor.from_pretrained(folder))

    @torch.no_grad()
    def _alpha_one(self, frame_1hwc, text_prompt="", bbox=None, **kw):
        model, processor = self._model
        prompt = str(text_prompt or "").strip() or None      # None = the processor's default subject prompt
        boxes = None
        if bbox is not None and len(bbox) >= 4:
            x0, y0, x1, y1 = (float(v) for v in bbox[:4])
            if x1 > x0 and y1 > y0:
                boxes = [[x0, y0, x1, y1]]
        return model.predict(processor, _to_pil(frame_1hwc[0]), prompt, boxes, return_type="alpha")


__all__: List[str] = ["FeyNoBgSegmenter", "FinegrainBoxSegmenter", "RMBG3Segmenter", "VRMBG3Segmenter",
                      "MultiMatteSegmenter", "NON_COMMERCIAL_BRIA", "vrmbg_folder", "multimatte_folder",
                      "fetch_pinned", "hf_token", "PINNED"]
