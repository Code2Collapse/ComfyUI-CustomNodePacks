# PORTED FROM: ComfyUI-AusBoss nodes/_fine_edge_helpers.py (RMBG3_* constants, _rmbg3_parts, rmbg3_size, _rmbg3_matte,
#              _drop_rmbg3), https://github.com/ausboss/ComfyUI-AusBoss, MIT License, Copyright (c) 2026 ausboss.
#              Adapted for MaskOpsMEC (L9.429, masking wave 2): plain-English "put file X in folder Y from URL Z"
#              messages, the core node lookup kept, the cache reduced to one model. Wave 3 (L9.440, owner D0.46):
#              the node's auto_download fetches the three files from a pinned revision (download_missing).
"""RMBG-3.0 (Bria) through ComfyUI's own FIBO 2.0 nodes - a 4-step image model that paints the subject's alpha.

LICENCE: the RMBG-3.0 weights are NON-COMMERCIAL (CC BY-NC 4.0 on briaai/RMBG-3.0-Comfy; the gated original
briaai/RMBG-3.0 points to the same licence). Commercial use needs a licence from Bria (the badge is information only: owner D0.46). The three files are found in
ComfyUI's own folders; with the node's auto_download on, the missing ones are fetched from briaai/RMBG-3.0-Comfy at a
pinned revision (download_missing, owner D0.46 2026-12-04 - this replaces the "manual download only" rule).

Runs on ComfyUI's own nodes, looked up at run time (no core code is copied into this Apache-2.0 pack):
UNETLoader, CLIPLoader (type "fibo2"), VAELoader, TextEncodeFibo2, KSampler, VAEDecode. TextEncodeFibo2 exists from
ComfyUI 0.43 on (checked: absent in 0.39.0, present in 0.46.3 comfy_extras/nodes_fibo2.py).
"""
from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

HF_PAGE = "https://huggingface.co/briaai/RMBG-3.0-Comfy"
LICENCE = ("NON-COMMERCIAL: RMBG-3.0 weights are CC BY-NC 4.0 (Bria AI) - "
           "https://huggingface.co/briaai/RMBG-3.0-Comfy ; commercial use needs a Bria licence.")
UNET_FOLDER = "diffusion_models"
UNET_PREFIX = "rmbg3"
UNET_PREFERRED = ("rmbg3_int8_convrot.safetensors", "rmbg3_bf16.safetensors")
TEXT_PREFERRED = ("qwen3vl_4b_int8_convrot.safetensors", "qwen3vl_4b_bf16.safetensors")
VAE_PREFERRED = ("flux2-vae.safetensors",)
# The instruction RMBG-3.0 was trained with (as Comfy's RMBG-3.0 template sends it), 4 steps, no guidance, seed 42.
ASK = (
    '{"edit_instruction": "Generate a detailed grayscale alpha matte. Map the opaque foreground '
    "to white and the background to black. Produce soft, anti-aliased grayscale gradients at the "
    'edges of the subject to represent fine details and transparency."}'
)
STEPS = 4
SEED = 42
AREA = 1024 * 1024

NEEDS_FIBO2 = ("RMBG-3.0 runs on ComfyUI's FIBO 2.0 nodes (TextEncodeFibo2), which this ComfyUI does not have - "
               "they arrived in ComfyUI 0.43. Update ComfyUI, or pick another backend.")
NEEDS_FILES = ("RMBG-3.0 is not installed (non-commercial, Bria). Missing: {missing}. Tick auto_download on the node "
               "to fetch it, or download from {page} and "
               "put: diffusion_models/rmbg3_int8_convrot.safetensors (or rmbg3_bf16) into {unet_dir}; "
               "text_encoders/qwen3vl_4b_int8_convrot.safetensors (or _bf16) into {text_dir}; "
               "vae/flux2-vae.safetensors into {vae_dir}. Then press R (refresh) and run again.")
#: what download_missing fetches (repo path, ComfyUI folder) - the int8 files, the ones _pick prefers
DOWNLOADS = (("diffusion_models/rmbg3_int8_convrot.safetensors", UNET_FOLDER),
             ("text_encoders/qwen3vl_4b_int8_convrot.safetensors", "text_encoders"),
             ("vae/flux2-vae.safetensors", "vae"))
REPO = "briaai/RMBG-3.0-Comfy"

_KEPT: dict = {}


def _folder_paths():
    try:
        import folder_paths  # type: ignore
        return folder_paths
    except Exception:  # noqa: BLE001 - outside ComfyUI
        return None


def _files(folder: str) -> list:
    fp = _folder_paths()
    if fp is None or folder not in getattr(fp, "folder_names_and_paths", {}):
        return []
    try:
        return list(fp.get_filename_list(folder))
    except Exception:  # noqa: BLE001
        return []


def _folder_dir(folder: str) -> str:
    fp = _folder_paths()
    try:
        roots = fp.get_folder_paths(folder) if fp is not None else []
        if roots:
            return roots[0]
    except Exception:  # noqa: BLE001
        pass
    return os.path.join("ComfyUI", "models", folder)


def _base(name: str) -> str:
    return str(name).replace("\\", "/").rsplit("/", 1)[-1].lower()


def _pick(folder: str, preferred: tuple, fits) -> Optional[str]:
    files = _files(folder)
    for want in preferred:
        for name in files:
            if _base(name) == want:
                return name
    return next((n for n in files if fits(_base(n))), None)


def core_node(key: str, method: str = "execute"):
    """One of ComfyUI's own node classes (from the loaded `nodes` module), or None."""
    mappings = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", None)
    node = mappings.get(key) if isinstance(mappings, dict) else None
    return node if node is not None and hasattr(node, method) else None


def find_files() -> Tuple[Optional[str], Optional[str], Optional[str]]:
    unet = _pick(UNET_FOLDER, UNET_PREFERRED, lambda b: b.startswith(UNET_PREFIX))
    text = _pick("text_encoders", TEXT_PREFERRED, lambda b: "qwen3vl_4b" in b or "qwen3-vl-4b" in b)
    vae = _pick("vae", VAE_PREFERRED,
                lambda b: "flux2" in b and "vae" in b and "decoder" not in b and "encoder" not in b)
    return unet, text, vae


def missing_message(unet, text, vae) -> str:
    missing = [what for what, have in (("the RMBG-3.0 model (rmbg3_*.safetensors)", unet),
                                       ("its text encoder (qwen3vl_4b_*.safetensors)", text),
                                       ("its VAE (flux2-vae.safetensors)", vae)) if not have]
    return NEEDS_FILES.format(missing=", ".join(missing), page=HF_PAGE, unet_dir=_folder_dir(UNET_FOLDER),
                              text_dir=_folder_dir("text_encoders"), vae_dir=_folder_dir("vae"))


def download_missing() -> None:
    """L9.440: the missing parts, from the pinned revision into ComfyUI's own folders - only with the node's
    auto_download (else the plain "not installed" message). Never pip, never another folder."""
    from .._download_policy import downloads_allowed
    unet, text, vae = find_files()
    if unet and text and vae:
        return
    if not downloads_allowed():
        raise FileNotFoundError(missing_message(unet, text, vae))
    from .segmenters.wave2_backends import fetch_pinned
    have = {UNET_FOLDER: unet, "text_encoders": text, "vae": vae}
    for repo_path, folder in DOWNLOADS:
        if not have[folder]:
            dest = _folder_dir(folder)
            if not os.path.isabs(dest):                # no ComfyUI model folder known: never guess a place
                raise FileNotFoundError(missing_message(unet, text, vae))
            fetch_pinned(REPO, [repo_path], dest, what="RMBG-3.0", page=HF_PAGE)


def check_ready() -> Tuple[str, str, str]:
    """The three file names, or FileNotFoundError / ImportError with a plain-English message. Does not download
    (RMBG3Segmenter.load calls download_missing first when they are missing)."""
    unet, text, vae = find_files()
    if not (unet and text and vae):
        raise FileNotFoundError(missing_message(unet, text, vae))
    if None in (core_node("UNETLoader", "load_unet"), core_node("CLIPLoader", "load_clip"),
                core_node("VAELoader", "load_vae"), core_node("TextEncodeFibo2"),
                core_node("KSampler", "sample"), core_node("VAEDecode", "decode")):
        raise ImportError(NEEDS_FIBO2)          # a missing part of ComfyUI: the node falls back, with this text
    return unet, text, vae


def load_parts():
    unet, text, vae = check_ready()
    fp = _folder_paths()
    paths = [fp.get_full_path(f, n) for f, n in ((UNET_FOLDER, unet), ("text_encoders", text), ("vae", vae))]
    stamp = tuple((p, os.path.getmtime(p), os.path.getsize(p)) for p in paths if p)
    kept = _KEPT.get("parts")
    if kept is not None and kept[0] == stamp:
        return kept[1]
    _KEPT.clear()
    parts = (
        core_node("UNETLoader", "load_unet")().load_unet(unet_name=unet, weight_dtype="default")[0],
        core_node("CLIPLoader", "load_clip")().load_clip(clip_name=text, type="fibo2", device="default")[0],
        core_node("VAELoader", "load_vae")().load_vae(vae_name=vae)[0],
    )
    _KEPT["parts"] = (stamp, parts)
    return parts


def paint_size(width: int, height: int) -> Tuple[int, int]:
    """About one megapixel, the picture's shape, each side a multiple of 16 (stretched, never cut)."""
    scale = (AREA / max(1, width * height)) ** 0.5
    return max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16)


def _result(out):
    return out.result if hasattr(out, "result") else out


@torch.no_grad()
def matte_one(frame_1hwc: torch.Tensor) -> torch.Tensor:
    """RMBG-3.0's alpha for one picture (1,H,W,C in 0..1) -> (H,W) in 0..1 on the CPU."""
    model, clip, vae = load_parts()
    height, width = int(frame_1hwc.shape[1]), int(frame_1hwc.shape[2])
    pw, ph = paint_size(width, height)
    pic = frame_1hwc[..., :3].float().movedim(-1, 1)
    pic = F.interpolate(pic, size=(ph, pw), mode="bicubic", align_corners=False, antialias=True)
    pic = pic.clamp(0.0, 1.0).movedim(1, -1)
    positive, negative, latent = _result(core_node("TextEncodeFibo2").execute(
        clip=clip, prompt=ASK, negative_prompt="", vae=vae, images={"image_1": pic},
        width=pw, height=ph, batch_size=1))
    painted = core_node("KSampler", "sample")().sample(
        model=model, seed=SEED, steps=STEPS, cfg=1.0, sampler_name="euler", scheduler="simple",
        positive=positive, negative=negative, latent_image=latent, denoise=1.0)[0]
    decoded = core_node("VAEDecode", "decode")().decode(vae=vae, samples=painted)[0]
    if not isinstance(decoded, torch.Tensor) or decoded.ndim != 4:
        raise ValueError("RMBG-3.0 returned no picture")
    matte = decoded[:1, :, :, 0].detach().float().cpu()          # the red channel, as the template reads it
    matte = F.interpolate(matte[:, None], size=(height, width), mode="bilinear", align_corners=False)[0, 0]
    return matte.clamp(0.0, 1.0)


def forget() -> None:
    _KEPT.clear()
