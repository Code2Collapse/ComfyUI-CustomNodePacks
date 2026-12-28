"""
L9.589 Wave 3: Edit Lock & Fast Inpaint (C2C/Image, C2C/Inpaint).

Nodes:
- EditLockC2C        ("Edit Lock (C2C)")
- EditLockRestoreC2C ("Edit Lock Restore (C2C)")
- LaMaInpaintC2C     ("LaMa Inpaint (C2C)")

# PORTED FROM / inspired by ComfyUI-AusBoss (MIT) — upgraded for HDR float32,
# [B,H,W,C] video batches, tiled 2K/4K LaMa, and per-frame interrupts.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from ._common import check_interrupt
from .wave2_precision_vfx import _gaussian_blur_bchw, _prep_mask


def _feather_mask(mask_bhw: torch.Tensor, feather_px: float) -> torch.Tensor:
    if feather_px <= 0.1:
        return mask_bhw.clamp(0.0, 1.0)
    m4 = mask_bhw.unsqueeze(1).float()
    return _gaussian_blur_bchw(m4, float(feather_px)).squeeze(1).clamp(0.0, 1.0)


def _is_h3_vae(vae: Any) -> bool:
    fsm = getattr(vae, "first_stage_model", None)
    return "minimax" in type(fsm).__name__.lower() or bool(getattr(fsm, "is_h3", False))


def _mask_to_latent_frames(m_bhw: torch.Tensor, latent_t: int, vae: Any) -> torch.Tensor:
    """[F,H,W] pixel-frame mask -> [T,H,W]: a latent frame is editable where any pixel frame it covers is (L9.656)."""
    from ..latent_mask_ops import _h3_spans, _temporal_groups

    n = int(m_bhw.shape[0])
    groups = None
    if _is_h3_vae(vae):
        groups = _h3_spans(n, latent_t)
    elif n == latent_t:
        return m_bhw
    else:
        # Causal video VAEs (Wan, Hunyuan, LTX): first frame alone, then `s` frames per latent.
        try:
            own = vae.temporal_compression_decode()
        except Exception:
            own = None
        for s in (own, 4, 8, 2, 6):
            if isinstance(s, int) and s > 1 and (n - 1) // s + 1 == latent_t:
                groups = [(0, 1)] + [(1 + k * s, 1 + (k + 1) * s) for k in range(latent_t - 1)]
                break
    if groups is None:
        groups = _temporal_groups(n, latent_t, "", 1)
    return torch.stack([m_bhw[f0:f1].amax(dim=0) for f0, f1 in groups], dim=0)


class EditLockC2C:
    """Locks untouched pixels outside the edit mask during model sampling (when VAE is provided)
    and bundles original plate + mask into a C2C_EDIT_LOCK payload for EditLockRestoreC2C.
    """

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Holds everything outside the mask to the original while a model edits the inside. Finish "
        "with Edit Lock Restore. With a VAE connected, the area is also held at every sampling step."
    )
    FUNCTION = "lock"
    RETURN_TYPES = ("MODEL", "C2C_EDIT_LOCK")
    RETURN_NAMES = ("model", "edit_lock")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {
                    "tooltip": "The model that will edit the picture. It is only changed when a VAE is "
                               "connected."}),
                "images": ("IMAGE", {"tooltip": "Original plate whose untouched pixels are locked."}),
                "mask": ("MASK", {"tooltip": "Editable region (white = model may edit, black = locked to original)."}),
                "feather_px": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 128.0, "step": 1.0,
                    "tooltip": "Softness of the border between the editable and the locked area, in pixels."}),
                "lock_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "How firmly the area outside the mask is held. 1 = the original pixels, 0 = no "
                               "lock."}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "Optional VAE: when wired, also locks untouched latent pixels at every denoising step."}),
                "invert_mask": ("BOOLEAN", {"default": False,
                    "tooltip": "On: white is locked and black may be edited."}),
            },
        }

    def lock(
        self,
        model: Any,
        images: torch.Tensor,
        mask: torch.Tensor,
        feather_px: float = 8.0,
        lock_strength: float = 1.0,
        vae: Any = None,
        invert_mask: bool = False,
    ):
        b, h, w, _ = images.shape
        m = _prep_mask(mask, b, h, w, images.device)
        if invert_mask:
            m = 1.0 - m
        m_soft = _feather_mask(m, feather_px)

        patched_model = model
        # L9.660: core's name is set_model_sampler_post_cfg_function; the other one never existed there, so no lock ran.
        setter = next((n for n in ("set_model_sampler_post_cfg_function", "set_model_post_cfg_function") if hasattr(model, n)), None)
        if vae is not None and hasattr(model, "clone") and setter is not None and lock_strength > 0.0:
            try:
                patched_model = model.clone()
                plate = images[:, :, :, :3]
                is_h3 = _is_h3_vae(vae)
                if is_h3 and b > 1 and not getattr(vae, "not_video", False) and (5 - b) % 17:
                    # core's empty H3 latent rounds up to 17k+5 frames: hold the last frame so all its latents have a reference
                    plate = torch.cat([plate, plate[-1:].expand((5 - b) % 17, -1, -1, -1)], dim=0)
                ref_lat = vae.encode(plate)
                if isinstance(ref_lat, dict) and "samples" in ref_lat:
                    ref_lat = ref_lat["samples"]
                ref_lat = ref_lat.detach().cpu()
                m_cpu = m_soft.detach().cpu()
                strength = float(lock_strength)
                # L9.656: a video latent [1,C,T,h,w] carries the clip on T, so its mask frames go there, not on the batch.
                on_time_axis = ref_lat.ndim == 5 and m_cpu.shape[0] > 1 and ref_lat.shape[0] != m_cpu.shape[0]
                if on_time_axis:
                    m_cpu = _mask_to_latent_frames(m_cpu, int(ref_lat.shape[2]), vae)

                warned = []

                def _no_lock(denoised):
                    if not warned:
                        warned.append(True)
                        logging.warning("[EditLockC2C] plate latent %s does not fit the sampled latent %s: the per-step lock is "
                                        "off for this run (Edit Lock Restore still works).", tuple(ref_lat.shape), tuple(denoised.shape))
                    return denoised

                def _lock_latent(denoised, inner):
                    if denoised.ndim < 4:
                        return denoised
                    target_spatial = denoised.shape[-2:]
                    rl = ref_lat.to(device=denoised.device, dtype=denoised.dtype)
                    fmt = getattr(inner, "latent_format", None)
                    if fmt is not None:  # L9.660: the sampler works in the model's scaled space, the VAE does not
                        try:
                            rl = fmt.process_in(rl)
                        except RuntimeError:  # another model's VAE
                            return _no_lock(denoised)
                    if is_h3 and rl.ndim == denoised.ndim == 5:
                        rl = rl[:, :, :denoised.shape[2]]
                    if rl.ndim == denoised.ndim == 4 and rl.shape[-2:] != target_spatial:
                        rl = F.interpolate(rl, size=target_spatial, mode="bilinear", align_corners=False)
                    if rl.shape[1:] != denoised.shape[1:] or rl.shape[0] not in (1, denoised.shape[0]):
                        return _no_lock(denoised)
                    ml = F.interpolate(m_cpu.unsqueeze(1).to(device=denoised.device, dtype=denoised.dtype), size=target_spatial, mode="bilinear", align_corners=False)
                    if on_time_axis and denoised.ndim == 5:
                        ml = ml.permute(1, 0, 2, 3).unsqueeze(0)[:, :, :denoised.shape[2]]  # [T,1,h,w] -> [1,1,T,h,w]
                    while ml.ndim < denoised.ndim:
                        ml = ml.unsqueeze(2)
                    if any(a not in (1, d) for a, d in zip(ml.shape, denoised.shape)):
                        return _no_lock(denoised)
                    # Outside edit mask (1 - ml) -> blend back toward original latent
                    keep = (1.0 - ml) * strength
                    return denoised * (1.0 - keep) + rl * keep

                def _post_cfg(args):
                    denoised, inner = args.get("denoised"), args.get("model")
                    if denoised is None:
                        return denoised
                    shapes = getattr(inner, "latent_shapes", None)
                    if denoised.ndim == 3 and shapes is not None and len(shapes) > 1:
                        # L9.660: video+audio models sample one flat pack [B,1,N]; only its first stream (video) is locked
                        import comfy.utils
                        streams = comfy.utils.unpack_latents(denoised, shapes)
                        video = _lock_latent(streams[0], inner)
                        return denoised if video is streams[0] else comfy.utils.pack_latents([video] + streams[1:])[0]
                    return _lock_latent(denoised, inner)

                getattr(patched_model, setter)(_post_cfg)
            except Exception as e:
                logging.warning("[EditLockC2C] per-step lock not applied: %s: %s", type(e).__name__, e)
                patched_model = model

        edit_lock = {
            "version": 1,
            "original": images.detach().cpu(),
            "mask": m.detach().cpu(),
            "feather_px": float(feather_px),
            "lock_strength": float(lock_strength),
        }
        return (patched_model, edit_lock)


class EditLockRestoreC2C:
    """Restores locked pixels outside the edit mask onto the edited image/video batch
    and reports pixel drift outside the edit region.
    """

    CATEGORY = "C2C/Image"
    DESCRIPTION = (
        "Puts the original pixels back outside the edit mask, and reports how far the edit had "
        "changed them."
    )
    FUNCTION = "restore"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "edit_mask", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "edited": ("IMAGE", {
                    "tooltip": "The edited picture. It is resized to the original when the size differs."}),
                "edit_lock": ("C2C_EDIT_LOCK", {
                    "tooltip": "The edit_lock output of Edit Lock, with the original picture and the mask."}),
                "feather_px": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 128.0, "step": 1.0, "tooltip": "-1 = use feather_px from EditLockC2C."}),
                "strength": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05, "tooltip": "-1 = use lock_strength from EditLockC2C."}),
                "clamp": ("BOOLEAN", {"default": False, "tooltip": "Clamp output to [0, 1] (default False preserves HDR > 1.0)."}),
            },
        }

    def restore(
        self,
        edited: torch.Tensor,
        edit_lock: Dict[str, Any],
        feather_px: float = -1.0,
        strength: float = -1.0,
        clamp: bool = False,
    ):
        orig = edit_lock["original"].to(device=edited.device, dtype=torch.float32)
        raw_m = edit_lock["mask"].to(device=edited.device, dtype=torch.float32)
        fpx = float(edit_lock.get("feather_px", 8.0)) if feather_px < 0 else float(feather_px)
        lstr = float(edit_lock.get("lock_strength", 1.0)) if strength < 0 else float(strength)

        ed = edited.float()
        b, h, w, c = orig.shape
        if ed.shape[0] < b:
            ed = ed.expand(b, -1, -1, -1) if ed.shape[0] == 1 else torch.cat([ed, ed[-1:].expand(b - ed.shape[0], -1, -1, -1)], dim=0)
        elif ed.shape[0] > b:
            orig = orig.expand(ed.shape[0], -1, -1, -1) if b == 1 else torch.cat([orig, orig[-1:].expand(ed.shape[0] - b, -1, -1, -1)], dim=0)
            raw_m = raw_m.expand(ed.shape[0], -1, -1) if raw_m.shape[0] == 1 else torch.cat([raw_m, raw_m[-1:].expand(ed.shape[0] - raw_m.shape[0], -1, -1)], dim=0)
            b = ed.shape[0]

        if ed.shape[1:3] != (h, w):
            ed = F.interpolate(ed.permute(0, 3, 1, 2), size=(h, w), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)

        m_soft = _feather_mask(raw_m, fpx)
        locked = raw_m < 0.05
        if locked.any():
            diff_out = (ed[:, :, :, :3] - orig[:, :, :, :3]).abs()[locked.unsqueeze(-1).expand(-1, -1, -1, 3)]
            mean_delta = float(diff_out.mean().item())
            max_delta = float(diff_out.max().item())
        else:
            mean_delta = max_delta = 0.0

        # Where edit mask = 1 -> keep edited; where edit mask = 0 -> restore original by lstr
        blend = (m_soft + (1.0 - m_soft) * (1.0 - lstr)).unsqueeze(-1)
        out = orig * (1.0 - blend) + ed * blend
        if clamp:
            out = out.clamp(0.0, 1.0)

        report = (
            f"EditLockRestore: {b}f {w}x{h} | feather={fpx:.1f}px strength={lstr:.2f} | "
            f"outside-mask drift before restore: mean={mean_delta:.4f}, max={max_delta:.4f}"
        )
        return (out.contiguous(), m_soft.contiguous(), report)


_LAMA_CACHE: Dict[str, Any] = {}


def _release_lama() -> None:
    _LAMA_CACHE.clear()


try:  # L9.656: give the VRAM back when ComfyUI loads another model
    from .._c2c_memguard import register as _c2c_mem_register
    _c2c_mem_register("cnp.lama_inpaint", _release_lama, lambda: bool(_LAMA_CACHE))
except Exception:
    pass

_BIG_LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


def _find_lama_model(auto_download: bool = False) -> Optional[str]:
    candidates = []
    try:
        import folder_paths
        for key in ("inpaint", "upscale_models", "checkpoints"):
            for d in folder_paths.get_folder_paths(key):
                candidates.append(os.path.join(d, "big-lama.pt"))
        inpaint_dir = os.path.join(folder_paths.models_dir, "inpaint")
        candidates.insert(0, os.path.join(inpaint_dir, "big-lama.pt"))
    except Exception:
        inpaint_dir = os.path.expanduser("~/.cache/c2c_lama")
        candidates.append(os.path.join(inpaint_dir, "big-lama.pt"))

    for p in candidates:
        if os.path.isfile(p):
            return p

    if auto_download:
        import urllib.request
        os.makedirs(inpaint_dir, exist_ok=True)
        dest = os.path.join(inpaint_dir, "big-lama.pt")
        tmp = dest + ".part"
        urllib.request.urlretrieve(_BIG_LAMA_URL, tmp)
        os.replace(tmp, dest)
        return dest
    return None


def _run_lama_patch(model: Any, img_hwc: np.ndarray, mask_hw: np.ndarray, device: torch.device) -> np.ndarray:
    h, w = img_hwc.shape[:2]
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    im_t = torch.from_numpy(np.clip(img_hwc[:, :, :3], 0.0, 1.0)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    mk_t = torch.from_numpy((mask_hw >= 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    if pad_h or pad_w:
        im_t = F.pad(im_t, (0, pad_w, 0, pad_h), mode="reflect")
        mk_t = F.pad(mk_t, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
    with torch.no_grad():
        out = model(im_t, mk_t)
    out = out[0, :, :h, :w].permute(1, 2, 0).detach().cpu().numpy()
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _fallback_cv2_inpaint(img_hwc: np.ndarray, mask_hw: np.ndarray, radius: int = 5) -> np.ndarray:
    """Pure 32-bit float multi-scale normalized convolution fill (zero 8-bit conversion; preserves HDR > 1.0)."""
    rgb = img_hwc[:, :, :3].astype(np.float32, copy=True)
    known = (mask_hw < 0.5).astype(np.float32)
    if known.min() > 0.5 or known.max() < 0.5:
        return rgb
    # Multi-scale pull-push pyramid in pure float32 (zero uint8 quantization)
    val = torch.from_numpy(rgb * known[:, :, None]).permute(2, 0, 1).unsqueeze(0).float()
    wgt = torch.from_numpy(known).unsqueeze(0).unsqueeze(0).float()
    pyr_v, pyr_w = [val], [wgt]
    cur_v, cur_w = val, wgt
    while max(cur_v.shape[2], cur_v.shape[3]) > 1 and float(cur_w.min()) < 1e-4:
        cur_v = F.avg_pool2d(cur_v, 2, stride=2, ceil_mode=True)
        cur_w = F.avg_pool2d(cur_w, 2, stride=2, ceil_mode=True)
        pyr_v.append(cur_v)
        pyr_w.append(cur_w)
    fill = pyr_v[-1] / pyr_w[-1].clamp_min(1e-6)
    for lvl in range(len(pyr_v) - 2, -1, -1):
        up = F.interpolate(fill, size=pyr_v[lvl].shape[2:], mode="bilinear", align_corners=False)
        lv_w = pyr_w[lvl]
        fill = pyr_v[lvl] + up * (1.0 - lv_w)
    return fill[0].permute(1, 2, 0).numpy().astype(np.float32, copy=False)


class LaMaInpaintC2C:
    """Fast single-step LaMa / Big-LaMa object, rig & watermark removal on [B, H, W, C] + mask
    with tiled 2K/4K processing, explicit auto_download consent, and OpenCV Telea fallback.
    """

    CATEGORY = "C2C/Inpaint"
    DESCRIPTION = (
        "Removes what the mask covers and fills it from the surroundings with the LaMa model. "
        "Without the model file it uses OpenCV's simpler fill."
    )
    FUNCTION = "inpaint"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "mask": ("MASK", {"tooltip": "White = region to remove/inpaint."}),
                "mask_grow_px": ("INT", {"default": 6, "min": 0, "max": 64, "step": 1,
                    "tooltip": "Grows the mask by this many pixels so the object's edge is removed too."}),
                "feather_px": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 64.0, "step": 0.5,
                    "tooltip": "Softness of the seam between the filled area and the picture, in pixels."}),
                "tile_size": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 64, "tooltip": "Crop/tile window around the masked region for 2K/4K plates."}),
                "auto_download": ("BOOLEAN", {"default": False, "tooltip": "Consent to download big-lama.pt (~196 MB) into models/inpaint/ if missing. When False, falls back to OpenCV Telea."}),
            },
        }

    def inpaint(
        self,
        images: torch.Tensor,
        mask: torch.Tensor,
        mask_grow_px: int = 6,
        feather_px: float = 4.0,
        tile_size: int = 1024,
        auto_download: bool = False,
    ):
        b, h, w, c = images.shape
        m_b = _prep_mask(mask, b, h, w, images.device)
        if mask_grow_px > 0:
            k, r = int(mask_grow_px) * 2 + 1, int(mask_grow_px)
            # L9.647: separable square max pool (row then column pass) = the k x k pool bit for bit, O(k) per pixel.
            m_b = F.max_pool2d(m_b.unsqueeze(1), kernel_size=(1, k), stride=1, padding=(0, r))
            m_b = F.max_pool2d(m_b, kernel_size=(k, 1), stride=1, padding=(r, 0)).squeeze(1)

        m_blend = _feather_mask(m_b, feather_px)
        model_path = _find_lama_model(auto_download=auto_download)
        lama_model = None
        run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model_path:
            if model_path not in _LAMA_CACHE:
                _LAMA_CACHE[model_path] = torch.jit.load(model_path, map_location=run_device).eval()
            lama_model = _LAMA_CACHE[model_path]

        out_frames: List[np.ndarray] = []
        for i in range(b):
            check_interrupt()
            img_np = images[i].detach().cpu().numpy().astype(np.float32)
            m_np = m_b[i].detach().cpu().numpy().astype(np.float32)
            mb_np = m_blend[i].detach().cpu().numpy().astype(np.float32)

            if m_np.max() < 0.05:
                out_frames.append(img_np)
                continue

            # Crop to padded bounding box of mask if plate > tile_size (fast 2K/4K handling)
            ys, xs = np.where(m_np >= 0.5)
            if ys.size == 0:  # L9.656: only pixels >= 0.5 are ever filled, so a fainter mask changes nothing
                out_frames.append(img_np)
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            pad = max(64, int(tile_size // 4))
            cy0, cy1 = max(0, y0 - pad), min(h, y1 + pad)
            cx0, cx1 = max(0, x0 - pad), min(w, x1 + pad)

            sub_img = img_np[cy0:cy1, cx0:cx1, :3]
            sub_m = m_np[cy0:cy1, cx0:cx1]
            if lama_model is not None:
                filled_sub = _run_lama_patch(lama_model, sub_img, sub_m, run_device)
            else:
                filled_sub = _fallback_cv2_inpaint(sub_img, sub_m, radius=max(5, int(mask_grow_px) + 3))

            filled = img_np[:, :, :3].copy()
            filled[cy0:cy1, cx0:cx1] = filled_sub
            blended_rgb = img_np[:, :, :3] * (1.0 - mb_np[:, :, None]) + filled * mb_np[:, :, None]
            if c > 3:
                out_frames.append(np.concatenate([blended_rgb, img_np[:, :, 3:]], axis=2).astype(np.float32))
            else:
                out_frames.append(blended_rgb.astype(np.float32))

        out_t = torch.from_numpy(np.stack(out_frames, axis=0)).to(device=images.device, dtype=torch.float32)
        return (out_t,)


NODE_CLASS_MAPPINGS = {
    "EditLockC2C": EditLockC2C,
    "EditLockRestoreC2C": EditLockRestoreC2C,
    "LaMaInpaintC2C": LaMaInpaintC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "EditLockC2C": "Edit Lock (C2C)",
    "EditLockRestoreC2C": "Edit Lock Restore (C2C)",
    "LaMaInpaintC2C": "LaMa Inpaint (C2C)",
}
