# PORTED FROM: ComfyUI-WanNodeExperiments/nodes/wan_director/features/_local_vae_hdr.py
#   (Apache-2.0, same author - Code2Collapse; WNE @ 88ca5f3). Ported for L7.39: CNP's
#   C2CVAEQualityDecode imported it from .wan_director, which left CNP when WanDirector moved to WNE (D1.03),
#   so its spatial-tiled decode always failed and silently fell back to a plain decode.
"""Spatial-only VAE decode for Wan video latents.

Measured (L7.41 M1): forcing fp32 adds at most 0.17 dB to VAE round-trip on Flux
and Wan 2.1; half-precision on its own is ~0.15 of an 8-bit level on average.
This module tiles only H/W (all frames per tile) to avoid temporal flicker.
Clamping is core's process_output; callers choose clamp_output on the node.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import logging
import weakref
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F

log = logging.getLogger("MEC.VAE_HDR")


def _is_vae_dynamic(vae) -> bool:
    if hasattr(vae, "is_dynamic") and callable(vae.is_dynamic):
        return bool(vae.is_dynamic())
    patcher = getattr(vae, "patcher", None)
    if patcher is not None and hasattr(patcher, "is_dynamic") and callable(patcher.is_dynamic):
        return bool(patcher.is_dynamic())
    return False


# id(vae) -> (weakref to vae, fp32 copy); one at a time (a second VAE replaces the first). A WEAK reference
# (audit 2026-11-27): the cache held the source VAE itself, so a VAE the graph had dropped stayed in RAM together
# with its fp32 copy until another VAE came through. Now the copy is freed when its source VAE is.
_FP32_COPY: dict = {}


def _same_model(src, copy) -> bool:
    """The copy rebuilt the same network: same first_stage_model class, latent layout and identical weight keys and
    shapes. core's VAE() takes `config` / `metadata` that the VAE object does not keep (LTX, TAE...), so a rebuild
    from the state dict alone can pick a different architecture - that copy must not be used."""
    try:
        if type(getattr(src, "first_stage_model", None)) is not type(getattr(copy, "first_stage_model", None)):
            return False
        for attr in ("latent_channels", "latent_dim", "downscale_ratio", "upscale_ratio"):
            if repr(getattr(src, attr, None)) != repr(getattr(copy, attr, None)):
                return False
        a, b = src.get_sd(), copy.get_sd()
        return set(a) == set(b) and all(tuple(a[k].shape) == tuple(b[k].shape) for k in a)
    except Exception:  # noqa: BLE001 - cannot prove it is the same network: do not use it
        return False


def is_core_vae(vae) -> bool:
    """True for a core comfy.sd.VAE (its weights may be pinned: never cast them in place)."""
    try:
        import importlib
        return isinstance(vae, importlib.import_module("comfy.sd").VAE)
    except Exception:  # noqa: BLE001
        return False


def fp32_vae_copy(vae):
    """An fp32 VAE built from this VAE's weights through core's own constructor, or None if `vae` is not a core VAE.

    Casting the shared VAE's weights in place (vae_compute_dtype) breaks core 0.36 on a GPU: core pins those weights in
    host memory and tracks each parameter's dtype, so after the cast it moved stale pinned buffers and CUDA refused
    ("invalid argument"; L7.59 - the node's default force_fp32 crashed on an 8 GB card). A separate fp32 copy leaves
    the shared VAE untouched. Cached for the next run; costs the weights once more in RAM (Wan 2.1: ~0.5 GB fp32)."""
    try:
        import importlib
        core_sd = importlib.import_module("comfy.sd")
    except Exception:
        return None
    if not isinstance(vae, core_sd.VAE) or not hasattr(vae, "get_sd"):
        return None
    hit = _FP32_COPY.get(id(vae))
    if hit is not None and hit[0]() is vae:
        return hit[1]
    sd = {k: v.detach().to("cpu", torch.float32) for k, v in vae.get_sd().items()}
    copy = core_sd.VAE(sd=sd, dtype=torch.float32)
    del sd
    if not _same_model(vae, copy):
        log.warning("fp32 VAE copy rebuilt a different network (this VAE needs config/metadata core does not keep); "
                    "decoding at the VAE's own precision instead.")
        return None
    _FP32_COPY.clear()
    key = id(vae)
    try:
        ref = weakref.ref(vae, lambda _r, _k=key: _FP32_COPY.pop(_k, None))
    except TypeError:                                   # not weak-referenceable: do not cache
        return copy
    _FP32_COPY[key] = (ref, copy)
    return copy


@contextmanager
def vae_compute_dtype(vae, dtype: torch.dtype) -> Iterator[None]:
    """Set vae.vae_dtype for one decode; cast legacy (non-dynamic) weights."""
    if getattr(vae, "vae_dtype", None) == dtype:
        yield
        return

    prev_vae_dtype = getattr(vae, "vae_dtype", None)
    prev_weight_dtype = None
    cast_weights = (
        not _is_vae_dynamic(vae)
        and hasattr(vae, "first_stage_model")
    )
    try:
        vae.vae_dtype = dtype
        if cast_weights:
            prev_weight_dtype = next(vae.first_stage_model.parameters()).dtype
            if prev_weight_dtype != dtype:
                vae.first_stage_model.to(dtype=dtype)
        yield
    finally:
        if prev_vae_dtype is not None or hasattr(vae, "vae_dtype"):
            vae.vae_dtype = prev_vae_dtype
        if prev_weight_dtype is not None and hasattr(vae, "first_stage_model"):
            try:
                vae.first_stage_model.to(dtype=prev_weight_dtype)
            except (AttributeError, RuntimeError):
                pass


def standard_output_mapping(vae) -> bool:
    """True when process_output is core's (x+1)/2 then clamp mapping."""
    try:
        po = vae.process_output
        if po(torch.tensor([-3.0])) != 0.0:
            return False
        if po(torch.tensor([0.0])) != 0.5:
            return False
        if po(torch.tensor([3.0])) != 1.0:
            return False
        return True
    except Exception:
        return False


@contextmanager
def unclamped_output(vae) -> Iterator[None]:
    """Replace process_output with unclamped (x+1)/2 when the probe passes."""
    if not standard_output_mapping(vae):
        log.info(
            "VAE process_output is not core's standard mapping; "
            "clamp_output=False has no effect on this VAE."
        )
        yield
        return

    orig = vae.process_output
    try:
        vae.process_output = lambda t: t.add_(1.0).div_(2.0)
        yield
    finally:
        vae.process_output = orig


def _normalize_decoded(decoded: torch.Tensor, batch: int | None = None) -> torch.Tensor:
    """Return video decode as [B, T, H, W, C]. Image decode [B,H,W,C] -> T=1.

    `batch` = the latent's B for a 5-D video latent: a VAE that returns its frames flat ([B*T, H, W, C]) is folded
    back to [B, T, H, W, C] (audit 2026-11-27: it was read as B*T clips of one frame and the tiler crashed)."""
    if decoded.ndim == 4:
        if batch is not None and batch >= 1 and decoded.shape[0] % batch == 0 and decoded.shape[0] != batch:
            return decoded.reshape(batch, decoded.shape[0] // batch, *decoded.shape[1:])
        return decoded.unsqueeze(1)
    if decoded.ndim == 5:
        return decoded
    raise ValueError(f"VAE decode returned unexpected shape {tuple(decoded.shape)}")


def _standard_decode(vae, latents: torch.Tensor) -> torch.Tensor:
    """Decode latents; no dtype juggling or output clamp (caller owns both). A 5-D (video) latent always comes back
    as [B, T, H, W, C]."""
    decoded = vae.decode(latents)
    if isinstance(decoded, dict):
        decoded = decoded.get("samples", decoded.get("sample", next(iter(decoded.values()))))
    if not isinstance(decoded, torch.Tensor):
        raise TypeError(f"VAE decode returned {type(decoded).__name__}, expected a tensor.")
    return _normalize_decoded(decoded.float(), int(latents.shape[0]) if latents.ndim == 5 else None)


def _plan_tile_spans(total: int, tile_size: int, overlap: int) -> list[tuple[int, int]]:
    """Plan tile [start, end) spans along one spatial axis; always terminates."""
    tile_size = max(1, tile_size)
    overlap = min(max(0, overlap), (tile_size - 1) // 2)
    if total <= tile_size:
        return [(0, total)]

    stride = tile_size - overlap
    if stride < 1:
        raise ValueError(
            f"tile overlap {overlap} is too large for tile size {tile_size} "
            f"(stride would be {stride})"
        )

    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < total:
        end = min(pos + tile_size, total)
        spans.append((pos, end))
        if end == total:
            break
        pos += stride
    return spans


def decode_wan_spatial_tiled(
    vae,
    latents: torch.Tensor,
    tile_latent: int,
    overlap_latent: int,
) -> torch.Tensor:
    """Decode Wan latents [B,C,T,H,W] with spatial-only tiling.

    Returns decoded pixels [B, T_out, H_out, W_out, 3]. Frame count comes from
    the first decoded tile (Wan: 1+4*(T_latent-1), not T*4+1).
    """
    if latents.ndim != 5:
        log.warning(
            "Expected 5D latent [B,C,T,H,W], got %dD; using standard decode.",
            latents.ndim,
        )
        return _standard_decode(vae, latents)

    B, _C, T, H, W = latents.shape
    factor = vae.spacial_compression_decode() if hasattr(vae, "spacial_compression_decode") else 8
    tile_latent = max(1, tile_latent)
    eff = min(max(0, overlap_latent), (tile_latent - 1) // 2)

    if H <= tile_latent and W <= tile_latent:
        return _standard_decode(vae, latents)

    h_tiles = _plan_tile_spans(H, tile_latent, eff)
    w_tiles = _plan_tile_spans(W, tile_latent, eff)
    out_H = H * factor
    out_W = W * factor
    overlap_px = eff * factor

    log.info(
        "Spatial-tiled decode: %dx%d latent -> %dx%d tiles (%d total), "
        "overlap=%d latent, %d latent frames",
        H, W, len(h_tiles), len(w_tiles), len(h_tiles) * len(w_tiles),
        eff, T,
    )

    h0, h1 = h_tiles[0]
    w0, w1 = w_tiles[0]
    first = _standard_decode(vae, latents[:, :, :, h0:h1, w0:w1])
    T_out = first.shape[1]
    dtype = first.dtype
    device = first.device

    output = torch.zeros((B, T_out, out_H, out_W, 3), dtype=dtype, device=device)
    weight = torch.zeros((1, 1, out_H, out_W, 1), dtype=dtype, device=device)

    def _accumulate(tile_decoded, h_start, h_end, w_start, w_end):
        oh_start = h_start * factor
        oh_end = h_end * factor
        ow_start = w_start * factor
        ow_end = w_end * factor
        mask = _build_feather_mask(
            oh_end - oh_start, ow_end - ow_start, overlap_px,
            h_start == 0, h_end == H, w_start == 0, w_end == W,
            dtype, device,
        )
        n_frames = min(tile_decoded.shape[1], T_out)
        output[:, :n_frames, oh_start:oh_end, ow_start:ow_end, :] += (
            tile_decoded[:, :n_frames] * mask
        )
        weight[:, :, oh_start:oh_end, ow_start:ow_end, :] += mask[:1, :1]

    _accumulate(first, h0, h1, w0, w1)

    for h_start, h_end in h_tiles:
        for w_start, w_end in w_tiles:
            _ic_check()  # L9.525: Stop button
            if h_start == h0 and w_start == w0:
                continue
            tile_lat = latents[:, :, :, h_start:h_end, w_start:w_end]
            tile_decoded = _standard_decode(vae, tile_lat)
            _accumulate(tile_decoded, h_start, h_end, w_start, w_end)

    weight = weight.clamp(min=1e-6)
    return output / weight


def _build_feather_mask(
    h: int, w: int, overlap_px: int,
    is_top: bool, is_bottom: bool,
    is_left: bool, is_right: bool,
    dtype: torch.dtype, device: torch.device,
) -> torch.Tensor:
    """Build a 2D linear feathering mask for tile blending."""
    mask_h = torch.ones(h, dtype=dtype, device=device)
    mask_w = torch.ones(w, dtype=dtype, device=device)

    ramp = min(overlap_px, h // 2, w // 2)
    if ramp < 1:
        return torch.ones((1, 1, h, w, 1), dtype=dtype, device=device)

    if not is_top:
        mask_h[:ramp] = torch.linspace(0, 1, ramp, dtype=dtype, device=device)
    if not is_bottom:
        mask_h[-ramp:] = torch.linspace(1, 0, ramp, dtype=dtype, device=device)
    if not is_left:
        mask_w[:ramp] = torch.linspace(0, 1, ramp, dtype=dtype, device=device)
    if not is_right:
        mask_w[-ramp:] = torch.linspace(1, 0, ramp, dtype=dtype, device=device)

    mask_2d = mask_h.unsqueeze(1) * mask_w.unsqueeze(0)
    return mask_2d.reshape(1, 1, h, w, 1)
