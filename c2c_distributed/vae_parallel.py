"""Parallel VAE decode over several GPUs (ledger L9.416, design docs/research/agy_neon_innovation_2026-12-03.md s1 step 1).

Video latents [B, C, T, H, W] are cut into one TIME chunk per GPU; stills [B, C, H, W] are cut by batch item (exact)
or, for one big image, into horizontal BANDS. Each chunk decodes on its own rank (a thread per GPU, Windows and Linux;
the decode itself needs no collective), the pieces are blended where they overlap and written back in order.

Causal video VAEs (Wan 2.1 / 2.2, MiniMax H3, LTX, Hunyuan) - the frame math (core comfy/sd.py VAE.upscale_ratio[0]):

    f(n) = max(0, n * k - (k - 1))       frames decoded from n latents, k = 4 (Wan, H3) or 8 (LTX)

The first latent of ANY standalone decode is treated as the clip's first frame (1 frame, not k). Core's
decode_tiled_3d therefore places a time tile that starts at latent p at frame p * k (aligned to its END) and hides the
mismatch with a feather. Here every chunk instead decodes `context` extra latents BEFORE its range (warm-up for the
causal convolution caches) and throws their frames away:

    chunk keeps latents [ks, e), decodes [ds, e) with ds = max(0, ks - context)
    decoded frames  = f(e - ds);  dropped (warm-up) = f(ks - ds);  kept = f(e - ds) - f(ks - ds)
    kept frames land at global frames [f(e) - kept, f(e))           (end-aligned, exactly core's convention)

With context >= 1 the kept count is k * (e - ks) = f(e) - f(ks) and the chunk tiles the output exactly; with context 0
it is the core decode_tiled_3d behaviour (first latent of the chunk = 1 frame, so overlap is raised to >= 1 as core
does with overlap_t >= 1, or k - 1 frames would be decoded by nobody). A chunk also re-decodes `overlap`
latents of its predecessor; those frames are blended (linear or Hann, complementary weights). Non-causal VAEs
(f(n) = k * n) use the same formulas. With one rank the VAE's own decode() runs unchanged (bit-identical).

Exactness: a causal VAE whose temporal receptive field is R latents decodes exactly when context >= R; real Wan / LTX
VAEs carry a cache from the clip start (receptive field grows with depth), so the result is close, not bit-equal.
"""
from __future__ import annotations

import copy
import math
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import torch

from . import comm as C

BLENDS = ("linear", "hann")
_MODULE_LOCKS: dict = {}
_LOCKS_GUARD = threading.Lock()


# ── frame math ───────────────────────────────────────────────────────────────────────────────────────────────────

def frames_fn(vae) -> Callable[[int], int]:
    """f(n): frames decoded from n latents, from core's VAE.upscale_ratio (time entry for video VAEs)."""
    up = getattr(vae, "upscale_ratio", None)
    t = up[0] if isinstance(up, (tuple, list)) else None
    if t is None:
        raise ValueError("this VAE has no time axis (upscale_ratio is not a (time, height, width) tuple): it is not "
                         "a video VAE, decode its latents as images instead")
    if callable(t):
        return lambda n: int(t(int(n)))
    return lambda n: int(round(t * int(n)))


def spatial_factor(vae) -> int:
    up = getattr(vae, "upscale_ratio", 8)
    s = up[-1] if isinstance(up, (tuple, list)) else up
    if callable(s) or not isinstance(s, (int, float)) or s <= 0:
        raise ValueError("this VAE's spatial upscale is not a fixed number: band splitting cannot place the pieces")
    return int(round(s))


@dataclass
class Chunk:
    rank: int
    start: int          # own range [start, end) (the chunks partition the latents)
    end: int
    keep_from: int      # ks: first latent whose frames this chunk writes (start - overlap)
    decode_from: int    # ds: first latent decoded (keep_from - context)


def plan_chunks(length: int, world: int, context: int = 2, overlap: int = 1) -> List[Chunk]:
    """Cut `length` latents into up to `world` nearly equal chunks (never empty)."""
    if length < 1:
        raise ValueError("the latent has no frames to decode")
    if context < 0 or overlap < 0:
        raise ValueError("context and overlap must be 0 or more latent frames")
    if context == 0:
        overlap = max(1, overlap)   # a chunk's first latent decodes to 1 frame, not k: the gap must be overlapped
    n = max(1, min(int(world), int(length)))
    bounds = [round(i * length / n) for i in range(n + 1)]
    out = []
    for r in range(n):
        s, e = bounds[r], bounds[r + 1]
        ks = max(0, s - overlap)
        out.append(Chunk(r, s, e, ks, max(0, ks - context)))
    return out


def ramp(n: int, blend: str, device=None, dtype=torch.float32) -> torch.Tensor:
    """Weights of the LATER piece over n overlapping frames, strictly between 0 and 1; the earlier gets 1 - w."""
    if blend not in BLENDS:
        raise ValueError(f"blend must be one of {BLENDS}, not {blend!r}")
    x = torch.arange(1, n + 1, dtype=torch.float64) / (n + 1)
    w = x if blend == "linear" else 0.5 - 0.5 * torch.cos(math.pi * x)
    return w.to(device=device, dtype=dtype)


# ── generic engines (decode_fn(latent_piece, rank) -> decoded piece, channels first) ────────────────────────────

def _run(world: int, job: Callable[[int], torch.Tensor], devices: Optional[list], runner=None) -> list:
    if world == 1:
        return [job(0)]
    if runner is not None:
        return runner(world, job)
    return C.run_ranks(world, lambda comm: job(comm.rank), devices=devices)


def temporal_decode(samples: torch.Tensor, decode_fn: Callable, frames: Callable[[int], int], world: int,
                    context: int = 2, overlap: int = 1, blend: str = "linear", devices: Optional[list] = None,
                    runner=None, output_device="cpu") -> torch.Tensor:
    """samples [B, C, T, H, W] -> decoded [B, C', F, H', W'] with F = frames(T)."""
    if samples.dim() != 5:
        raise ValueError(f"a video latent has 5 dimensions [batch, channels, time, height, width], got {samples.dim()}")
    T = samples.shape[2]
    chunks = plan_chunks(T, world, context, overlap)
    if len(chunks) == 1:
        return decode_fn(samples, 0).to(output_device)

    def job(r):
        c = chunks[r]
        out = decode_fn(samples[:, :, c.decode_from:c.end], r)
        drop = frames(c.keep_from - c.decode_from)
        return out[:, :, drop:].to(output_device)

    pieces = _run(len(chunks), job, devices, runner)
    total = frames(T)
    first = pieces[0]
    out = torch.zeros(first.shape[:2] + (total,) + first.shape[3:], dtype=torch.float32, device=output_device)
    wsum = torch.zeros((1, 1, total, 1, 1), dtype=torch.float32, device=output_device)
    prev_end = 0
    for c, p in zip(chunks, pieces):
        end = frames(c.end)
        start = end - p.shape[2]
        want = frames(c.end - c.decode_from) - frames(c.keep_from - c.decode_from)
        if start < 0 or p.shape[2] != want or p.shape[3:] != first.shape[3:]:
            raise RuntimeError(f"chunk {c.rank} decoded to an unexpected size {tuple(p.shape)}: this VAE does not "
                               "follow the frame formula of its upscale_ratio - use a plain VAE Decode")
        w = torch.ones(p.shape[2], dtype=torch.float32, device=output_device)
        n_ov = max(0, prev_end - start)
        if n_ov:
            r_ = ramp(n_ov, blend, output_device)
            w[:n_ov] = r_
            wsum_prev = wsum[0, 0, start:start + n_ov, 0, 0]
            # earlier pieces already wrote weight 1 here: scale them to 1 - r so the pair sums to one
            out[:, :, start:start + n_ov] *= (1 - r_).view(1, 1, -1, 1, 1) / wsum_prev.view(1, 1, -1, 1, 1)
            wsum[0, 0, start:start + n_ov, 0, 0] = 1 - r_
        out[:, :, start:end] += p.float() * w.view(1, 1, -1, 1, 1)
        wsum[0, 0, start:end, 0, 0] += w
        prev_end = end
    if bool((wsum <= 0).any()):
        raise RuntimeError("some frames were decoded by no chunk (internal planning error)")
    return (out / wsum).to(first.dtype)


def batch_decode(samples: torch.Tensor, decode_fn: Callable, world: int, devices: Optional[list] = None,
                 runner=None, output_device="cpu") -> torch.Tensor:
    """Split the batch over the ranks (exact: every item decodes alone as it would in a batch)."""
    B = samples.shape[0]
    n = max(1, min(world, B))
    if n == 1:
        return decode_fn(samples, 0).to(output_device)
    bounds = [round(i * B / n) for i in range(n + 1)]
    pieces = _run(n, lambda r: decode_fn(samples[bounds[r]:bounds[r + 1]], r).to(output_device), devices, runner)
    return torch.cat(pieces, 0)


def band_decode(samples: torch.Tensor, decode_fn: Callable, scale: int, world: int, overlap: int = 8,
                blend: str = "linear", devices: Optional[list] = None, runner=None,
                output_device="cpu") -> torch.Tensor:
    """One big still [B, C, H, W]: horizontal bands of latent rows, each with `overlap` extra rows on both sides,
    blended over the overlap (like core's tiled decode, which is not bit-exact either)."""
    H = samples.shape[2]
    n = max(1, min(world, H // max(1, overlap + 1)))
    if n == 1:
        return decode_fn(samples, 0).to(output_device)
    bounds = [round(i * H / n) for i in range(n + 1)]
    spans = [(max(0, bounds[r] - overlap), min(H, bounds[r + 1] + overlap)) for r in range(n)]
    pieces = _run(n, lambda r: decode_fn(samples[:, :, spans[r][0]:spans[r][1]], r).to(output_device), devices,
                  runner)
    p0 = pieces[0]
    out = torch.zeros(p0.shape[:2] + (H * scale,) + p0.shape[3:], dtype=torch.float32, device=output_device)
    wsum = torch.zeros((1, 1, H * scale, 1), dtype=torch.float32, device=output_device)
    for r, (lo, hi) in enumerate(spans):
        p = pieces[r]
        if p.shape[2] != (hi - lo) * scale:
            raise RuntimeError(f"band {r} decoded to {p.shape[2]} rows, expected {(hi - lo) * scale}: this VAE's "
                               "spatial factor is not a fixed number")
        w = torch.ones(p.shape[2], dtype=torch.float32, device=output_device)
        f = overlap * scale
        if r > 0 and f:
            w[:2 * f] = ramp(2 * f, blend, output_device)
        if r < n - 1 and f:
            w[-2 * f:] = torch.minimum(w[-2 * f:], ramp(2 * f, blend, output_device).flip(0))
        out[:, :, lo * scale:hi * scale] += p.float() * w.view(1, 1, -1, 1)
        wsum[0, 0, lo * scale:hi * scale, 0] += w
    return (out / wsum).to(p0.dtype)


# ── core VAE glue ────────────────────────────────────────────────────────────────────────────────────────────────

def _module_lock(module) -> threading.Lock:
    """Video VAEs keep their causal cache ON the module (e.g. Wan's _feat_map): one module, one decode at a time."""
    with _LOCKS_GUARD:
        return _MODULE_LOCKS.setdefault(id(module), threading.Lock())


def replica(vae, device):
    """A copy of a core VAE on another device (cached on the VAE; weights are copied once)."""
    if torch.device(device) == torch.device(vae.device):
        return vae
    cache = vae.__dict__.setdefault("_c2c_replicas", {})
    key = str(torch.device(device))
    if key not in cache:
        import comfy.model_patcher
        try:
            from ..nodes._vae_copy import copy_vae_module
        except ImportError:  # imported as a top-level package (tests)
            from nodes._vae_copy import copy_vae_module
        rep = copy.copy(vae)
        rep.__dict__.pop("_c2c_replicas", None)
        # never a plain deepcopy: it would copy core's memory handles and free them twice (process abort)
        rep.first_stage_model = copy_vae_module(vae.first_stage_model).to(vae.patcher.offload_device)
        rep.device = torch.device(device)
        rep.patcher = comfy.model_patcher.ModelPatcher(rep.first_stage_model, load_device=rep.device,
                                                        offload_device=vae.patcher.offload_device)
        cache[key] = rep
    return cache[key]


def core_decode_fn(vaes: Sequence):
    """decode_fn for core VAE objects (one per rank): the same call core's decode_tiled_3d makes, without
    process_output (applied once to the blended result)."""
    def fn(piece, rank):
        v = vaes[rank]
        with _module_lock(v.first_stage_model), torch.no_grad():
            x = piece.to(device=v.device, dtype=v.vae_dtype)
            return v.first_stage_model.decode(x).to(device=v.output_device, dtype=torch.float32)
    return fn


def pick_devices(vae, gpus: int) -> list:
    import comfy.model_management as mm
    primary = torch.device(vae.device)
    others = [d for d in mm.get_all_torch_devices(exclude_current=False) if torch.device(d) != primary]
    devs = [primary] + [torch.device(d) for d in others]
    return devs if gpus <= 0 else devs[:max(1, gpus)]


def decode(vae, samples: torch.Tensor, gpus: int = 0, context: int = 2, overlap: int = 1, blend: str = "linear",
           band_overlap: int = 8) -> tuple:
    """Core VAE + latent -> (images like VAE.decode returns, report lines)."""
    from .usp import simulate_ranks
    devices = pick_devices(vae, gpus)
    sim = simulate_ranks()
    report = []
    if len(devices) < 2 and sim >= 2:
        devices = [devices[0]] * sim
        report.append(f"SIMULATION (C2C_DISTRIBUTED_SIMULATE={sim}): {sim} ranks share {devices[0]} and run one "
                      "after another - tests the split, never faster")
    is_video = samples.dim() == 5 and getattr(vae, "latent_dim", 2) == 3
    if len(devices) < 2:
        report.append("1 GPU: plain VAE decode (the VAE's own decode, unchanged)")
        return vae.decode(samples), report
    from .inventory import require_kernels
    require_kernels([d for d in devices if d.type == "cuda"])
    import comfy.model_management as mm
    vaes = [replica(vae, d) for d in devices]
    for v in {id(v): v for v in vaes}.values():
        mm.load_models_gpu([v.patcher], force_full_load=getattr(v, "disable_offload", False))
    fn = core_decode_fn(vaes)
    out_dev = vae.output_device
    if is_video:
        if samples.shape[2] < 2:
            report.append("one latent frame: nothing to split in time - plain VAE decode")
            return vae.decode(samples), report
        out = temporal_decode(samples, fn, frames_fn(vae), len(devices), context, overlap, blend, devices,
                              output_device=out_dev)
        n = len(plan_chunks(samples.shape[2], len(devices), context, overlap))
        report.append(f"time split: {samples.shape[2]} latent frames in {n} chunks on {', '.join(map(str, devices[:n]))}; "
                      f"context {context}, overlap {overlap} ({blend})")
    else:
        if samples.dim() == 5:
            samples = samples[:, :, 0]
        if samples.shape[0] >= 2:
            out = batch_decode(samples, fn, len(devices), devices, output_device=out_dev)
            report.append(f"batch split: {samples.shape[0]} images over {min(len(devices), samples.shape[0])} GPUs (exact)")
        else:
            out = band_decode(samples, fn, spatial_factor(vae), len(devices), band_overlap, blend, devices,
                              output_device=out_dev)
            report.append(f"band split: one image in horizontal bands over {len(devices)} GPUs, {band_overlap} latent "
                          f"rows blended ({blend})")
    out = vae.process_output(out.to(dtype=vae.vae_output_dtype()))
    return out.movedim(1, -1), report
