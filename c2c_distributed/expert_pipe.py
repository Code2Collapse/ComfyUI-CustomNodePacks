"""Wan 2.2 dual-expert pipeline over two GPUs (ledger L9.418, design docs/research/agy_neon_innovation_2026-12-03.md
s1 step 2).

Wan 2.2 A14B is two 14B experts: the HIGH-noise expert runs the first steps, the LOW-noise expert the rest. Users wire
it as two KSamplerAdvanced nodes (high: add noise, steps 0..switch, return with leftover noise; low: no noise,
steps switch..end). On one GPU every sample swaps the two 14B models. Here the high expert stays on GPU 0 and the low
expert on GPU 1; sample k+1's high-noise steps run on GPU 0 while sample k's low-noise steps run on GPU 1.

Switch point: a step index, or (as the official Wan 2.2 code) the first step whose sigma is below a boundary
(t2v 0.875, i2v 0.900).

With one GPU both stages run one after another on that GPU (the same as the two-KSamplerAdvanced wiring).
"""
from __future__ import annotations

import queue
import threading
from typing import Callable, List, Optional, Sequence

import torch

WAN22_BOUNDARY = {"t2v": 0.875, "i2v": 0.900}


def switch_step_from_sigmas(sigmas: Sequence[float], boundary: float) -> int:
    """Index of the first step whose start sigma is below `boundary` (the low expert takes over there).
    sigmas has steps + 1 entries (the last is 0)."""
    s = [float(x) for x in sigmas]
    if len(s) < 2:
        raise ValueError("the schedule has no steps")
    steps = len(s) - 1
    for i in range(steps):
        if s[i] < boundary:
            return i
    return steps


def pipeline(items: Sequence, stage_high: Callable, stage_low: Callable, pipelined: bool = True,
             timeout: float = 24 * 3600.0) -> List:
    """Run stage_low(stage_high(item)) for every item; results in item order.

    pipelined: stage_high runs in this thread, stage_low in a second one, joined by a one-slot queue - so at most one
    hand-over latent waits (memory stays bounded) and both stages work at the same time. The first failure stops
    both stages and is re-raised with the item number."""
    n = len(items)
    if not pipelined or n < 2:
        return [stage_low(stage_high(x)) for x in items]
    handoff: "queue.Queue" = queue.Queue(maxsize=1)
    results: list = [None] * n
    err: list = []
    stop = threading.Event()
    DONE = object()

    def low_worker():
        while True:
            got = handoff.get()
            if got is DONE:
                return
            k, lat = got
            if stop.is_set():
                continue
            try:
                results[k] = stage_low(lat)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
                err.append((k, "low-noise", exc))
                stop.set()

    t = threading.Thread(target=low_worker, name="c2c-expert-low", daemon=True)
    t.start()
    try:
        for k, x in enumerate(items):
            if stop.is_set():
                break
            try:
                lat = stage_high(x)
            except BaseException as exc:  # noqa: BLE001
                err.append((k, "high-noise", exc))
                stop.set()
                break
            while not stop.is_set():
                try:
                    handoff.put((k, lat), timeout=0.5)
                    break
                except queue.Full:
                    continue
    finally:
        handoff.put(DONE)
        t.join(timeout)
    if err:
        k, stage, exc = err[0]
        if isinstance(exc, (KeyboardInterrupt,)) or type(exc).__name__ == "InterruptProcessingException":
            raise exc
        raise RuntimeError(f"sample {k + 1} failed in the {stage} stage: {type(exc).__name__}: {exc}") from exc
    if t.is_alive():
        raise RuntimeError("the low-noise stage did not finish in time")
    return results


# ── ComfyUI glue ─────────────────────────────────────────────────────────────────────────────────────────────────

def place_low_expert(model_low, model_high, gpus: int = 0):
    """Clone of model_low that loads on the second GPU (weights are shared with model_low, not copied).
    Returns (model, devices, report line)."""
    import comfy.model_management as mm
    dev0 = torch.device(model_high.load_device)
    others = [torch.device(d) for d in mm.get_all_torch_devices(exclude_current=False) if torch.device(d) != dev0]
    if gpus == 1 or not others:
        return model_low, [dev0, torch.device(model_low.load_device)], \
            f"1 GPU: both experts on {dev0}, one after another (core may swap them between stages)"
    dev1 = others[0]
    from .inventory import require_kernels
    require_kernels([d for d in (dev0, dev1) if d.type == "cuda"])
    m = model_low.clone()
    m.load_device = dev1
    return m, [dev0, dev1], f"high-noise expert on {dev0}, low-noise expert on {dev1}"


def sample_two_stage(model_high, model_low, positive, negative, latent: dict, seed: int, steps: int, cfg: float,
                     sampler_name: str, scheduler: str, switch: int, cfg_low: Optional[float] = None,
                     pipelined: bool = True, add_noise: bool = True) -> dict:
    """Two KSamplerAdvanced passes per batch item; items flow through the two experts as a pipeline."""
    import comfy.sample

    samples = comfy.sample.fix_empty_latent_channels(model_high, latent["samples"],
                                                     latent.get("downscale_ratio_spacial", None),
                                                     latent.get("downscale_ratio_temporal", None))
    batch_inds = latent.get("batch_index")
    noise_all = (comfy.sample.prepare_noise(samples, seed, batch_inds) if add_noise
                 else comfy.sample.prepare_empty_noise(samples))
    mask = latent.get("noise_mask")
    B = samples.shape[0]
    cfg_lo = cfg if cfg_low is None or cfg_low < 0 else cfg_low

    def item_mask(k):
        if mask is None:
            return None
        return mask if mask.shape[0] != B else mask[k:k + 1]

    def high(k):
        x = samples[k:k + 1]
        if switch <= 0:
            return k, x
        out = comfy.sample.sample(model_high, noise_all[k:k + 1], steps, cfg, sampler_name, scheduler, positive,
                                  negative, x, denoise=1.0, disable_noise=not add_noise, start_step=0,
                                  last_step=switch, force_full_denoise=False, noise_mask=item_mask(k), seed=seed)
        return k, out

    def low(kx):
        k, x = kx
        if switch >= steps:
            return x
        zeros = comfy.sample.prepare_empty_noise(x)
        return comfy.sample.sample(model_low, zeros, steps, cfg_lo, sampler_name, scheduler, positive, negative, x,
                                   denoise=1.0, disable_noise=True, start_step=switch, last_step=steps,
                                   force_full_denoise=True, noise_mask=item_mask(k), seed=seed)

    outs = pipeline(list(range(B)), high, low, pipelined=pipelined and B > 1)
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = torch.cat([o.to(samples.device) for o in outs], 0)
    return out
