"""Sequence parallelism inside one ComfyUI process (Ulysses / Ring / USP), any OS.

How a model call runs (docs/c2c-distributed.md):

1. ComfyUI core's MultiGPU clones give one copy of the model per GPU (`comfy.multigpu.create_multigpu_deepclones`,
   reloaded from the loader, LoRA and patches re-applied by core every run).
2. A CALC_COND_BATCH wrapper takes the clones away from core's own cond splitter for this model (the two would fight
   over the GPUs) and hands them to:
3. a DIFFUSION_MODEL wrapper. The call's batch items (cond / uncond, images) go to GPU groups first - that needs no
   exchange at all. Inside a group the SAME call runs on every GPU at once: rank 0 in the sampler's thread, the
   others on core's per-device worker threads, each with the inputs moved to its GPU.
4. Inside the model, a block-replace patch on every transformer block cuts the token sequence into one shard per GPU
   at the first block and gathers it back after the last one, so everything outside the blocks (patch embedding,
   head, unpatchify) is untouched. RoPE tables / per-token modulation are cut the same way.
5. Self-attention inside the blocks goes through the attention override: Ulysses all-to-all and / or Ring passes
   (attention.py), exact. Cross-attention to the (replicated) text needs no exchange and runs locally.

No model code is copied (ComfyUI is GPL-3.0; this pack is Apache-2.0): only core's documented extension points -
wrappers, `patches_replace["dit"]`, `optimized_attention_override` - are used.

Supported model classes are listed in ADAPTERS; anything else is refused with the reason, never run wrong.
"""
from __future__ import annotations

import dataclasses
import sys
import logging
import threading
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch

from . import attention as A
from .comm import Comm, run_ranks
from .planner import Plan, plan_sequence_parallel, worth_splitting

log = logging.getLogger("c2c.distributed")

STATE_KEY = "c2c_usp"                 # transformer_options: UspState of the node that set this model up
RANKS_KEY = "c2c_usp_ranks"           # transformer_options: [(device, ModelPatcher)] for this sampling run
POOL_KEY = "c2c_usp_pool"             # transformer_options: core's MultiGPUThreadPool, when it made one
WRAPPER_KEY = "c2c_usp"
SIM_KEY = "c2c_usp_sim"               # additional models: extra copies on ONE device (C2C_DISTRIBUTED_SIMULATE)


def simulate_ranks() -> int:
    """C2C_DISTRIBUTED_SIMULATE=N: run N ranks on the one device there is - a test of the whole path (exchanges,
    clones, sampler) on a single-GPU or CPU box. Slower than no split and N x the model memory; never for speed."""
    import os
    try:
        return max(0, int(os.environ.get("C2C_DISTRIBUTED_SIMULATE", "0") or 0))
    except ValueError:
        return 0

_tls = threading.local()


# ── model adapters ──────────────────────────────────────────────────────────────────────────────────────────

class Adapter:
    """How one model family lays out tokens inside its blocks."""

    name = "?"
    classes: Tuple[str, ...] = ()
    img_dim = 1                         # token dim of the block stream ("img")
    self_attention_first_only = True    # True: only the first attention call per block is self-attention
    self_attention_marked = False       # True: self-attention is the call made while ctx.in_self is set
    batch_split = False                 # True: a call's batch items (cond / uncond, images) may go to different GPUs
    sequence = True                     # False: never split tokens (batch split only)

    def heads(self, dm) -> Optional[int]:
        return None

    def tokens_estimate(self, dm, args, kwargs) -> Optional[int]:
        return None

    def shard_args(self, args: dict, sl: slice, total: int) -> dict:
        raise NotImplementedError

    def prepare(self, dm) -> None:
        """Hook run on each rank's model copy before a split call (idempotent). Default: nothing."""
        return None

    custom_block = None                 # callable(ctx, args, original) -> out: the family's own shard / gather

    def n_blocks(self, dm) -> int:
        return len(dm.blocks)

    def patch_keys(self, dm) -> List[Tuple[str, int]]:
        """The `patches_replace["dit"]` keys of every transformer block."""
        return [("double_block", i) for i in range(self.n_blocks(dm))]

    def refuse(self, dm, args, kwargs) -> Optional[str]:
        """Why this call cannot be token-split (it then runs on one GPU, with a warning); None = it can."""
        return None

    control_split = False               # True: ControlNet residuals are cut per rank (take_control + the block)
    cfg_groups = False                  # True: cond / uncond run as separate model calls (the model takes batch 1
                                        # only), so they go to separate GPU groups at the calc_cond_batch level

    def control(self, args, kwargs):
        """The call's ControlNet residual dict (core model_base passes `control=` as a keyword), or None."""
        return kwargs.get("control")

    def take_control(self, a: list, kw: dict, ctx: "RankCtx") -> None:
        """Per rank, before a token-split call: move the residuals into ctx so the family's block adds them to
        the shard. Only for adapters with control_split."""
        return None


def _cut(t, dim: int, sl: slice, total: int):
    """Slice `t` along `dim` when that dim is the token axis (length == total); otherwise leave it."""
    if isinstance(t, torch.Tensor) and t.dim() > dim and t.shape[dim] == total:
        idx = [slice(None)] * t.dim()
        idx[dim] = sl
        return t[tuple(idx)]
    return t


class WanAdapter(Adapter):
    name = "Wan 2.1 / 2.2"
    classes = ("WanModel",)
    img_dim = 1
    batch_split = True

    def batch(self, args, kwargs):
        x = args[0] if args else kwargs.get("x")
        return int(x.shape[0]) if isinstance(x, torch.Tensor) else 1

    def heads(self, dm):
        return int(getattr(dm, "num_heads", 0)) or None

    def tokens_estimate(self, dm, args, kwargs):
        x = args[0] if args else kwargs.get("x")
        ps = getattr(dm, "patch_size", None)
        if not isinstance(x, torch.Tensor) or x.dim() != 5 or not ps:
            return None
        t, h, w = x.shape[2:]
        return -(-t // ps[0]) * -(-h // ps[1]) * -(-w // ps[2])

    def shard_args(self, args, sl, total):
        out = dict(args)
        out["img"] = _cut(args["img"], 1, sl, total)
        out["pe"] = _cut(args.get("pe"), 1, sl, total)
        out["vec"] = _cut(args.get("vec"), 1, sl, total)        # Wan 2.2 TI2V: per-token timestep modulation
        return out


def _vace_block_forward(self, c, x, **kw):
    """L9.43: VaceWanAttentionBlock.forward under the token split. VaceWanModel runs its VACE blocks OUTSIDE the
    block-replace patch, on the full-length `x_orig` / `freqs` and the full VACE context stream `c`, and adds the
    block's skip output to the (sharded) main stream. Here those are cut to this rank's token slice - so the skip
    matches the shard and the VACE block's self-attention goes through the exact USP exchange - and gathered back
    if a VACE block ever runs after the stream was gathered (VACE layer on the last block). No split: unchanged."""
    fwd = type(self).forward
    ctx = _ctx()
    if ctx is None:
        return fwd(self, c, x, **kw)
    if not ctx.sharded:
        if isinstance(c, torch.Tensor) and isinstance(x, torch.Tensor) and c.shape[1] != x.shape[1]:
            c = A.unshard(ctx.comm, c, dim=1)
        return fwd(self, c, x, **kw)
    sl, total = ctx.sl, ctx.total
    c = _cut(c, 1, sl, total)
    x = _cut(x, 1, sl, total)
    if "freqs" in kw:
        kw["freqs"] = _cut(kw["freqs"], 1, sl, total)
    e = kw.get("e")
    if isinstance(e, torch.Tensor) and e.dim() == 4:          # Wan 2.2 per-token modulation [B, L, 6, C]
        kw["e"] = _cut(e, 1, sl, total)
    ctx.attn_calls = 0
    return fwd(self, c, x, **kw)


class VaceWanAdapter(WanAdapter):
    name = "Wan VACE"
    classes = ("VaceWanModel",)

    def prepare(self, dm):
        import types
        for b in getattr(dm, "vace_blocks", None) or []:
            if not getattr(b, "_c2c_vace_split", False):
                b.forward = types.MethodType(_vace_block_forward, b)   # deepcopy re-binds to the copy
                b._c2c_vace_split = True


def _face_fuser_forward(self, x, motion_vec, motion_mask=None, **kw):
    """L9.43: Wan Animate FaceBlock.forward under the token split. AnimateWanModel runs a face-adapter block after
    every 5th DiT block, OUTSIDE the block-replace patch, on the (sharded) main stream: each latent frame's tokens
    cross-attend to that frame's motion tokens only (`B (L S)` with L = latent frames). A shard does not start on a
    frame boundary, so it is cut into per-frame runs and each run attends to its own frame's motion tokens - exact,
    since every query row's softmax is over its own frame's keys alone. No exchange is needed. No split or after
    the gather: unchanged."""
    fwd = type(self).forward
    ctx = _ctx()
    if (ctx is None or not ctx.sharded or motion_mask is not None or kw
            or not isinstance(x, torch.Tensor) or x.shape[1] == ctx.total):
        return fwd(self, x, motion_vec, motion_mask, **kw)
    frames = int(motion_vec.shape[1])
    if frames <= 0 or ctx.total % frames:
        raise RuntimeError("C2C Multi-GPU Split: Wan Animate face adapter token count is not a whole number of "
                           "frames - remove the node for this model.")
    per = ctx.total // frames
    outs = []
    pos = ctx.sl.start
    while pos < ctx.sl.stop:
        f = pos // per
        end = min(ctx.sl.stop, (f + 1) * per)
        a, b = pos - ctx.sl.start, end - ctx.sl.start
        outs.append(fwd(self, x[:, a:b], motion_vec[:, f:f + 1]))
        pos = end
    return torch.cat(outs, dim=1) if outs else x[:, :0]


class AnimateWanAdapter(WanAdapter):
    name = "Wan Animate"
    classes = ("AnimateWanModel",)

    def prepare(self, dm):
        import types
        fa = getattr(dm, "face_adapter", None)
        for b in getattr(fa, "fuser_blocks", None) or []:
            if not getattr(b, "_c2c_face_split", False):
                b.forward = types.MethodType(_face_fuser_forward, b)   # deepcopy re-binds to the copy
                b._c2c_face_split = True


def _expand_e_slice(e, sl: slice, total: int):
    """Per-token rows of a frame-level modulation tensor `e` [B, F, ...] for the token slice `sl` of a `total`-token
    stream - exactly what core wan `repeat_e(e, x_full)` would give for those rows (token j -> row j // r, with
    r = total // F, or r + 1 when F does not divide total). Per-token `e` (F == total) is cut; F == 1 broadcasts."""
    if not isinstance(e, torch.Tensor) or e.dim() < 3:
        return e
    f = int(e.shape[1])
    if f == total:
        return _cut(e, 1, sl, total)
    if f <= 1:
        return e
    r = total // f
    if r <= 1:
        raise RuntimeError("C2C Multi-GPU Split: Wan S2V modulation is longer than the token stream - remove the "
                           "node for this model.")
    if r * f != total:
        r += 1
    idx = torch.arange(sl.start, sl.stop, device=e.device) // r
    return e.index_select(1, idx)


def _audio_injector_forward(self, x, block_id, audio_emb, audio_emb_global, seq_len, scale=1.0):
    """L9.43: Wan S2V AudioInjector_WAN.forward under the token split. WanModel_S2V runs the audio injector after
    the injected blocks, OUTSIDE the block-replace patch, on the (sharded) main stream: the first `seq_len` (video)
    tokens are viewed per latent frame (`b (t n) c`) and each frame cross-attends to its own audio tokens. A shard
    is cut into per-frame runs over the video tokens it holds, each injected with its own frame's audio (and AdaIN
    global) row - exact, every row's softmax is over its own frame's keys alone; reference / motion tokens past
    seq_len are untouched as in core. No split or after the gather: unchanged."""
    fwd = type(self).forward
    ctx = _ctx()
    if (ctx is None or not ctx.sharded or not isinstance(x, torch.Tensor) or x.shape[1] == ctx.total
            or self.injected_block_id.get(block_id, None) is None):
        return fwd(self, x, block_id, audio_emb, audio_emb_global, seq_len, scale)
    frames = int(audio_emb.shape[1])
    if frames <= 0 or seq_len % frames:
        raise RuntimeError("C2C Multi-GPU Split: Wan S2V audio token count is not a whole number of frames - "
                           "remove the node for this model.")
    per = seq_len // frames
    pos, stop = ctx.sl.start, min(ctx.sl.stop, int(seq_len))
    while pos < stop:
        f = pos // per
        end = min(stop, (f + 1) * per)
        a, b = pos - ctx.sl.start, end - ctx.sl.start
        g = audio_emb_global[:, f:f + 1] if isinstance(audio_emb_global, torch.Tensor) else audio_emb_global
        x[:, a:b] = fwd(self, x[:, a:b].clone(), block_id, audio_emb[:, f:f + 1], g, b - a, scale)
        pos = end
    return x


class S2VWanAdapter(WanAdapter):
    """Wan 2.2 S2V: token stream = video + reference + FramePack motion tokens, frame-level modulation `e0`
    expanded per token before the cut, audio injector run per frame on the shard."""

    name = "Wan S2V"
    classes = ("WanModel_S2V",)

    def shard_args(self, args, sl, total):
        out = dict(args)
        out["img"] = _cut(args["img"], 1, sl, total)
        out["pe"] = _cut(args.get("pe"), 1, sl, total)
        out["vec"] = _expand_e_slice(args.get("vec"), sl, total)
        return out

    def prepare(self, dm):
        import types
        inj = getattr(dm, "audio_injector", None)
        if inj is not None and not getattr(inj, "_c2c_audio_split", False):
            inj.forward = types.MethodType(_audio_injector_forward, inj)   # deepcopy re-binds to the copy
            inj._c2c_audio_split = True


class MiniMaxH3Adapter(Adapter):
    name = "MiniMax H3"
    # L9.481: core 0.46.3 MiniMaxH3ImageModel subclasses MiniMaxH3Model and reuses its _run_blocks / DiTBlock
    # unchanged (one latent frame, no audio stream, batch 1); older cores never build it, so the name is inert there
    classes = ("MiniMaxH3Model", "MiniMaxH3ImageModel")
    img_dim = 0                         # packed stream [N, C], batch 1
    cfg_groups = True                   # core runs batch 1 only (both H3 _forward methods raise otherwise), so cond and
                                        # uncond are two calls: each goes to its own GPU group, which token-splits it
    self_attention_first_only = False   # the block's only attention is self-attention

    def heads(self, dm):
        try:
            return int(dm.blocks[0].attn.heads)
        except Exception:  # noqa: BLE001
            return None

    def shard_args(self, args, sl, total):
        out = dict(args)
        out["img"] = _cut(args["img"], 0, sl, total)
        out["rope_freqs"] = _cut(args.get("rope_freqs"), 1, sl, total)
        segs = []
        for a, b, row in args.get("mod_segments") or []:   # (start, stop, row) over the packed tokens
            lo, hi = max(a, sl.start), min(b, sl.stop)
            if lo >= hi:
                continue
            if isinstance(row, torch.Tensor) and row.dim() > 0:
                row = row[lo - a:hi - a]
            segs.append((lo - sl.start, hi - sl.start, row))
        out["mod_segments"] = segs
        return out


def _flux_block(ctx: "RankCtx", args: dict, original):
    """L9.43: one Flux block under the token split (core flux/model.py forward_orig: double blocks run joint
    attention over cat(txt, img), single blocks over the joint stream cat(txt, img); `pe` always covers txt + img).

    Double blocks: the image stream is cut at the first double block and gathered after the last one; the text
    stream stays whole on every rank, its rows enter the attention exchange once (ctx.prefix, see
    attention_override). Single blocks: the joint stream is cut at the first single block and gathered after the
    last one. `pe` is cut to the same rows. Modulation `vec` is per sample, never per token."""
    to = args["transformer_options"]
    kind = to.get("block_type")
    i = int(to.get("block_index", 0))
    n = int(to.get("total_blocks", 0))
    img, pe = args["img"], args.get("pe")
    if kind not in ("double", "single"):
        raise RuntimeError(f"C2C Multi-GPU Split: unknown Flux block type {kind!r} - remove the node for this model.")
    if not ctx.sharded:
        ctx.total = int(img.shape[1])
        sizes = A.shard_sizes(ctx.total, ctx.comm.world)
        start = sum(sizes[:ctx.comm.rank])
        ctx.sl = slice(start, start + sizes[ctx.comm.rank])
        ctx.sharded = True
        img = img[:, ctx.sl]
    sl, total = ctx.sl, ctx.total
    lt = int(args["txt"].shape[1]) if kind == "double" else 0
    if isinstance(pe, torch.Tensor):
        if pe.dim() < 3 or pe.shape[2] != lt + total:
            raise RuntimeError("C2C Multi-GPU Split: Flux position table does not match the token stream - remove "
                               "the node for this model.")
        pe = torch.cat((pe[:, :, :lt], pe[:, :, lt + sl.start:lt + sl.stop]), dim=2) if lt else pe[:, :, sl]
    ctx.prefix = lt
    ctx.attn_calls = 0
    try:
        out = original({**args, "img": img, "pe": pe})
    finally:
        ctx.prefix = 0
    last = i >= n - 1
    if last:
        out = dict(out)
        out["img"] = A.unshard(ctx.comm, out["img"], dim=1)
        ctx.sharded = False
    if ctx.control is not None:
        _flux_add_control(ctx, out["img"], kind, i, sl, 0 if kind == "double" else int(to["img_slice"][0]), last)
    return out


def _flux_control_rows(sl: slice, start: int, n_res: int) -> Optional[Tuple[slice, slice]]:
    """(shard rows, residual rows) where a residual covering global rows [start, start + n_res) meets the shard
    holding global rows `sl` - None when they do not meet."""
    lo, hi = max(sl.start, start), min(sl.stop, start + n_res)
    if lo >= hi:
        return None
    return slice(lo - sl.start, hi - sl.start), slice(lo - start, hi - start)


def _flux_add_control(ctx: "RankCtx", img, kind: str, i: int, sl: slice, start: int, whole: bool):
    """L9.43: core Flux forward_orig adds ControlNet residuals right after each block, per token: double block i
    `img[:, :R] += input[i]` (image rows), single block i `img[:, txt : txt + R] += output[i]` (joint rows). Under
    the token split the stream is a shard, so this rank adds the residual rows of its own shard (uneven shards,
    residual shorter than the stream, e.g. reference tokens after it) - the same elementwise in-place add, so the
    values equal core's. After the last block the stream is whole again and the whole residual is added, as in core.
    take_control blanked these entries in the copy core sees, so nothing is added twice."""
    res = ctx.control.get("input" if kind == "double" else "output")
    if not res or i >= len(res) or res[i] is None:
        return
    add = res[i]
    if whole:
        img[:, start:start + add.shape[1]] += add
        return
    rows = _flux_control_rows(sl, start, int(add.shape[1]))
    if rows is not None:
        img[:, rows[0]] += add[:, rows[1]]


class FluxAdapter(Adapter):
    """Flux (core comfy/ldm/flux/model.py `Flux`: Flux.1, Kontext, Flux.2): double + single stream blocks."""

    name = "Flux"
    classes = ("Flux",)
    img_dim = 1
    self_attention_first_only = False   # every attention call in a Flux block is the joint self-attention
    batch_split = True
    custom_block = staticmethod(_flux_block)

    def batch(self, args, kwargs):
        if kwargs.get("view_grid") is not None:     # UltraTex views of one sample attend jointly: keep together
            return 1
        x = self._arg(args, kwargs, "x")
        return int(x.shape[0]) if isinstance(x, torch.Tensor) and x.dim() > 0 else 1

    def heads(self, dm):
        return int(getattr(dm, "num_heads", 0)) or None

    def n_blocks(self, dm):
        return len(dm.double_blocks) + len(dm.single_blocks)

    def patch_keys(self, dm):
        return ([("double_block", i) for i in range(len(dm.double_blocks))]
                + [("single_block", i) for i in range(len(dm.single_blocks))])

    # core Flux.forward hands _forward (x, timestep, context, y, guidance, ref_latents, control, transformer_options)
    # POSITIONALLY to the diffusion-model wrappers; direct callers may use keywords
    _POS = {"x": 0, "ref_latents": 5, "control": 6}

    def _arg(self, args, kwargs, name):
        i = self._POS[name]
        return args[i] if len(args) > i else kwargs.get(name)

    def tokens_estimate(self, dm, args, kwargs):
        x = self._arg(args, kwargs, "x")
        ps = int(getattr(dm, "patch_size", 0) or 0)
        if not isinstance(x, torch.Tensor) or x.dim() != 4 or ps <= 0:
            return None
        tok = lambda t: ((t.shape[-2] + ps // 2) // ps) * ((t.shape[-1] + ps // 2) // ps)
        refs = self._arg(args, kwargs, "ref_latents") or []
        return tok(x) + sum(tok(r) for r in refs if isinstance(r, torch.Tensor))

    control_split = True

    def control(self, args, kwargs):
        return self._arg(args, kwargs, "control")

    def take_control(self, a, kw, ctx):
        c = self._arg(a, kw, "control")
        if not isinstance(c, dict):
            return
        ctx.control = c
        blank = {k: ([None] * len(v) if k in ("input", "output") and isinstance(v, (list, tuple)) else v)
                 for k, v in c.items()}
        if len(a) > self._POS["control"]:
            a[self._POS["control"]] = blank
        else:
            kw["control"] = blank

    def refuse(self, dm, args, kwargs):
        method = kwargs.get("ref_latents_method", getattr(getattr(dm, "params", None), "default_ref_method", None))
        if self._arg(args, kwargs, "ref_latents") and method == "index_timestep_zero":
            return "Flux reference latents with 'index_timestep_zero' modulate token ranges"
        return None


def _ltx_cut_pe(pe, sl: slice, total: int):
    """LTX RoPE: (rotation matrix [B, T, H, D/2, 2, 2], split_mode) - cut the token rows. None if it does not fit."""
    if pe is None:
        return None
    if (not isinstance(pe, tuple) or len(pe) != 2 or not isinstance(pe[0], torch.Tensor) or pe[0].dim() < 2
            or pe[0].shape[1] != total):
        raise ValueError("position table does not match the video tokens")
    return (pe[0][:, sl], pe[1])


def _ltx_cut_timestep(t, sl: slice, total: int):
    """LTX per-token modulation for the token slice: a tensor [B, 1 | T, C] (cut when per token) or core's
    av_model.CompressedTimestep (one row per latent frame, `patches_per_frame` tokens each) -> the same per-token
    rows as a plain tensor [B, n, C]. Core's get_ada_values computes `table + row` either way, elementwise, so the
    values are identical to what the unsplit block uses for those tokens."""
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        if t.dim() < 2 or t.shape[1] == 1:
            return t
        if t.shape[1] != total:
            raise ValueError("modulation rows do not match the video tokens")
        return t[:, sl]
    data, ppf = getattr(t, "data", None), getattr(t, "patches_per_frame", None)
    if not isinstance(data, torch.Tensor) or data.dim() != 3 or not isinstance(ppf, int) or ppf < 1:
        raise ValueError(f"unknown modulation type {type(t).__name__}")
    n = int(data.shape[1])
    if ppf == 1:
        if n == 1:
            return data
        if n != total:
            raise ValueError("modulation rows do not match the video tokens")
        return data[:, sl]
    if n * ppf != total:
        raise ValueError("compressed modulation frames do not match the video tokens")
    idx = torch.arange(sl.start, sl.stop, device=data.device) // ppf
    return data.index_select(1, idx)


def _ltx_attn1_forward(self, *a, **kw):
    """L9.43: marks the LTX video self-attention (block.attn1) so the attention override exchanges exactly this
    call - text cross-attention, audio self-attention and the audio <-> video cross-attentions stay local."""
    fwd = type(self).forward
    ctx = _ctx()
    if ctx is None:
        return fwd(self, *a, **kw)
    prev, ctx.in_self = ctx.in_self, True
    try:
        return fwd(self, *a, **kw)
    finally:
        ctx.in_self = prev


def _ltx_v2a_forward(self, x, context=None, mask=None, pe=None, k_pe=None, transformer_options={}):
    """L9.43: LTX-2 AV video_to_audio_attn under the token split. The (replicated) audio queries attend to ALL
    video tokens: the video keys / values are gathered from every rank (and their cross RoPE is the full table kept
    at the first block), so every rank computes the same, whole audio update - exact."""
    fwd = type(self).forward
    ctx = _ctx()
    if (ctx is not None and ctx.sharded and not ctx.passthrough and isinstance(context, torch.Tensor)
            and context.shape[1] != ctx.total):
        context = A.unshard(ctx.comm, context, dim=1)
        if k_pe is not None:
            k_pe = ctx.extra.get("v_cross_pe_full", k_pe)
    return fwd(self, x, context=context, mask=mask, pe=pe, k_pe=k_pe, transformer_options=transformer_options)


def _ltx_block(ctx: "RankCtx", args: dict, original):
    """L9.43: one LTX block under the token split (core lightricks/model.py LTXVModel and av_model.py LTXAVModel
    `_process_transformer_blocks`, block replace key ("double_block", i)).

    LTXV: the video stream (incl. appended keyframe / guide tokens) is cut at the first block and gathered after
    the last; RoPE `pe` and the per-token timestep modulation `vec` (keyframe-conditioned latents carry per-token
    timesteps) are cut with it; text context / mask / prompt timestep stay whole. LTX-2 AV (`img` = (video, audio)):
    only the video stream is cut; the audio stream stays whole on every rank (replicated compute); the audio ->
    video cross-attention is local (video queries, whole audio keys), video -> audio gathers the video keys.
    Anything not exactly splittable (guide attention mask, unexpected shapes) runs every block whole on every rank
    (same result, no speed-up) with a warning."""
    to = args["transformer_options"]
    i = int(ctx.extra.get("next_block", 0))           # core LTX does not set block_index: count the calls
    ctx.extra["next_block"] = i + 1
    last = i >= ctx.n_blocks - 1
    av = isinstance(args["img"], (tuple, list))
    if not ctx.sharded and not ctx.passthrough:
        vx = args["img"][0] if av else args["img"]
        total = int(vx.shape[1])
        sizes = A.shard_sizes(total, ctx.comm.world)
        start = sum(sizes[:ctx.comm.rank])
        sl = slice(start, start + sizes[ctx.comm.rank])
        why = None
        if args.get("self_attention_mask") is not None:
            why = "LTX guide attention strength / mask (per-guide self-attention bias)"
        elif min(sizes) < 1:
            why = f"{total} video tokens over {ctx.comm.world} GPUs"
        else:
            try:
                if av:
                    _ltx_cut_pe(args.get("v_pe"), sl, total)
                    _ltx_cut_pe(args.get("v_cross_pe"), sl, total)
                    for k in ("v_timestep", "v_cross_scale_shift_timestep", "v_cross_gate_timestep"):
                        _ltx_cut_timestep(args.get(k), sl, total)
                else:
                    _ltx_cut_pe(args.get("pe"), sl, total)
                    _ltx_cut_timestep(args.get("vec"), sl, total)
            except ValueError as e:
                why = f"LTX {e}"
        if why:
            ctx.passthrough = True
            st = to.get(STATE_KEY)
            if ctx.comm.rank == 0 and st is not None:
                st.note(f"{why}: every GPU ran the whole call (no split, same result)", warn=True)
        else:
            ctx.total, ctx.sl, ctx.sharded = total, sl, True
    if ctx.passthrough:
        out = original(args)
        if last:
            ctx.passthrough = False
            ctx.extra.clear()
        return out
    sl, total = ctx.sl, ctx.total
    local = dict(args)
    if av:
        vx, ax = args["img"]
        if vx.shape[1] == total:
            vx = vx[:, sl]
        local["img"] = (vx, ax)
        if args.get("v_cross_pe") is not None and args["v_cross_pe"][0].shape[1] == total:
            ctx.extra["v_cross_pe_full"] = args["v_cross_pe"]
        local["v_pe"] = _ltx_cut_pe(args.get("v_pe"), sl, total)
        local["v_cross_pe"] = _ltx_cut_pe(args.get("v_cross_pe"), sl, total)
        for k in ("v_timestep", "v_cross_scale_shift_timestep", "v_cross_gate_timestep"):
            local[k] = _ltx_cut_timestep(args.get(k), sl, total)
    else:
        img = args["img"]
        local["img"] = img[:, sl] if img.shape[1] == total else img
        local["pe"] = _ltx_cut_pe(args.get("pe"), sl, total)
        local["vec"] = _ltx_cut_timestep(args.get("vec"), sl, total)
    ctx.attn_calls = 0
    out = original(local)
    if last:
        out = dict(out)
        if av:
            vx, ax = out["img"]
            out["img"] = (A.unshard(ctx.comm, vx, dim=1), ax)
        else:
            out["img"] = A.unshard(ctx.comm, out["img"], dim=1)
        ctx.sharded = False
        ctx.extra.clear()
    return out


class LTXAdapter(Adapter):
    """LTX-Video / LTX-2 (core comfy/ldm/lightricks/model.py `LTXVModel`) and LTX-2 audio-video
    (av_model.py `LTXAVModel`): one transformer block list, video tokens split, audio replicated."""

    name = "LTX-Video / LTX-2 (+ audio-video)"
    classes = ("LTXVModel", "LTXAVModel")
    img_dim = 1
    self_attention_marked = True        # only block.attn1 (video self-attention) is exchanged, see _ltx_attn1_forward
    batch_split = True
    custom_block = staticmethod(_ltx_block)

    # core LTXBaseModel.forward hands _forward (x, timestep, context, attention_mask, frame_rate,
    # transformer_options, keyframe_idxs) POSITIONALLY to the diffusion-model wrappers, denoise_mask as a keyword
    _POS = {"x": 0, "keyframe_idxs": 6}

    def _arg(self, args, kwargs, name):
        i = self._POS[name]
        return args[i] if len(args) > i else kwargs.get(name)

    def _video(self, args, kwargs):
        x = self._arg(args, kwargs, "x")
        if isinstance(x, (list, tuple)):
            x = x[0] if x else None
        return x if isinstance(x, torch.Tensor) else None

    def batch(self, args, kwargs):
        kf = self._arg(args, kwargs, "keyframe_idxs")
        if isinstance(kf, torch.Tensor) and kf.dim() > 2 and kf.shape[2] > 0:
            return 1                    # keyframe / guide tokens: keep the call whole (its grid mask is per call)
        x = self._video(args, kwargs)
        return int(x.shape[0]) if x is not None and x.dim() > 0 else 1

    def heads(self, dm):
        return int(getattr(dm, "num_attention_heads", 0)) or None

    def n_blocks(self, dm):
        return len(dm.transformer_blocks)

    def tokens_estimate(self, dm, args, kwargs):
        x = self._video(args, kwargs)
        if x is None or x.dim() != 5:
            return None
        ps = getattr(getattr(dm, "patchifier", None), "patch_size", (1, 1, 1)) or (1, 1, 1)
        return (x.shape[2] // ps[0]) * (x.shape[3] // ps[1]) * (x.shape[4] // ps[2])

    def prepare(self, dm):
        import types
        for b in getattr(dm, "transformer_blocks", None) or []:
            a1 = getattr(b, "attn1", None)
            if a1 is not None and not getattr(a1, "_c2c_ltx_self", False):
                a1.forward = types.MethodType(_ltx_attn1_forward, a1)      # deepcopy re-binds to the copy
                a1._c2c_ltx_self = True
            v2a = getattr(b, "video_to_audio_attn", None)
            if v2a is not None and not getattr(v2a, "_c2c_ltx_v2a", False):
                v2a.forward = types.MethodType(_ltx_v2a_forward, v2a)
                v2a._c2c_ltx_v2a = True


class BatchOnlyAdapter(Adapter):
    """Any other model: no token split (that needs a per-family adapter), but the call's batch items - cond /
    uncond, image batches, Tile Split's tiles - still go to different GPUs, which needs no model knowledge."""

    name = "batch split only"
    classes = ()
    batch_split = True
    sequence = False

    def batch(self, args, kwargs):
        x = args[0] if args else kwargs.get("x")
        return int(x.shape[0]) if isinstance(x, torch.Tensor) and x.dim() > 0 else 1


ADAPTERS: Tuple[Adapter, ...] = (WanAdapter(), VaceWanAdapter(), AnimateWanAdapter(), S2VWanAdapter(),
                               MiniMaxH3Adapter(), FluxAdapter(), LTXAdapter())
BATCH_ONLY = BatchOnlyAdapter()


def adapter_for(dm) -> Optional[Adapter]:
    name = type(dm).__name__
    for a in ADAPTERS:
        if name in a.classes:
            return a
    return None


def supported_models() -> List[str]:
    return [f"{a.name} ({', '.join(a.classes)})" for a in ADAPTERS]


# ── per-rank state (thread-local) ───────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class RankCtx:
    comm: Comm
    mesh: A.Mesh
    adapter: Adapter
    n_blocks: int
    prev_override: Optional[Callable] = None
    total: int = 0                      # full token count of the block stream
    sl: slice = slice(0, 0)
    sharded: bool = False
    attn_calls: int = 0
    prefix: int = 0                     # replicated leading tokens in self-attention (Flux double-block text)
    in_self: bool = False               # inside the marked self-attention module (LTX attn1)
    passthrough: bool = False           # this call runs whole on every rank (not exactly splittable)
    control: Optional[dict] = None      # this rank's ControlNet residuals (adapters with control_split)
    extra: dict = dataclasses.field(default_factory=dict)


def _ctx() -> Optional[RankCtx]:
    return getattr(_tls, "ctx", None)


# ── block patch: shard at the first block, gather after the last ─────────────────────────────────────────────

def block_patch(args: dict, extra: dict) -> dict:
    ctx = _ctx()
    original = extra["original_block"]
    if ctx is None:
        return original(args)
    i = int(args["transformer_options"].get("block_index", 0))
    ad = ctx.adapter
    if ad.custom_block is not None:
        return ad.custom_block(ctx, args, original)
    img = args["img"]
    if not ctx.sharded:
        ctx.total = int(img.shape[ad.img_dim])
        sizes = A.shard_sizes(ctx.total, ctx.comm.world)
        start = sum(sizes[:ctx.comm.rank])
        ctx.sl = slice(start, start + sizes[ctx.comm.rank])
        ctx.sharded = True
        local = ad.shard_args(args, ctx.sl, ctx.total)
    else:
        local = ad.shard_args({**args, "img": None}, ctx.sl, ctx.total)
        local["img"] = img                                  # already this rank's shard
    ctx.attn_calls = 0
    out = original(local)
    if i >= ctx.n_blocks - 1:
        out = dict(out)
        out["img"] = A.unshard(ctx.comm, out["img"], dim=ad.img_dim)
        ctx.sharded = False
    return out


# ── attention override ──────────────────────────────────────────────────────────────────────────────────────

def _local(func, prev, q, k, v, heads, **kw):
    if prev is not None:
        return prev(func, q, k, v, heads, **kw)
    return func(q, k, v, heads, **kw)


def attention_override(func, q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **kw):
    ctx = _ctx()
    if ctx is not None:
        prev = ctx.prev_override
    else:                                                   # not inside a parallel call: keep the user's override
        prev = getattr((kw.get("transformer_options") or {}).get(STATE_KEY), "prev_override", None)
    if ctx is None or not ctx.sharded:
        return _local(func, prev, q, k, v, heads, mask=mask, skip_reshape=skip_reshape,
                      skip_output_reshape=skip_output_reshape, **kw)
    ctx.attn_calls += 1
    tok_dim = 2 if skip_reshape else 1
    pre = ctx.prefix
    local_len = ctx.sl.stop - ctx.sl.start + pre
    if ctx.adapter.self_attention_marked:
        is_self = ctx.in_self and q.shape[tok_dim] == k.shape[tok_dim] == local_len
    else:
        is_self = (q.shape[tok_dim] == k.shape[tok_dim] == local_len
                   and (not ctx.adapter.self_attention_first_only or ctx.attn_calls == 1))
    if not is_self:                                         # cross-attention to replicated context: no exchange
        return _local(func, prev, q, k, v, heads, mask=mask, skip_reshape=skip_reshape,
                      skip_output_reshape=skip_output_reshape, **kw)
    if mask is not None:
        raise RuntimeError("C2C Multi-GPU Split: this model passed an attention mask to self-attention, which the "
                           "sequence-parallel path does not support yet - remove the node for this model.")
    qb, kb, vb = (A.to_bhld(t, heads, skip_reshape) for t in (q, k, v))

    def local_fn(qq, kk, vv):
        out = _local(func, prev, qq, kk, vv, qq.shape[1], mask=None, skip_reshape=True,
                     skip_output_reshape=True, **kw)
        if out.dim() == 3:                                  # a kernel that ignores skip_output_reshape
            b, n, hd = out.shape
            out = out.view(b, n, qq.shape[1], hd // qq.shape[1]).transpose(1, 2)
        return out

    if not pre:
        out = A.usp_attention(ctx.mesh, qb, kb, vb, local_fn=local_fn)
        return A.from_bhld(out, skip_output_reshape)
    # joint attention over [replicated text, sharded image] (Flux double blocks): the text rows enter the exchange
    # once, on the group's first rank, and their output is broadcast back - so every rank keeps the same text stream
    lead = ctx.comm.rank == 0
    if not lead:
        qb, kb, vb = (t[:, :, pre:] for t in (qb, kb, vb))
    out = A.usp_attention(ctx.mesh, qb, kb, vb, local_fn=local_fn)
    head = out[:, :, :pre].contiguous() if lead else out.new_empty(out.shape[0], out.shape[1], pre, out.shape[3])
    head = ctx.comm.broadcast(head, src=0)
    if not lead:
        out = torch.cat((head.to(out.dtype), out), dim=2)
    return A.from_bhld(out, skip_output_reshape)



# ── dispatch: one call, every GPU ────────────────────────────────────────────────────────────────────────────

def _move(obj, device, memo=None):
    """Copy containers and move every tensor inside to `device` (dicts, lists, tuples, dataclasses)."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device) if obj.device != device else obj
    if isinstance(obj, dict):
        return {k: _move(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move(v, device) for v in obj]
    if isinstance(obj, tuple):
        moved = [_move(v, device) for v in obj]
        return type(obj)(*moved) if hasattr(obj, "_fields") else tuple(moved)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        try:
            return dataclasses.replace(obj, **{f.name: _move(getattr(obj, f.name), device)
                                               for f in dataclasses.fields(obj) if f.init})
        except Exception:  # noqa: BLE001 - frozen / custom init: leave it
            return obj
    return obj


def _move_options(to: dict, device) -> dict:
    """transformer_options for one rank: its own dict (models write into it per block), tensors on its device."""
    out = {}
    for k, v in to.items():
        if k in (RANKS_KEY, POOL_KEY, STATE_KEY, "wrappers", "callbacks", "patches", "patches_replace"):
            out[k] = v
        else:
            out[k] = _move(v, device)
    return out


def _find_options(args, kwargs) -> Tuple[Optional[dict], Optional[int]]:
    to = kwargs.get("transformer_options")
    if isinstance(to, dict):
        return to, None
    for i, a in enumerate(args):
        if isinstance(a, dict) and ("patches" in a or "wrappers" in a or STATE_KEY in a or RANKS_KEY in a):
            return a, i
    return None, None


def foreign_patches(to: dict) -> List[str]:
    """Patches that would see sharded tokens without knowing it -> refuse rather than produce garbage."""
    bad = []
    for key, fn in ((to.get("patches_replace") or {}).get("dit") or {}).items():
        if fn is not block_patch:
            bad.append(f"block replace {key}")
    for kind in ("double_block", "single_block", "attn1_patch", "attn1_output_patch"):
        if (to.get("patches") or {}).get(kind):
            bad.append(f"patch '{kind}'")
    if to.get("optimized_attention_override") is not attention_override:
        bad.append("another attention override was set after C2C Multi-GPU Split")
    return bad


def existing_block_patches(to: dict) -> List[str]:
    """Block-level patches already on the model when the Split node is applied (A27 GPU-002). apply() used to
    overwrite patches_replace["dit"] entries silently - e.g. core's MiniMax H3 Fun ControlNet registers its
    control injection there (comfy_extras/nodes_minimax_h3.py MiniMaxH3FunControlPatch.register, core 0.39)."""
    found = []
    dit = (to.get("patches_replace") or {}).get("dit") or {}
    others = sorted(str(k) for k, fn in dit.items() if fn is not block_patch)
    if others:
        names = sorted({type(fn).__name__ for fn in dit.values() if fn is not block_patch})
        found.append(f"{len(others)} block replace(s) by {', '.join(names)}")
    for kind in ("double_block", "single_block", "attn1_patch", "attn1_output_patch"):
        if (to.get("patches") or {}).get(kind):
            found.append(f"patch '{kind}'")
    return found


_PER_CHUNK_KEYS = ("cond_or_uncond", "uuids")          # transformer_options lists with one entry per cond chunk


def _slice_batch(obj, total: int, lo: int, hi: int):
    """Copy containers, cutting every tensor whose first dim is the call's batch to items [lo, hi)."""
    if isinstance(obj, torch.Tensor):
        return obj[lo:hi] if obj.dim() > 0 and obj.shape[0] == total else obj
    if isinstance(obj, dict):
        return {k: _slice_batch(v, total, lo, hi) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_slice_batch(v, total, lo, hi) for v in obj]
    if isinstance(obj, tuple) and not hasattr(obj, "_fields"):
        return tuple(_slice_batch(v, total, lo, hi) for v in obj)
    return obj


def _slice_options(to: dict, total: int, lo: int, hi: int) -> dict:
    out = dict(to)
    sig = to.get("sigmas")
    if isinstance(sig, torch.Tensor) and sig.dim() > 0 and sig.shape[0] == total:
        out["sigmas"] = sig[lo:hi]
    for key in _PER_CHUNK_KEYS:
        v = to.get(key)
        if isinstance(v, list) and v and total % len(v) == 0:
            chunk = total // len(v)
            out[key] = [v[c] for c in range(lo // chunk, -(-hi // chunk))]
    return out


def _layout(world: int, batch: int, tokens, adapter: Adapter, min_tokens: int) -> Tuple[int, int]:
    """(batch degree, sequence degree): batch items first (no exchange at all), tokens for the rest."""
    bdeg = 1
    if adapter.batch_split and batch > 1:
        bdeg = max(d for d in range(1, world + 1) if world % d == 0 and batch % d == 0)
    if not adapter.sequence:
        return bdeg, 1
    seq = world // bdeg
    if tokens is not None and seq > 1 and not worth_splitting(tokens, seq, min_tokens):
        seq = max([d for d in range(1, seq + 1) if (world // bdeg) % d == 0 and (d == 1 or tokens // d >= min_tokens)])
    return bdeg, seq


def _process_call(executor, args, kwargs, to: dict, pos, state: "UspState"):
    """A27 GPU-009: the same model call on worker PROCESSES (procmodel / procrun), torch.distributed in between."""
    from . import procmodel
    dm = executor.class_obj
    ad = adapter_for(dm)
    if ad is None:
        raise RuntimeError(f"C2C Multi-GPU Split (processes): {type(dm).__name__} has no sequence adapter")
    bad = foreign_patches(to)
    if bad:
        raise RuntimeError("C2C Multi-GPU Split cannot run with: " + "; ".join(bad)
                           + ". Put C2C Multi-GPU Split last in the model chain, or remove the conflicting node.")
    later = [w for w in list(getattr(executor, "wrappers", []) or [])[int(getattr(executor, "idx", 0)) + 1:]]
    if later:
        raise RuntimeError(f"C2C Multi-GPU Split (processes): {len(later)} other model wrapper(s) come after this "
                           f"node and would run on the first GPU only - use rank_backend 'threads' or remove them")
    g = state.group
    world = g.world
    why = ad.refuse(dm, args, kwargs)
    if not why and ad.control(args, kwargs) is not None:
        why = "ControlNet / control conditioning on the process backend"
    if why:
        state.note(f"{why}: ran on one GPU", warn=True)
        return executor(*args, **kwargs)
    tokens = ad.tokens_estimate(dm, args, kwargs)
    if tokens is not None and not worth_splitting(tokens, world, state.min_tokens_per_gpu):
        state.note(f"{tokens} tokens: below {state.min_tokens_per_gpu} per GPU, ran on one GPU", warn=True)
        return executor(*args, **kwargs)
    plan = plan_sequence_parallel(world, heads=ad.heads(dm), tokens=tokens, prefer=state.prefer,
                                  fast_domain=state.fast_domain or None, min_tokens_per_rank=0)
    cpu = torch.device("cpu")
    payload = {"key": g.rec["key"], "method": getattr(executor.original, "__name__", "_forward"), "pos": pos,
               "args": [None if i == pos else _move(a, cpu) for i, a in enumerate(args)],
               "kwargs": {k: _move(v, cpu) for k, v in kwargs.items() if k != "transformer_options"},
               "options": procmodel.call_options(to), "plan": (plan.ulysses, plan.ring)}
    def rank0(comm):
        ad.prepare(dm)
        _tls.ctx = RankCtx(comm=comm, mesh=A.Mesh.build(comm, plan.ulysses, plan.ring), adapter=ad,
                           n_blocks=ad.n_blocks(dm), prev_override=None)
        try:
            return executor(*args, **kwargs)
        finally:
            _tls.ctx = None
    state.note(f"{plan.mode}: Ulysses {plan.ulysses} x Ring {plan.ring} over {world} processes ({g.reason})"
               + (f", {tokens} tokens" if tokens else ""))
    with g.using():                         # L9.251: the idle release never closes a group mid-call
        pr = g.ensure()
        return pr.run(procmodel.rank_call, payload, rank0=rank0)[0]


def diffusion_model_wrapper(executor, *args, **kwargs):
    to, pos = _find_options(args, kwargs)
    state = (to or {}).get(STATE_KEY)
    if state is not None and getattr(state, "backend", "threads") == "processes" and state.enabled():
        return _process_call(executor, args, kwargs, to, pos, state)
    ranks = (to or {}).get(RANKS_KEY)
    if not to or state is None or not ranks or len(ranks) < 2 or not state.enabled():
        return executor(*args, **kwargs)
    dm = executor.class_obj
    ad = adapter_for(dm) or BATCH_ONLY
    bad = foreign_patches(to) if ad.sequence else []
    if bad:
        raise RuntimeError("C2C Multi-GPU Split cannot run with: " + "; ".join(bad)
                           + ". Put C2C Multi-GPU Split last in the model chain, or remove the conflicting node.")
    world = len(ranks)
    why = ad.refuse(dm, args, kwargs) if ad.sequence else None
    if not why and ad.sequence and not ad.control_split and ad.control(args, kwargs) is not None:
        why = f"{ad.name}: ControlNet / control conditioning is not token-split for this model"
    if why:
        state.note(f"{why}: ran on one GPU", warn=True)
        return executor(*args, **kwargs)
    tokens = ad.tokens_estimate(dm, args, kwargs)
    batch = ad.batch(args, kwargs) if ad.batch_split else 1
    bdeg, seq = _layout(world, batch, tokens, ad, state.min_tokens_per_gpu)
    if bdeg * seq < 2:
        # A27 GPU-007: a call that falls back to one GPU while several are set up is a WARNING, not silent
        state.note(f"batch {batch}: does not split over {world} GPUs, ran on one GPU" if not ad.sequence else
                   f"{tokens} tokens: below {state.min_tokens_per_gpu} per GPU, ran on one GPU", warn=True)
        return executor(*args, **kwargs)
    used = bdeg * seq
    plan = plan_sequence_parallel(seq, heads=ad.heads(dm) if ad.sequence else None, tokens=tokens, prefer=state.prefer,
                                  fast_domain=state.fast_domain or None, min_tokens_per_rank=0)
    what = []
    if bdeg > 1:
        what.append(f"batch {bdeg} ({batch // bdeg} of {batch} items per group)")
    if seq > 1:
        what.append(f"{plan.mode}: Ulysses {plan.ulysses} x Ring {plan.ring}")
    state.note(" x ".join(what) + f" over {used} GPUs" + (f", {tokens} tokens" if tokens else "")
               + (f" ({world - used} idle)" if used < world else ""))
    devices = [torch.device(d) for d, _ in ranks[:used]]
    pool = to.get(POOL_KEY)
    original_name = getattr(executor.original, "__name__", "_forward")
    per = batch // bdeg

    def rank_fn(comm: Comm):
        r = comm.rank
        g = r // seq
        dev = devices[r]
        a = list(args)
        kw = dict(kwargs)
        own_to = to
        if bdeg > 1:
            lo, hi = g * per, (g + 1) * per
            a = [x if i == pos else _slice_batch(x, batch, lo, hi) for i, x in enumerate(a)]
            kw = {k: (v if k == "transformer_options" else _slice_batch(v, batch, lo, hi)) for k, v in kw.items()}
            own_to = _slice_options(to, batch, lo, hi)
        if r > 0:
            a = [x if i == pos else _move(x, dev) for i, x in enumerate(a)]
            kw = {k: (v if k == "transformer_options" else _move(v, dev)) for k, v in kw.items()}
        own = _move_options(own_to, dev)
        if pos is None:
            kw["transformer_options"] = own
        else:
            a[pos] = own
        sub = comm.split([[gg * seq + i for i in range(seq)] for gg in range(bdeg)]) if bdeg > 1 else comm
        if seq > 1 and ad.sequence:
            ad.prepare(dm if r == 0 else ranks[r][1].model.diffusion_model)
            _tls.ctx = RankCtx(comm=sub, mesh=A.Mesh.build(sub, plan.ulysses, plan.ring), adapter=ad,
                               n_blocks=ad.n_blocks(dm), prev_override=state.prev_override)
            if ad.control_split:
                ad.take_control(a, kw, _tls.ctx)
        try:
            if r == 0:
                out = executor(*a, **kw)
            else:
                dm_r = ranks[r][1].model.diffusion_model
                fn = getattr(dm_r, original_name)
                cls = type(executor)
                out = cls.new_class_executor(fn, dm_r, executor.wrappers, executor.idx + 1).execute(*a, **kw)
        finally:
            _tls.ctx = None
        if bdeg == 1:
            return out
        # batch groups: each group's first rank hands its slice to rank 0, which puts the batch back together
        leaves = _tensor_leaves(out)
        if r == 0:
            got = [leaves] + [[comm.recv(t, gg * seq) for t in leaves] for gg in range(1, bdeg)]
            return _rebuild(out, [torch.cat([g[i] for g in got], dim=0) for i in range(len(leaves))])
        if r % seq == 0:
            for t in leaves:
                comm.send(t, 0)
        return None

    use_pool = pool is not None and len(set(devices)) == used and all(d in pool.devices for d in devices[1:])
    submit = (lambda r, job: pool.submit(devices[r], job)) if use_pool else None
    results = None
    try:
        results = run_ranks(used, rank_fn, devices=devices, submit=submit, timeout=state.timeout)
    finally:
        if use_pool:
            stuck = drain_pool(pool, devices[1:used])
            if stuck:
                msg = (f"C2C Multi-GPU Split: the worker thread on {', '.join(str(d) for d in stuck)} did not come "
                       f"back (a rank is stuck in a GPU call); that GPU stays busy until ComfyUI restarts")
                if results is not None:     # only when nothing else is already being raised
                    raise RuntimeError(msg)
                log.error(msg)
    return results[0]


DRAIN_TIMEOUT_S = 30.0


def drain_pool(pool, devices, timeout: float = DRAIN_TIMEOUT_S) -> list:
    """Collect the pool's (None, None) acknowledgement for each rank job, with a bound (A27 GPU-003).

    core's MultiGPUThreadPool.get_result has no timeout: after a rank hung, an unbounded drain blocked the sampler
    for ever. run_ranks has already waited for every rank, so a missing acknowledgement here means a stuck rank.
    Returns the devices whose job did not come back."""
    import queue as _queue
    stuck = []
    queues = getattr(pool, "_result_queues", None)
    for d in devices:
        q = queues.get(d) if isinstance(queues, dict) else None
        if q is None:                       # an unknown pool type: its own blocking call, as before
            pool.get_result(d)
            continue
        try:
            q.get(timeout=timeout)
        except _queue.Empty:
            stuck.append(d)
    return stuck


def _tensor_leaves(out) -> List[torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (list, tuple)) and out and all(isinstance(t, torch.Tensor) for t in out):
        return list(out)
    raise RuntimeError(f"C2C Multi-GPU Split: cannot reassemble a batch-split model output of type "
                       f"{type(out).__name__}")


def _rebuild(out, leaves):
    if isinstance(out, torch.Tensor):
        return leaves[0]
    return type(out)(leaves) if isinstance(out, tuple) else list(leaves)


def calc_cond_batch_wrapper(executor, model, conds, x_in, timestep, model_options):
    """Take core's MultiGPU clones for sequence parallelism instead of core's cond split."""
    to = model_options.get("transformer_options") or {}
    state = to.get(STATE_KEY)
    clones = model_options.get("multigpu_clones")
    if state is None or not state.enabled():    # A27 GPU-004: switched off = core's own CFG split stays intact
        return executor(model, conds, x_in, timestep, model_options)
    if clones:
        ranks = list(clones.items())
    elif state.sim:
        ranks = [(x_in.device, None)] + [(c.load_device, c) for c in state.sim]
    else:
        return executor(model, conds, x_in, timestep, model_options)
    # ControlNet: batch split cuts the residuals with the batch; on the token split the adapter decides per call
    # (Flux: exact per-shard residuals; other families: the call runs on one GPU with a warning)
    mo = dict(model_options)
    mo.pop("multigpu_clones", None)
    to = dict(to)
    to[RANKS_KEY] = ranks
    to[POOL_KEY] = model_options.get("multigpu_thread_pool")
    mo["transformer_options"] = to
    try:
        groups = _cfg_group_count(model, conds, ranks)
        if groups >= 2:
            return _cfg_group_call(executor, model, conds, x_in, timestep, mo, ranks, groups, state)
        return executor(model, conds, x_in, timestep, mo)
    except RuntimeError as exc:             # L9.544: a raw device-mismatch error, said in words
        from .offload import explain_device_error
        plain = explain_device_error(exc)
        if plain is not None:
            raise plain from exc
        raise


# ── cond / uncond on separate GPU groups (models that take batch 1: MiniMax H3) ───────────────────────────────

def _cfg_group_count(model, conds, ranks) -> int:
    """How many GPU groups the call's conds go to: the largest divisor of the GPU count that is <= the number of
    live conds; 1 = no group split (one cond, e.g. turbo at CFG 1, an adapter without cfg_groups, ControlNet)."""
    dm = getattr(model, "diffusion_model", None)
    ad = adapter_for(dm) if dm is not None else None
    if ad is None or not ad.cfg_groups:
        return 1
    live = [c for c in conds if c]
    if len(live) < 2 or len(ranks) < 2:
        return 1
    if any(isinstance(x, dict) and x.get("control") is not None for c in live for x in c):
        return 1                            # control objects are per device: keep the one-call-at-a-time path
    world = len(ranks)
    return max(d for d in range(1, min(len(live), world) + 1) if world % d == 0)


def _cfg_assign(conds, groups: int) -> List[List[int]]:
    """cond indices per group: the live conds round-robin (cond -> group 0, uncond -> group 1, ...)."""
    live = [i for i, c in enumerate(conds) if c]
    return [live[g::groups] for g in range(groups)]


def _cfg_merge(conds, x_in, outs, assign):
    """Each cond's output from the group that ran it; conds no group ran (None) keep group 0's zeros."""
    merged = list(outs[0])
    for g, idx in enumerate(assign):
        for i in idx:
            merged[i] = outs[g][i].to(x_in.device) if hasattr(outs[g][i], "to") else outs[g][i]
    return merged


def _cfg_group_call(executor, model, conds, x_in, timestep, mo, ranks, groups: int, state):
    size = len(ranks) // groups
    assign = _cfg_assign(conds, groups)
    group_ranks = [ranks[g * size:(g + 1) * size] for g in range(groups)]
    to = mo["transformer_options"]
    state.note(f"CFG groups: {groups} groups x {size} GPU{'s' if size > 1 else ''} (cond / uncond in parallel) "
               f"over {groups * size} GPUs")
    models = [model]
    for g in range(1, groups):
        patcher = group_ranks[g][0][1]
        bm = getattr(patcher, "model", None)
        if bm is not None and getattr(bm, "current_patcher", None) is None and patcher in (state.sim or []):
            patcher.pre_run()               # simulated copies are not run by the sampler (core pre_runs real clones)
        if bm is None or getattr(bm, "current_patcher", None) is None:
            state.note("CFG groups: a GPU group's model copy is not loaded, cond / uncond ran one after the other",
                       warn=True)
            return executor(model, conds, x_in, timestep, mo)
        models.append(bm)

    def group_fn(comm: Comm):
        g = comm.rank
        dev = torch.device(group_ranks[g][0][0])
        own = [c if i in assign[g] else None for i, c in enumerate(conds)]
        g_to = dict(to)
        g_to[RANKS_KEY] = group_ranks[g]
        g_mo = dict(mo)
        g_mo["transformer_options"] = g_to
        if g == 0:
            return executor(model, own, x_in, timestep, g_mo)
        try:
            import comfy.model_management as mm
            mm.set_torch_device(dev)
        except Exception:  # noqa: BLE001 - CPU / older core: nothing to select
            pass
        xi = x_in.to(dev) if x_in.device != dev else x_in
        ts = timestep.to(dev) if isinstance(timestep, torch.Tensor) and timestep.device != dev else timestep
        g_to = _move_options(g_to, dev)
        g_mo["transformer_options"] = g_to
        with torch.no_grad():
            return executor(models[g], own, xi, ts, g_mo)

    devices = [torch.device(gr[0][0]) for gr in group_ranks]
    outs = run_ranks(groups, group_fn, devices=devices, timeout=state.timeout)
    return _cfg_merge(conds, x_in, outs, assign)


# ── node-side setup ─────────────────────────────────────────────────────────────────────────────────────────

class UspState:
    """Per-node settings carried in transformer_options (deep-copied by core with the model options)."""

    def __init__(self, prefer="auto", min_tokens_per_gpu=1024, fast_domain=0, prev_override=None,
                 timeout=600.0):
        self.prefer = prefer
        self.min_tokens_per_gpu = int(min_tokens_per_gpu)
        self.fast_domain = int(fast_domain)
        self.prev_override = prev_override
        self.timeout = float(timeout)
        self.last: List[str] = []
        self.sim: list = []                 # simulated rank copies (ModelPatchers on the main device)
        self.batch_only = False             # model without a sequence adapter: batch split only
        self.backend = "threads"            # "processes": procmodel worker group (A27 GPU-009)
        self.group = None                   # procmodel.ModelGroup, shared by copies

    def __deepcopy__(self, memo):
        n = UspState(self.prefer, self.min_tokens_per_gpu, self.fast_domain, self.prev_override, self.timeout)
        n.last = self.last                  # shared log, so the node can read what the runs did
        n.sim = self.sim
        n.batch_only = self.batch_only
        n.backend, n.group = self.backend, self.group
        return n

    @staticmethod
    def enabled() -> bool:
        from . import enabled
        return enabled()

    def note(self, msg: str, warn: bool = False):
        if not self.last or self.last[-1] != msg:
            self.last.append(msg)
            del self.last[:-20]
            (log.warning if warn else log.info)("C2C Multi-GPU Split: %s", msg)


LIMITS = (
    "full model replicas: every GPU holds a complete copy; model-weight VRAM is NOT pooled (this is not FSDP / "
    "model sharding - a model that does not fit on one GPU does not fit here either)",
    "physical multi-GPU speed-up has not been measured on real multi-GPU hardware yet",
    "C2C_DISTRIBUTED_SIMULATE runs ranks on one device to test correctness; it says nothing about speed",
    "ControlNet / control conditioning on the token split: Flux residuals are cut per shard (exact); for other "
    "models, and on the process backend, a call with ControlNet runs on one GPU with a warning",
    "an attention mask passed to self-attention on the sequence-parallel path stops the run with an error",
    "models without a token-split adapter (Wan 2.1 / 2.2 / VACE / Animate / S2V, MiniMax H3, Flux) are "
    "batch-split only, never sequence-parallel",
    "Flux: reference latents with ref_latents_method 'index_timestep_zero' and UltraTex view grids are not "
    "token-split (index_timestep_zero runs on one GPU, view grids keep their views together)",
)


def layout_report(m, ad, n: int, sim: int, simulating: bool) -> list:
    """What the user is about to run, before it runs (A26 4.1 / 4.7): mode, workers, devices, memory, backend."""
    try:
        size = float(m.model_size())
    except Exception:  # noqa: BLE001
        size = 0.0
    copies = [m] + list(m.get_additional_models_with_key("multigpu"))
    devices = [str(getattr(c, "load_device", "?")) for c in copies]
    if simulating:
        mode, devices = "SIMULATION (correctness only)", [str(m.load_device)] * sim
    elif n < 2:
        mode = "single GPU (no split)"
    elif ad.sequence:
        mode = "sequence parallel (Ulysses / Ring / USP) with full model replicas"
    else:
        mode = "batch split with full model replicas"
    workers = sim if simulating else n
    gb = size / 2 ** 30
    lines = [f"mode: {mode}", f"workers: {workers}; devices: {', '.join(devices)}",
             (f"model memory: {gb:.2f} GB per worker, {gb * workers:.2f} GB in total (full copies, not pooled)"
              if size else "model memory: unknown (the loader did not report a size); each worker holds a full copy"),
             "communication: threads in this process; tensors move between GPUs with device copies (peer-to-peer "
             "where the GPUs allow it, otherwise through host memory) - no NCCL / torch.distributed process group"]
    return lines + ["limits:"] + [f"  - {x}" for x in LIMITS]


PROCESS_LIMITS = (
    "one PROCESS per GPU, each loading its own full model copy from the loader's reload recipe; weight memory is "
    "NOT pooled (not FSDP / model sharding)",
    "models with a token-split adapter only (Wan family, MiniMax H3, Flux); other models stay on the thread path",
    "refused: hook patches, object patches on the diffusion model, other model wrappers or patches after this "
    "node, an attention override set before it, options that cannot be sent to another process",
    "the call's tensors travel through a file store each step (correct, not the fastest transport)",
    "verified with gloo on CPU ranks only (SIMULATED); NCCL on real GPUs is not verified yet",
)


def apply_processes(model, gpus: int = 0, prefer: str = "auto", min_tokens_per_gpu: int = 1024,
                    fast_domain: int = 0, backend: Optional[str] = None, device_kind: Optional[str] = None):
    """MODEL -> MODEL whose calls run on worker processes (A27 GPU-009). Returns (model, report lines, state)."""
    from . import procmodel
    dm = model.model.diffusion_model
    ad = adapter_for(dm)
    if ad is None:
        raise ValueError(f"C2C Multi-GPU Split (processes): {type(dm).__name__} has no token-split adapter "
                         f"({'; '.join(supported_models())}); use rank_backend 'threads' for a batch split")
    m = model.clone()
    to = m.model_options.setdefault("transformer_options", {})
    clash = existing_block_patches(to)
    if clash:
        raise ValueError("C2C Multi-GPU Split: this model already carries block patches from other nodes ("
                         + "; ".join(clash) + "); they would silently stop working. Remove one of them.")
    prev = to.get("optimized_attention_override")
    if prev is not None and prev is not attention_override:
        raise ValueError("C2C Multi-GPU Split (processes): an attention override was set before this node (e.g. "
                         "Sage attention); it cannot be sent to other processes - use rank_backend 'threads'")
    try:
        rec = procmodel.recipe_of(m)
    except procmodel.NotDistributable as exc:
        raise ValueError(f"C2C Multi-GPU Split (processes): {exc}") from exc
    sim = simulate_ranks()
    if sim >= 2 and device_kind is None:
        world, device_kind, backend = sim, "cpu", backend or "gloo"
    else:
        from . import procrun
        # L9.251: count the GPUs ComfyUI itself uses (its device list), not every device torch can see
        visible = len(procrun.comfy_cuda_devices())
        world = visible if int(gpus) <= 0 else min(int(gpus), visible)
        if world >= 2 and device_kind is None and sys.platform == "win32":
            # Audit 2026-11-27: Windows torch wheels have no NCCL, so the worker processes fell back to gloo on CPU
            # ranks (the whole model on the CPU) - or failed with "unsupported gloo device".
            raise ValueError("C2C Multi-GPU Split: rank_backend 'processes' needs NCCL, which Windows builds of "
                             "PyTorch do not have. On Windows choose rank_backend 'threads' (it uses every GPU "
                             "from this process); 'processes' is for Linux.")
    report = [f"model: {type(dm).__name__} ({ad.name}), heads {ad.heads(dm)}", "rank backend: processes"]
    state = UspState(prefer, min_tokens_per_gpu, fast_domain, None)
    state.backend = "processes"
    if world >= 2:
        from . import procrun
        try:            # choose() runs the capability gate on the rank devices BEFORE any worker exists
            reason = procrun.choose(world, backend, device_kind)[2]
        except RuntimeError as exc:
            raise ValueError(f"C2C Multi-GPU Split (processes): {exc}") from exc
        state.group = procmodel.group_for(rec, world, backend, device_kind, timeout_s=state.timeout)
        report.append(f"workers: {world} ranks, {reason}; the worker "
                      f"processes start and load the model at the first model call")
        p = plan_sequence_parallel(world, heads=ad.heads(dm), prefer=prefer, fast_domain=fast_domain or None)
        report.append(f"plan: {p.mode} (Ulysses {p.ulysses} x Ring {p.ring})" + "".join(f"; {x}" for x in p.notes))
        to[STATE_KEY] = state
        to["parallel_layout"] = "sequence"
        to["optimized_attention_override"] = attention_override
        for kind, i in ad.patch_keys(dm):
            m.set_model_patch_replace(block_patch, "dit", kind, i)
        m.remove_wrappers_with_key("diffusion_model", WRAPPER_KEY)
        m.add_wrapper_with_key("diffusion_model", WRAPPER_KEY, diffusion_model_wrapper)
    else:
        report.append(f"GPUs: {world} visible - nothing to split, the model runs as before")
    report += ["limits:"] + [f"  - {x}" for x in PROCESS_LIMITS]
    return m, report, state


def apply(model, gpus: int = 0, prefer: str = "auto", min_tokens_per_gpu: int = 1024, fast_domain: int = 0,
          make_clones: bool = True):
    """MODEL -> MODEL with sequence parallelism set up. Returns (model, report lines)."""
    dm = model.model.diffusion_model
    ad = adapter_for(dm)
    if ad is None:
        ad = BATCH_ONLY
        report = [f"model: {type(dm).__name__} - batch split only (cond / uncond, image batches, tiles to "
                  f"different GPUs). Splitting the tokens of one item needs an adapter: "
                  f"{'; '.join(supported_models())}."]
    else:
        report = [f"model: {type(dm).__name__} ({ad.name}), heads {ad.heads(dm)}"]
    passthrough = False
    m = model.clone()
    if make_clones:
        import comfy.model_management as mm
        import comfy.multigpu
        available = len(mm.get_all_torch_devices(exclude_current=False))
        want = available if int(gpus) <= 0 else min(int(gpus), available)
        if want >= 2:
            try:
                m = comfy.multigpu.create_multigpu_deepclones(m, want, reuse_loaded=True)
            except RuntimeError as exc:     # loader without a reload factory (core's own requirement)
                raise ValueError(f"C2C Multi-GPU Split needs one model copy per GPU and this loader cannot make "
                                 f"them: {exc}") from exc
        n = 1 + len(m.get_additional_models_with_key("multigpu"))
        if n >= 2:
            # L9.251 capability gate: a GPU without kernels in this torch build is refused here, in words, instead
            # of failing mid-run with a raw "no kernel image" CUDA error
            from .inventory import require_kernels
            require_kernels([getattr(c, "load_device", None) for c in [m] + list(
                m.get_additional_models_with_key("multigpu"))])
        sim = simulate_ranks()
        sim_copies = []
        if n < 2 and sim >= 2:
            try:
                sim_copies = [m.deepclone_multigpu(new_load_device=m.load_device) for _ in range(sim - 1)]
            except RuntimeError as exc:
                raise ValueError(f"C2C_DISTRIBUTED_SIMULATE needs a loader that can reload the model: {exc}") from exc
            m.set_additional_models(SIM_KEY, sim_copies)
            report.append(f"SIMULATION (C2C_DISTRIBUTED_SIMULATE={sim}): {sim} ranks on {m.load_device} - tests the "
                          f"whole path, slower than one GPU and {sim} x the model memory")
            n = sim
        elif n < 2:
            report.append(f"GPUs: 1 of {available} visible - nothing to split, the model runs as before")
            # Audit 2026-11-27 + agy review: with one GPU the node promises a pass-through, but it still replaced
            # every block and so refused models that carry other block patches (e.g. a MiniMax H3 ControlNet) on
            # 1-GPU rigs. The plan and state are still built; the blocks are left alone.
            passthrough = True
        if n >= 2 and not sim_copies:
            report.append(f"GPUs: {n} of {available} visible")
        if ad.sequence:
            p = plan_sequence_parallel(n, heads=ad.heads(dm), prefer=prefer, fast_domain=fast_domain or None)
            report.append(f"plan (one item per call): {p.mode} (Ulysses {p.ulysses} x Ring {p.ring})"
                          + "".join(f"; {x}" for x in p.notes) + "; with CFG or a batch, items go to GPU groups first")
        elif n >= 2:
            report.append(f"plan: batch items over up to {n} GPUs (the largest divisor of {n} that divides the batch)")
        report = layout_report(m, ad, n, sim, bool(sim_copies)) + report
    to = m.model_options.setdefault("transformer_options", {})
    if ad.sequence and not passthrough:
        clash = existing_block_patches(to)
        if clash:
            raise ValueError(
                "C2C Multi-GPU Split: this model already carries block patches from other nodes ("
                + "; ".join(clash) + "). The token split replaces every transformer block, so those nodes "
                "(e.g. a MiniMax H3 / Wan ControlNet patch, a block cache) would silently stop working. Remove "
                "C2C Multi-GPU Split for this model, or remove those nodes.")
    prev = to.get("optimized_attention_override")
    if prev is attention_override:
        prev = getattr(to.get(STATE_KEY), "prev_override", None)
    state = UspState(prefer, min_tokens_per_gpu, fast_domain, prev)
    if make_clones:
        state.sim = sim_copies
    state.batch_only = not ad.sequence
    to[STATE_KEY] = state
    # documented marker other packs read (A26 4.5): one parallel layout per model call
    to["parallel_layout"] = "sequence" if ad.sequence else "batch"
    if ad.sequence and not passthrough:
        to["optimized_attention_override"] = attention_override
        for kind, i in ad.patch_keys(dm):
            m.set_model_patch_replace(block_patch, "dit", kind, i)
    m.remove_wrappers_with_key("diffusion_model", WRAPPER_KEY)
    m.remove_wrappers_with_key("calc_cond_batch", WRAPPER_KEY)
    m.add_wrapper_with_key("diffusion_model", WRAPPER_KEY, diffusion_model_wrapper)
    m.add_wrapper_with_key("calc_cond_batch", WRAPPER_KEY, calc_cond_batch_wrapper)
    return m, report, state
