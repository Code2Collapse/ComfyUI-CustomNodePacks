# C2C Distributed: multi-GPU for ComfyUI

Two nodes for machines with several GPUs. **C2C GPU Inventory** tells you what this machine can do; **C2C Multi-GPU
Split** spreads each model call over the GPUs. With one GPU, the split node passes the model through unchanged.

| Node | Use it to |
|---|---|
| [C2C GPU Inventory](#c2c-gpu-inventory-c2cgpuinventory) | List the GPUs, their links and the multi-GPU modes this machine can run; watch memory; check whether a job fits |
| [C2C Multi-GPU Split](#c2c-multi-gpu-split-c2csequenceparallel) | Run every model call of one generation on several GPUs |

**Honest status.** Speed-up on real multi-GPU hardware is **not measured**. The owner's machine has one GPU; the
exactness checks ran with simulated ranks on one GPU, on the CPU, and in WSL (see
[What is measured](#what-is-measured-2026-10-24-owners-pc-one-rtx-4060-laptop-cpu-testbed)). The 2026-11-19
additions (live monitor, fit estimate, memory-aware GPU choice, preflight; commit 4ebaa55) were tested on the CPU with
stand-ins: GPU behaviour NOT VERIFIED.

**Turning it off.** Settings > C2C > Multi-GPU > **C2C Distributed (multi-GPU)** (needs a restart), or the
environment variable `C2C_DISTRIBUTED=off` (it wins over the setting). Off: both nodes stop with that reason.

## C2C GPU Inventory (`C2CGPUInventory`)

**Menu:** 🐺 C2C/🧰 Core/Distributed · **Parameters:** [NODE_REFERENCE](../NODE_REFERENCE.md#c2cgpuinventory)

### What it is for

A report on this machine: each GPU (architecture, memory, bf16 / fp8 / fp4 support, whether this torch build has
kernels for it), how the GPUs are linked (P2P, NVLink), Grace / aarch64 hosts, whether NCCL and gloo really work
here, and which multi-GPU modes can run. Run it before setting up C2C Multi-GPU Split, or to see why a mode is not
available.

### Minimal wiring

The node needs no inputs. Its text shows on the node; wire `summary` or `report_json` to a text display if you want
them elsewhere.

### Key controls

- `probe_backends` (on): really creates a NCCL / gloo process group in a subprocess to see whether it works. A few
  seconds, cached until ComfyUI restarts. Off: only what the hardware reports.
- `qualify` (off): the full qualification. One process per physical GPU, collectives checked, latency and
  bandwidth, a hung rank detected, fp16 / bf16 kernel tests on every GPU. Tens of seconds.
- `live_monitor` (off, new 2026-11-19): also reads the live state into `live_json`. While on, the node runs again on
  every queue.
- `workload_vram_gb` (0 = off, new 2026-11-19), with `workload_precision` and `workload_gpus`: checks whether a job
  that needs this much memory per GPU fits, in `suitability`.

### Reading the outputs

- `summary`: readable text: GPUs, links, working backends, usable modes.
- `report_json`: the full inventory (`host`, `torch`, `gpus`, `comfy`, `backends`, the `modes` rows with
  `can_run`, `how` and `why_not`), plus `qualification` when `qualify` is on. The qualification `status` is
  `MULTI_GPU_VERIFIED` only for two or more distinct physical GPUs that passed; otherwise `SINGLE_GPU_ONLY`,
  `NO_GPU` or `FAILED`.
- `live_json` (live monitor on): per GPU the free / total memory, this process's allocated / reserved memory,
  utilisation (null without the `pynvml` package), how many models ComfyUI has loaded there and their size; plus the
  ComfyUI queue (`active_jobs`, `pending_jobs`) and `notes` for anything that could not be read.
- `suitability` (`workload_vram_gb` above 0): per GPU `fits_total`, `fits_free` (with the live monitor), `precision`
  (`native` or emulated, with the reason), `kernels_ok` and `suitable`, and a `verdict` line such as "fits: 2 of 2
  GPU(s) qualify, 2 needed". The need is checked with 10% headroom. It is an estimate from memory sizes and
  architecture flags, not a measured run. The verdict also shows on the node.

### Common mistakes

- **Expecting the modes to pool memory.** Every mode except weight sharding keeps a full model copy on each GPU. The
  weight-sharding row stays `can_run: false`: no node shards a ComfyUI model yet.
- **Reading `MULTI_GPU_VERIFIED` into a one-GPU result.** With one GPU the qualification says `SINGLE_GPU_ONLY`;
  nothing multi-GPU can be verified on such a machine.

## C2C Multi-GPU Split (`C2CSequenceParallel`)

**Menu:** 🐺 C2C/🧰 Core/Distributed · **Parameters:** [NODE_REFERENCE](../NODE_REFERENCE.md#c2csequenceparallel)
Needs two or more CUDA GPUs to do anything, and ComfyUI core with `comfy/multigpu.py` (0.39 or later). Speed-up NOT
MEASURED.

### What it is for

It takes a MODEL and returns one whose every call is split over the GPUs of this machine:
- **Any model:** the batch items of a call (cond and uncond, an image batch, Tile Split's tiles) go to different GPUs.
  No data is exchanged between them.
- **Wan 2.1 / 2.2 and MiniMax H3:** the tokens of one item are also split (Ulysses all-to-all and / or Ring), with an
  exact result.

Each GPU holds a full copy of the model, made by ComfyUI's own multi-GPU clones: weight memory is not pooled.

### When to pick it

- To spread one long generation over several GPUs on one machine. It replaces core's **MultiGPU CFG Split** for this
  model.
- To render many separate jobs on many GPUs or machines, use the render farm instead ([render-farm.md](render-farm.md)).
- A model that does not fit one GPU cannot be helped by this node.

### Minimal wiring

```
Load Diffusion Model ──► (LoRA, attention nodes) ──► C2C Multi-GPU Split ──► model ──► KSampler
                                                                       └─► plan
```

Put it **last** in the model chain, after LoRA and attention nodes. Use a core loader: the clones need core's reload
recipe.

### Key controls

- `gpus`: how many GPUs to use; 0 = all that ComfyUI sees.
- `strategy`: `auto` (Ulysses as far as heads and fast links allow, Ring for the rest), `ulysses`, or `ring`.
- `min_tokens_per_gpu` (1024): calls with fewer tokens per GPU run on one GPU, because the exchange would cost more
  than it saves.
- `fast_link_gpus`: how many GPUs share fast links (NVLink); 0 = all. Ulysses stays inside this many GPUs.
- `rank_backend`: `threads` (default; Windows and Linux, any model) or `processes (Linux, NCCL)` (one worker process
  per GPU; Wan and MiniMax H3 only; verified on CPU test ranks only, not on real GPUs).
- `memory_policy` (new 2026-11-19): `off` as before; `report` lists each GPU's free memory against one model copy plus
  `memory_headroom_gb`; `fit` also uses only the GPUs with room. GPUs are taken in core's order (the model's GPU first)
  and the count stops at the first GPU without room.
- `preflight_workers` (new 2026-11-19): before splitting, a small matrix multiply on each GPU that would be used,
  compared with the CPU. A failed GPU is left out together with the GPUs after it.

### Reading the outputs

- `model`: the split model (unchanged with one GPU).
- `plan`: text, also shown on the node: the chosen mode, devices, memory per GPU and the communication path, before
  sampling starts. With `memory_policy` or `preflight_workers` on, it adds lines such as "memory: one model copy needs
  ~X GB per GPU", one line per GPU ("fits" / "DOES NOT FIT"), "memory fit: using N GPU(s)" and "preflight: cuda:1 ok".

### Common mistakes

- **Another node after it** that patches the transformer blocks or sets an attention override: refused at run time
  ("put C2C Multi-GPU Split last"). A block patch made **before** it (core's MiniMax H3 Fun ControlNet, a block cache)
  is refused too.
- **ControlNet or control conditioning** on the token-split path: refused at run time (not supported yet).
- **A custom loader** (some GGUF loaders) without core's reload recipe: refused, "use a core loader".
- **The model's own GPU fails `preflight_workers`**: the node stops with an error; fix the GPU / driver or load the
  model on another device.
- **A GPU with no kernels in this torch build**: refused with a hint to install a matching torch build, instead of a
  CUDA error mid-run.
- **Expecting a speed-up with `C2C_DISTRIBUTED_SIMULATE`**: that variable runs several ranks on one device to test the
  setup; it is slower than not splitting.
- **Worker copies stay loaded** (`processes` backend): ComfyUI's "Unload models" also stops the workers. Settings >
  C2C > Multi-GPU > **Unload idle GPU workers after (s)** (`C2C_DISTRIBUTED_IDLE_UNLOAD_S`; 0 = keep loaded) frees
  them after that many idle seconds.

---

# Design record (L9.38, A27)

Status 2026-11-19: slices 0, 1, 2a and 2c built and tested; the multi-process path (2b) is built and checked with
gloo CPU ranks in WSL only; NCCL on real GPUs is not verified. Speed-up is **not measured yet**: that needs a machine
with two or more GPUs (see "What is measured"). This part is the A7 design record: what the subsystem does, what it
refuses to do, how it fails, what it costs, and how to turn it off.

## What it is for

One ComfyUI, several GPUs, used together:

| Mode | What runs where | Speeds up | Where it comes from |
|---|---|---|---|
| **CFG / batch split** | cond and uncond (and batch chunks) of each step on different GPUs | one generation, up to ~2x with CFG > 1 | **ComfyUI core** (`MultiGPU CFG Split`, 0.39+) for any model; inside **C2C Multi-GPU Split** the batch split of each call comes first and is combined with sequence parallelism (e.g. 2 x 4 on 8 GPUs) |
| **Sequence parallel (Ulysses / Ring / USP)** | every attention layer splits the token sequence over the GPUs | one long video, attention-bound models | **C2C Multi-GPU Split** (this package), one box, any OS |
| **Data parallel** | each GPU or machine renders whole jobs: seeds, shots, batches | throughput | C2C Farm (`renderfarm/`); fan-out node = slice 3 |
| **FSDP (weight sharding)** | each GPU holds 1/N of the weights | a model that does not fit one GPU | slice 2b' (not built; tensor-parallel building blocks only), Linux + NCCL |
| **Tile work-stealing** | upscale / refine tiles pulled by whichever GPU is free | big frames | slice 4 |

It lives in `c2c_distributed/` (a sub-package of this pack).

## Hard facts this design rests on (measured, not assumed)

| Fact | Measured | Consequence |
|---|---|---|
| Windows torch 2.9.0+cu130: `is_nccl_available()` False; gloo cannot create a device (`makeDeviceForHostname(): unsupported gloo device`, also with `GLOO_DEVICE_TRANSPORT` UV / TCP_LIBUV) | 2026-10-24, owner's PC | no torch.distributed collectives on Windows at all |
| ComfyUI core 0.39 ships `comfy/multigpu.py`: per-GPU deep clones reloaded from the loader (`deepclone_multigpu`), LoRA / patches re-synced every run (`match_multigpu_clones`), a persistent per-device thread pool, and the `MultiGPU CFG Split` / `Select Model/CLIP/VAE Device` nodes | read 2026-10-24 (`comfy_extras/nodes_multigpu.py`) | CFG split is core's; we reuse core's clones and thread pool instead of a worker-process pool |
| Core attention dispatch honours `transformer_options["optimized_attention_override"]`, called as `override(func, q, k, v, heads, mask=..., skip_reshape=..., skip_output_reshape=..., transformer_options=...)` | `comfy/ldm/modules/attention.py` `wrap_attn` | sequence-parallel attention plugs in without copying any model code |
| Wan (`WanModel.forward_orig`) and MiniMax H3 (`MiniMaxH3Model._forward`) run every transformer block through `patches_replace["dit"][("double_block", i)]` with the token stream as `img` and the RoPE table as `pe` / `rope_freqs` | read 2026-10-24 | tokens can be cut before block 0 and gathered after the last block through a documented hook |
| One process can drive several GPUs from threads; tensors move GPU-to-GPU with `.to(device)` (P2P / NVLink when present) | core does exactly this for CFG split | **the thread backend works on Windows**, no NCCL needed on one box |
| The cu130 wheel carries sm_75 / 80 / 86 / 90 / 100 / 120 kernels | `torch.cuda.get_arch_list()` | Turing to Blackwell; Hopper and B200 / GB200 native; B300 (sm_103) and GB10 / DGX Spark (sm_121) run the same-major cubins; the Inventory node reports this per GPU |
| Grace hosts (GH200 / GB200 / DGX Spark) are aarch64 Linux | NVIDIA platform docs | nothing in the package assumes x86 |
| Ulysses needs heads divisible by its degree | DeepSpeed-Ulysses, arXiv 2309.14509 | the planner splits into Ulysses x Ring (USP, arXiv 2405.07719) |

Sources and the survey of raylight / ComfyUI-Distributed: workspace `docs/evidence/L9.38/research.md`.

## How C2C Multi-GPU Split runs a model call

```
sampler thread (rank 0, GPU 0)                 core's per-device threads (ranks 1..N-1)
  CALC_COND_BATCH wrapper: takes core's MultiGPU clones away from core's cond splitter for this model
  DIFFUSION_MODEL wrapper: batch items (cond / uncond) to GPU groups first - no exchange - then the SAME call
                           on every GPU of a group, inputs moved to each GPU's clone
     Wan / H3 forward (unchanged core code)        same, on the clone
       block 0 patch: cut tokens + RoPE rows       cut its own shard
       self-attention -> override:  Ulysses all-to-all (heads) / Ring K/V passes, exact
       cross-attention to text: local, no exchange
       last block patch: gather tokens             gather
     head / unpatchify on the whole sequence       (result discarded)
```

* `c2c_distributed/comm.py`: one `Comm` interface (all_gather, all_to_all with uneven sizes, send / recv, ring
  step, broadcast, barrier, sub-groups). `ThreadComm`: ranks as threads, tensors moved to the receiver's device,
  every collective times out (600 s default) and a failing rank releases the others. `TorchComm`:
  torch.distributed (NCCL) for slice 2b.
* `c2c_distributed/attention.py`: Ulysses, Ring (online-softmax merge of per-block log-sum-exp) and the USP hybrid
  over a `Mesh` (ring x ulysses). The pure-Ulysses path calls the model's own attention kernel (SDPA / flash /
  sage) on the gathered head group; Ring steps use an exact block kernel. Global attention masks are sliced per
  rank (raylight's USP path drops the mask).
* `c2c_distributed/usp.py`: the wrappers and patches above, model adapters (`WanModel`; `MiniMaxH3Model` with its
  packed stream and modulation segments re-mapped per shard), refusals.
* `c2c_distributed/planner.py`: Ulysses as large as heads and the fast-link domain allow, Ring for the rest;
  calls with too few tokens per GPU use fewer GPUs. The batch degree (`usp._layout`) is the largest divisor of the
  GPU count that divides the call's batch (Wan; H3 runs batch 1): a batch split needs no exchange, so it goes first.
  E.g. 8 GPUs, CFG on: cond and uncond on 4 GPUs each, Ulysses 4 inside each group.
* `c2c_distributed/inventory.py`: GPUs, architecture, kernels in this torch build, P2P and NVLink matrix, Grace /
  aarch64 host, NCCL / gloo usability measured in a subprocess, which modes can run.

No ComfyUI model code is copied (ComfyUI is GPL-3.0, this pack Apache-2.0): only core's extension points.

## Nodes

The two nodes are described for users at the top of this page:
[C2C GPU Inventory](#c2c-gpu-inventory-c2cgpuinventory) and
[C2C Multi-GPU Split](#c2c-multi-gpu-split-c2csequenceparallel).

## What is measured (2026-10-24, owner's PC: one RTX 4060 Laptop, CPU testbed)

| Check | Result | Evidence |
|---|---|---|
| Ulysses / Ring / USP attention vs one-device attention, 2-8 ranks, 37 tokens (uneven shards), with and without a mask, float64 | max error <= 1.9e-15 | `tests/test_c2c_distributed.py` (local) |
| Tiny Wan forward split over 2 / 3 / 4 ranks (Ulysses, Ring, USP 2x2), CPU float32 | max error < 2e-5 x output scale | same |
| Same on the GPU, real CUDA kernels, bf16 and fp16, 1920 tokens, 2-4 ranks sharing cuda:0 | Ulysses 2 / 4: **bit-identical** to the unsplit model; Ulysses 3 and Ring: error vs an fp32 reference equal to the unsplit model's own (bf16 0.68-0.69 % both, fp16 0.085 % both) | workspace `docs/evidence/L9.38/usp_gpu_check.json` |
| End to end: core loader (`load_diffusion_model`, model detection) + core KSampler (euler, CFG 4, 3 steps) on a tiny Wan, with vs without the node, 2 / 3 simulated ranks | latents differ by <= 1.05e-5 (latent magnitude 12.6) | `tests/test_c2c_distributed.py` |
| Same for MiniMax H3 (tiny H3, joint video + audio latent, text-to-video layout), 2 / 3 ranks | video and audio latents differ by <= 3.8e-6 (magnitude 5.3-5.5) | same |
| Batch split: Wan sampler with CFG 4 on 2 ranks (cond / uncond apart) and 4 ranks (batch 2 x Ulysses 2) | latents differ by <= 1.12e-5 | same |
| Batch split on the GPU, bf16 / fp16, batch 2 on 2 and 4 ranks | error vs fp32 equal to the unsplit batched call (bf16 0.686 % vs 0.687 %, fp16 0.085 % both) | `usp_gpu_check.json` |
| Batch split for a model with no adapter: tiny Flux (core detection, pooled `y`, `guidance`) through core's KSampler, 2 latents x CFG = 4 items on 2 and 4 ranks | latents differ by <= 2.8e-5 (magnitude 26.3) | `tests/test_c2c_distributed.py` |
| Same path with a stand-in model: tensor and tuple outputs, ControlNet residuals and pooled inputs cut with the batch, batches that do not divide | exact | same |
| Guard: are those comparisons meaningful? Halving every attention output | changes the latents by > 1e-2 (Wan and H3), so a broken split could not pass | same |
| `TorchComm` over real torch.distributed, separate processes (WSL Arch Linux, torch 2.9.0+cpu, gloo), 2 and 4 ranks: all_gather, uneven all_to_all, ring step, sub-groups, broadcast; Ulysses / Ring / USP attention vs one process, float64 | all pass; attention <= 1.3e-15. Found and fixed: gloo has no list all_to_all (now all_to_all_single), and send / recv / broadcast / ring took group ranks where torch wants global ranks | workspace `docs/evidence/L9.38/torchcomm_gloo_check.json` |
| Speed-up on real GPUs | **not measured** - needs >= 2 GPUs | owner / cloud run |
| MiniMax H3 image-to-video / reference layouts | segment re-mapping unit-tested; not sampled end to end | - |

`C2C_DISTRIBUTED_SIMULATE=N` runs N ranks on the one device a box has, through the whole path (clones, sampler,
exchanges): a test of the setup on a single-GPU or CPU machine. It is slower than not splitting and takes N x the
model memory; never use it for speed.

## Failure modes and what happens

| Failure | Behaviour |
|---|---|
| Model class without a sequence adapter (Wan Animate, S2V, Flux, SDXL, ...) | batch split only (cond / uncond, image batches, tiles); the node's report says so. ControlNet residuals are cut with the batch |
| Another node patches the transformer blocks or sets an attention override after this one | refused at run time, naming the patch ("put C2C Multi-GPU Split last") - never a silently wrong picture |
| A node patched the transformer blocks BEFORE this one (core's MiniMax H3 Fun ControlNet, a block cache) | refused when the node runs (A27 GPU-002). Until 2026-11-13 the token split silently REPLACED those patches, so the ControlNet stopped working without a word |
| ControlNet / control conditioning | refused at run time (not supported yet) |
| A user attention override set BEFORE the node (e.g. Sage attention) | kept: it computes the local attention on every rank |
| Heads not divisible by the Ulysses degree | planner picks Ulysses x Ring that divides, or Ring only, and says so |
| Too few tokens per GPU | that call runs on one GPU; logged as a WARNING with the reason (A27 GPU-007) |
| A rank raises (OOM, interrupt) | every other rank is released from its collective; the run fails with that rank's error; rank 0's own exception keeps its type (ComfyUI's interrupt still works) |
| A rank stalls | the collective times out after 600 s and names the rank; the worker-pool drain is bounded too (A27 GPU-003: it used to wait for ever on a stuck GPU thread) |
| `C2C_DISTRIBUTED=off` (or the setting off) while core's MultiGPU clones exist | core's own CFG split runs untouched (A27 GPU-004) |
| A GPU whose compute capability has no kernels in this torch build | refused before running, with the torch build hint, instead of a raw CUDA error mid-run (L9.251) |
| `memory_policy` = fit and a GPU lacks room for one model copy | that GPU and every later one are left out; the plan says so (L9.174) |
| `preflight_workers` and a GPU fails the small kernel check | that GPU and every later one are left out; a failed model GPU stops the run (L9.174) |
| Loader without a reload factory (some custom loaders, GGUF) | refused: core's multi-GPU clones need it ("use a core loader") |
| Core's `MultiGPU CFG Split` also in the chain | this node takes the clones; its own batch split does the cond / uncond part per call |
| Batch does not divide the GPU count (3 items, 2 GPUs) | tokens are split instead |

## Budgets

* No cost when unused: importing starts nothing; the Inventory probes run only when its node runs (backend probes
  cached per ComfyUI run).
* Memory: one full model copy per GPU (as core's CFG split). Weight sharding is not built (slice 2b').
* Worker processes (`rank_backend` processes) keep their model copies loaded between runs. ComfyUI's "Unload models"
  and its out-of-memory path stop them; the setting **Unload idle GPU workers after (s)**
  (`C2C_DISTRIBUTED_IDLE_UNLOAD_S`, default 0 = keep) frees them after that many idle seconds (ad8e8ed).
* Exchange per attention call: Ulysses moves q, k, v and the output once each (3 + 1 all-to-alls of the shard);
  Ring passes K and V N-1 times. On PCIe without P2P the copies go through host memory - the Inventory node warns.

## Compatibility

* Nothing changes for workflows that do not use the new nodes; with one GPU the model is unchanged.
* Kill switch: Settings > C2C > Multi-GPU > C2C Distributed (multi-GPU) (restart; c5d0416), or `C2C_DISTRIBUTED=off`
  (the variable wins; off / 0 / false / no). The nodes refuse with that reason, and a model already patched runs as
  one normal single-GPU call.
* Licences: Apache-2.0 like the pack. raylight (Apache-2.0) and ComfyUI-Distributed (Apache-2.0) were read for
  behaviour; their ComfyUI-derived files (GPL-3.0) were not copied.

## Slices

| Slice | What | State |
|---|---|---|
| 0 | C2C GPU Inventory | done |
| 1 | Comm, exact Ulysses / Ring / USP attention, planner | done |
| 2a | C2C Multi-GPU Split, one box, Wan + MiniMax H3 | done; speed to measure on >= 2 GPUs |
| 2b | Multi-process ranks over NCCL / gloo (`procrun.ProcessRanks`, A27 GPU-008) | runtime + self-test done: exact USP across processes, failure detection < 0.5 s, no orphans (gloo CPU ranks in WSL = SIMULATED); NCCL on GPUs CODE_COMPLETE_HARDWARE_UNVERIFIED |
| 2b' | ComfyUI model in worker processes (raylight's actor model, GPU-009); FSDP2 weight sharding (L9.216 M2 / M3) | design / >= 2-GPU Linux box needed |
| 2c | Batch (CFG) split x sequence parallel | done (Wan) |
| 2d | ControlNet; more adapters (VACE, Animate, Flux, LTX); H3 cond / uncond on separate GPU groups (H3 calls run batch 1) | VACE adapter done (`VaceWanAdapter`, L9.43, 4ae2e55); ControlNet, Animate, Flux, LTX and H3 GPU groups to do |
| 3 | Data-parallel fan-out to Farm backends, collector | to do |
| 4 | Tile work-stealing upscale / refine | tile-task service and dispatch code built (`tasks.py`, `tiles.py`, `tile_dispatch.py`; L9.214 / L9.215), tested with CPU workers; the multi-GPU replica provider is not built and multi-GPU speed is NOT VERIFIED |

## A27 (2026-11-13): repair audit, four modes, GPU families, multi-process path

Audit against upstream raylight and the fixes: `MASTER_TASK_REGISTER.md` section 4 (workspace).

**Four separate modes.** The Inventory's `modes` rows carry `a27_mode`:

| Mode | What it is | VRAM per GPU |
|---|---|---|
| 1 | Data parallel: independent jobs on different GPUs, and CFG / batch items of one call (whole items per GPU) | full model per GPU |
| 2 | Pieces of one item: tiles / windows, recombined | full model per GPU |
| 3 | Sequence / attention parallelism: Ulysses / Ring / USP | full model per GPU |
| 4 | Model-weight sharding: tensor parallel / FSDP2 | the only mode that lowers weight memory per GPU |

Mode 4 has building blocks only; no node shards a ComfyUI model. Modes 1–3 are never VRAM pooling.

**GPU families.**
- The Inventory reads PTX from `torch.cuda.get_gencode_flags()`. `get_arch_list()` lists cubins only, so the earlier
  PTX check could never fire.
- It shows build coverage for V100 7.0 / T4 7.5 / A100 8.0 / L40S 8.9 / H100 9.0 / B200 10.0 / B300 10.3, labelled
  BUILD_COVERAGE_ONLY.
- It warns that CUDA 13 builds dropped Volta.
- It reports the GPU UUID, driver and driver-CUDA, cuDNN, NCCL and the optional extensions (import only).
- qualify adds a kernel smoke test: fp16 / bf16 GEMM and attention on every GPU against float64. A GPU that cannot
  run them makes the result FAILED.

Measured on the owner's RTX 4060 Laptop, torch 2.9.0+cu130:
- no PTX in this build;
- Volta unsupported; Ada and B300 run same-major cubins;
- fp16 / bf16 kernels pass;
- SINGLE_GPU_ONLY (`docs/evidence/A27/gpu/` in the workspace).

**Multi-process path** (`c2c_distributed/procrun.py`):
- One process per rank, NCCL on CUDA ranks, gloo on CPU ranks; Ray is not needed.
- Commands travel through a file store, so idle workers never hit a collective timeout.
- Any failure tears the group down and names the root-cause rank.
- Self-test: `python -m c2c_distributed.procrun --world 4` (Linux / WSL).
- On Windows, torch cannot form a multi-process group: the runtime refuses at start and leaves no process behind.

**Model on worker processes** (`rank_backend = processes (Linux, NCCL)` on C2C Multi-GPU Split; `procmodel.py`,
GPU-009). This is raylight's one-actor-per-GPU model, built on ComfyUI's own mechanisms:
- **Recipe.** Each worker rebuilds the model from core's reload recipe (`cached_patcher_init`, the same factory core
  uses for its multi-GPU clones) plus the weight patches (LoRA), and loads it on its GPU.
- **Each call.** Every model call is sent to the workers: the call tensors plus the plain-data transformer_options.
  The token split and attention exchange then run over torch.distributed.
- **Refused, never dropped silently:**
  - hook patches;
  - object patches on the diffusion model;
  - options that cannot be pickled;
  - other wrappers or patches after the node;
  - an attention override set before it;
  - models without a token-split adapter.

Measured (SIMULATED: gloo CPU ranks, separate processes in WSL, core 0.39 sampler):

| Model | Ranks | Max |diff| vs one process | Magnitude |
|---|---|---|---|
| tiny Wan, CFG 4, 4 weight patches | 2 (Ulysses) | 1.6e-5 | 13 |
| tiny Wan, CFG 4, 4 weight patches | 3 (Ring) | 1.7e-5 | 13 |
| tiny H3, video | 2 / 3 | 3.3e-6 / 4.3e-6 | 5.3 |
| tiny H3, audio | 2 / 3 | 2.4e-6 / 2.9e-6 | 5.5 |

The weight patches move the output by 9.7, so a worker without them would fail the check. A second sampling run
reuses the loaded workers.

NCCL on real GPUs: CODE_COMPLETE_HARDWARE_UNVERIFIED.

Also fixed: `TorchComm`'s sub-group cache outlived its process group, so a second group in the same process failed
with "not registered".
