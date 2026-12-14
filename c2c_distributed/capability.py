"""L9.82 slice 1: model-level capability matrix (A20 Part 16).

Pure functions, no node code. ``matrix(report, facts, backend)`` answers, per Part 16 field, whether one of the five
backends can run this job, and for every refusal says WHY and WHAT TO CHANGE in place (owner rule: no dead-end
blocks). Inputs:

* ``report``  - the hardware report of ``inventory.inventory()`` (``gpus``, ``host``, ``backends``), optionally with a
  per-GPU ``free_gb`` (``scheduling.live_snapshot``) and ``remote_workers`` (list of ``{"name", "auth"}`` where auth is
  ``verified`` / ``configured`` / ``none``).
* ``facts``   - ``{"model": inspect_model(..), "vae": inspect_component(..), "clip": .., "clip_vision": ..,
  "controlnets": [..], "inputs": inspect_inputs(..), "sampler": sampler_facts(..), "paths": [..]}``. Every key is
  optional: a missing fact gives ``unknown``, never a guess.

Design: docs/research/l982_gpu_distributed_design_2026-12-07.md section 4 (workspace root).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

BACKENDS = ("LocalSingleGPU", "LocalDevicePlacement", "IndependentJobWorkers", "RaylightModelParallel",
            "RemoteDistributedWorkers")
FIELDS = ("architecture", "model", "vae", "text_encoder", "clip_vision", "loras", "controlnets", "conditioning",
          "latents", "model_patches", "quantization", "precision", "sampler", "devices", "memory")
OK, WARN, REFUSE, UNKNOWN = "ok", "warn", "refuse", "unknown"
GB = float(2 ** 30)
HEADROOM_GB = 1.0

# samplers that call the model outside calc_cond_batch (core comfy/samplers.py KSAMPLER wrappers) or keep
# model-side state between calls; the split is per model call, so these need a warning, not a refusal
_OUTSIDE_CALC_COND = {"uni_pc", "uni_pc_bh2"}      # UniPC wraps the model itself (comfy/extra_samplers/uni_pc.py)
_CFG_PP = ("_cfg_pp",)                              # read the uncond output through a post-cfg hook


def _row(field: str, status: str, reason: str = "", fix: str = "") -> dict:
    if status in (REFUSE, UNKNOWN, WARN) and not fix:
        fix = "LocalSingleGPU runs this job as it is; pick it in the backend combo."
    return {"field": field, "status": status, "reason": reason, "fix": fix}


# ── inspection (duck-typed; every read is guarded, a missing attribute is reported, not guessed) ─────────────────

def _numel_bytes(module) -> Optional[tuple]:
    try:
        n = b = 0
        for p in module.parameters():
            n += p.numel()
            b += p.numel() * p.element_size()
        return n, b
    except Exception:  # noqa: BLE001
        return None


def _quant_kind(dtypes: Iterable[str], classes: Iterable[str]) -> str:
    ds, cs = set(dtypes), " ".join(classes).lower()
    if "gguf" in cs or "ggml" in cs:
        return "gguf"
    if any("float8" in d for d in ds):
        return "fp8"
    if any(d in ("torch.uint8", "torch.int8") for d in ds) or "nf4" in cs or "fp4" in cs:
        return "int/fp4"
    return "none"


def inspect_model(patcher) -> dict:
    """Facts of a ComfyUI ModelPatcher (core 0.46.3 field names, design section 3)."""
    out: Dict[str, Any] = {"present": patcher is not None}
    if patcher is None:
        return out
    base = getattr(patcher, "model", None)
    cfg = getattr(base, "model_config", None)
    dm = getattr(base, "diffusion_model", None)
    out["architecture"] = type(cfg).__name__ if cfg is not None else None
    out["diffusion_class"] = type(dm).__name__ if dm is not None else None
    sz = _numel_bytes(dm) if dm is not None else None
    out["params"], out["size_gb"] = (sz[0], round(sz[1] / GB, 3)) if sz else (None, None)
    dtypes, classes = set(), set()
    if dm is not None:
        try:
            for p in dm.parameters():
                dtypes.add(str(p.dtype))
                classes.add(type(p).__name__)
        except Exception:  # noqa: BLE001
            pass
    out["weight_dtypes"] = sorted(dtypes) or None
    out["quant"] = _quant_kind(dtypes, classes) if dtypes else None
    mc = getattr(base, "manual_cast_dtype", None)
    out["manual_cast"] = str(mc) if mc is not None else None
    out["lora_patches"] = len(getattr(patcher, "patches", None) or {})
    out["hook_patches"] = bool(getattr(patcher, "hook_patches", None))
    out["object_patches"] = sorted(str(k) for k in (getattr(patcher, "object_patches", None) or {}))
    to = (getattr(patcher, "model_options", None) or {}).get("transformer_options", {}) or {}
    pr = to.get("patches_replace") or {}
    out["patches_replace"] = sorted(str(k) for k in pr)
    out["dit_replace"] = len(pr.get("dit") or {})
    out["wrappers"] = sorted(str(k) for k in (to.get("wrappers") or {}))
    out["attention_override"] = to.get("optimized_attention_override") is not None
    out["reloadable"] = getattr(patcher, "cached_patcher_init", None) is not None
    out["heads"] = None
    out["usp_adapter"] = None
    if dm is not None:
        try:
            from . import usp
            ad = usp.adapter_for(dm)
            if ad is not None:
                out["usp_adapter"] = ad.name
                out["heads"] = ad.heads(dm)
                out["control_split"] = bool(getattr(ad, "control_split", False))
            out["foreign_patches"] = list(usp.existing_block_patches(to)) + (
                ["an attention override is set"] if out["attention_override"] else [])
        except Exception:  # noqa: BLE001 - usp unavailable: reported as unknown
            out["usp_adapter"] = None
    return out


def inspect_component(obj) -> dict:
    """VAE / CLIP / CLIP vision / ControlNet facts: dtype, device, size, clonable per device."""
    if obj is None:
        return {"present": False}
    patcher = getattr(obj, "patcher", None) or getattr(obj, "control_model_wrapped", None)
    mod = getattr(patcher, "model", None) or getattr(obj, "first_stage_model", None) or getattr(obj, "model", None)
    sz = _numel_bytes(mod) if mod is not None else None
    dtype = None
    try:
        dtype = str(next(mod.parameters()).dtype)
    except Exception:  # noqa: BLE001
        pass
    dev = getattr(patcher, "load_device", None) or getattr(obj, "device", None)
    return {"present": True, "class": type(obj).__name__, "dtype": dtype, "device": str(dev) if dev else None,
            "size_gb": round(sz[1] / GB, 3) if sz else None,
            "clonable": patcher is not None and hasattr(patcher, "clone")}


def inspect_inputs(conditioning=None, latent=None, ranks: int = 1, wan_frames: bool = False) -> dict:
    """Batch / frame / token counts, divisibility by ``ranks``, masks and hooks in the conditioning."""
    out: Dict[str, Any] = {"ranks": int(ranks)}
    if latent is not None:
        s = latent.get("samples") if isinstance(latent, dict) else latent
        shape = tuple(getattr(s, "shape", ()) or ())
        out["latent_shape"] = list(shape) or None
        out["batch"] = shape[0] if shape else None
        out["frames"] = shape[2] if len(shape) == 5 else None
        out["noise_mask"] = isinstance(latent, dict) and latent.get("noise_mask") is not None
        tokens = 1
        for d in shape[2:]:
            tokens *= int(d)
        out["tokens"] = tokens if len(shape) > 2 else None
        out["tokens_divisible"] = None if out["tokens"] is None else out["tokens"] % max(1, int(ranks)) == 0
        if wan_frames and out["frames"] is not None:
            out["wan_4n1"] = True       # Wan latent frames are already (pixel 4n+1) -> n+1; any latent count is legal
    if conditioning is not None:
        masks = hooks = 0
        n = 0
        try:
            for item in conditioning:
                n += 1
                extra = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
                masks += int(extra.get("mask") is not None)
                hooks += int(extra.get("hooks") is not None)
        except Exception:  # noqa: BLE001
            n = None
        out.update({"cond_entries": n, "cond_masks": masks, "cond_hooks": hooks})
    return out


def sampler_facts(name: Optional[str]) -> dict:
    if not name:
        return {"name": None}
    n = str(name)
    return {"name": n, "outside_calc_cond": n in _OUTSIDE_CALC_COND, "cfg_pp": n.endswith(_CFG_PP)}


# ── hardware helpers ──────────────────────────────────────────────────────────────────────────────────────────

def _gpus(report: dict) -> List[dict]:
    return list((report or {}).get("gpus") or [])


def _free_gb(g: dict) -> Optional[float]:
    v = g.get("free_gb")
    return float(v) if v is not None else None


def _backend_ok(report: dict, name: str) -> Optional[bool]:
    b = ((report or {}).get("backends") or {}).get(name)
    return None if not b else bool(b.get("usable"))


def _windows(report: dict) -> bool:
    return str(((report or {}).get("host") or {}).get("os", "")).lower().startswith("win")


# ── matrix ────────────────────────────────────────────────────────────────────────────────────────────────────

def matrix(report: dict, facts: dict, backend: str) -> List[dict]:
    """One row per Part 16 field: {field, status ok|warn|refuse|unknown, reason, fix}."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; one of {', '.join(BACKENDS)}")
    facts = facts or {}
    m = facts.get("model") or {}
    inp = facts.get("inputs") or {}
    gl = _gpus(report)
    n = len(gl)
    local = backend == "LocalSingleGPU"
    rows: List[dict] = []

    # architecture / model
    if not m.get("present"):
        rows.append(_row("architecture", UNKNOWN, "no MODEL connected", "connect the MODEL to the inspector"))
        rows.append(_row("model", UNKNOWN, "no MODEL connected", "connect the MODEL to the inspector"))
    else:
        arch = m.get("architecture") or m.get("diffusion_class") or "unknown"
        if backend == "RaylightModelParallel" and not m.get("usp_adapter"):
            rows.append(_row("architecture", REFUSE, f"{arch}: no sequence-parallel adapter for "
                             f"{m.get('diffusion_class')}",
                             "use IndependentJobWorkers (one full copy per GPU: seeds, takes, tiles) or "
                             "LocalSingleGPU"))
        else:
            rows.append(_row("architecture", OK, arch))
        if backend in ("IndependentJobWorkers", "RaylightModelParallel", "RemoteDistributedWorkers") \
                and m.get("reloadable") is False:
            rows.append(_row("model", REFUSE, "this loader cannot rebuild the model on another device "
                             "(no cached_patcher_init)",
                             "load the model with a core loader (Load Diffusion Model / Load Checkpoint)"))
        else:
            rows.append(_row("model", OK, f"{m.get('size_gb')} GB" if m.get("size_gb") is not None else ""))

    # components: vae / text encoder / clip vision
    for field, key in (("vae", "vae"), ("text_encoder", "clip"), ("clip_vision", "clip_vision")):
        c = facts.get(key)
        if c is None:
            rows.append(_row(field, OK if local else UNKNOWN, "not connected",
                             "" if local else f"connect the {field.replace('_', ' ')} to check it"))
        elif not c.get("present"):
            rows.append(_row(field, OK, "not used"))
        elif backend == "LocalDevicePlacement" and n < 2:
            rows.append(_row(field, REFUSE, f"only {n} GPU: there is no second device to place the "
                             f"{field.replace('_', ' ')} on",
                             "use LocalSingleGPU, or offload it to CPU with core's device option"))
        elif backend == "LocalDevicePlacement" and not c.get("clonable"):
            rows.append(_row(field, REFUSE, f"{c.get('class')} cannot be cloned to another device",
                             "load it with the core loader, or keep it on the main GPU (LocalSingleGPU)"))
        else:
            rows.append(_row(field, OK, f"{c.get('class')} {c.get('dtype') or ''}".strip()))

    # loras
    if not m.get("present"):
        rows.append(_row("loras", UNKNOWN, "no MODEL connected", "connect the MODEL to the inspector"))
    elif m.get("hook_patches") and not local:
        rows.append(_row("loras", REFUSE, "scheduled LoRA hooks are on the model; they are not reproduced on "
                         "other devices", "apply the LoRA with Load LoRA (weight patch) instead of a hook"))
    else:
        rows.append(_row("loras", OK, f"{m.get('lora_patches', 0)} weight patches (rebuilt per device)"))

    # controlnets
    cns = facts.get("controlnets")
    if cns is None:
        rows.append(_row("controlnets", OK if local else UNKNOWN, "not connected",
                         "" if local else "connect the ControlNet(s) to check them"))
    elif cns and backend == "RaylightModelParallel" and m.get("usp_adapter") and not m.get("control_split"):
        rows.append(_row("controlnets", WARN, f"{len(cns)} ControlNet(s): {m.get('usp_adapter')} does not token-split "
                         f"control, so those calls run on one GPU", "expect less speed-up; or use "
                         "IndependentJobWorkers (one full copy per GPU)"))
    else:
        rows.append(_row("controlnets", OK, f"{len(cns)} connected"))

    # conditioning
    if "cond_entries" not in inp:
        rows.append(_row("conditioning", OK if local else UNKNOWN, "not connected",
                         "" if local else "connect the positive conditioning to check it"))
    elif inp.get("cond_hooks") and not local:
        rows.append(_row("conditioning", REFUSE, "conditioning carries hooks (scheduled LoRA/ControlNet hooks)",
                         "remove the hook nodes from the conditioning chain, or use LocalSingleGPU"))
    elif inp.get("cond_masks") and backend == "RaylightModelParallel":
        rows.append(_row("conditioning", WARN, "area/mask conditioning: masked calls run whole on every rank",
                         "drop the conditioning mask for the split pass, or use IndependentJobWorkers"))
    else:
        rows.append(_row("conditioning", OK, f"{inp.get('cond_entries')} entries"))

    # latents
    if "latent_shape" not in inp:
        rows.append(_row("latents", OK if local else UNKNOWN, "not connected",
                         "" if local else "connect the LATENT to check it"))
    elif backend == "RaylightModelParallel" and inp.get("tokens_divisible") is False:
        r = inp.get("ranks")
        rows.append(_row("latents", REFUSE, f"{inp.get('tokens')} latent tokens do not divide over {r} ranks",
                         f"change width/height/length so the token count is a multiple of {r}, or use {r - 1} "
                         f"GPUs" if r and r > 2 else "change width/height/length, or use LocalSingleGPU"))
    elif backend == "IndependentJobWorkers" and (inp.get("batch") or 1) < 2 and n >= 2:
        rows.append(_row("latents", WARN, "batch 1: one job unit only, the other GPUs stay idle",
                         "queue several seeds / takes, or tile the image (tile_refine)"))
    else:
        rows.append(_row("latents", OK, str(inp.get("latent_shape"))))

    # model patches
    if not m.get("present"):
        rows.append(_row("model_patches", UNKNOWN, "no MODEL connected", "connect the MODEL to the inspector"))
    else:
        dm_obj = [k for k in m.get("object_patches") or [] if k.startswith("diffusion_model")]
        if dm_obj and backend in ("RaylightModelParallel", "IndependentJobWorkers", "RemoteDistributedWorkers"):
            rows.append(_row("model_patches", REFUSE, f"object patches on the diffusion model "
                             f"({', '.join(dm_obj)}) cannot be reproduced on another device or process",
                             "remove the node that patches the model object, or use LocalSingleGPU"))
        elif backend == "RaylightModelParallel" and m.get("foreign_patches"):
            rows.append(_row("model_patches", REFUSE, "; ".join(m["foreign_patches"]),
                             "put C2C Multi-GPU Split last in the model chain, or remove the conflicting node"))
        elif m.get("patches_replace") or m.get("wrappers"):
            rows.append(_row("model_patches", WARN if not local else OK,
                             f"replace {m.get('patches_replace')} wrappers {m.get('wrappers')}",
                             "" if local else "these run on each device; check the result once on one GPU"))
        else:
            rows.append(_row("model_patches", OK, "none"))

    # quantization / precision
    q = m.get("quant")
    if q is None:
        rows.append(_row("quantization", UNKNOWN, "weight dtype not readable", "connect the MODEL to the inspector"))
    elif q in ("gguf", "int/fp4") and backend == "RaylightModelParallel":
        rows.append(_row("quantization", REFUSE, f"{q} weights: the per-rank rebuild supports only core "
                         f"safetensors weights", "load an fp16/bf16/fp8 safetensors model, or use "
                         "IndependentJobWorkers"))
    elif q == "fp8" and any(g.get("fp8") is False for g in gl):    # "fp8": inventory.fp8_smoke result when probed
        rows.append(_row("quantization", WARN, "fp8 weights on a GPU without fp8 compute: upcast per layer",
                         "expected slower; use fp16/bf16 weights on that GPU"))
    else:
        rows.append(_row("quantization", OK, q))
    if m.get("present"):
        dt = ", ".join(m.get("weight_dtypes") or []) or "unknown"
        rows.append(_row("precision", OK, f"weights {dt}; manual cast {m.get('manual_cast')}"))
    else:
        rows.append(_row("precision", UNKNOWN, "no MODEL connected", "connect the MODEL to the inspector"))

    # sampler
    s = facts.get("sampler") or {}
    if not s.get("name"):
        rows.append(_row("sampler", OK if local else UNKNOWN, "not given",
                         "" if local else "give the sampler name to check it"))
    elif s.get("outside_calc_cond") and backend == "RaylightModelParallel":
        rows.append(_row("sampler", WARN, f"{s['name']} calls the model outside calc_cond_batch",
                         "use euler / dpmpp_2m for the split pass"))
    else:
        rows.append(_row("sampler", OK, s["name"]))

    # devices
    rows.append(_devices_row(report, facts, backend, n))
    rows.append(_memory_row(report, m, backend, gl))
    assert [r["field"] for r in rows] == list(FIELDS), [r["field"] for r in rows]
    return rows


def _devices_row(report: dict, facts: dict, backend: str, n: int) -> dict:
    if backend == "LocalSingleGPU":
        return _row("devices", OK, f"{n} GPU(s) visible; one is used" if n else "CPU")
    if backend == "RemoteDistributedWorkers":
        workers = (report or {}).get("remote_workers") or []
        if not workers:
            return _row("devices", REFUSE, "no remote worker configured",
                        "add a worker with a token in Settings > C2C > Render farm, or use a local backend")
        good = [w for w in workers if w.get("auth") == "verified"]
        if not good:
            return _row("devices", REFUSE, "no remote worker has verified authentication (workers are never used "
                        "without it)", "set the worker's token and press Test connection")
        local_paths = [p for p in facts.get("paths") or [] if _looks_local(p)]
        if local_paths:
            return _row("devices", REFUSE, f"the job references local-only paths ({', '.join(local_paths[:3])})",
                        "upload the files to the farm storage or use model names instead of paths")
        return _row("devices", OK, f"{len(good)} authenticated worker(s)")
    if n < 2:
        return _row("devices", REFUSE, f"{n} CUDA GPU visible; {backend} needs 2 or more",
                    "use LocalSingleGPU here, or RemoteDistributedWorkers with an authenticated worker")
    if backend == "RaylightModelParallel":
        m = facts.get("model") or {}
        r = (facts.get("inputs") or {}).get("ranks") or n
        heads = m.get("heads")
        if heads and heads % r:
            return _row("devices", REFUSE, f"{heads} attention heads do not divide over {r} ranks",
                        f"use a GPU count that divides {heads} (e.g. {_divisor_below(heads, r)})")
        if _windows(report) and (facts.get("rank_backend") == "processes"):
            return _row("devices", REFUSE, "Windows has no multi-process collective backend",
                        "use the thread rank backend (default) or run on Linux")
        if facts.get("rank_backend") == "processes" and _backend_ok(report, "nccl") is False:
            return _row("devices", REFUSE, "NCCL is not usable (backend probe failed)",
                        "use the thread rank backend, or fix NCCL (see C2C GPU Inventory > backends)")
    return _row("devices", OK, f"{n} GPUs")


def _memory_row(report: dict, m: dict, backend: str, gl: List[dict]) -> dict:
    size = m.get("size_gb")
    if size is None:
        return _row("memory", UNKNOWN, "model size unknown", "connect the MODEL to the inspector")
    if backend == "RemoteDistributedWorkers":
        return _row("memory", UNKNOWN, "remote worker memory is checked by the worker at lease time",
                    "nothing to do here; the worker refuses a job it cannot fit")
    if not gl:
        return _row("memory", WARN if backend == "LocalSingleGPU" else REFUSE, "no CUDA GPU: CPU memory only",
                    "run on a CUDA machine")
    if backend == "IndependentJobWorkers":
        short = [g.get("index") for g in gl if _free_gb(g) is not None and _free_gb(g) < size + HEADROOM_GB]
        if len(short) == len(gl):
            return _row("memory", REFUSE, f"a full copy needs {size + HEADROOM_GB:.1f} GB; no GPU has that free",
                        "use an fp8 model, or RaylightModelParallel to split the model")
        if short:
            return _row("memory", WARN, f"GPU(s) {short} cannot hold a full copy; they get no work",
                        "free those GPUs or use an fp8 model")
    if backend == "RaylightModelParallel":
        return _row("memory", OK, f"each rank holds the full {size} GB weights (no sharding yet)")
    free = [_free_gb(g) for g in gl if _free_gb(g) is not None]
    if not free:
        return _row("memory", UNKNOWN, "free memory not measured", "run C2C GPU Inventory with the live snapshot")
    return _row("memory", OK, f"{size} GB model, {max(free):.1f} GB free")


def _divisor_below(heads: int, r: int) -> int:
    for k in range(r - 1, 0, -1):
        if heads % k == 0:
            return k
    return 1


def _looks_local(p: str) -> bool:
    s = str(p)
    return len(s) > 2 and (s[1] == ":" or s.startswith("/") or s.startswith("\\\\"))


def verdict(rows: List[dict]) -> str:
    st = {r["status"] for r in rows}
    return REFUSE if REFUSE in st else WARN if (WARN in st or UNKNOWN in st) else OK


def all_backends(report: dict, facts: dict) -> Dict[str, dict]:
    """Every backend's rows + verdict (the inspector's JSON)."""
    return {b: {"verdict": verdict(r), "rows": r} for b in BACKENDS for r in [matrix(report, facts, b)]}


# ── L9.82 slice 6: backend selector (pure; no node wiring - the node preset waits on owner Q1/Q2) ───────────────
# Preference when several backends pass: split across local GPUs first, then independent local workers, then
# Raylight, then remote workers; LocalSingleGPU is the fallback that always runs the job as it is.
PREFERENCE = ("LocalDevicePlacement", "IndependentJobWorkers", "RaylightModelParallel", "RemoteDistributedWorkers",
              "LocalSingleGPU")
_RANK = {OK: 0, WARN: 1, UNKNOWN: 1, REFUSE: 2}


def select_backend(report: dict, facts: dict, prefer: Optional[str] = None) -> dict:
    """Pick one backend from the matrix. Returns ``{"backend", "verdict", "reason", "fix", "table"}``.

    ``prefer`` (a name from BACKENDS, or "auto"/None) is honoured unless the matrix refuses it; then the result names
    the refused row and falls back (owner rule: no dead-end blocks). ``table`` lists every backend with its verdict
    and first non-ok row, in PREFERENCE order, so a caller can show why each one was or was not chosen."""
    res = all_backends(report, facts)
    table = []
    for b in PREFERENCE:
        rows = res[b]["rows"]
        first = next((r for r in rows if r["status"] == REFUSE), None) or next(
            (r for r in rows if r["status"] != OK), None)
        table.append({"backend": b, "verdict": res[b]["verdict"],
                      "field": first["field"] if first else "", "reason": first["reason"] if first else "",
                      "fix": first["fix"] if first else ""})
    by = {t["backend"]: t for t in table}
    if prefer and prefer != "auto" and prefer not in by:
        raise ValueError(f"unknown backend {prefer!r}; one of {', '.join(BACKENDS)} or 'auto'")
    if prefer and prefer != "auto" and by[prefer]["verdict"] != REFUSE:
        t = by[prefer]
        return {"backend": prefer, "verdict": t["verdict"], "reason": "requested", "fix": t["fix"], "table": table}
    best = min(table, key=lambda t: (_RANK.get(t["verdict"], 2), PREFERENCE.index(t["backend"])))
    if best["verdict"] == REFUSE:      # every backend refuses: report LocalSingleGPU's own reason, never a guess
        best = by["LocalSingleGPU"]
    reason = "auto: first passing backend in preference order"
    fix = best["fix"]
    if prefer and prefer != "auto":
        r = by[prefer]
        reason = f"{prefer} refused ({r['field']}: {r['reason']}); fell back to {best['backend']}"
        fix = r["fix"]
    return {"backend": best["backend"], "verdict": best["verdict"], "reason": reason, "fix": fix, "table": table}


__all__ = ["BACKENDS", "FIELDS", "inspect_model", "inspect_component", "inspect_inputs", "sampler_facts",
           "matrix", "verdict", "all_backends", "PREFERENCE", "select_backend"]
