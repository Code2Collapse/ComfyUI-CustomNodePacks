"""LoRA file report: model-level, weights only, CPU (L9.467 slice 1).

Pure module, no node registration. It answers "does this LoRA file actually reach the base model, and how large is the
change it makes?" without generating anything.

Key mapping is NOT re-implemented: it uses ComfyUI core ``comfy.lora.model_lora_keys_unet`` /
``model_lora_keys_clip`` to build the key map and ``comfy.lora.load_lora(..., log_missing=False)`` to decide which
LoRA keys are consumed. The base model is described by its state-dict KEYS (and shapes), read from a safetensors
header (no tensors loaded) or a JSON key list, wrapped in a small shim so the core functions run without loading the
model. Architecture-specific key maps (Flux, SD3, Wan, LTX, H3 ...) need ``model_class`` (a ``comfy.model_base`` class
name) and, for some, ``unet_config``; without it only the generic ``lora_unet_*`` / plain-key formats are mapped.

Maths per plain-LoRA module (up B: out x r, down A: r x in, scale as core applies it):
    core scale = alpha / r if the file stores ``.alpha``, else 1.0 (comfy/weight_adapter/lora.py calculate_weight).
    ||dW||_F = scale * ||B A||_F, with ||B A||_F^2 = tr((A A^T)(B^T B)) (r x r Gram matrices, BA never formed).
    singular values of B A from the r x r core R_B R_A^T (QR of B and A^T).
    effective rank = exp(entropy of sigma / sum sigma) (Roy & Vetterli 2007); stable rank = sum sigma^2 / max sigma^2.
DoRA, Tucker (lora_mid), reshape, LoHa, LoKr, GLoRA, OFT, BOFT and ``set`` patches are reported UNSUPPORTED_FORMAT:
the Gram shortcut does not hold for them and no plain-LoRA norm is given. ``diff`` patches are dense dW and are
measured directly.

"Overcooked" flags are HEURISTICS (configurable thresholds, no published source) and never enter the verdict.
"""
from __future__ import annotations

import json
import math
import re
import struct
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch

REPORT_SCHEMA = "c2c.lora_report/1"

# Verdicts, most severe first.
V_NONFINITE = "ERROR_NONFINITE"
V_SHAPE = "ERROR_SHAPE_MISMATCH"
V_UNMATCHED = "UNMATCHED_KEYS"
V_PARTIAL = "PARTIAL_MATCH"
V_DEAD = "NO_MEASURABLE_EFFECT"
V_UNSUPPORTED = "UNSUPPORTED_FORMAT_ONLY"
V_OK = "OK"
PROBLEM_VERDICTS = {V_NONFINITE, V_SHAPE, V_UNMATCHED, V_PARTIAL, V_DEAD, V_UNSUPPORTED}

_BLOCK_RE = re.compile(
    r"(?:^|\.)((?:blocks|layers|input_blocks|output_blocks|middle_block|double_blocks|single_blocks|"
    r"transformer_blocks|single_transformer_blocks|down_blocks|up_blocks|joint_blocks|resblocks)\.\d+)"
)


@dataclass
class Thresholds:
    dead_rel: float = 1e-4        # ||dW|| / ||W|| below this = dead (needs base weights)
    dead_abs: float = 1e-8        # ||dW|| below this = dead when no base weights are given
    overcook_rel: float = 0.1     # HEURISTIC, report only
    overcook_pct: float = 99.0    # HEURISTIC, report only: norm above this percentile of the file
    overcook_stable_rank: float = 1.5  # HEURISTIC: one direction dominates


# ---------------------------------------------------------------------------------------------------------------
# Base-model key sources (no tensors loaded)
# ---------------------------------------------------------------------------------------------------------------
def read_safetensors_header(path: str | Path) -> dict[str, tuple[int, ...]]:
    """Key -> shape from a safetensors header. Reads only the JSON header, never the tensor data."""
    with open(path, "rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: not a safetensors file (short header)")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > 256 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header length {n}")
        header = json.loads(fh.read(n).decode("utf-8"))
    return {k: tuple(int(d) for d in v.get("shape", [])) for k, v in header.items() if k != "__metadata__"}


def read_key_list(path: str | Path) -> dict[str, tuple[int, ...] | None]:
    """JSON key list: either ``["k1", ...]`` or ``{"k1": [shape], ...}`` (shape may be null)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "keys" in data and isinstance(data["keys"], (list, dict)):
        data = data["keys"]
    if isinstance(data, list):
        return {str(k): None for k in data}
    if isinstance(data, dict):
        return {str(k): (tuple(int(d) for d in v) if v is not None else None) for k, v in data.items()}
    raise ValueError(f"{path}: expected a JSON list or object of keys")


def load_key_source(path: str | Path) -> dict[str, tuple[int, ...] | None]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        return read_key_list(p)
    return read_safetensors_header(p)


def normalize_unet_keys(keys: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Bring checkpoint / diffusion-model-only keys to ComfyUI's ``diffusion_model.*`` form.

    Returns (normalized key -> shape, normalized key -> original key)."""
    if any(k.startswith("model.diffusion_model.") for k in keys):
        pick = {k[len("model."):]: k for k in keys if k.startswith("model.diffusion_model.")}
    elif any(k.startswith("diffusion_model.") for k in keys):
        pick = {k: k for k in keys if k.startswith("diffusion_model.")}
    else:
        pick = {"diffusion_model." + k: k for k in keys}
    return {n: keys[o] for n, o in pick.items()}, pick


# ---------------------------------------------------------------------------------------------------------------
# Shim model so core key-map functions run on keys only
# ---------------------------------------------------------------------------------------------------------------
def _shim_model(shapes: dict[str, Any], model_class: str | None, unet_config: dict | None):
    import comfy.model_base as mb

    base = object
    if model_class:
        base = getattr(mb, model_class, None)
        if not isinstance(base, type):
            raise ValueError(f"unknown comfy.model_base class {model_class!r}")
    sd = {k: types.SimpleNamespace(shape=torch.Size(v) if v is not None else torch.Size([])) for k, v in shapes.items()}
    cfg = types.SimpleNamespace(unet_config=dict(unet_config or {}))
    shim_cls = type("_C2CKeyShim", (base,), {"state_dict": lambda self, *a, **k: sd, "model_config": cfg})
    return object.__new__(shim_cls)


def build_key_map(unet_shapes: dict[str, Any] | None = None, clip_shapes: dict[str, Any] | None = None,
                  model_class: str | None = None, unet_config: dict | None = None) -> dict[str, Any]:
    import comfy.lora as cl

    key_map: dict[str, Any] = {}
    if unet_shapes:
        cl.model_lora_keys_unet(_shim_model(unet_shapes, model_class, unet_config), key_map)
    if clip_shapes:
        cl.model_lora_keys_clip(_shim_model(clip_shapes, None, None), key_map)
    return key_map


class _RecordingDict(dict):
    """Records which keys core ``load_lora`` actually reads (= consumed keys)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.read: set[str] = set()

    def __getitem__(self, key):
        v = super().__getitem__(key)
        self.read.add(key)
        return v

    def get(self, key, default=None):
        if key in self:
            self.read.add(key)
        return super().get(key, default)


# ---------------------------------------------------------------------------------------------------------------
# Maths
# ---------------------------------------------------------------------------------------------------------------
def lowrank_stats(up: torch.Tensor, down: torch.Tensor, scale: float) -> dict[str, float]:
    """Norm and spectrum of scale * up @ down without forming the product."""
    B = up.reshape(up.shape[0], -1).to(torch.float64)
    A = down.reshape(down.shape[0], -1).to(torch.float64)
    gram = torch.trace((A @ A.T) @ (B.T @ B)).clamp_min(0.0)
    fro = abs(scale) * math.sqrt(float(gram))
    _, rb = torch.linalg.qr(B)
    _, ra = torch.linalg.qr(A.T)
    sv = torch.linalg.svdvals(rb @ ra.T) * abs(scale)
    return {"fro": fro, **spectrum_stats(sv)}


def dense_stats(dw: torch.Tensor) -> dict[str, float]:
    m = dw.reshape(dw.shape[0], -1).to(torch.float64) if dw.ndim > 1 else dw.reshape(1, -1).to(torch.float64)
    sv = torch.linalg.svdvals(m)
    return {"fro": float(torch.linalg.norm(m)), **spectrum_stats(sv)}


def spectrum_stats(sv: torch.Tensor) -> dict[str, float]:
    sv = sv[sv > 0]
    if sv.numel() == 0:
        return {"sigma_max": 0.0, "effective_rank": 0.0, "stable_rank": 0.0}
    p = sv / sv.sum()
    ent = float(-(p * torch.log(p)).sum())
    return {"sigma_max": float(sv.max()), "effective_rank": math.exp(ent),
            "stable_rank": float((sv ** 2).sum() / sv.max() ** 2)}


def block_of(base_key: str) -> str:
    m = _BLOCK_RE.search(base_key)
    if m:
        return m.group(1)
    parts = base_key.split(".")
    return ".".join(parts[:2]) if len(parts) > 2 else parts[0]


def _nonfinite(t: torch.Tensor) -> int:
    if not (t.is_floating_point() or t.is_complex()):
        return 0
    return int((~torch.isfinite(t)).sum())


# ---------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class _Ctx:
    shapes: dict[str, Any]
    orig_names: dict[str, str]
    base_weights: Any = None
    thresholds: Thresholds = field(default_factory=Thresholds)


def _target_key(target) -> tuple[str, int | None]:
    """Core patch keys are a base key or (base key, (dim, offset, size)) for sliced weights."""
    if isinstance(target, tuple):
        sl = target[1] if len(target) > 1 else None
        size = int(sl[2]) if isinstance(sl, (tuple, list)) and len(sl) >= 3 else None
        return str(target[0]), size
    return str(target), None


def _base_norm(ctx: _Ctx, key: str, out_size: int | None) -> float | None:
    if ctx.base_weights is None:
        return None
    name = ctx.orig_names.get(key, key)
    try:
        w = ctx.base_weights.get_tensor(name)
    except Exception:
        return None
    if out_size is not None:
        w = w[:out_size]
    return float(torch.linalg.norm(w.to(torch.float64).reshape(-1)))


def _numel_tail(shape) -> int:
    n = 1
    for d in shape[1:]:
        n *= int(d)
    return n


def analyze_lora(lora_sd: dict[str, torch.Tensor], key_map: dict[str, Any], ctx: _Ctx,
                 lora_name: str = "<memory>") -> dict[str, Any]:
    import comfy.lora as cl
    import comfy.weight_adapter as wa

    rec = _RecordingDict(lora_sd)
    patches = cl.load_lora(rec, key_map, log_missing=False)
    consumed = set(rec.read)
    unmatched = sorted(k for k in lora_sd if k not in consumed)

    inverse: dict[Any, list[str]] = {}
    for lk, tgt in key_map.items():
        try:
            inverse.setdefault(tgt, []).append(lk)
        except TypeError:
            pass

    nonfinite_total = {k: _nonfinite(v) for k, v in lora_sd.items()}
    nonfinite_keys = sorted(k for k, n in nonfinite_total.items() if n)
    dtypes = sorted({str(v.dtype).replace("torch.", "") for v in lora_sd.values()})

    modules: list[dict[str, Any]] = []
    th = ctx.thresholds
    for target, patch in patches.items():
        base_key, out_size = _target_key(target)
        if isinstance(patch, tuple) and patch and patch[0] == "config":
            continue
        prefixes = [p for p in inverse.get(target, []) if any(k.startswith(p + ".") or k.startswith(p + "_lora.")
                                                               for k in consumed)]
        mod: dict[str, Any] = {"lora_prefix": prefixes[0] if prefixes else None, "base_key": base_key,
                               "block": block_of(base_key[len("diffusion_model."):] if base_key.startswith(
                                   "diffusion_model.") else base_key)}
        base_shape = ctx.shapes.get(base_key)
        mod["base_shape"] = list(base_shape) if base_shape else None
        if out_size is not None:
            mod["slice_out"] = out_size
        tensors: list[torch.Tensor] = []

        if isinstance(patch, wa.LoRAAdapter):
            up, down, alpha_raw, mid, dora, reshape = patch.weights
            tensors = [up, down] + [t for t in (mid, dora) if isinstance(t, torch.Tensor)]
            rank = int(down.shape[0])
            mod.update({"format": "lora", "rank": rank, "alpha": alpha_raw, "alpha_present": alpha_raw is not None,
                        "scale": (alpha_raw / rank) if alpha_raw is not None else 1.0,
                        "scale_if_alpha_eq_rank": 1.0, "dtype": str(up.dtype).replace("torch.", "")})
            # alpha missing: core uses 1.0; a trainer that meant alpha = rank also gives 1.0; alpha = 1 convention
            # would give 1/r. Report both so the user sees the ambiguity.
            if alpha_raw is None:
                mod["scale_if_alpha_eq_1"] = 1.0 / rank
            if dora is not None:
                mod["format"] = "dora"
            elif mid is not None:
                mod["format"] = "lora_tucker"
            elif reshape is not None:
                mod["format"] = "lora_reshape"
            exp_out, exp_in = int(up.shape[0]), _numel_tail(down.shape)
            if up.ndim > 2 and _numel_tail(up.shape) != rank:
                mod["format"] = "lora_conv_up_kernel"
        elif isinstance(patch, tuple) and patch and patch[0] == "diff":
            dw = patch[1][0]
            tensors = [dw]
            mod.update({"format": "diff", "dtype": str(dw.dtype).replace("torch.", "")})
            exp_out, exp_in = int(dw.shape[0]), _numel_tail(dw.shape) if dw.ndim > 1 else 1
        else:
            name = patch[0] if isinstance(patch, tuple) and patch else type(patch).__name__
            mod.update({"format": str(name).replace("Adapter", "").lower(), "status": "UNSUPPORTED_FORMAT"})
            modules.append(mod)
            continue

        nf = sum(_nonfinite(t) for t in tensors)
        if nf:
            mod.update({"status": "NONFINITE", "nonfinite": nf})
            modules.append(mod)
            continue

        if base_shape:
            b_out = out_size if out_size is not None else int(base_shape[0])
            b_in = _numel_tail(base_shape) if len(base_shape) > 1 else 1
            if (exp_out, exp_in) != (b_out, b_in):
                mod.update({"status": "SHAPE_MISMATCH", "lora_out_in": [exp_out, exp_in],
                            "base_out_in": [b_out, b_in]})
                modules.append(mod)
                continue

        if mod["format"] not in ("lora", "diff"):
            mod["status"] = "UNSUPPORTED_FORMAT"
            modules.append(mod)
            continue

        st = lowrank_stats(up, down, mod["scale"]) if mod["format"] == "lora" else dense_stats(dw)
        mod.update({"delta_fro": st["fro"], "sigma_max": st["sigma_max"],
                    "effective_rank": st["effective_rank"], "stable_rank": st["stable_rank"]})
        bn = _base_norm(ctx, base_key, out_size)
        if bn:
            mod["base_fro"] = bn
            mod["rel_change"] = st["fro"] / bn
            mod["dead"] = mod["rel_change"] < th.dead_rel
            mod["dead_basis"] = "relative"
        else:
            mod["dead"] = st["fro"] < th.dead_abs
            mod["dead_basis"] = "absolute"
        mod["status"] = "DEAD" if mod["dead"] else "OK"
        modules.append(mod)

    # Overcooked heuristic (report only, not in verdict)
    measured = [m for m in modules if "delta_fro" in m]
    if measured:
        norms = sorted(m["delta_fro"] for m in measured)
        idx = min(len(norms) - 1, max(0, int(math.ceil(th.overcook_pct / 100.0 * len(norms))) - 1))
        pct = norms[idx]
        for m in measured:
            reasons = []
            if m.get("rel_change", 0.0) > th.overcook_rel:
                reasons.append(f"rel_change>{th.overcook_rel}")
            if len(measured) >= 20 and m["delta_fro"] > pct:
                reasons.append(f"norm>p{th.overcook_pct:g}")
            if m["stable_rank"] and m["stable_rank"] < th.overcook_stable_rank and m["delta_fro"] >= pct:
                reasons.append("one_direction_dominates")
            if reasons:
                m["overcooked_heuristic"] = reasons

    counts: dict[str, int] = {}
    for m in modules:
        counts[m["status"]] = counts.get(m["status"], 0) + 1

    blocks: dict[str, dict[str, Any]] = {}
    for m in modules:
        b = blocks.setdefault(m["block"], {"modules": 0, "measured": 0, "dead": 0, "unsupported": 0,
                                           "sq_fro": 0.0, "max_rel_change": None})
        b["modules"] += 1
        if m["status"] == "UNSUPPORTED_FORMAT":
            b["unsupported"] += 1
        if "delta_fro" in m:
            b["measured"] += 1
            b["sq_fro"] += m["delta_fro"] ** 2
            b["dead"] += int(m["dead"])
            if "rel_change" in m:
                b["max_rel_change"] = max(b["max_rel_change"] or 0.0, m["rel_change"])
    for b in blocks.values():
        b["delta_fro"] = math.sqrt(b.pop("sq_fro"))

    n_tensor_keys = len(lora_sd)
    if nonfinite_keys:
        verdict = V_NONFINITE
    elif counts.get("SHAPE_MISMATCH"):
        verdict = V_SHAPE
    elif not modules:
        verdict = V_UNMATCHED
    elif unmatched:
        verdict = V_PARTIAL
    elif measured and all(m["dead"] for m in measured):
        verdict = V_DEAD
    elif not measured:
        verdict = V_UNSUPPORTED
    else:
        verdict = V_OK

    return {
        "schema": REPORT_SCHEMA,
        "lora": lora_name,
        "verdict": verdict,
        "unmatched_keys": {"count": len(unmatched), "of_total": n_tensor_keys, "keys": unmatched},
        "errors": {"nonfinite_keys": nonfinite_keys,
                   "nonfinite_values": int(sum(nonfinite_total.values())),
                   "shape_mismatch": [m for m in modules if m["status"] == "SHAPE_MISMATCH"]},
        "summary": {"modules": len(modules), "status_counts": counts, "dtypes": dtypes,
                    "key_map_size": len(key_map),
                    "total_delta_fro": math.sqrt(sum(m["delta_fro"] ** 2 for m in measured)),
                    "base_weights": ctx.base_weights is not None},
        "thresholds": {**th.__dict__, "note": "overcooked flags are heuristics, not part of the verdict"},
        "blocks": dict(sorted(blocks.items())),
        "modules": modules,
    }


def report_lora(lora: str | Path | dict[str, torch.Tensor], *, unet_keys: str | Path | dict | None = None,
                clip_keys: str | Path | dict | None = None, model_class: str | None = None,
                unet_config: dict | None = None, base_weights: str | Path | None = None,
                thresholds: Thresholds | None = None) -> dict[str, Any]:
    """Build the report. ``unet_keys`` / ``clip_keys``: a safetensors path (header only), a JSON key list path, or a
    dict key -> shape. ``base_weights``: optional safetensors with the real base weights (relative change; read one
    tensor at a time)."""
    if isinstance(lora, dict):
        lora_sd, name = lora, "<memory>"
    else:
        import safetensors.torch
        lora_sd, name = safetensors.torch.load_file(str(lora), device="cpu"), str(lora)

    def _src(s):
        if s is None:
            return None
        return dict(s) if isinstance(s, dict) else load_key_source(s)

    unet_raw, clip_raw = _src(unet_keys), _src(clip_keys)
    unet_shapes, orig = normalize_unet_keys(unet_raw) if unet_raw else ({}, {})
    shapes = dict(unet_shapes)
    if clip_raw:
        shapes.update(clip_raw)
        orig.update({k: k for k in clip_raw})
    key_map = build_key_map(unet_shapes, clip_raw, model_class, unet_config)

    handle = None
    if base_weights is not None:
        from safetensors import safe_open
        handle = safe_open(str(base_weights), framework="pt", device="cpu")
    ctx = _Ctx(shapes=shapes, orig_names=orig, base_weights=handle, thresholds=thresholds or Thresholds())
    return analyze_lora(lora_sd, key_map, ctx, lora_name=name)


# ---------------------------------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------------------------------
def _f(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def to_markdown(rep: dict[str, Any], top: int = 15) -> str:
    um = rep["unmatched_keys"]
    L = [f"# LoRA report: {rep['lora']}", ""]
    # Unmatched keys FIRST: the most common silent "LoRA does nothing" cause.
    if um["count"]:
        L.append(f"**UNMATCHED KEYS: {um['count']} of {um['of_total']} LoRA keys are not applied by ComfyUI.**")
        for k in um["keys"][:top]:
            L.append(f"- `{k}`")
        if um["count"] > top:
            L.append(f"- ... {um['count'] - top} more (see JSON)")
    else:
        L.append(f"Unmatched keys: 0 of {um['of_total']}.")
    L += ["", f"**Verdict: {rep['verdict']}**", ""]
    er = rep["errors"]
    if er["nonfinite_keys"]:
        L.append(f"- NaN/Inf: {er['nonfinite_values']} values in {len(er['nonfinite_keys'])} keys "
                 f"(e.g. `{er['nonfinite_keys'][0]}`). No score is given for those modules.")
    for m in er["shape_mismatch"][:top]:
        L.append(f"- SHAPE MISMATCH `{m['base_key']}`: LoRA out/in {m['lora_out_in']} vs base {m['base_out_in']}")
    s = rep["summary"]
    L += ["", f"Modules: {s['modules']} · status {s['status_counts']} · dtypes {', '.join(s['dtypes'])} · "
              f"total ||dW||_F {_f(s['total_delta_fro'])} · base weights {'yes' if s['base_weights'] else 'no'}", ""]
    if rep["blocks"]:
        L += ["## Per block", "", "| block | modules | dead | unsupported | ||dW||_F | max rel |",
              "|---|---|---|---|---|---|"]
        for b, v in rep["blocks"].items():
            L.append(f"| {b} | {v['modules']} | {v['dead']} | {v['unsupported']} | {_f(v['delta_fro'])} | "
                     f"{_f(v['max_rel_change'])} |")
    meas = sorted((m for m in rep["modules"] if "delta_fro" in m), key=lambda m: -m["delta_fro"])
    if meas:
        L += ["", f"## Top {min(top, len(meas))} modules by ||dW||_F", "",
              "| base key | fmt | rank | alpha | scale | ||dW||_F | rel | eff. rank | stable rank | status |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m in meas[:top]:
            L.append(f"| `{m['base_key']}` | {m['format']} | {_f(m.get('rank'))} | {_f(m.get('alpha'))} | "
                     f"{_f(m.get('scale'))} | {_f(m['delta_fro'])} | {_f(m.get('rel_change'))} | "
                     f"{_f(m['effective_rank'], 3)} | {_f(m['stable_rank'], 3)} | {m['status']} |")
    if any(m.get("format") == "lora" and not m.get("alpha_present") for m in rep["modules"]):
        L += ["", "Note: some modules store no `.alpha`. ComfyUI applies scale 1.0 (= alpha equal to rank); a "
                  "trainer that assumed alpha = 1 intended 1/rank (`scale_if_alpha_eq_1` in JSON)."]
    oc = [m for m in rep["modules"] if m.get("overcooked_heuristic")]
    if oc:
        L += ["", "## Overcooked (HEURISTIC, not in verdict)", ""]
        for m in oc[:top]:
            L.append(f"- `{m['base_key']}`: {', '.join(m['overcooked_heuristic'])}")
    return "\n".join(L) + "\n"


__all__ = ["Thresholds", "report_lora", "analyze_lora", "build_key_map", "read_safetensors_header",
           "read_key_list", "normalize_unet_keys", "lowrank_stats", "dense_stats", "to_markdown",
           "PROBLEM_VERDICTS", "REPORT_SCHEMA"]
