"""
workflow_doctor.py — v2.0 P2: static analysis of a ComfyUI workflow graph.

Runs a battery of deterministic checks against a serialized graph (the same
shape `app.graph.serialize()` produces in the frontend) and returns a list of
findings ranked by severity. The JS layer can then offer a one-click "Ask AI
to dig deeper" handoff to `/c2c/ai/stream` with feature="workflow_doctor".

Wire-format
-----------
POST /c2c/doctor/analyze
Body:
    {
        "workflow": { "nodes": [...], "links": [...] }   # LiteGraph serialize
    }
Reply:
    {
        "success": true,
        "data": {
            "summary": {"errors": int, "warnings": int, "infos": int,
                        "optimizations": int},
            "findings": [
                {
                    "id": "missing_input",
                    "severity": "error" | "warning" | "info" | "optimization",
                    # L9.83 S1, findings inside a subgraph only:
                    # "node_id": "7:5" (composite instance path),
                    # "graph_path": [7], "subgraph_id": "...", "subgraph_name": "..."
                    "node_id": 12,
                    "node_type": "KSampler",
                    "title": "Required input 'model' is not connected",
                    "detail": "...",
                    "fix_hint": "..."
                },
                ...
            ],
            "stats": {"nodes": 17, "links": 14, "checkpoints": 1, ...}
        }
    }

GET /c2c/doctor/rules
    Reply: list of {id, title, severity_default, description}.

The checks here are entirely offline / no-AI. They are the same kind of
checks a senior ComfyUI user does by eye: input wiring, sampler sanity,
model-family mismatches, CFG/steps/denoise extremes, orphans, cycles.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

log = logging.getLogger("MEC.workflow_doctor")

# -------------------------------------------------------------- rule catalog
RULES: List[Dict[str, str]] = [
    {"id": "missing_input",        "severity": "error",
     "title": "Required input is not connected",
     "description": "A node has a non-optional input slot with no incoming link."},
    {"id": "empty_text",           "severity": "warning",
     "title": "CLIPTextEncode has empty text",
     "description": "An empty prompt usually produces poor results — even an empty negative should be intentional."},
    {"id": "disabled_node",        "severity": "info",
     "title": "Node is muted/bypassed",
     "description": "LiteGraph mode 4 means the node is bypassed (its inputs pass straight through); mode 2 means "
                    "muted (it does not run). Downstream nodes may receive something other than they expect."},
    {"id": "duplicate_seed",       "severity": "warning",
     "title": "Multiple KSamplers share the same seed",
     "description": "Two or more samplers using the same fixed seed will produce identical noise — usually unintended."},
    {"id": "cfg_extreme",          "severity": "warning",
     "title": "KSampler cfg is outside the usable range",
     "description": "cfg < 1 or > 20 typically yields washed-out or burned outputs."},
    {"id": "steps_extreme",        "severity": "warning",
     "title": "KSampler steps is outside the usable range",
     "description": "steps < 4 (under-sampled) or > 150 (wasted compute) for typical samplers."},
    {"id": "denoise_zero",         "severity": "warning",
     "title": "KSampler denoise = 0",
     "description": "Zero denoise means the sampler passes the latent through unchanged."},
    {"id": "lora_stack_deep",      "severity": "info",
     "title": "Deep LoRA stack",
     "description": "More than 5 LoRA loaders chained — quality may degrade and load time grows."},
    {"id": "orphan_output",        "severity": "info",
     "title": "Output node has no upstream sampler",
     "description": "A SaveImage / PreviewImage is connected but no sampler feeds into it — output will be empty or pass-through."},
    {"id": "unconnected_terminal", "severity": "info",
     "title": "Sampler/Decoder has no consumer",
     "description": "A KSampler / VAEDecode produces output that nothing uses — wasted compute."},
    {"id": "checkpoint_mismatch",  "severity": "warning",
     "title": "Multiple checkpoint families in one graph",
     "description": "Mixing SDXL and SD1.5 components (CLIP / VAE / model) generally fails or produces noise."},
    {"id": "cycle",                "severity": "error",
     "title": "Graph contains a cycle",
     "description": "LiteGraph graphs must be acyclic; execution will fail or hang."},
    {"id": "empty_latent_size",    "severity": "warning",
     "title": "EmptyLatentImage dimensions are unusual",
     "description": "Width/height not a multiple of 8, or below 64, or above 4096."},
    {"id": "no_sampler",           "severity": "info",
     "title": "No sampler in graph",
     "description": "Workflow contains no KSampler/SamplerCustom — this may be intentional (pure I/O) but unusual."},
    # ---- v2 P8: mask-hygiene rules
    {"id": "temporal_gaussian_long_batch", "severity": "warning",
     "title": "Gaussian temporal smoothing on long batch",
     "description": "MaskTemporalMEC with temporal_mode=gaussian on >12-frame batch causes mask drag/smearing on fast motion."},
    {"id": "sam3_no_neg_boxes", "severity": "info",
     "title": "SAM 3.1 used without negative bbox prompts",
     "description": "SAM 3.x benefits from negative bounding boxes to exclude false positives — consider supplying input_boxes_labels."},
    {"id": "video_inpaint_no_roto", "severity": "warning",
     "title": "Video inpaint without roto_quality",
     "description": "InpaintCropProMEC on multi-frame input should set roto_quality=True for crisp edges and laplacian-pyramid blending."},
    {"id": "vitmatte_manual_trimap", "severity": "info",
     "title": "ViTMatte with manual trimap mode",
     "description": "ViTMatte typically produces best results with trimap_mode=auto; manual trimaps may under/over-segment hair and fine edges."},
    {"id": "multiframe_integrity_disabled", "severity": "error",
     "title": "Mask integrity check disabled on multi-frame workflow",
     "description": "MaskRefineMEC on a multi-frame batch with enable_integrity_check=False loses silent-failure detection. Enable it or add MaskTemporalMEC."},
    # ---- v2 P0.5: deeper graph-shape rules
    {"id": "type_mismatch",        "severity": "warning",
     "title": "Wire connects mismatched types",
     "description": "A link declares a source type that differs from the destination input type. The engine may silently coerce or fail at runtime."},
    {"id": "vae_missing_for_decode", "severity": "error",
     "title": "VAE decoder has no VAE input",
     "description": "VAEDecode (or equivalent) is wired but its 'vae' socket is empty — execution will fail."},
    {"id": "lora_strength_sum",    "severity": "warning",
     "title": "Stacked LoRA strength sums above safe range",
     "description": "Summed strength_model across LoraLoader nodes exceeds 2.0. Quality typically degrades; consider reducing per-LoRA strength."},
    {"id": "sdxl_resolution_not_div64", "severity": "warning",
     "title": "SDXL latent dimension not divisible by 64",
     "description": "SDXL produces best results when width and height are multiples of 64."},
    {"id": "vae_unet_family_mismatch", "severity": "error",
     "title": "VAE model family differs from UNet/checkpoint family",
     "description": "Wiring an SDXL VAE to an SD1.5 UNet (or vice-versa) yields broken latents."},
    # ---- L9.83 S1: subgraph-aware checks
    {"id": "broken_subgraph_interface", "severity": "error",
     "title": "Broken subgraph interface",
     "description": "A subgraph instance points at a missing definition, or a link uses an interface slot "
                    "(subgraph input/output) or an inner node that does not exist."},
    {"id": "subgraph_unused_input", "severity": "optimization",
     "title": "Subgraph input is not used inside",
     "description": "A subgraph interface input is not wired to any node inside the subgraph; "
                    "remove it to simplify the interface."},
    {"id": "vault_protected", "severity": "info",
     "title": "Protected (Vault), not analysed",
     "description": "C2C Vault contents are never read by the Doctor."},
    # ---- L9.83 S3: dependency checks (server-side truth: NODE_CLASS_MAPPINGS, INPUT_TYPES, folder_paths)
    {"id": "missing_node_type", "severity": "error",
     "title": "Node type is not installed",
     "description": "The workflow uses a node class this server does not know (custom node pack missing or failed to import)."},
    {"id": "missing_model", "severity": "error",
     "title": "Model file not found",
     "description": "A model selector (checkpoint, LoRA, VAE, encoder, ...) names a file that is not in its model folder."},
    {"id": "missing_executable", "severity": "error",
     "title": "Required program not found",
     "description": "A node needs an external program (e.g. ffmpeg) that is not on PATH or configured."},
    # ---- L9.83 S7: resource + output rules (static; memory figures are estimates, never measurements)
    {"id": "duplicate_model_load", "severity": "optimization",
     "title": "Same model loaded twice",
     "description": "Two active loader nodes of the same type load the same file with the same settings; "
                    "wire one loader to both consumers to save memory and load time."},
    {"id": "large_decode_estimate", "severity": "info",
     "title": "Large decoded batch (estimate)",
     "description": "Width x height x frames of an empty latent implies a large decoded IMAGE tensor "
                    "(float32 RGB estimate, excludes model weights and activations)."},
    {"id": "duplicate_output_prefix", "severity": "info",
     "title": "Two outputs share a filename prefix",
     "description": "Two active save nodes write with the same filename_prefix, so their files interleave "
                    "in one numbered sequence."},
    {"id": "rule_provider_failed", "severity": "info",
     "title": "A pack's Doctor rules could not run",
     "description": "A registered rule provider raised an error; its checks were skipped for this graph level. "
                    "The other checks are unaffected."},
]

_RULES_BY_ID = {r["id"]: r for r in RULES}
_SEVERITIES = ("error", "warning", "info", "optimization")

# ------------------------------------------------- L9.83 S8: pack rule providers
# A pack adds its own static checks without touching this file:
#     register_rules("minimax_h3", [{"id": "h3_off_grid", "severity": "warning", "title": ..., "description": ...}],
#                    check)
# check(nodes, links) gets deep copies of ONE graph level (root or one subgraph definition; vault-protected nodes are
# never passed) and returns finding dicts {"id", "node_id", "node_type", "detail", "fix_hint", "fix"?}. Only ids the
# provider registered are accepted. A provider that raises yields one rule_provider_failed info finding.
_PROVIDERS: Dict[str, Dict[str, Any]] = {}
_BUILTIN_RULE_IDS = frozenset(_RULES_BY_ID)


def register_rules(provider_id: str, rules: List[Dict[str, Any]], check: Any) -> None:
    """Register (or replace) a pack's rules. Raises ValueError on a bad rule or an id another provider owns."""
    if not isinstance(provider_id, str) or not provider_id.strip():
        raise ValueError("provider_id must be a non-empty string")
    if not callable(check):
        raise ValueError(f"{provider_id}: check must be callable")
    clean: List[Dict[str, str]] = []
    for r in rules or []:
        if not isinstance(r, dict) or not isinstance(r.get("id"), str) or not r["id"]:
            raise ValueError(f"{provider_id}: every rule needs a string id")
        if r.get("severity") not in _SEVERITIES:
            raise ValueError(f"{provider_id}: rule {r['id']} severity must be one of {_SEVERITIES}")
        owner = next((pid for pid, p in _PROVIDERS.items() if r["id"] in p["ids"]), None)
        if r["id"] in _BUILTIN_RULE_IDS or (owner is not None and owner != provider_id):
            raise ValueError(f"{provider_id}: rule id {r['id']} is already registered")
        clean.append({"id": r["id"], "severity": r["severity"], "title": str(r.get("title") or r["id"]),
                      "description": str(r.get("description") or ""), "provider": provider_id})
    if len({r["id"] for r in clean}) != len(clean):
        raise ValueError(f"{provider_id}: duplicate rule ids")
    unregister_rules(provider_id)
    _PROVIDERS[provider_id] = {"ids": frozenset(r["id"] for r in clean), "check": check}
    for r in clean:
        RULES.append(r)
        _RULES_BY_ID[r["id"]] = r


def unregister_rules(provider_id: str) -> bool:
    p = _PROVIDERS.pop(provider_id, None)
    if p is None:
        return False
    RULES[:] = [r for r in RULES if r["id"] not in p["ids"]]
    for rid in p["ids"]:
        _RULES_BY_ID.pop(rid, None)
    return True


def _run_providers(nodes: List[Dict[str, Any]], links: List[Any]) -> List[Dict[str, Any]]:
    import copy
    out: List[Dict[str, Any]] = []
    for pid, p in list(_PROVIDERS.items()):
        try:
            raw = p["check"](copy.deepcopy(nodes), copy.deepcopy(links)) or []
        except Exception as e:  # noqa: BLE001
            log.warning("[workflow_doctor] rule provider %s failed: %s", pid, e)
            f = _finding("rule_provider_failed", detail=f"{pid}: {type(e).__name__}: {e}"[:300],
                         fix_hint="Report this to the pack that registered the rules.")
            f["provider"] = pid
            out.append(f)
            continue
        for r in raw:
            if not isinstance(r, dict) or r.get("id") not in p["ids"]:
                log.warning("[workflow_doctor] provider %s returned an unregistered finding: %r", pid,
                            r.get("id") if isinstance(r, dict) else type(r).__name__)
                continue
            fx = r.get("fix") if isinstance(r.get("fix"), dict) else None
            f = _finding(r["id"], node_id=r.get("node_id"), node_type=r.get("node_type"),
                         detail=str(r.get("detail") or ""), fix_hint=str(r.get("fix_hint") or ""), fix=fx)
            f["provider"] = pid
            out.append(f)
    return out


def _finding(rule_id: str, *, node_id: Optional[int] = None,
             node_type: Optional[str] = None, detail: str = "",
             fix_hint: str = "", severity_override: Optional[str] = None,
             title_override: Optional[str] = None,
             fix: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rule = _RULES_BY_ID[rule_id]
    out: Dict[str, Any] = {
        "id": rule_id,
        "severity": severity_override or rule["severity"],
        "title": title_override or rule["title"],
        "node_id": node_id,
        "node_type": node_type,
        "detail": detail,
        "fix_hint": fix_hint,
    }
    if fix is not None:
        out["fix"] = fix
    return out


# ------------------------------------------------------------ graph helpers
def _normalize_nodes(wf: Dict[str, Any]) -> List[Dict[str, Any]]:
    nodes = wf.get("nodes")
    if isinstance(nodes, list):
        return [n for n in nodes if isinstance(n, dict)]
    return []


def _normalize_links(wf: Dict[str, Any]) -> List[Tuple[int, int, int, int, int, str]]:
    """LiteGraph links are arrays: [link_id, src_node, src_slot, dst_node, dst_slot, type]."""
    out: List[Tuple[int, int, int, int, int, str]] = []
    for ln in wf.get("links", []) or []:
        if isinstance(ln, dict):  # subgraph definitions serialize links as objects
            ln = [ln.get("id"), ln.get("origin_id"), ln.get("origin_slot"),
                  ln.get("target_id"), ln.get("target_slot"), ln.get("type") or ""]
        if isinstance(ln, list) and len(ln) >= 5:
            try:
                out.append((int(ln[0]), int(ln[1]), int(ln[2]),
                            int(ln[3]), int(ln[4]),
                            str(ln[5]) if len(ln) > 5 else ""))
            except (TypeError, ValueError):
                continue
    return out


_WIDGET_LAYOUT_CACHE: Dict[str, List[str]] = {}


def _widget_layout_for(node_type: str) -> List[str]:
    """Return the positional widget-name layout for a node class, as it would
    appear in LiteGraph's `widgets_values` array.

    A widget is created for every primitive input (INT/FLOAT/STRING/BOOLEAN/COMBO).
    Slot-type inputs (IMAGE, MASK, LATENT, MODEL, CLIP, VAE, CONDITIONING, ...)
    do NOT consume a widgets_values slot. Some widgets (seed/INT with control,
    text/STRING multiline) emit an extra positional value — we handle the most
    common: seed → followed by `control_after_generate` string.
    """
    if node_type in _WIDGET_LAYOUT_CACHE:
        return _WIDGET_LAYOUT_CACHE[node_type]
    layout: List[str] = []
    try:
        from nodes import NODE_CLASS_MAPPINGS  # type: ignore
        cls = NODE_CLASS_MAPPINGS.get(node_type)
        if cls is not None:
            it = cls.INPUT_TYPES() if hasattr(cls, "INPUT_TYPES") else {}
            for section in ("required", "optional"):
                for name, spec in (it.get(section) or {}).items():
                    if not isinstance(spec, (list, tuple)) or not spec:
                        continue
                    t = spec[0]
                    # COMBO widget: first element is a list of choices
                    if isinstance(t, (list, tuple)):
                        layout.append(name)
                        continue
                    if t in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"):  # "COMBO" = V3 combo spec
                        layout.append(name)
                        # seed widgets emit a hidden control_after_generate slot
                        if t == "INT" and name in ("seed", "noise_seed"):
                            layout.append("control_after_generate")
    except Exception:  # noqa: BLE001
        pass
    _WIDGET_LAYOUT_CACHE[node_type] = layout
    return layout


def _widget_value(node: Dict[str, Any], name_hints: Iterable[str]) -> Any:
    """Look up a widget value by name. Robust against the three shapes we
    actually see in the wild:

      1. LiteGraph serialize(): `widgets_values` is a positional list; widget
         names are NOT included. We recover them from NODE_CLASS_MAPPINGS.
      2. API JSON (graphToPrompt): `inputs` is a dict of {name: value-or-link}.
      3. Legacy/test shape: node carries `widgets` metadata with names.
    """
    hints = list(name_hints)
    # (1) legacy `widgets`+`widgets_values` paired arrays
    widgets = node.get("widgets") or []
    values = node.get("widgets_values") or []
    if widgets and values and len(widgets) == len(values):
        for w, v in zip(widgets, values):
            if (w or {}).get("name", "") in hints:
                return v
    # (2) API-JSON `inputs` dict
    inputs = node.get("inputs")
    if isinstance(inputs, dict):
        for hint in hints:
            if hint in inputs:
                val = inputs[hint]
                # API-JSON puts links as [node_id, slot] lists — those aren't widget values
                if not isinstance(val, list):
                    return val
    # (3) positional via INPUT_TYPES layout
    if values:
        ntype = node.get("type") or ""
        layout = _widget_layout_for(ntype)
        for hint in hints:
            if hint in layout:
                idx = layout.index(hint)
                if idx < len(values):
                    return values[idx]
    return None


def _has_incoming_link(links: List[Tuple[int, int, int, int, int, str]],
                       dst_node: int, dst_slot: int) -> bool:
    for _, _, _, dn, ds, _ in links:
        if dn == dst_node and ds == dst_slot:
            return True
    return False


def _has_outgoing_link(links: List[Tuple[int, int, int, int, int, str]],
                       src_node: int) -> bool:
    for _, sn, _, _, _, _ in links:
        if sn == src_node:
            return True
    return False


def _detect_cycle(nodes: List[Dict[str, Any]],
                  links: List[Tuple[int, int, int, int, int, str]]) -> bool:
    adj: Dict[int, List[int]] = {}
    for n in nodes:
        adj.setdefault(int(n.get("id", -1)), [])
    for _, sn, _, dn, _, _ in links:
        adj.setdefault(sn, []).append(dn)
    WHITE, GRAY, BLACK = 0, 1, 2
    color: Dict[int, int] = {k: WHITE for k in adj}

    def dfs(u: int) -> bool:
        color[u] = GRAY
        for v in adj.get(u, ()):
            c = color.get(v, WHITE)
            if c == GRAY:
                return True
            if c == WHITE and dfs(v):
                return True
        color[u] = BLACK
        return False

    for k in list(adj.keys()):
        if color[k] == WHITE and dfs(k):
            return True
    return False


# --------------------------------------------------------- analyzer entry
_SAMPLER_TYPES = ("KSampler", "KSamplerAdvanced", "SamplerCustom",
                  "SamplerCustomAdvanced")
_OUTPUT_TYPES = ("SaveImage", "PreviewImage", "VHS_VideoCombine",
                 "SaveAnimatedWEBP", "SaveAnimatedPNG")
_CHECKPOINT_TYPES = ("CheckpointLoaderSimple", "CheckpointLoader",
                     "UNETLoader")


def _analyze_flat(workflow: Dict[str, Any]) -> Dict[str, Any]:
    """Run all static checks on ONE graph level (root or one subgraph definition)."""
    nodes = _normalize_nodes(workflow)
    links = _normalize_links(workflow)
    findings: List[Dict[str, Any]] = []

    # ---------- stats
    stats: Dict[str, Any] = {
        "nodes": len(nodes), "links": len(links),
        "checkpoints": 0, "samplers": 0, "loras": 0,
        "controlnets": 0, "outputs": 0,
    }

    # ---------- cycle
    if _detect_cycle(nodes, links):
        findings.append(_finding(
            "cycle",
            detail="The graph contains at least one cycle; ComfyUI cannot execute cyclic graphs.",
            fix_hint="Find the loop by toggling links and break it. Use Auto-Checkpoint to revert if needed."))

    # ---------- per-node checks
    sampler_seeds: Dict[int, List[int]] = {}
    checkpoint_families: List[str] = []
    has_sampler = False

    for n in nodes:
        nid = int(n.get("id", -1))
        ntype = str(n.get("type", "") or n.get("class_type", ""))
        if not ntype:
            continue

        # disabled
        if n.get("mode") == 4:
            findings.append(_finding(
                "disabled_node", node_id=nid, node_type=ntype,
                detail=f"Node {ntype} (id {nid}) is bypassed (mode 4).",
                fix_hint="Right-click the node and unmute if you want it to run.",
                fix={"kind": "set_mode", "node_id": nid, "value": 0,
                     "label": f"Unmute {ntype} #{nid}"}))

        # missing required inputs — collapsed into ONE finding per node so a
        # freshly-added node with 8 unwired sockets emits 1 entry, not 8.
        _missing: list[tuple[str, str]] = []
        for slot_idx, inp in enumerate(n.get("inputs") or []):
            if not isinstance(inp, dict):
                continue
            if inp.get("link") is not None:
                continue
            # Heuristic: an input is "required" if it has no `widget` field
            # (widget-only inputs default to widget value, no link needed).
            if inp.get("widget") is not None:
                continue
            iname = inp.get("name", f"slot{slot_idx}")
            itype = str(inp.get("type", "?"))
            _missing.append((iname, itype))
        if _missing:
            if len(_missing) == 1:
                iname, itype = _missing[0]
                findings.append(_finding(
                    "missing_input", node_id=nid, node_type=ntype,
                    detail=f"{ntype}.{iname} has no incoming link.",
                    fix_hint=f"Connect a {itype} output into '{iname}'.",
                    title_override=f"Required input '{iname}' is not connected"))
            else:
                names = ", ".join(f"{n_}({t_})" for n_, t_ in _missing)
                findings.append(_finding(
                    "missing_input", node_id=nid, node_type=ntype,
                    detail=f"{ntype} has {len(_missing)} unconnected required inputs: {names}.",
                    fix_hint="Wire each listed input to a producer of the matching type.",
                    title_override=f"{len(_missing)} required inputs are not connected"))

        # CLIPTextEncode empty
        if ntype.startswith("CLIPTextEncode"):
            text = _widget_value(n, ("text",))
            if isinstance(text, list) and text:
                text = text[0]
            if not (isinstance(text, str) and text.strip()):
                findings.append(_finding(
                    "empty_text", node_id=nid, node_type=ntype,
                    detail="The prompt text widget is empty.",
                    fix_hint="Either enter a prompt or mute the node."))

        # KSampler sanity
        if ntype in _SAMPLER_TYPES:
            stats["samplers"] += 1
            has_sampler = True
            cfg = _widget_value(n, ("cfg",))
            steps = _widget_value(n, ("steps",))
            denoise = _widget_value(n, ("denoise",))
            seed = _widget_value(n, ("seed", "noise_seed"))
            if isinstance(cfg, (int, float)) and (cfg < 1 or cfg > 20):
                findings.append(_finding(
                    "cfg_extreme", node_id=nid, node_type=ntype,
                    detail=f"cfg = {cfg}",
                    fix_hint="Try cfg between 4 and 9 for most samplers.",
                    fix={"kind": "set_widget", "node_id": nid,
                         "widget": "cfg", "value": 7.0,
                         "label": f"Set cfg=7.0 on {ntype} #{nid}"}))
            if isinstance(steps, int) and (steps < 4 or steps > 150):
                findings.append(_finding(
                    "steps_extreme", node_id=nid, node_type=ntype,
                    detail=f"steps = {steps}",
                    fix_hint="Try 20–40 steps for most samplers.",
                    fix={"kind": "set_widget", "node_id": nid,
                         "widget": "steps", "value": 25,
                         "label": f"Set steps=25 on {ntype} #{nid}"}))
            if isinstance(denoise, (int, float)) and denoise == 0:
                findings.append(_finding(
                    "denoise_zero", node_id=nid, node_type=ntype,
                    detail="denoise = 0 will pass the latent through unchanged.",
                    fix_hint="Set denoise > 0 (1.0 for txt2img, ~0.6 for img2img refine).",
                    fix={"kind": "set_widget", "node_id": nid,
                         "widget": "denoise", "value": 1.0,
                         "label": f"Set denoise=1.0 on {ntype} #{nid}"}))
            if isinstance(seed, int) and seed >= 0:
                sampler_seeds.setdefault(seed, []).append(nid)

            if not _has_outgoing_link(links, nid):
                findings.append(_finding(
                    "unconnected_terminal", node_id=nid, node_type=ntype,
                    detail=f"{ntype} (id {nid}) output is not connected.",
                    fix_hint="Pipe its LATENT into VAEDecode → SaveImage / PreviewImage."))

        # LoRA / ControlNet / Checkpoint stats
        if ntype.startswith("LoraLoader"):
            stats["loras"] += 1
        if ntype.startswith("ControlNet") or "ControlNet" in ntype:
            stats["controlnets"] += 1
        if ntype in _CHECKPOINT_TYPES:
            stats["checkpoints"] += 1
            ckpt = _widget_value(n, ("ckpt_name", "unet_name"))
            if isinstance(ckpt, str):
                fam = _guess_family(ckpt)
                if fam:
                    checkpoint_families.append(fam)

        # EmptyLatentImage size
        if ntype == "EmptyLatentImage":
            w = _widget_value(n, ("width",))
            h = _widget_value(n, ("height",))
            bad = []
            fix_changes: List[Dict[str, Any]] = []
            for axis, val in (("width", w), ("height", h)):
                if isinstance(val, int):
                    if val < 64 or val > 4096 or val % 8 != 0:
                        bad.append(f"{axis}={val}")
                        clamped = max(64, min(4096, val))
                        rounded = max(64, ((clamped + 4) // 8) * 8)
                        if rounded != val:
                            fix_changes.append({"widget": axis, "value": rounded})
            if bad:
                fix_payload = None
                if fix_changes:
                    pretty = ", ".join(f"{c['widget']}={c['value']}" for c in fix_changes)
                    fix_payload = {
                        "kind": "set_widget_many", "node_id": nid,
                        "changes": fix_changes,
                        "label": f"Round latent size to {pretty} on #{nid}",
                    }
                findings.append(_finding(
                    "empty_latent_size", node_id=nid, node_type=ntype,
                    detail="Unusual latent size: " + ", ".join(bad),
                    fix_hint="Use multiples of 8 between 64 and 4096.",
                    fix=fix_payload))

        if ntype in _OUTPUT_TYPES:
            stats["outputs"] += 1

        # ---------- v2 P8: mask-hygiene rules ----------
        # Detect whether this is a multi-frame / video workflow once.
        # We approximate "video / multi-frame" by checking known video loaders
        # OR EmptyLatentImage batch_size > 1.
        # (Computed lazily below — see _is_multiframe_graph.)

        # Rule 1: gaussian temporal smoothing on long batches
        if ntype == "MaskTemporalMEC":
            tmode = _widget_value(n, ("temporal_mode",))
            if tmode == "gaussian" and _approx_batch_size(nodes) > 12:
                findings.append(_finding(
                    "temporal_gaussian_long_batch", node_id=nid, node_type=ntype,
                    detail=f"MaskTemporalMEC temporal_mode=gaussian with approx batch>{12}.",
                    fix_hint="Switch temporal_mode to 'raft_flow' for motion-preserving stabilization."))

        # Rule 2: SAM 3.1 without negative bbox prompts
        if ntype in ("UnifiedSegmentation",) or "SAM3" in ntype:
            seg_mode = _widget_value(n, ("model_name", "model", "seg_model", "segmenter"))
            uses_sam3 = isinstance(seg_mode, str) and ("sam3" in seg_mode.lower() or "sam 3" in seg_mode.lower())
            if uses_sam3 or "SAM3" in ntype:
                neg_slot_names = ("neg_bbox_json", "input_boxes_labels", "negative_bbox")
                has_neg = False
                for inp in n.get("inputs") or []:
                    if isinstance(inp, dict) and inp.get("name") in neg_slot_names and inp.get("link") is not None:
                        has_neg = True
                        break
                wv = _widget_value(n, neg_slot_names)
                if isinstance(wv, str) and wv.strip():
                    has_neg = True
                if not has_neg:
                    findings.append(_finding(
                        "sam3_no_neg_boxes", node_id=nid, node_type=ntype,
                        detail="SAM 3.x detected without negative bbox prompts (neg_bbox_json).",
                        fix_hint="Set neg_bbox_json to a [x1,y1,x2,y2] around regions that should be excluded."))

        # Rule 3: video inpaint without roto_quality
        if ntype == "InpaintCropProMEC":
            roto = _widget_value(n, ("roto_quality",))
            if _approx_batch_size(nodes) > 1 and roto is not True:
                findings.append(_finding(
                    "video_inpaint_no_roto", node_id=nid, node_type=ntype,
                    detail="InpaintCropProMEC running on a multi-frame batch with roto_quality=False.",
                    fix_hint="Enable roto_quality=True for crisp 1-px erosion + laplacian-pyramid blending."))

        # Rule 4: ViTMatte-capable node with non-auto trimap, OR MaskMattingMEC
        # using a vitmatte backend without a subject_preset tuned for it.
        if "ViTMatte" in ntype or "VitMatte" in ntype:
            tri = _widget_value(n, ("trimap_mode", "trimap"))
            if isinstance(tri, str) and tri.lower() not in ("auto", ""):
                findings.append(_finding(
                    "vitmatte_manual_trimap", node_id=nid, node_type=ntype,
                    detail=f"trimap_mode='{tri}' (not 'auto') for a ViTMatte-capable node.",
                    fix_hint="Set trimap_mode='auto' unless you have a verified hand-painted trimap."))
        if ntype == "MaskMattingMEC":
            matter = _widget_value(n, ("matter",))
            subj = _widget_value(n, ("subject_preset", "preset"))
            if (isinstance(matter, str) and "vitmatte" in matter.lower() and
                    isinstance(subj, str) and subj.lower() in ("general", "none", "")):
                findings.append(_finding(
                    "vitmatte_manual_trimap", node_id=nid, node_type=ntype,
                    detail=f"matter='{matter}' with subject_preset='{subj}'.",
                    title_override="ViTMatte backend without a tuned subject preset",
                    fix_hint="Pick subject_preset=hair / fur / hard_edge so the auto-trimap matches the subject."))

        # Rule 5: integrity disabled in multi-frame
        if ntype == "MaskRefineMEC":
            integrity = _widget_value(n, ("enable_integrity_check",))
            if _approx_batch_size(nodes) > 1 and integrity is False:
                findings.append(_finding(
                    "multiframe_integrity_disabled", node_id=nid, node_type=ntype,
                    detail="MaskRefineMEC on multi-frame batch with enable_integrity_check=False.",
                    fix_hint="Enable enable_integrity_check=True or add a MaskTemporalMEC node."))

    # ---------- duplicate seeds
    for seed, sampler_ids in sampler_seeds.items():
        if len(sampler_ids) > 1:
            findings.append(_finding(
                "duplicate_seed",
                detail=f"Seed {seed} is shared by samplers: {sorted(sampler_ids)}",
                fix_hint="Randomize one of them or use control_after_generate=randomize."))

    # ---------- v2 P0.5: deeper graph-shape checks
    findings.extend(_check_type_mismatch(nodes, links))
    findings.extend(_check_vae_missing_for_decode(nodes, links))
    findings.extend(_check_lora_strength_sum(nodes))
    findings.extend(_check_sdxl_resolution(nodes, checkpoint_families))
    findings.extend(_check_vae_unet_family(nodes, links))
    findings.extend(_check_resources_outputs(nodes))

    # ---------- LoRA stack depth
    if stats["loras"] > 5:
        findings.append(_finding(
            "lora_stack_deep",
            detail=f"{stats['loras']} LoRA loaders chained.",
            fix_hint="Consider merging LoRAs offline or trimming to the strongest 2–3."))

    # ---------- checkpoint family mismatch
    fams = set(f for f in checkpoint_families if f != "unknown")
    if len(fams) > 1:
        findings.append(_finding(
            "checkpoint_mismatch",
            detail=f"Multiple model families detected: {sorted(fams)}",
            fix_hint="Make sure each sampler uses a CLIP / VAE matching its checkpoint family."))

    # ---------- orphan outputs
    for n in nodes:
        ntype = str(n.get("type", "") or n.get("class_type", ""))
        if ntype not in _OUTPUT_TYPES:
            continue
        nid = int(n.get("id", -1))
        # Walk upstream BFS, look for any sampler.
        if not _upstream_has(nodes, links, nid, _SAMPLER_TYPES):
            findings.append(_finding(
                "orphan_output", node_id=nid, node_type=ntype,
                detail=f"{ntype} (id {nid}) has no upstream sampler.",
                fix_hint="Connect a KSampler → VAEDecode → this output node."))

    # ---------- no sampler at all
    if not has_sampler and nodes:
        findings.append(_finding(
            "no_sampler",
            detail="No sampler nodes in the graph.",
            fix_hint="Add a KSampler if you intended to generate an image."))

    # ---------- summary
    return {"summary": _summarize(findings), "findings": findings, "stats": stats}


def _summarize(findings: List[Dict[str, Any]]) -> Dict[str, int]:
    summary = {"errors": 0, "warnings": 0, "infos": 0, "optimizations": 0}
    for f in findings:
        s = f["severity"]
        if s == "error":
            summary["errors"] += 1
        elif s == "warning":
            summary["warnings"] += 1
        elif s == "optimization":
            summary["optimizations"] += 1
        else:
            summary["infos"] += 1
    return summary


# ------------------------------------------------- L9.83 S1: subgraph walk
_VAULT_TYPES = frozenset(("C2C_SecureSubgraph", "C2C_SecureSubgraphOutput",
                          "C2C_VaultLocked", "C2C_VaultSealed"))
_SG_INPUT_NODE = -10    # subgraph interface pseudo-nodes in definition links
_SG_OUTPUT_NODE = -20
# whole-workflow rules that are meaningless for one subgraph on its own
_ROOT_ONLY_RULES = frozenset(("no_sampler", "orphan_output"))
_MAX_SUBGRAPH_DEPTH = 32
_UUID_RE = None


def _looks_like_subgraph_ref(ntype: str) -> bool:
    global _UUID_RE
    if _UUID_RE is None:
        import re
        _UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
    return bool(_UUID_RE.match(ntype))


def _is_vault_node(n: Dict[str, Any]) -> bool:
    props = n.get("properties")
    if isinstance(props, dict) and "c2c_vault" in props:
        return True
    return str(n.get("type", "") or n.get("class_type", "")) in _VAULT_TYPES


def _is_vault_definition(d: Dict[str, Any]) -> bool:
    for key in ("extra", "properties"):
        v = d.get(key)
        if isinstance(v, dict) and "c2c_vault" in v:
            return True
    return False


def _collect_definitions(wf: Dict[str, Any], out: Dict[str, Dict[str, Any]], depth: int = 0) -> None:
    defs = wf.get("definitions")
    if depth > _MAX_SUBGRAPH_DEPTH or not isinstance(defs, dict):
        return
    for d in defs.get("subgraphs") or []:
        if isinstance(d, dict) and d.get("id") is not None and str(d["id"]) not in out:
            out[str(d["id"])] = d
            _collect_definitions(d, out, depth + 1)


def _vault_finding(n: Dict[str, Any], node_id: Any) -> Dict[str, Any]:
    # type and id only: no widget, property or payload of the vault is read
    ntype = str(n.get("type", "") or n.get("class_type", ""))
    return _finding("vault_protected", node_id=node_id, node_type=ntype,
                    detail="C2C Vault: protected, not analysed.",
                    fix_hint="Open the vault (with its password) to edit what is inside.")


def _check_interface(defn: Dict[str, Any], nodes: List[Dict[str, Any]],
                     links: List[Tuple[int, int, int, int, int, str]], name: str
                     ) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    n_in = len(defn.get("inputs") or [])
    n_out = len(defn.get("outputs") or [])
    ids = {int(n.get("id", -1)) for n in nodes}
    used_inputs = set()
    for lid, sn, ss, dn, ds, _t in links:
        problems = []
        if sn == _SG_INPUT_NODE:
            if ss >= n_in:
                problems.append(f"link #{lid} reads subgraph input slot {ss}, but '{name}' has {n_in} input(s)")
            used_inputs.add(ss)
        elif sn not in ids:
            problems.append(f"link #{lid} starts at node #{sn}, which is not inside '{name}'")
        if dn == _SG_OUTPUT_NODE:
            if ds >= n_out:
                problems.append(f"link #{lid} writes subgraph output slot {ds}, but '{name}' has {n_out} output(s)")
        elif dn not in ids:
            problems.append(f"link #{lid} ends at node #{dn}, which is not inside '{name}'")
        for p in problems:
            out.append(_finding("broken_subgraph_interface", detail=p + ".",
                                fix_hint="Open the subgraph and re-wire or remove the broken link."))
    for i, sin in enumerate(defn.get("inputs") or []):
        if i in used_inputs:
            continue
        label = (sin or {}).get("label") or (sin or {}).get("name") or f"input {i}"
        out.append(_finding("subgraph_unused_input",
                            detail=f"Input '{label}' of subgraph '{name}' is not connected to anything inside.",
                            fix_hint="Remove the input from the subgraph interface, or wire it inside."))
    return out


def _check_instances(nodes: List[Dict[str, Any]], defs: Dict[str, Dict[str, Any]]
                     ) -> List[Dict[str, Any]]:
    """Instance-side interface checks at one graph level (node_id = local id)."""
    out: List[Dict[str, Any]] = []
    for n in nodes:
        ntype = str(n.get("type", "") or "")
        if _is_vault_node(n):
            continue
        nid = int(n.get("id", -1))
        defn = defs.get(ntype)
        if defn is None:
            if _looks_like_subgraph_ref(ntype):
                out.append(_finding(
                    "broken_subgraph_interface", node_id=nid, node_type=ntype,
                    detail=f"Node #{nid} is a subgraph instance, but its definition {ntype} is missing "
                           f"from the workflow.",
                    fix_hint="Re-import the subgraph or replace the node."))
            continue
        name = str(defn.get("name") or ntype)
        n_in = len(defn.get("inputs") or [])
        n_out = len(defn.get("outputs") or [])
        for i, inp in enumerate(n.get("inputs") or []):
            if i >= n_in and isinstance(inp, dict) and inp.get("link") is not None:
                out.append(_finding(
                    "broken_subgraph_interface", node_id=nid, node_type=name,
                    detail=f"Instance #{nid} has a wire into input {i} ('{inp.get('name', i)}'), "
                           f"but subgraph '{name}' declares {n_in} input(s).",
                    fix_hint="Remove the stale wire, or add the input back to the subgraph."))
        for j, o in enumerate(n.get("outputs") or []):
            if j >= n_out and isinstance(o, dict) and o.get("links"):
                out.append(_finding(
                    "broken_subgraph_interface", node_id=nid, node_type=name,
                    detail=f"Instance #{nid} has wires from output {j} ('{o.get('name', j)}'), "
                           f"but subgraph '{name}' declares {n_out} output(s).",
                    fix_hint="Remove the stale wire, or add the output back to the subgraph."))
    return out


def analyze(workflow: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run all static checks on the root graph and, recursively, inside every
    subgraph instance (L9.83 S1). Root findings keep their historic shape; a
    finding inside a subgraph carries a composite node_id ("7:5") and
    graph_path/subgraph_id/subgraph_name. Vault-protected nodes and
    definitions are never read."""
    defs: Dict[str, Dict[str, Any]] = {}
    _collect_definitions(workflow, defs)
    root_nodes = _normalize_nodes(workflow)
    dep = _DepContext(context)
    vault_root = [n for n in root_nodes if _is_vault_node(n)]
    if vault_root:
        workflow = {**workflow, "nodes": [n for n in root_nodes if not _is_vault_node(n)]}
    res = _analyze_flat(workflow)
    findings = res["findings"]
    stats = res["stats"]
    for n in vault_root:
        findings.append(_vault_finding(n, int(n.get("id", -1))))
    findings.extend(_check_dependencies([n for n in root_nodes if not _is_vault_node(n)], dep))
    findings.extend(_run_providers([n for n in root_nodes if not _is_vault_node(n)], _normalize_links(workflow)))
    if not defs:
        res["summary"] = _summarize(findings)
        return res

    findings.extend(_check_instances(root_nodes, defs))
    seen: set = set()
    sg_nodes = 0

    def walk(nodes: List[Dict[str, Any]], path: List[int], depth: int) -> None:
        nonlocal sg_nodes
        if depth > _MAX_SUBGRAPH_DEPTH:
            return
        for inst in nodes:
            ntype = str(inst.get("type", "") or "")
            defn = defs.get(ntype)
            if defn is None or _is_vault_node(inst):
                continue
            ipath = path + [int(inst.get("id", -1))]
            prefix = ":".join(str(p) for p in ipath)
            if _is_vault_definition(defn):
                if ntype not in seen:
                    seen.add(ntype)
                    findings.append(_vault_finding(inst, prefix if path else ipath[-1]))
                continue
            if ntype in seen:      # each definition is reported once (first instance)
                continue
            seen.add(ntype)
            name = str(defn.get("name") or ntype)
            inner_all = _normalize_nodes(defn)
            inner = [n for n in inner_all if not _is_vault_node(n)]
            sg_nodes += len(inner)
            inner_links = _normalize_links(defn)
            sub = _analyze_flat({"nodes": inner, "links": inner_links})
            local = [f for f in sub["findings"] if f["id"] not in _ROOT_ONLY_RULES]
            local.extend(_check_interface(defn, inner_all, inner_links, name))
            local.extend(_check_instances(inner, defs))
            local.extend(_check_dependencies(inner, dep))
            local.extend(_run_providers(inner, inner_links))
            for n in inner_all:
                if _is_vault_node(n):
                    local.append(_vault_finding(n, int(n.get("id", -1))))
            for f in local:
                nid = f.get("node_id")
                f["node_id"] = f"{prefix}:{nid}" if nid is not None else prefix
                if nid is None:
                    f["node_type"] = name
                f["graph_path"] = list(ipath)
                f["subgraph_id"] = ntype
                f["subgraph_name"] = name
                fx = f.get("fix")
                if isinstance(fx, dict) and fx.get("node_id") is not None:
                    # L9.83 S2: the fix targets the same composite id as the finding (a local id
                    # would hit the root node with that number)
                    f["fix"] = {**fx, "node_id": f["node_id"], "graph_path": list(ipath)}
                    # L9.83 S3: the label names the same composite id as the preview ("#7:8:5")
                    if nid is not None and isinstance(fx.get("label"), str):
                        f["fix"]["label"] = re.sub(rf"#{nid}(?![\d:])", f"#{f['node_id']}", fx["label"])
                findings.append(f)
            walk(inner, ipath, depth + 1)

    walk(_normalize_nodes(workflow), [], 0)
    stats["subgraphs"] = len(seen)
    stats["subgraph_nodes"] = sg_nodes
    res["summary"] = _summarize(findings)
    return res


# ----------------------------------------------------- v2 P0.5 rule checks
_GENERIC_TYPES = {"", "*", "any", "ANY"}
_VAE_DECODER_TYPES = ("VAEDecode", "VAEDecodeTiled", "VAEDecodeAudio")
_VAE_SOURCE_TYPES = ("VAELoader", "CheckpointLoaderSimple",
                     "CheckpointLoader", "UNETLoader")


def _check_type_mismatch(nodes: List[Dict[str, Any]],
                         links: List[Tuple[int, int, int, int, int, str]]
                         ) -> List[Dict[str, Any]]:
    """Flag links where the LiteGraph-declared types on both ends are concrete
    and differ. Skips wildcard, empty, or `any` types — those are legal."""
    by_id: Dict[int, Dict[str, Any]] = {int(n.get("id", -1)): n for n in nodes}
    out: List[Dict[str, Any]] = []
    seen_pairs: set[tuple[int, int, int, int]] = set()
    for _, sn, ss, dn, ds, link_type in links:
        src = by_id.get(sn)
        dst = by_id.get(dn)
        if not src or not dst:
            continue
        s_outs = src.get("outputs") or []
        d_ins = dst.get("inputs") or []
        if ss >= len(s_outs) or ds >= len(d_ins):
            continue
        s_type = str((s_outs[ss] or {}).get("type", "") or "")
        d_type = str((d_ins[ds] or {}).get("type", "") or "")
        if s_type in _GENERIC_TYPES or d_type in _GENERIC_TYPES:
            continue
        if s_type == d_type:
            continue
        key = (sn, ss, dn, ds)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        out.append(_finding(
            "type_mismatch", node_id=dn, node_type=str(dst.get("type", "")),
            detail=f"Wire #{sn}.{s_type} → #{dn}.{(d_ins[ds] or {}).get('name', ds)}({d_type})",
            fix_hint=f"Insert a converter between the two nodes, or pick a "
                     f"compatible source for the {d_type} input."))
    return out


def _check_vae_missing_for_decode(nodes: List[Dict[str, Any]],
                                  links: List[Tuple[int, int, int, int, int, str]]
                                  ) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for n in nodes:
        ntype = str(n.get("type", "") or n.get("class_type", ""))
        if ntype not in _VAE_DECODER_TYPES:
            continue
        nid = int(n.get("id", -1))
        # find the 'vae' input slot
        ins = n.get("inputs") or []
        vae_slot_idx = None
        for i, inp in enumerate(ins):
            if isinstance(inp, dict) and inp.get("name") == "vae":
                vae_slot_idx = i
                break
        if vae_slot_idx is None:
            continue
        if not _has_incoming_link(links, nid, vae_slot_idx):
            out.append(_finding(
                "vae_missing_for_decode", node_id=nid, node_type=ntype,
                detail=f"{ntype} #{nid} 'vae' input is empty.",
                fix_hint="Wire a VAELoader output or the VAE socket of your "
                         "CheckpointLoaderSimple into this node."))
    return out


def _check_lora_strength_sum(nodes: List[Dict[str, Any]]
                             ) -> List[Dict[str, Any]]:
    total = 0.0
    contributing_ids: List[int] = []
    for n in nodes:
        ntype = str(n.get("type", "") or n.get("class_type", ""))
        if not ntype.startswith("LoraLoader"):
            continue
        s = _widget_value(n, ("strength_model", "strength"))
        if isinstance(s, (int, float)):
            total += float(s)
            try:
                contributing_ids.append(int(n.get("id", -1)))
            except (TypeError, ValueError):
                pass
    if total <= 2.0 or not contributing_ids:
        return []
    return [_finding(
        "lora_strength_sum",
        detail=f"Sum of LoRA strength_model across {len(contributing_ids)} "
               f"loaders = {total:.2f} (ids {sorted(contributing_ids)}).",
        fix_hint="Reduce per-LoRA strength so the sum stays at or below 2.0.")]


def _check_sdxl_resolution(nodes: List[Dict[str, Any]],
                           checkpoint_families: List[str]
                           ) -> List[Dict[str, Any]]:
    if "sdxl" not in {f for f in checkpoint_families}:
        return []
    out: List[Dict[str, Any]] = []
    for n in nodes:
        ntype = str(n.get("type", "") or n.get("class_type", ""))
        if ntype != "EmptyLatentImage":
            continue
        nid = int(n.get("id", -1))
        w = _widget_value(n, ("width",))
        h = _widget_value(n, ("height",))
        bad = []
        changes: List[Dict[str, Any]] = []
        for axis, val in (("width", w), ("height", h)):
            if isinstance(val, int) and (val % 64 != 0):
                bad.append(f"{axis}={val}")
                clamped = max(64, min(4096, val))
                rounded = max(64, ((clamped + 32) // 64) * 64)
                if rounded != val:
                    changes.append({"widget": axis, "value": rounded})
        if bad:
            fix_payload = None
            if changes:
                pretty = ", ".join(f"{c['widget']}={c['value']}" for c in changes)
                fix_payload = {
                    "kind": "set_widget_many", "node_id": nid,
                    "changes": changes,
                    "label": f"Round to SDXL grid ({pretty}) on #{nid}",
                }
            out.append(_finding(
                "sdxl_resolution_not_div64", node_id=nid, node_type=ntype,
                detail=f"SDXL workflow with EmptyLatentImage dims not on 64-grid: {', '.join(bad)}.",
                fix_hint="SDXL expects width and height as multiples of 64 (e.g. 1024×1024, 832×1216).",
                fix=fix_payload))
    return out


def _check_vae_unet_family(nodes: List[Dict[str, Any]],
                           links: List[Tuple[int, int, int, int, int, str]]
                           ) -> List[Dict[str, Any]]:
    """For each VAEDecode whose VAE comes from a VAELoader, compare the
    VAELoader's vae_name family to the model family that produced the latent
    feeding the same decoder."""
    by_id: Dict[int, Dict[str, Any]] = {int(n.get("id", -1)): n for n in nodes}
    # Build dst → list of (slot_idx, src_node, src_slot) for fast lookup
    incoming: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for _, sn, ss, dn, ds, _ in links:
        incoming[(dn, ds)] = (sn, ss)
    out: List[Dict[str, Any]] = []
    seen_keys: set[tuple[int, int]] = set()
    for n in nodes:
        ntype = str(n.get("type", "") or n.get("class_type", ""))
        if ntype not in _VAE_DECODER_TYPES:
            continue
        nid = int(n.get("id", -1))
        ins = n.get("inputs") or []
        vae_slot = next((i for i, inp in enumerate(ins)
                         if isinstance(inp, dict) and inp.get("name") == "vae"), None)
        sam_slot = next((i for i, inp in enumerate(ins)
                         if isinstance(inp, dict) and inp.get("name") in ("samples", "latent")),
                        None)
        if vae_slot is None or sam_slot is None:
            continue
        vae_src = incoming.get((nid, vae_slot))
        sam_src = incoming.get((nid, sam_slot))
        if not vae_src or not sam_src:
            continue
        vae_fam = _trace_vae_family(by_id, incoming, vae_src[0])
        unet_fam = _trace_unet_family(by_id, incoming, sam_src[0])
        if vae_fam and unet_fam and vae_fam != "unknown" and unet_fam != "unknown":
            if vae_fam != unet_fam:
                key = (nid, vae_slot)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                out.append(_finding(
                    "vae_unet_family_mismatch", node_id=nid, node_type=ntype,
                    detail=f"{ntype} #{nid} mixes VAE family '{vae_fam}' with UNet family '{unet_fam}'.",
                    fix_hint=f"Use a {unet_fam} VAE (or swap the model to {vae_fam})."))
    return out


def _trace_vae_family(by_id: Dict[int, Dict[str, Any]],
                      incoming: Dict[Tuple[int, int], Tuple[int, int]],
                      start: int, _depth: int = 0) -> str:
    if _depth > 12:
        return "unknown"
    n = by_id.get(start)
    if not n:
        return "unknown"
    t = str(n.get("type", "") or n.get("class_type", ""))
    if t == "VAELoader":
        name = _widget_value(n, ("vae_name",))
        if isinstance(name, str):
            return _guess_family(name) or "unknown"
        return "unknown"
    if t in _CHECKPOINT_TYPES:
        name = _widget_value(n, ("ckpt_name", "unet_name"))
        if isinstance(name, str):
            return _guess_family(name) or "unknown"
        return "unknown"
    # Pass-through nodes: walk upstream via the first incoming link.
    ins = n.get("inputs") or []
    for i, _ in enumerate(ins):
        src = incoming.get((start, i))
        if src:
            fam = _trace_vae_family(by_id, incoming, src[0], _depth + 1)
            if fam and fam != "unknown":
                return fam
    return "unknown"


def _trace_unet_family(by_id: Dict[int, Dict[str, Any]],
                       incoming: Dict[Tuple[int, int], Tuple[int, int]],
                       start: int, _depth: int = 0) -> str:
    if _depth > 12:
        return "unknown"
    n = by_id.get(start)
    if not n:
        return "unknown"
    t = str(n.get("type", "") or n.get("class_type", ""))
    if t in _CHECKPOINT_TYPES:
        name = _widget_value(n, ("ckpt_name", "unet_name"))
        if isinstance(name, str):
            return _guess_family(name) or "unknown"
    # Walk upstream through samplers, conditioning nodes, etc.
    ins = n.get("inputs") or []
    for i, _ in enumerate(ins):
        src = incoming.get((start, i))
        if src:
            fam = _trace_unet_family(by_id, incoming, src[0], _depth + 1)
            if fam and fam != "unknown":
                return fam
    return "unknown"


# ------------------------------------------------------------ helpers
# ------------------------------------------------ L9.83 S7: resources + outputs
_LOADER_EXCLUDE_WORDS = ("lora",)       # LoRA loaders patch a model chain: same file twice can be intended
_LARGE_DECODE_BYTES = 4 * 1024 ** 3     # 4 GiB of float32 RGB frames
_EMPTY_LATENT_FRAMES = ("length", "num_frames", "frames", "video_frames")
_SAVE_PREFIX_WIDGET = "filename_prefix"


def _active(n: Dict[str, Any]) -> bool:
    return n.get("mode") not in (2, 4)    # 2 = muted, 4 = bypassed


def _named_widget(n: Dict[str, Any], name: str) -> Any:
    """Widget by name incl. dict widgets_values (VHS style); then the positional lookup."""
    wv = n.get("widgets_values")
    if isinstance(wv, dict):
        return wv.get(name)
    return _widget_value(n, (name,))


def _is_model_loader(n: Dict[str, Any]) -> bool:
    t = str(n.get("type") or "")
    tl = t.lower()
    if "loader" not in tl or any(w in tl for w in _LOADER_EXCLUDE_WORDS):
        return False
    wv = n.get("widgets_values")
    vals = list(wv.values()) if isinstance(wv, dict) else (wv if isinstance(wv, list) else [])
    return any(_looks_like_model_file(v) for v in vals)


def _int_or_none(v: Any) -> Optional[int]:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None


def _check_resources_outputs(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """S7 rules on ONE graph level. Read-only: no fix payloads that rewire links (only the reversible
    set_widget kind is offered, for a renamed output prefix)."""
    import json as _json
    out: List[Dict[str, Any]] = []
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for n in nodes:
        if _active(n) and _is_model_loader(n):
            try:
                key = str(n.get("type")) + "|" + _json.dumps(n.get("widgets_values"), sort_keys=True, default=str)
            except Exception:  # noqa: BLE001
                continue
            groups.setdefault(key, []).append(n)
    for grp in groups.values():
        if len(grp) < 2:
            continue
        ids = [int(n.get("id", -1)) for n in grp]
        files = [v for v in (grp[0].get("widgets_values") or []) if _looks_like_model_file(v)] \
            if isinstance(grp[0].get("widgets_values"), list) else \
            [v for v in grp[0]["widgets_values"].values() if _looks_like_model_file(v)]
        out.append(_finding(
            "duplicate_model_load", node_id=ids[1], node_type=str(grp[0].get("type")),
            detail=f"Nodes {ids} load {files[0] if files else 'the same file'} with identical settings.",
            fix_hint=f"Keep #{ids[0]} and connect its outputs to the consumers of the others."))

    for n in nodes:
        if not _active(n):
            continue
        w = _int_or_none(_named_widget(n, "width"))
        h = _int_or_none(_named_widget(n, "height"))
        if w is None or h is None or "latent" not in str(n.get("type") or "").lower():
            continue
        frames = _int_or_none(_named_widget(n, "batch_size")) or 1
        for k in _EMPTY_LATENT_FRAMES:
            f = _int_or_none(_named_widget(n, k))
            if f:
                frames *= f
                break
        est = w * h * 3 * 4 * frames
        if est >= _LARGE_DECODE_BYTES:
            nid = int(n.get("id", -1))
            out.append(_finding(
                "large_decode_estimate", node_id=nid, node_type=str(n.get("type")),
                detail=f"Estimate: {w}x{h} x {frames} frame(s) decode to about {est / 1024 ** 3:.1f} GiB "
                       "as float32 RGB (not measured; model weights and activations not included).",
                fix_hint="Decode in chunks (tiled / batched VAE decode) or lower the frame count or resolution."))

    savers: List[Tuple[Dict[str, Any], str]] = []
    for n in nodes:
        if not _active(n):
            continue
        t = str(n.get("type") or "")
        if "save" not in t.lower() and "combine" not in t.lower():
            continue
        prefix = _named_widget(n, _SAVE_PREFIX_WIDGET)
        if prefix is None and isinstance(n.get("widgets_values"), list) and t in _OUTPUT_TYPES \
                and n["widgets_values"] and isinstance(n["widgets_values"][0], str):
            prefix = n["widgets_values"][0]   # SaveImage-style: filename_prefix is the first widget
        if isinstance(prefix, str) and prefix:
            savers.append((n, prefix))
    used = {p for _, p in savers}     # every prefix in use; suggestions are added as they are made
    seen: Dict[str, int] = {}
    for n, prefix in savers:
        t = str(n.get("type") or "")
        nid = int(n.get("id", -1))
        if prefix not in seen:
            seen[prefix] = nid
            continue
        new, k = f"{prefix}_{nid}", 2
        while new in used:            # the suggestion must not collide with any prefix already in use
            new, k = f"{prefix}_{nid}_{k}", k + 1
        used.add(new)
        out.append(_finding(
            "duplicate_output_prefix", node_id=nid, node_type=t,
            detail=f"#{nid} and #{seen[prefix]} both save with filename_prefix '{prefix}'.",
            fix_hint=f"Give #{nid} its own prefix, e.g. '{new}'.",
            fix={"kind": "set_widget", "node_id": nid, "widget": _SAVE_PREFIX_WIDGET, "value": new,
                 "label": f"Set filename_prefix='{new}' on {t} #{nid}"}))
    return out


def _approx_batch_size(nodes: List[Dict[str, Any]]) -> int:
    """Heuristic batch-size for the graph. Looks at EmptyLatentImage.batch_size,
    VHS_LoadVideo.frame_load_cap, and any node with a 'batch_size' widget."""
    max_b = 1
    video_loader_types = ("VHS_LoadVideo", "VHS_LoadVideoPath", "LoadVideo")
    for n in nodes:
        ntype = str(n.get("type", "") or n.get("class_type", ""))
        bs = _widget_value(n, ("batch_size", "frame_load_cap"))
        if isinstance(bs, int) and bs > max_b:
            max_b = bs
        if ntype in video_loader_types:
            # If no widget value found, assume >1.
            if max_b == 1:
                max_b = 16
    return max_b


def _guess_family(ckpt_name: str) -> str:
    n = ckpt_name.lower()
    if "xl" in n or "sdxl" in n or "pony" in n or "illustrious" in n:
        return "sdxl"
    if "sd3" in n or "stable-diffusion-3" in n:
        return "sd3"
    if "flux" in n:
        return "flux"
    if "sd15" in n or "sd_15" in n or "v1-5" in n or "anyloraCheckpoint" in n:
        return "sd1.5"
    if "cascade" in n:
        return "cascade"
    if "wan" in n:
        return "wan"
    return "unknown"


def _upstream_has(nodes: List[Dict[str, Any]],
                  links: List[Tuple[int, int, int, int, int, str]],
                  start: int, type_set: Tuple[str, ...]) -> bool:
    by_id = {int(n.get("id", -1)): str(n.get("type", "") or n.get("class_type", ""))
             for n in nodes}
    # Build reverse adj: dst -> [src,...]
    rev: Dict[int, List[int]] = {}
    for _, sn, _, dn, _, _ in links:
        rev.setdefault(dn, []).append(sn)
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in rev.get(u, ()):
            if v in seen:
                continue
            if by_id.get(v, "") in type_set:
                return True
            seen.add(v)
            stack.append(v)
    return False


# ------------------------------------------------- L9.83 S3: dependency rules
# Frontend-only node types (never in NODE_CLASS_MAPPINGS). The client adds the virtual types it has
# registered (LiteGraph `isVirtualNode`) in body.client.virtual_types, so other packs' virtual nodes pass too.
_FRONTEND_ONLY_TYPES = frozenset(("Reroute", "Note", "MarkdownNote", "PrimitiveNode", "GroupNode"))
_MODEL_EXTS = (".safetensors", ".ckpt", ".pt", ".pt2", ".pth", ".bin", ".pkl", ".sft", ".gguf", ".onnx")
_MODEL_FOLDERS = ("checkpoints", "loras", "vae", "text_encoders", "clip", "diffusion_models", "unet",
                  "controlnet", "clip_vision", "upscale_models", "style_models", "gligen", "hypernetworks",
                  "embeddings", "photomaker", "model_patches", "audio_encoders", "vae_approx")
# node type -> programs it cannot run without. Packs add entries with register_executable_need().
_EXECUTABLE_NEEDS: Dict[str, Tuple[str, ...]] = {
    "VHS_VideoCombine": ("ffmpeg",),
    "VHS_LoadVideoFFmpeg": ("ffmpeg",),
    "VHS_LoadVideoFFmpegPath": ("ffmpeg",),
}
_EXE_PROBE_TTL = 300.0
_EXE_CACHE: Dict[str, Tuple[float, Optional[str]]] = {}


def register_executable_need(node_type: str, *programs: str) -> None:
    """Pack hook: declare that `node_type` cannot run without `programs` (looked up on PATH, cached)."""
    _EXECUTABLE_NEEDS[str(node_type)] = tuple(dict.fromkeys(_EXECUTABLE_NEEDS.get(node_type, ()) + programs))


def _probe_program(name: str) -> Optional[str]:
    """Cached (5 min) lookup; ffmpeg also honours C2C_FFMPEG / VHS_FORCE_FFMPEG_PATH and imageio-ffmpeg."""
    now = time.monotonic()
    hit = _EXE_CACHE.get(name)
    if hit is not None and now - hit[0] < _EXE_PROBE_TTL:
        return hit[1]
    found: Optional[str] = None
    if name == "ffmpeg":
        for env in ("C2C_FFMPEG", "VHS_FORCE_FFMPEG_PATH"):
            if os.environ.get(env):
                found = os.environ[env]
                break
    if found is None:
        found = shutil.which(name)
    if found is None and name == "ffmpeg":
        try:
            from imageio_ffmpeg import get_ffmpeg_exe  # type: ignore
            found = get_ffmpeg_exe()
        except Exception:  # noqa: BLE001 - not installed or its binary is missing
            found = None
    _EXE_CACHE[name] = (now, found)
    return found


def _class_mappings() -> Optional[Dict[str, Any]]:
    """Core's NODE_CLASS_MAPPINGS, or None when not running inside ComfyUI (then the
    missing-type and missing-model rules are skipped instead of guessing)."""
    import sys
    mod = sys.modules.get("nodes")
    if mod is None or not hasattr(mod, "init_extra_nodes"):   # CNP's own nodes/ package is not core
        return None
    m = getattr(mod, "NODE_CLASS_MAPPINGS", None)
    return m if isinstance(m, dict) else None


def _folder_paths() -> Any:
    try:
        import folder_paths  # type: ignore
        return folder_paths
    except Exception:  # noqa: BLE001
        return None


class _DepContext:
    """Per-analyze cache: class mappings, combo specs per class, folder file sets."""

    def __init__(self, client: Optional[Dict[str, Any]]):
        self.mappings = _class_mappings()
        self.fp = _folder_paths()
        vt = (client or {}).get("virtual_types") if isinstance(client, dict) else None
        self.virtual = set(_FRONTEND_ONLY_TYPES) | {str(t) for t in (vt or []) if isinstance(t, str)}
        self._combos: Dict[str, List[Tuple[str, List[str]]]] = {}
        self._folders: Optional[Dict[str, set]] = None

    def combos(self, ntype: str) -> List[Tuple[str, List[str]]]:
        if ntype in self._combos:
            return self._combos[ntype]
        out: List[Tuple[str, List[str]]] = []
        cls = (self.mappings or {}).get(ntype)
        try:
            it = cls.INPUT_TYPES() if cls is not None and hasattr(cls, "INPUT_TYPES") else {}
            for section in ("required", "optional"):
                for name, spec in ((it or {}).get(section) or {}).items():
                    if not isinstance(spec, (list, tuple)) or not spec:
                        continue
                    opts = None
                    if isinstance(spec[0], (list, tuple)):
                        opts = list(spec[0])
                    elif spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
                        opts = list(spec[1].get("options") or [])
                    if opts is not None:
                        out.append((name, [str(o) for o in opts]))
        except Exception:  # noqa: BLE001 - a broken INPUT_TYPES must not break the Doctor
            log.debug("[workflow_doctor] INPUT_TYPES failed for %s", ntype, exc_info=True)
        self._combos[ntype] = out
        return out

    def folder_of(self, options: List[str]) -> Optional[str]:
        """The model folder whose file list covers this combo's options (None if not a model combo)."""
        if self.fp is None or not options:
            return None
        if self._folders is None:
            self._folders = {}
            for f in _MODEL_FOLDERS:
                try:
                    self._folders[f] = set(self.fp.get_filename_list(f))
                except Exception:  # noqa: BLE001 - folder not registered in this core
                    continue
        opts = set(options)
        best, score = None, 0
        for f, files in self._folders.items():
            hit = len(opts & files)
            if hit > score:
                best, score = f, hit
        return best if score and score * 2 >= len([o for o in opts if o.lower().endswith(_MODEL_EXTS)]) else None


def _looks_like_model_file(v: Any) -> bool:
    return isinstance(v, str) and v.lower().endswith(_MODEL_EXTS)


def _check_dependencies(nodes: List[Dict[str, Any]], ctx: "_DepContext") -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for n in nodes:
        ntype = str(n.get("type", "") or n.get("class_type", ""))
        if not ntype or _looks_like_subgraph_ref(ntype) or ntype in ctx.virtual:
            continue
        nid = int(n.get("id", -1))
        if n.get("mode") in (2, 4):          # muted / bypassed nodes do not run
            continue
        # --- missing node type
        if ctx.mappings is not None and ntype not in ctx.mappings:
            props = n.get("properties") if isinstance(n.get("properties"), dict) else {}
            pack = props.get("cnr_id") or props.get("aux_id")
            out.append(_finding(
                "missing_node_type", node_id=nid, node_type=ntype,
                detail=f"Node type '{ntype}' is not installed on this server"
                       + (f" (saved from pack '{pack}')." if pack else "."),
                fix_hint="Install the pack that provides it (ComfyUI-Manager: Install Missing Custom Nodes), "
                         "or check the server log for an import error."))
            continue
        # --- missing model file (per model combo widget)
        if ctx.mappings is not None:
            values = n.get("widgets_values")
            combos = dict(ctx.combos(ntype))
            if combos and values:
                if isinstance(values, dict):
                    pairs = list(values.items())
                else:
                    layout = _widget_layout_for(ntype)
                    pairs = list(zip(layout, values)) if isinstance(values, list) else []
                for name, val in pairs:
                    opts = combos.get(name)
                    if opts is None or not _looks_like_model_file(val) or val in opts:
                        continue
                    folder = ctx.folder_of(opts)
                    if folder is None and not any(_looks_like_model_file(o) for o in opts):
                        continue      # not a model selector
                    if folder and ctx.fp is not None:
                        try:
                            if ctx.fp.get_full_path(folder, val):
                                continue  # on disk, list just not refreshed
                        except Exception:  # noqa: BLE001
                            pass
                    base = re.split(r"[\\/]", val)[-1].lower()
                    same = [o for o in opts if re.split(r"[\\/]", o)[-1].lower() == base]
                    where = f"models/{folder}" if folder else "its model folder"
                    fix = None
                    if len(same) == 1:
                        fix = {"kind": "set_widget", "node_id": nid, "widget": name, "value": same[0],
                               "label": f"Use '{same[0]}' for {name} on {ntype} #{nid}"}
                    out.append(_finding(
                        "missing_model", node_id=nid, node_type=ntype,
                        detail=f"{name} = '{val}' is not in {where}"
                               + (f"; a file with the same name exists as '{same[0]}'." if fix else "."),
                        fix_hint=("Point it at the moved file." if fix else
                                  f"Download the file into {where}, or pick an installed one."),
                        fix=fix))
        # --- missing executable
        for prog in _EXECUTABLE_NEEDS.get(ntype, ()):
            if _probe_program(prog) is None:
                out.append(_finding(
                    "missing_executable", node_id=nid, node_type=ntype,
                    detail=f"{ntype} needs '{prog}', which is not on PATH"
                           + (" (nor C2C_FFMPEG / VHS_FORCE_FFMPEG_PATH / imageio-ffmpeg)." if prog == "ffmpeg" else "."),
                    fix_hint=f"Install {prog} and put it on PATH, then restart ComfyUI."))
    return out


# ------------------------------------------------------------ aiohttp routes
def register_routes(server: Any) -> None:
    try:
        from aiohttp import web
    except Exception as e:
        log.warning("[workflow_doctor] aiohttp unavailable: %s", e)
        return

    routes = server.routes

    @routes.post("/c2c/doctor/analyze")
    async def _analyze(req: "web.Request") -> "web.Response":
        try:
            body = await req.json()
        except Exception:
            body = {}
        wf = body.get("workflow") if isinstance(body, dict) else None
        if not isinstance(wf, dict):
            return web.json_response(
                {"success": False, "error": "missing_workflow"}, status=400)
        client = body.get("client") if isinstance(body.get("client"), dict) else None
        try:
            data = analyze(wf, client)
        except Exception as e:
            log.exception("[workflow_doctor] analyze failed")
            return web.json_response(
                {"success": False, "error": "analyze_failed", "message": str(e)},
                status=500)
        return web.json_response({"success": True, "data": data})

    @routes.get("/c2c/doctor/rules")
    async def _rules(_req: "web.Request") -> "web.Response":
        return web.json_response({"success": True, "data": RULES})

    registered = ["POST /c2c/doctor/analyze", "GET /c2c/doctor/rules"]
    try:  # L9.83 S6 change tracker; a failure here must not lose the routes above
        try:
            from .workflow_change_tracker import register_diff_route
        except ImportError:
            from workflow_change_tracker import register_diff_route  # type: ignore
        register_diff_route(routes)
        registered.append("POST /c2c/doctor/diff")
    except Exception as e:  # noqa: BLE001
        log.warning("[workflow_doctor] /c2c/doctor/diff not registered: %s", e)

    # the info line names only routes that really registered
    log.info("[workflow_doctor] Routes registered: %s", ", ".join(registered))


# L9.83 S8: CNP's own providers (guarded: a provider that fails to import changes nothing else)
try:
    from . import workflow_doctor_media as _wd_media  # type: ignore
except ImportError:
    try:
        import workflow_doctor_media as _wd_media  # type: ignore  # tests: nodes/ on sys.path
    except ImportError as _e:  # noqa: F841
        _wd_media = None
if _wd_media is not None:
    try:
        _wd_media.register(register_rules, _named_widget)
    except Exception as _e:  # noqa: BLE001
        log.warning("[workflow_doctor] media rules not registered: %s", _e)
