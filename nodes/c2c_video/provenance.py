"""Provenance sidecar for Save Video (C2C) - '<name>.provenance.json' next to the written file (agy idea #9).

What made this render, read from the queued graph (the API prompt) and the running process:
  * models / LoRAs named in the graph: folder kind, name as picked in the widget, size, SHA-256 (cached per file
    size + mtime for the life of the process; a '<model>.sha256' file beside the model is used when present);
  * every node's settings: numbers, booleans and combo choices (sampler, scheduler, dtype ...). Free text (prompts,
    paths, tokens) is NOT written - the workflow PNG (save_metadata) carries the full graph;
  * the node packs those nodes come from: folder name, version (pyproject.toml) and git commit (read from .git,
    no subprocess);
  * versions: ComfyUI core, frontend package, Python, torch, numpy, PyAV, OS family.

Never written: absolute paths (only the output file NAME and model names relative to their model folder), input
names that look like secrets (key / token / secret / password / auth / cookie / credential), environment
variables. Author: Code2Collapse. Apache-2.0.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import re
import sys
import time
from typing import Any

#: input names never copied (case-insensitive substring match)
SECRET_RE = re.compile(r"(api[_-]?key|apikey|token|secret|passw|auth|cookie|credential|private|totp|session)",
                       re.IGNORECASE)
MODEL_EXTS = {".ckpt", ".pt", ".pt2", ".bin", ".pth", ".safetensors", ".pkl", ".sft", ".gguf", ".onnx"}
#: folder kinds that hold models (others - custom_nodes, configs, input ... - are never searched)
_SKIP_FOLDERS = {"custom_nodes", "configs", "datasets", "classifiers", "diffusers"}
_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_CHUNK = 8 * 1024 * 1024


def sidecar_path(master_path: str, is_sequence: bool) -> str:
    """'<name>.provenance.json' next to a video file; '<folder>.provenance.json' beside an image-sequence folder."""
    if is_sequence:
        return str(master_path).rstrip("/\\") + ".provenance.json"
    return os.path.splitext(str(master_path))[0] + ".provenance.json"


def sha256_file(path: str) -> tuple[str | None, str]:
    """(hex digest or None, how). Cached per (real path, size, mtime_ns); a '<file>.sha256' next to it wins."""
    try:
        st = os.stat(path)
    except OSError as exc:
        return None, f"not readable ({exc.__class__.__name__})"
    key = (os.path.realpath(path), int(st.st_size), int(st.st_mtime_ns))
    if key in _HASH_CACHE:
        return _HASH_CACHE[key], "cached"
    side = path + ".sha256"
    try:
        if os.path.isfile(side) and os.stat(side).st_mtime_ns >= st.st_mtime_ns:
            with open(side, encoding="utf-8", errors="replace") as fh:
                tok = (fh.read(200).split() or [""])[0].lower()
            if re.fullmatch(r"[0-9a-f]{64}", tok):
                _HASH_CACHE[key] = tok
                return tok, "sidecar .sha256"
    except OSError:
        pass
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while True:
                b = fh.read(_CHUNK)
                if not b:
                    break
                h.update(b)
    except OSError as exc:
        return None, f"not readable ({exc.__class__.__name__})"
    _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key], "hashed"


def _folder_paths():
    try:
        import folder_paths  # type: ignore
        return folder_paths
    except Exception:  # noqa: BLE001 - outside ComfyUI
        return None


def _is_link(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[0], (str, int)) and isinstance(v[1], int)


def _resolve_model(name: str) -> tuple[str, str] | None:
    """(folder kind, full path) of a model file name picked in a widget, or None."""
    fp = _folder_paths()
    if fp is None or not isinstance(name, str) or os.path.splitext(name)[1].lower() not in MODEL_EXTS:
        return None
    if os.path.isabs(name):
        return None                        # a typed absolute path is a user path: never resolved, never written
    for kind in list(getattr(fp, "folder_names_and_paths", {}) or {}):
        if kind in _SKIP_FOLDERS:
            continue
        try:
            full = fp.get_full_path(kind, name)
        except Exception:  # noqa: BLE001
            full = None
        if full and os.path.isfile(full):
            return kind, full
    return None


def _node_classes() -> dict:
    core = sys.modules.get("nodes")          # ComfyUI's own nodes.py, already loaded by the server (never imported here)
    reg = getattr(core, "NODE_CLASS_MAPPINGS", None)
    return dict(reg) if isinstance(reg, dict) else {}


def _combo_inputs(cls: Any) -> set[str]:
    """Names of the class's combo (list) inputs - their chosen values are settings, not free text."""
    out: set[str] = set()
    try:
        spec = cls.INPUT_TYPES()
    except Exception:  # noqa: BLE001 - a node whose INPUT_TYPES fails just reports numbers
        return out
    for group in ("required", "optional"):
        for k, s in ((spec or {}).get(group) or {}).items():
            t = s[0] if isinstance(s, (list, tuple)) and s else None
            if isinstance(t, (list, tuple)) or t == "COMBO":
                out.add(str(k))
    return out


def _safe_combo_value(v: str) -> bool:
    """A combo choice is written unless it names a file or a path (image / video names are user content)."""
    return ("/" not in v and "\\" not in v and not re.search(r"\.[A-Za-z0-9]{2,5}$", v) and len(v) <= 120)


def graph_record(prompt: Any) -> tuple[list[dict], list[dict], set[str]]:
    """(models, settings per node, class types) from the API prompt."""
    models: list[dict] = []
    settings: list[dict] = []
    classes: set[str] = set()
    if not isinstance(prompt, dict):
        return models, settings, classes
    reg = _node_classes()
    combo_cache: dict[str, set[str]] = {}
    seen: dict[str, dict] = {}
    for nid in sorted(prompt, key=lambda k: (len(str(k)), str(k))):
        node = prompt.get(nid)
        if not isinstance(node, dict):
            continue
        ct = str(node.get("class_type") or "")
        classes.add(ct)
        if ct not in combo_cache:
            combo_cache[ct] = _combo_inputs(reg[ct]) if ct in reg else set()
        rec: dict[str, Any] = {}
        for k, v in sorted((node.get("inputs") or {}).items()):
            if _is_link(v) or SECRET_RE.search(str(k)):
                continue
            if isinstance(v, bool) or (isinstance(v, (int, float)) and not isinstance(v, bool)):
                rec[k] = v
            elif isinstance(v, str):
                hit = _resolve_model(v)
                if hit is not None:
                    kind, full = hit
                    m = seen.get(full)
                    if m is None:
                        digest, how = sha256_file(full)
                        m = {"kind": kind, "name": v.replace("\\", "/"), "size": os.path.getsize(full),
                             "sha256": digest, "sha256_from": how, "used_by": []}
                        seen[full] = m
                        models.append(m)
                    m["used_by"].append({"node_id": str(nid), "class_type": ct, "input": str(k)})
                    rec[k] = v.replace("\\", "/")
                elif k in combo_cache[ct] and _safe_combo_value(v):
                    rec[k] = v
        settings.append({"node_id": str(nid), "class_type": ct, "inputs": rec})
    return models, settings, classes


def _git_commit(start: str) -> dict | None:
    """{'commit', 'branch'} of the git checkout holding ``start`` (read from .git, no subprocess), or None."""
    d = os.path.abspath(start)
    for _ in range(6):
        g = os.path.join(d, ".git")
        if os.path.isfile(g):                                  # worktree / submodule: 'gitdir: <path>'
            try:
                with open(g, encoding="utf-8") as fh:
                    line = fh.read().strip()
                if line.startswith("gitdir:"):
                    g = os.path.normpath(os.path.join(d, line[7:].strip()))
            except OSError:
                return None
        if os.path.isdir(g):
            try:
                with open(os.path.join(g, "HEAD"), encoding="utf-8") as fh:
                    head = fh.read().strip()
                if not head.startswith("ref:"):
                    return {"commit": head[:40], "branch": None}
                ref = head[4:].strip()
                common = g
                cd = os.path.join(g, "commondir")
                if os.path.isfile(cd):
                    with open(cd, encoding="utf-8") as fh:
                        common = os.path.normpath(os.path.join(g, fh.read().strip()))
                for base in (g, common):
                    rp = os.path.join(base, *ref.split("/"))
                    if os.path.isfile(rp):
                        with open(rp, encoding="utf-8") as fh:
                            return {"commit": fh.read().strip()[:40], "branch": ref.rsplit("/", 1)[-1]}
                pr = os.path.join(common, "packed-refs")
                if os.path.isfile(pr):
                    with open(pr, encoding="utf-8") as fh:
                        for line in fh:
                            parts = line.strip().split(" ")
                            if len(parts) == 2 and parts[1] == ref:
                                return {"commit": parts[0][:40], "branch": ref.rsplit("/", 1)[-1]}
                return {"commit": None, "branch": ref.rsplit("/", 1)[-1]}
            except OSError:
                return None
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


def _pyproject_version(pack_dir: str) -> str | None:
    try:
        with open(os.path.join(pack_dir, "pyproject.toml"), encoding="utf-8") as fh:
            m = re.search(r'^\s*version\s*=\s*"([^"]+)"', fh.read(), re.MULTILINE)
        return m.group(1) if m else None
    except OSError:
        return None


def _pack_dir_of(module_name: str) -> str | None:
    mod = sys.modules.get(module_name)
    f = getattr(mod, "__file__", None)
    if not f:
        return None
    d = os.path.dirname(os.path.abspath(f))
    while True:
        parent = os.path.dirname(d)
        if os.path.basename(parent).lower() == "custom_nodes":
            return d
        if parent == d:
            return None
        d = parent


def packs_record(classes: set[str]) -> list[dict]:
    """The node packs the graph's nodes come from (folder name, version, git commit), plus this pack."""
    reg = _node_classes()
    dirs: dict[str, list[str]] = {}
    own = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    dirs.setdefault(own, [])
    for ct in sorted(classes):
        cls = reg.get(ct)
        d = _pack_dir_of(getattr(cls, "__module__", "")) if cls is not None else None
        if d:
            dirs.setdefault(d, []).append(ct)
    out = []
    for d, cts in sorted(dirs.items(), key=lambda kv: os.path.basename(kv[0]).lower()):
        git = _git_commit(d) or {}
        out.append({"name": os.path.basename(d), "version": _pyproject_version(d), "commit": git.get("commit"),
                    "branch": git.get("branch"), "nodes_used": len(cts)})
    return out


def versions_record() -> dict:
    v: dict[str, Any] = {"python": platform.python_version(), "os": platform.system()}
    try:
        import comfyui_version  # type: ignore
        v["comfyui"] = getattr(comfyui_version, "__version__", None)
    except Exception:  # noqa: BLE001
        v["comfyui"] = None
    fp = _folder_paths()
    core_dir = os.path.dirname(os.path.abspath(fp.__file__)) if fp is not None and getattr(fp, "__file__", None) \
        else None
    v["comfyui_commit"] = (_git_commit(core_dir) or {}).get("commit") if core_dir else None
    try:
        import importlib.metadata as _md
        v["frontend"] = _md.version("comfyui-frontend-package")
    except Exception:  # noqa: BLE001
        v["frontend"] = None
    for name in ("torch", "numpy", "av"):
        mod = sys.modules.get(name)
        if mod is None:
            try:
                mod = __import__(name)
            except Exception:  # noqa: BLE001
                mod = None
        v[name] = getattr(mod, "__version__", None) if mod is not None else None
    return v


#: Save settings never written (they hold names / paths / free text the user typed)
_SAVE_SKIP = {"filename_prefix", "subfolder", "naming_resolved", "burn_in_template", "burn_in_artist",
              "write_token", "pixel_aspect_custom"}


def build(*, outputs: list[str], is_sequence: bool, node_id: Any, prompt: Any, save_settings: dict,
          fmt: dict, frames: int, fps: float, width: int, height: int) -> dict:
    """The provenance record (JSON-safe). ``outputs`` are full paths: only their names are written."""
    t0 = time.perf_counter()
    models, settings, classes = graph_record(prompt)
    names = [os.path.basename(str(p).rstrip("/\\")) for p in outputs]
    out_rec: dict[str, Any] = {"files": names[:1] + ([names[-1]] if len(names) > 1 else []),
                               "file_count": len(names)}
    save = {k: v for k, v in sorted(save_settings.items())
            if k not in _SAVE_SKIP and not SECRET_RE.search(k) and isinstance(v, (str, int, float, bool))
            and not (isinstance(v, str) and not _safe_combo_value(v))}
    rec = {
        "c2c_provenance": 1, "node": "SaveVideoC2C", "node_id": None if node_id is None else str(node_id),
        "written": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "output": out_rec, "image_sequence": bool(is_sequence),
        "frames": int(frames), "fps": float(fps), "width": int(width), "height": int(height),
        "format": fmt, "save_settings": save,
        "models": models, "graph_settings": settings,
        "packs": packs_record(classes), "versions": versions_record(),
        "notes": ["Free text (prompts, file names, paths) is not recorded; save_metadata writes the full workflow "
                  "into '<name>.png'.",
                  "Model SHA-256 is of the file on disk when this was written."],
    }
    if prompt is None:
        rec["notes"].append("No graph was available (API call without a prompt): models and settings are empty.")
    rec["build_seconds"] = round(time.perf_counter() - t0, 3)
    json.dumps(rec)                       # JSON-safe by construction; fail here, not half-way through the write
    return rec


# --- L9.580: generation summary for the review slate (names and numbers only; no hashing, no file I/O) -------------

#: sampler-ish keys read from a sampler node or from the node one link back
_GEN_KEYS = ("seed", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")
_GEN_NUMERIC = {"seed", "noise_seed", "steps", "cfg", "denoise"}
_MODEL_KEY_RE = re.compile(r"^(ckpt|unet|lora|vae|clip|model|clip_vision|control_net|upscale_model)_name\d*$",
                           re.IGNORECASE)
_MODEL_KIND = (("ckpt", "checkpoint"), ("unet", "diffusion model"), ("lora", "LoRA"), ("vae", "VAE"),
               ("clip_vision", "CLIP vision"), ("clip", "text encoder"), ("control_net", "ControlNet"),
               ("upscale_model", "upscale model"))
#: a sampler / scheduler name that is not in core's lists is printed only when it is a short token like this
_GEN_TOKEN_RE = re.compile(r"[A-Za-z0-9_.+-]{1,40}")
_GEN_CHOICE_KEYS = {"sampler_name": "SAMPLERS", "scheduler": "SCHEDULERS"}
GEN_MAX_NODES = 2048
GEN_MAX_SAMPLERS = 6
GEN_MAX_MODELS = 8


def _nid_key(k: Any) -> tuple:
    """Numeric-aware order for ids like '3', '12', '12:5'."""
    return tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in str(k).split(":"))


def _short(v: Any, n: int = 80) -> str:
    s = str(v)
    return s if len(s) <= n else s[: n - 3] + "..."


# credential shapes (GitHub / OpenAI / HF / Slack / AWS keys, long opaque runs) never reach the slate (L9.580 review)
_SECRETISH_RE = re.compile(r"^(ghp_|gho_|ghs_|github_pat_|sk-|hf_|xox[abprs]-|AKIA)|[A-Za-z0-9]{24,}")


def _core_choices(key: str) -> tuple:
    """comfy.samplers.KSampler.SAMPLERS / SCHEDULERS of the installed ComfyUI (empty when it cannot be read)."""
    attr = _GEN_CHOICE_KEYS.get(key)
    if attr is None:
        return ()
    mod = sys.modules.get("comfy.samplers")
    if mod is None:
        try:
            import comfy.samplers as mod  # noqa: PLC0415 - already loaded inside the server
        except Exception:  # noqa: BLE001 - outside ComfyUI: only the token rule applies
            return ()
    try:
        return tuple(str(x) for x in getattr(mod.KSampler, attr))
    except Exception:  # noqa: BLE001
        return ()


def _literal_gen(key: str, v: Any) -> Any:
    """A literal value usable on the slate, or None (paths, bools are never used). sampler_name / scheduler: a
    name the installed core lists, or a short [A-Za-z0-9_.+-]{1,40} token that does not look like a credential (other
    packs' sampler names), else '?' (free text or a key, e.g. linked from a PrimitiveString)."""
    if isinstance(v, bool):
        return None
    if key in _GEN_NUMERIC:
        return v if isinstance(v, (int, float)) else None
    if key in _GEN_CHOICE_KEYS:
        if not isinstance(v, str):
            return None
        if v in _core_choices(key):
            return v
        return v if (_GEN_TOKEN_RE.fullmatch(v) and not _SECRETISH_RE.search(v)) else "?"
    return None


def _one_hop(prompt: dict, link: Any, key: str) -> Any:
    """The literal behind a linked input, one node back, read only from a source input of the same name (seed and
    noise_seed count as one) or 'value' (Primitive nodes). Anything else - a lone width, index... - stays 'linked'."""
    src = prompt.get(str(link[0]))
    inputs = (src or {}).get("inputs") if isinstance(src, dict) else None
    if not isinstance(inputs, dict):
        return "linked"
    alias = ("seed", "noise_seed") if key in ("seed", "noise_seed") else (key,)
    for k in alias + ("value",):
        if k in inputs and not _is_link(inputs[k]):
            got = _literal_gen(key, inputs[k])
            if got is not None:
                return got
    return "linked"


def _model_kind(key: str) -> str:
    kl = key.lower()
    for pre, kind in _MODEL_KIND:
        if kl.startswith(pre):
            return kind
    return "model"


def _full_sampler(inputs: dict) -> bool:
    """A node that samples by itself (KSampler-like or SamplerCustomAdvanced-like), not a seed / cfg source."""
    return ("steps" in inputs and "cfg" in inputs) or (
        _is_link(inputs.get("noise")) and (_is_link(inputs.get("guider")) or _is_link(inputs.get("sampler"))))


def generation_summary(prompt: Any, unique_id: Any) -> dict:
    """What the graph says made this clip, for the review slate (L9.580).

    -> {"available", "scope" ("upstream" | "whole graph"), "samplers": [...], "models": [...], "more_samplers",
    "more_models", "why"}. Reads PROMPT only (the API prompt as queued). Model names come only from inputs whose
    NAME is a model-key (ckpt_name, unet_name, lora_name, vae_name, clip_name, model_name ...), printed as the
    basename with any URL query / fragment cut; URL values, free text inputs (prompt text, notes) and inputs whose
    name or value looks like a secret are never read. Never hashes or opens a file."""
    if not isinstance(prompt, dict):
        return {"available": False, "scope": None, "samplers": [], "models": [], "more_samplers": 0,
                "more_models": 0, "why": "no graph (called without a prompt)"}
    me = None if unique_id is None else str(unique_id)
    if me is not None and isinstance(prompt.get(me), dict):
        scope = "upstream"
        seen: set[str] = set()
        todo = [me]
        while todo and len(seen) < GEN_MAX_NODES:
            nid = todo.pop()
            node = prompt.get(nid)
            if not isinstance(node, dict):
                continue
            node_inputs = node.get("inputs")
            if not isinstance(node_inputs, dict):
                continue
            for v in node_inputs.values():
                if _is_link(v):
                    src = str(v[0])
                    if src not in seen and src != me and isinstance(prompt.get(src), dict):
                        seen.add(src)
                        todo.append(src)
        ids = sorted(seen, key=_nid_key)
    else:
        scope = "whole graph"
        ids = sorted((k for k in prompt if isinstance(prompt.get(k), dict)), key=_nid_key)[:GEN_MAX_NODES]
    samplers: list[dict] = []
    models: list[dict] = []
    model_seen: set[tuple[str, str]] = set()
    fed: set[str] = set()                  # nodes whose values were read into a sampler one hop down (RandomNoise...)
    for nid in ids:
        node = prompt[nid]
        ct = _short(node.get("class_type") or "?", 60)
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict):
            continue
        if any(k in inputs for k in ("seed", "noise_seed")) or _full_sampler(inputs):
            rec: dict[str, Any] = {"id": str(nid), "class_type": ct}
            for k in _GEN_KEYS:
                if k in inputs:
                    v = inputs[k]
                    val = _one_hop(prompt, v, k) if _is_link(v) else _literal_gen(k, v)
                    if val is not None:
                        rec["seed" if k == "noise_seed" else k] = val
                    if _is_link(v) and val != "linked":
                        fed.add(str(v[0]))
            # SamplerCustomAdvanced & co.: noise / guider / sigmas / sampler arrive through links - one hop each
            for k, v in inputs.items():
                if not _is_link(v) or k in _GEN_KEYS:
                    continue
                src = prompt.get(str(v[0]))
                sin = (src or {}).get("inputs") if isinstance(src, dict) else None
                if not isinstance(sin, dict) or _full_sampler(sin):     # a 2-pass chain: never borrow a sampler's
                    continue
                for gk in _GEN_KEYS:
                    out = "seed" if gk == "noise_seed" else gk
                    if out in rec or gk not in sin or _is_link(sin[gk]):
                        continue
                    val = _literal_gen(gk, sin[gk])
                    if val is not None:
                        rec[out] = val
                        fed.add(str(v[0]))
            samplers.append(rec)
        for k, v in sorted(inputs.items()):
            if not isinstance(v, str) or not _MODEL_KEY_RE.match(str(k)) or SECRET_RE.search(str(k)):
                continue
            if "://" in v:                                  # a URL (may carry a token): never on the slate
                continue
            base = re.split(r"[?#]", os.path.basename(v.replace("\\", "/")), maxsplit=1)[0]
            if SECRET_RE.search(base):                      # a token-looking file name: left out too
                continue
            if not base or base.lower() in ("none", "null") or not _MODEL_KEY_RE.match(str(k)):
                continue
            kind = _model_kind(str(k))
            m: dict[str, Any] = {"kind": kind, "name": _short(base)}
            if kind == "LoRA":
                s = inputs.get("strength_model", inputs.get("strength"))
                if isinstance(s, (int, float)) and not isinstance(s, bool):
                    m["strength"] = s
            sig = (kind, m["name"], str(m.get("strength")))
            if sig in model_seen:
                continue
            model_seen.add(sig)
            models.append(m)
    samplers = [r for r in samplers if r["id"] not in fed]     # shown inside the sampler they feed, not twice
    return {"available": True, "scope": scope,
            "samplers": samplers[:GEN_MAX_SAMPLERS], "more_samplers": max(0, len(samplers) - GEN_MAX_SAMPLERS),
            "models": models[:GEN_MAX_MODELS], "more_models": max(0, len(models) - GEN_MAX_MODELS), "why": None}
