"""L9.632 Universal Mask Finish - executor hooks (same H1 / H3 / H5 architecture as ``nodes/_precision_guard``).

| Hook | Target (core 0.46.3 and 0.47, READ) | Job |
|---|---|---|
| H1 | ``execution.PromptExecutor.execute_async`` | per-prompt ``{unique_id: cfg}`` from ``extra_pnginfo.workflow`` |
| H3 | ``execution.get_output_data`` | finish MASK inputs (copies) before the call, MASK outputs after it |
| H5 | ``comfy_execution.caching.CacheKeySetInputSignature.get_immediate_node_signature`` | cache-key salt |

The per-node config is ``node.properties.c2c_mask_finish`` (Neon's front end, js/c2c_mask_finish.js). Ids follow the
Precision Guard: top-level ``nodes[].id`` -> ``"<id>"``, a node inside a subgraph definition -> ``"<instance>:<inner>"``
(recursively). A property on the subgraph INSTANCE node is not applied to its contents (no slot mapping yet).

No property on any node (or the kill switch ``C2C_MASK_FINISH_DISABLE=1``): every wrapper calls the original with the
same arguments and returns its result object unchanged, and H5 returns core's signature object unchanged, so outputs
and cache keys are identical to a ComfyUI without this package. The wrappers compose with the Precision Guard's in
either install order: the signature checks follow ``__wrapped__``, ``functools.wraps(updated=())`` never copies the
other package's marker, and ``uninstall`` restores an attribute only when this package's wrapper is on top (otherwise
it disables its wrapper in place, which then passes through).
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import json
import logging
import math
import os
from typing import Any, Dict, Optional, Tuple

from . import finish

log = logging.getLogger("C2C.MaskFinish")

MARK = "__c2c_mask_finish__"
PROP = "c2c_mask_finish"
KILL_ENV = "C2C_MASK_FINISH_DISABLE"

try:  # reuse the Precision Guard's declared-type helpers (wildcards never hashed; MultiType / MatchType aware)
    from .._precision_guard.detect import MATCHTYPE, _allows, _type_name
except Exception:  # noqa: BLE001 - the guard package is absent: exact-type fallback
    MATCHTYPE = "COMFY_MATCHTYPE_V3"

    def _type_name(t):  # type: ignore[no-redef]
        return str.__str__(t) if isinstance(t, str) else ""

    def _allows(tn, opts, want):  # type: ignore[no-redef]  # noqa: ARG001
        return tn == want or ("," in tn and want in (x.strip() for x in tn.split(",")))

try:
    from .._precision_guard.hooks import signature_ok
except Exception:  # noqa: BLE001
    def signature_ok(fn, expected, exact: bool = False) -> bool:  # type: ignore[no-redef]
        try:
            names = tuple(inspect.signature(inspect.unwrap(fn)).parameters)
        except (TypeError, ValueError):
            return False
        return names == tuple(expected) if exact else names[:len(expected)] == tuple(expected)

EXPECTED = {
    "execute_async": ("self", "prompt", "prompt_id", "extra_data", "execute_outputs"),
    "get_output_data": ("prompt_id", "unique_id", "obj", "input_data_all"),
    "cache_salt": ("self", "dynprompt", "node_id", "ancestor_order_mapping"),
}

HOOKS: Dict[str, bool] = {"execute_async": False, "get_output_data": False, "cache_salt": False}
_ORIG: Dict[str, Tuple[Any, str, Any, Any]] = {}
_ENABLED = [True]          # False after an uninstall that could not restore (another wrapper on top): pass-through
_LOGGED: set = set()
_SLOT_CACHE: Dict[type, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}

_PROMPT: "contextvars.ContextVar[Optional[Dict[str, Dict[str, Any]]]]" = contextvars.ContextVar(
    "c2c_mask_finish_prompt", default=None)


def killed() -> bool:
    return os.environ.get(KILL_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _warn_once(key: str, msg: str, *a) -> None:
    if key not in _LOGGED and len(_LOGGED) < 4096:
        _LOGGED.add(key)
        log.warning("[mask-finish] " + msg, *a)


# ── config ────────────────────────────────────────────────────────────────────────────────────────────────────
def _num(v, name, default):
    """Read a number the way the front end's ``readMaskFinish`` does (``Number(x)``), so the badge and the run agree:
    a numeric string such as ``"0.5"`` counts (hand-edited / foreign workflows); anything not a finite number falls
    back to ``default`` (the front end shows the default too). ``name`` is kept for callers."""
    if v is None or isinstance(v, bool):
        return default
    if isinstance(v, str):
        try:
            v = float(v.strip())
        except ValueError:
            return default
    if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        return default
    return float(v)


def normalise(raw: Any) -> Optional[Dict[str, Any]]:
    """Canonical config, or None when the property is inactive (same rule and clamps as the front end's
    ``readMaskFinish``). Raises ``ValueError`` on a malformed property. ``apply_to`` None = the front end's default
    (``output`` when the node has a MASK output, else ``input``), resolved per class in H3."""
    if not isinstance(raw, dict):
        raise ValueError(f"expected an object, got {type(raw).__name__}")
    mode = raw.get("mode", "pass_through")
    if mode == "original":                  # the front end's alias (readMaskFinish)
        mode = "pass_through"
    if mode not in finish.MODES:
        raise ValueError(f"unknown mode {mode!r}")
    apply_to = raw.get("apply_to")
    if apply_to is not None and apply_to not in finish.APPLY_TO:
        raise ValueError(f"unknown apply_to {apply_to!r}")
    thr = min(1.0, max(0.0, _num(raw.get("threshold"), "threshold", 0.5)))
    exp = int(round(min(finish.EXPAND_MAX, max(-finish.EXPAND_MAX, _num(raw.get("expand_px"), "expand_px", 0)))))
    fth = min(finish.FEATHER_MAX, max(0.0, _num(raw.get("feather_px"), "feather_px", 0.0)))
    inv = raw.get("invert", False)
    if not isinstance(inv, bool) and inv not in (0, 1):
        raise ValueError(f"invert must be true/false, got {inv!r}")
    inv = bool(inv)
    if mode == "pass_through":              # L9.657: "Original" never changes a mask, whatever values are left over
        return None
    return {"mode": mode, "apply_to": apply_to, "threshold": thr, "expand_px": exp, "feather_px": fth,
            "invert": inv}


def parse_configs(extra_data: Any) -> Dict[str, Dict[str, Any]]:
    """{api node id: cfg} for every node with an ACTIVE ``properties.c2c_mask_finish``. A malformed property logs
    one plain warning and is ignored (pass-through)."""
    out: Dict[str, Dict[str, Any]] = {}
    try:
        wf = ((extra_data or {}).get("extra_pnginfo") or {}).get("workflow")
        if not isinstance(wf, dict):
            return out
        defs = {}
        for sg in ((wf.get("definitions") or {}).get("subgraphs") or []):
            if isinstance(sg, dict) and sg.get("id") is not None:
                defs[str(sg["id"])] = sg.get("nodes") or []

        def walk(nodes, prefix, depth):
            for n in nodes or []:
                if not isinstance(n, dict) or n.get("id") is None:
                    continue
                nid = f"{prefix}{n['id']}"
                props = n.get("properties")
                if isinstance(props, dict) and PROP in props:
                    try:
                        cfg = normalise(props[PROP])
                        if cfg is not None:
                            out[nid] = cfg
                    except ValueError as exc:
                        _warn_once(f"cfg:{nid}:{exc}", "node %s: ignoring malformed %s (%s); mask passed through "
                                   "unchanged", nid, PROP, exc)
                sub = defs.get(str(n.get("type")))
                if sub is not None and depth < 16:
                    walk(sub, nid + ":", depth + 1)
        walk(wf.get("nodes"), "", 0)
    except Exception as exc:  # noqa: BLE001
        _warn_once("parse", "workflow properties unreadable (%s); masks passed through", exc)
    return out


# ── MASK slots by declared type ───────────────────────────────────────────────────────────────────────────────
def slots(cls: type) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
    """(MASK input names, MASK output indices) from ``INPUT_TYPES`` / ``RETURN_TYPES`` (V3 classes expose both).
    Exact ``"MASK"``, a MultiType list containing MASK, or a MatchType admitting MASK. Wildcard (``"*"``) and custom
    type objects never match. Run-time values that are not 2-D / 3-D float tensors are left alone anyway."""
    hit = _SLOT_CACHE.get(cls)
    if hit is not None:
        return hit
    ins, outs, match_mask = [], [], False
    try:
        it = cls.INPUT_TYPES() if hasattr(cls, "INPUT_TYPES") else {}
        for section in ("required", "optional"):
            for name, spec in ((it or {}).get(section) or {}).items():
                t = spec[0] if isinstance(spec, (tuple, list)) and spec else spec
                opts = spec[1] if isinstance(spec, (tuple, list)) and len(spec) > 1 else None
                tn = _type_name(t)
                if _allows(tn, opts, "MASK"):
                    ins.append(name)
                    match_mask = match_mask or tn == MATCHTYPE
    except Exception as exc:  # noqa: BLE001
        _warn_once(f"slots-in:{getattr(cls, '__name__', cls)}", "INPUT_TYPES unreadable: %s", exc)
    try:
        for i, t in enumerate(getattr(cls, "RETURN_TYPES", ()) or ()):
            tn = _type_name(t)
            if tn == "MASK" or ("," in tn and _allows(tn, None, "MASK")) or (tn == MATCHTYPE and match_mask):
                outs.append(i)
    except Exception as exc:  # noqa: BLE001
        _warn_once(f"slots-out:{getattr(cls, '__name__', cls)}", "RETURN_TYPES unreadable: %s", exc)
    res = (tuple(ins), tuple(outs))
    _SLOT_CACHE[cls] = res
    return res


def sides(cfg: Dict[str, Any], ins, outs) -> Tuple[bool, bool]:
    """(finish inputs, finish outputs) for a config on a class with these MASK slots."""
    at = cfg.get("apply_to") or ("output" if outs else "input")
    return (at in ("input", "both") and bool(ins), at in ("output", "both") and bool(outs))


def _finish_list(vals, cfg):
    if not isinstance(vals, list):
        return vals
    return [finish.apply(v, cfg) if finish.supported(v) else v for v in vals]


def _cls_of(obj):
    return obj if isinstance(obj, type) else type(obj)


# ── wrappers ──────────────────────────────────────────────────────────────────────────────────────────────────
def _make_h1(orig):
    sig = inspect.signature(inspect.unwrap(orig))

    @functools.wraps(orig, updated=())
    async def execute_async(*args, **kwargs):
        cfgs = None
        if _ENABLED[0] and not killed():
            try:
                extra = sig.bind_partial(*args, **kwargs).arguments.get("extra_data") or {}
                cfgs = parse_configs(extra) or None
            except Exception as exc:  # noqa: BLE001
                _warn_once("H1", "H1 error, masks passed through: %s", exc)
                cfgs = None
        tok = _PROMPT.set(cfgs)
        try:
            return await orig(*args, **kwargs)
        finally:
            _PROMPT.reset(tok)
    setattr(execute_async, MARK, True)
    return execute_async


def _make_h3(orig):
    @functools.wraps(orig, updated=())
    async def get_output_data(prompt_id, unique_id, obj, input_data_all, *args, **kwargs):
        cfgs = _PROMPT.get()
        cfg = cfgs.get(str(unique_id)) if cfgs else None
        if cfg is None:
            return await orig(prompt_id, unique_id, obj, input_data_all, *args, **kwargs)
        do_in = do_out = False
        outs = ()
        ida = input_data_all
        try:
            ins, outs = slots(_cls_of(obj))
            do_in, do_out = sides(cfg, ins, outs)
            if do_in and isinstance(input_data_all, dict):
                ida = dict(input_data_all)            # copies: the upstream node's cached tensors are never touched
                for name in ins:
                    if name in ida:
                        ida[name] = _finish_list(ida[name], cfg)
        except Exception as exc:  # noqa: BLE001
            _warn_once(f"H3-in:{unique_id}", "node %s: input finish failed, inputs passed through: %s", unique_id, exc)
            ida, do_out = input_data_all, False
        res = await orig(prompt_id, unique_id, obj, ida, *args, **kwargs)
        if not do_out:
            return res
        try:
            output, _ui, has_subgraph, pending = res[0], res[1], res[2], res[3]
            if pending or has_subgraph:
                _warn_once(f"H3-skip:{unique_id}", "node %s: async / expanding node, output finish not applied",
                           unique_id)
                return res
            new_out = list(output)
            for i in outs:
                if i < len(new_out):
                    new_out[i] = _finish_list(new_out[i], cfg)
            return (new_out,) + tuple(res[1:])
        except Exception as exc:  # noqa: BLE001
            _warn_once(f"H3-out:{unique_id}", "node %s: output finish failed, output passed through: %s",
                       unique_id, exc)
            return res
    setattr(get_output_data, MARK, True)
    return get_output_data


def salt_for(dynprompt, node_id) -> Optional[tuple]:
    """``("__c2c_mask_finish__", canonical cfg JSON)`` for a node whose MASK data this prompt's config changes."""
    cfgs = _PROMPT.get()
    cfg = cfgs.get(str(node_id)) if cfgs else None
    if cfg is None:
        return None
    try:
        import nodes as _core_nodes  # type: ignore  # core top-level module (same lookup as caching.py)
        cls = _core_nodes.NODE_CLASS_MAPPINGS[dynprompt.get_node(node_id)["class_type"]]
        do_in, do_out = sides(cfg, *slots(cls))
        if not (do_in or do_out):
            return None
    except Exception:  # noqa: BLE001 - unknown class: salt anyway (a needless re-run, never a stale cache)
        pass
    return (MARK, json.dumps(cfg, sort_keys=True, separators=(",", ":")))


def _make_h5(orig):
    @functools.wraps(orig, updated=())
    async def get_immediate_node_signature(self, dynprompt, node_id, ancestor_order_mapping, *args, **kwargs):
        sig = await orig(self, dynprompt, node_id, ancestor_order_mapping, *args, **kwargs)
        if _PROMPT.get() is None or not isinstance(sig, list):
            return sig
        try:
            s = salt_for(dynprompt, node_id)
        except Exception as exc:  # noqa: BLE001
            _warn_once("H5", "H5 error: %s", exc)
            s = None
        return sig + [s] if s is not None else sig
    setattr(get_immediate_node_signature, MARK, True)
    return get_immediate_node_signature


# ── install / uninstall ───────────────────────────────────────────────────────────────────────────────────────
def _targets():
    import execution as ex  # type: ignore
    try:
        from comfy_execution import caching as _caching  # type: ignore
        ck = getattr(_caching, "CacheKeySetInputSignature", None)
    except Exception:  # noqa: BLE001
        ck = None
    return {
        "execute_async": (getattr(ex, "PromptExecutor", None), "execute_async", _make_h1),
        "get_output_data": (ex, "get_output_data", _make_h3),
        "cache_salt": (ck, "get_immediate_node_signature", _make_h5),
    }


def _ours_in_chain(fn) -> bool:
    seen = 0
    while fn is not None and seen < 32:
        if getattr(fn, MARK, False):
            return True
        fn = getattr(fn, "__wrapped__", None)
        seen += 1
    return False


def installed() -> bool:
    return all(HOOKS.values()) and _ENABLED[0] and not killed()


def install() -> Dict[str, bool]:
    """Install H1 / H3 / H5 where the target's signature matches. Idempotent; nothing under the kill switch.
    All three or none: H3 without H5 would cache a finished output under an unsalted key."""
    if killed():
        log.info("[mask-finish] %s=1: Mask Finish not installed", KILL_ENV)
        return dict(HOOKS)
    _ENABLED[0] = True
    try:
        targets = _targets()
    except Exception as exc:  # noqa: BLE001
        log.info("[mask-finish] core execution module unavailable: %s", exc)
        return dict(HOOKS)
    plan = {}
    for key, (owner, attr, make) in targets.items():
        cur = None if owner is None else (owner.__dict__.get(attr) if isinstance(owner, type)
                                          else getattr(owner, attr, None))
        if cur is None:
            log.warning("[mask-finish] %s missing in core: not installed", attr)
            return dict(HOOKS)
        if _ours_in_chain(cur):
            HOOKS[key] = True
            continue
        if not inspect.iscoroutinefunction(inspect.unwrap(cur)) or not signature_ok(cur, EXPECTED[key]):
            log.warning("[mask-finish] core %s signature changed: not installed", attr)
            return dict(HOOKS)
        plan[key] = (owner, attr, cur, make)
    for key, (owner, attr, cur, make) in plan.items():
        w = make(cur)
        _ORIG[key] = (owner, attr, cur, w)
        setattr(owner, attr, w)
        HOOKS[key] = True
    log.info("[mask-finish] hooks: %s", HOOKS)
    return dict(HOOKS)


def uninstall() -> None:
    """Restore each attribute whose top value is this package's wrapper; a wrapper buried under another package's
    wrapper stays in the chain but turns into a pass-through (``_ENABLED``)."""
    buried = False
    for key, (owner, attr, orig, w) in list(_ORIG.items()):
        cur = owner.__dict__.get(attr) if isinstance(owner, type) else getattr(owner, attr, None)
        if cur is w:
            setattr(owner, attr, orig)
            _ORIG.pop(key, None)
            HOOKS[key] = False
        else:
            buried = True
    _ENABLED[0] = not buried
    if buried:
        for k in HOOKS:
            HOOKS[k] = False
