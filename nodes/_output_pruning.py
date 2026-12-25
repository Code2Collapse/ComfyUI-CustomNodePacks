"""L9.649: unwired outputs of multi-output nodes become ~0-byte placeholders (generalises L9.646 MaskOps).

``@prune_unwired_outputs(...)`` on a V1 node class:

* adds the hidden PROMPT / UNIQUE_ID inputs (hidden: never saved in a workflow, no visible IO change);
* before the node runs, reads from the prompt which output slots some node links (nodes/_prompt_links.py) and
  exposes that set to the node body through :func:`wanted` / :func:`current_need` (a body may skip building an
  unwired output; it must build every slot that :func:`wanted` reports);
* after it ran, replaces each unwired tensor output by a stride-0 zeros view of the same shape / dtype / device, so
  core's output cache no longer holds it. Wired slots are returned untouched (the same tensor objects);
* folds the linked-slot set into IS_CHANGED, so wiring a skipped output later re-runs the node instead of
  reusing the pruned cache entry (same scheme as MaskOps L9.646 and FacepointsLandmarksC2C).

Unknown linkage computes everything, exactly as before: direct calls / tests (no prompt), API runs without the
node in the prompt, node-expansion children (Vault, loops: ids not in the original prompt), OUTPUT_NODE classes.
Slots in ``keep`` (read by the node's own ui payload or by other slots) are always treated as wired. Subgraph ids
("12:5") are plain prompt keys and work unchanged.

Standard library + torch only; MiniMaxSuite carries its own copy (it cannot import CNP).
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import itertools
import math
from typing import Any, Dict, Iterable, Optional, Set

try:
    from ._prompt_links import output_links, running_prompt
except ImportError:  # loaded as a top-level module (tests)
    from _prompt_links import output_links, running_prompt  # type: ignore

PROMPT_KEY = "c2c_prune_prompt"   # hidden input names (never saved in a workflow)
UID_KEY = "c2c_prune_unique_id"
_NEED: contextvars.ContextVar = contextvars.ContextVar("c2c_output_need", default=None)
_SKIPPED: Dict[str, bool] = {}
_RERUN = itertools.count()


def placeholder_like(t):
    """Zeros of ``t``'s shape, dtype and device as a stride-0 view (one stored element)."""
    import torch
    return torch.zeros((1,) * t.ndim, dtype=t.dtype, device=t.device).expand(*t.shape)


def is_placeholder(t) -> bool:
    try:
        import torch
    except ImportError:  # pragma: no cover
        return False
    return (isinstance(t, torch.Tensor) and t.numel() > 1
            and all(int(st) == 0 for st, n in zip(t.stride(), t.shape) if int(n) > 1)
            and t.untyped_storage().nbytes() <= t.element_size())


def current_need() -> Optional[Set[int]]:
    """Slots the running node must build, or None = all (unknown linkage)."""
    return _NEED.get()


def wanted(i: int) -> bool:
    need = _NEED.get()
    return need is None or int(i) in need


def compute_need(prompt: Any, unique_id: Any, keep: Iterable[int] = (), closure: Optional[Dict[int, Iterable[int]]] = None,
                 n_outputs: Optional[int] = None) -> Optional[Set[int]]:
    """Linked slots of ``unique_id`` in ``prompt`` + ``keep`` + their ``closure`` (slot -> slots it is made from)."""
    slots = output_links(prompt, unique_id)
    if slots is None:
        return None
    need = set(int(i) for i in slots) | set(int(i) for i in keep)
    closure = closure or {}
    todo = list(need)
    while todo:
        for j in closure.get(todo.pop(), ()):
            if int(j) not in need:
                need.add(int(j))
                todo.append(int(j))
    if n_outputs is not None and all(i in need for i in range(n_outputs)):
        return None
    return need


def drop_unwired(result, need: Optional[Set[int]]):
    """Tuple/list result -> every tensor slot not in ``need`` replaced by a placeholder. Other values untouched."""
    if need is None or not isinstance(result, (tuple, list)):
        return result
    import torch
    out = [placeholder_like(v) if (isinstance(v, torch.Tensor) and i not in need and v.ndim >= 1 and not is_placeholder(v))
           else v for i, v in enumerate(result)]
    return tuple(out) if isinstance(result, tuple) else out


def wired_key(unique_id: Any) -> str:
    """IS_CHANGED part: the linked slots of the running prompt (core calls IS_CHANGED with PROMPT = {})."""
    if unique_id is None:
        return "linked:all"
    uid = str(unique_id)
    p = running_prompt(uid)
    if p is not None:
        slots = output_links(p, uid)
        return "linked:all" if slots is None else "linked:" + ",".join(str(i) for i in sorted(slots))
    if _SKIPPED.get(uid):
        return f"linked:unseen-after-skip:{next(_RERUN)}"
    return "linked:unseen"


def _accepts(fn, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    return name in sig.parameters or any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())


def _filter_kwargs(fn, kwargs: dict) -> dict:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _scalar(v):
    if isinstance(v, (list, tuple)) and len(v) == 1:
        return v[0]
    return v


def prune_unwired_outputs(keep: Iterable[int] = (), closure: Optional[Dict[int, Iterable[int]]] = None,
                          enabled_if=None):
    """Class decorator (V1 nodes). ``enabled_if(kwargs) -> bool``: False = compute everything this run."""
    keep = tuple(int(i) for i in keep)

    def deco(cls):
        if getattr(cls, "_C2C_PRUNE", False):
            return cls
        if getattr(cls, "OUTPUT_NODE", False):
            return cls  # its outputs are also its ui: never prune
        fname = cls.FUNCTION
        orig_fn = getattr(cls, fname)
        orig_it = cls.INPUT_TYPES
        n_out = len(getattr(cls, "RETURN_TYPES", ()) or ()) or None
        try:
            _h = dict((orig_it() or {}).get("hidden") or {})
        except Exception:  # noqa: BLE001
            _h = {}
        # The node's own hidden PROMPT / UNIQUE_ID keep their names (and still reach it). Otherwise dedicated keys:
        # a VISIBLE input may be called "prompt" (MaskPlacementMEC), so never reuse the bare names.
        p_key = next((k for k, v in _h.items() if v == "PROMPT"), None)
        u_key = next((k for k, v in _h.items() if v == "UNIQUE_ID"), None)
        own = {k for k in (p_key, u_key) if k}
        p_key = p_key or PROMPT_KEY
        u_key = u_key or UID_KEY

        @classmethod
        def INPUT_TYPES(c):
            spec = dict(orig_it.__func__(c) if hasattr(orig_it, "__func__") else orig_it())
            hidden = dict(spec.get("hidden") or {})
            hidden.setdefault(p_key, "PROMPT")
            hidden.setdefault(u_key, "UNIQUE_ID")
            spec["hidden"] = hidden
            return spec

        @functools.wraps(orig_fn)
        def run(self, *args, **kwargs):
            prompt = _scalar(kwargs.get(p_key))
            uid = _scalar(kwargs.get(u_key))
            for k in (p_key, u_key):
                if k not in own:
                    kwargs.pop(k, None)
            need = None
            try:
                if enabled_if is None or enabled_if(kwargs):
                    need = compute_need(prompt, uid, keep, closure, n_out)
            except Exception:  # noqa: BLE001 - any doubt: compute everything
                need = None
            token = _NEED.set(need)
            try:
                res = orig_fn(self, *args, **kwargs)
            finally:
                _NEED.reset(token)
            if need is None:
                return res
            if uid is not None:
                _SKIPPED[str(uid)] = True
            if isinstance(res, dict) and "result" in res:
                res = dict(res)
                res["result"] = drop_unwired(res["result"], need)
                return res
            return drop_unwired(res, need)

        orig_ic_fn = getattr(cls, "IS_CHANGED", None)

        @classmethod
        def IS_CHANGED(c, *args, **kwargs):
            key = wired_key(_scalar(kwargs.get(u_key)))
            if n_out and key == "linked:" + ",".join(str(i) for i in range(n_out)):
                key = "linked:all"  # every output wired = nothing pruned: same key as before L9.649
            if orig_ic_fn is None:
                return key
            kw = {k: v for k, v in kwargs.items() if k not in (p_key, u_key) or k in own}
            base = orig_ic_fn(*args, **_filter_kwargs(orig_ic_fn, kw))
            if key == "linked:all" or (isinstance(base, float) and math.isnan(base)):
                return base  # unknown linkage / nothing pruned / "always re-run": the old value, unchanged
            return f"{key}|{base!r}"

        cls.INPUT_TYPES = INPUT_TYPES
        setattr(cls, fname, run)
        cls.IS_CHANGED = IS_CHANGED
        cls._C2C_PRUNE = True
        cls._C2C_PRUNE_KEEP = keep
        cls._C2C_PRUNE_ORIG = (orig_it, orig_fn, orig_ic_fn)
        cls._C2C_PRUNE_KEYS = (p_key, u_key)  # tests compare against the undecorated node
        return cls

    return deco
