"""
workflow_change_tracker.py - L9.83 S6 (OWNER A20 17.6): structured diff of two workflows.

Pure function ``diff_workflows(before, after)`` over two LiteGraph ``serialize()`` JSONs, plus a loader for a saved
workflow from the ComfyUI user workflows folder (path-contained, ``.json`` only). Route (registered by
workflow_doctor.register_routes, localhost-only):

POST /c2c/doctor/diff
    {"before": {...workflow...} | omitted, "after": {...workflow...},
     "saved": "sub/name.json"   # optional: use this saved user workflow as "before"}
Reply {"success": true, "data": {"summary": {...counts...}, "changes": [...], "subgraphs": {...}}}

Change kinds: node_added, node_removed, node_type_changed, node_mode_changed, node_title_changed, widget_changed,
model_changed (widget value looks like a model / LoRA file), link_added, link_removed, link_type_changed (same
endpoints, different type), output_added, output_removed (output = node whose class has OUTPUT_NODE in core's
NODE_CLASS_MAPPINGS; unknown classes fall back to: no outgoing links and a whole word of the type name is a save /
preview word), subgraph_added,
subgraph_removed, subgraph_changed (nested diff under data.subgraphs[id]). Node ids are compared by id; a node whose
id is reused with a different type reports node_type_changed. Dict widgets_values (VHS style) are compared by key;
list widgets_values by position.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

MODEL_EXTS = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft", ".onnx")
_OUTPUT_HINTS = ("save", "preview", "output", "write", "export")
MAX_DEPTH = 8
MAX_SAVED_BYTES = 64 * 1024 * 1024
log = logging.getLogger("MEC.workflow_change_tracker")


def _nodes(wf: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for n in wf.get("nodes") or []:
        if isinstance(n, dict) and "id" in n:
            out[str(n["id"])] = n
    return out


def _links(wf: Dict[str, Any]) -> Dict[Tuple[str, int, str, int], Any]:
    """Link identity = (from node, from slot, to node, to slot); link ids are not stable across edits."""
    out: Dict[Tuple[str, int, str, int], Any] = {}
    for ln in wf.get("links") or []:
        try:
            if isinstance(ln, dict):  # subgraph definitions store links as objects
                key = (str(ln["origin_id"]), int(ln["origin_slot"]), str(ln["target_id"]), int(ln["target_slot"]))
                typ = ln.get("type")
            else:
                key = (str(ln[1]), int(ln[2]), str(ln[3]), int(ln[4]))
                typ = ln[5] if len(ln) > 5 else None
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        out[key] = typ
    return out


def _subgraph_defs(wf: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    defs = (wf.get("definitions") or {}).get("subgraphs") or []
    return {str(d["id"]): d for d in defs if isinstance(d, dict) and "id" in d}


def _widget_pairs(x: Dict[str, Any], y: Dict[str, Any]) -> List[Tuple[str, Any, Any]]:
    """(widget name, before, after) for every widget slot. Dict widgets_values (VHS style) are matched by KEY, so
    adding or removing one key never shifts the others; list values are matched by position. When one side is a dict
    and the other a list (the node switched format), the dict's values are compared by position."""
    wa, wb = x.get("widgets_values"), y.get("widgets_values")
    if isinstance(wa, dict) and isinstance(wb, list):   # format switched: compare by position
        wa = list(wa.values())
    elif isinstance(wa, list) and isinstance(wb, dict):
        wb = list(wb.values())
    if isinstance(wa, dict) or isinstance(wb, dict):
        da = wa if isinstance(wa, dict) else {}
        db = wb if isinstance(wb, dict) else {}
        keys = list(da) + [k for k in db if k not in da]
        return [(str(k), da.get(k), db.get(k)) for k in keys]
    la = list(wa) if isinstance(wa, list) else []
    lb = list(wb) if isinstance(wb, list) else []
    return [(str(i), la[i] if i < len(la) else None, lb[i] if i < len(lb) else None)
            for i in range(max(len(la), len(lb)))]


def _is_model_value(v: Any) -> bool:
    return isinstance(v, str) and v.lower().endswith(MODEL_EXTS)


def _outgoing(links: Dict[Tuple[str, int, str, int], Any]) -> set:
    return {k[0] for k in links}


def _core_output_flag(node_type: str) -> Optional[bool]:
    """OUTPUT_NODE of the class in core's NODE_CLASS_MAPPINGS; None when not inside ComfyUI or the class is unknown
    (CNP's own nodes/ package is not core: it has no init_extra_nodes)."""
    mod = sys.modules.get("nodes")
    if mod is None or not hasattr(mod, "init_extra_nodes"):
        return None
    m = getattr(mod, "NODE_CLASS_MAPPINGS", None)
    cls = m.get(node_type) if isinstance(m, dict) else None
    if cls is None:
        return None
    try:
        return bool(getattr(cls, "OUTPUT_NODE", False))
    except Exception:  # noqa: BLE001
        return None


def _type_words(node_type: str) -> set:
    """'VHS_VideoCombine' -> {'vhs','video','combine'}; 'SaveImageWebsocket' -> {'save','image','websocket'}."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", node_type)
    return {w.lower() for w in re.split(r"[^A-Za-z0-9]+|\s+", spaced) if w}


def _is_output_node(n: Dict[str, Any], nid: str, has_out: set) -> bool:
    t = str(n.get("type") or "")
    flag = _core_output_flag(t)
    if flag is not None:
        return flag
    return nid not in has_out and any(_is_output_word(w) for w in _type_words(t))


_OUTPUT_SUFFIXES = ("", "r", "er", "s", "rs", "ers")


def _is_output_word(w: str) -> bool:
    """A CamelCase word part that IS an output hint or a hint plus an agent/plural ending: 'saver', 'writer',
    'exporter' count; 'rewrite' (hint inside the word, not at its start) does not."""
    return any(w.startswith(h) and w[len(h):] in _OUTPUT_SUFFIXES for h in _OUTPUT_HINTS)


def _outputs(nodes: Dict[str, Dict[str, Any]], links) -> set:
    has_out = _outgoing(links)
    return {nid for nid, n in nodes.items() if _is_output_node(n, nid, has_out)}


def _label(n: Dict[str, Any]) -> str:
    return str(n.get("title") or n.get("type") or "?")


def _diff_graph(a: Dict[str, Any], b: Dict[str, Any]) -> List[Dict[str, Any]]:
    changes: List[Dict[str, Any]] = []
    na, nb = _nodes(a), _nodes(b)
    for nid in sorted(set(nb) - set(na), key=_sort_key):
        changes.append({"kind": "node_added", "node_id": nid, "node_type": nb[nid].get("type"), "label": _label(nb[nid])})
    for nid in sorted(set(na) - set(nb), key=_sort_key):
        changes.append({"kind": "node_removed", "node_id": nid, "node_type": na[nid].get("type"), "label": _label(na[nid])})
    for nid in sorted(set(na) & set(nb), key=_sort_key):
        x, y = na[nid], nb[nid]
        if x.get("type") != y.get("type"):
            changes.append({"kind": "node_type_changed", "node_id": nid, "before": x.get("type"), "after": y.get("type")})
            continue
        base = {"node_id": nid, "node_type": y.get("type"), "label": _label(y)}
        if (x.get("mode") or 0) != (y.get("mode") or 0):
            changes.append({**base, "kind": "node_mode_changed", "before": x.get("mode") or 0, "after": y.get("mode") or 0})
        if x.get("title") != y.get("title"):
            changes.append({**base, "kind": "node_title_changed", "before": x.get("title"), "after": y.get("title")})
        for name, va, vb in _widget_pairs(x, y):
            if va != vb:
                kind = "model_changed" if (_is_model_value(va) or _is_model_value(vb)) else "widget_changed"
                changes.append({**base, "kind": kind, "widget": name, "before": va, "after": vb})
    la, lb = _links(a), _links(b)
    for k in sorted(set(lb) - set(la), key=str):
        changes.append({"kind": "link_added", "from": [k[0], k[1]], "to": [k[2], k[3]], "type": lb[k]})
    for k in sorted(set(la) - set(lb), key=str):
        changes.append({"kind": "link_removed", "from": [k[0], k[1]], "to": [k[2], k[3]], "type": la[k]})
    for k in sorted(set(la) & set(lb), key=str):
        if la[k] != lb[k]:
            changes.append({"kind": "link_type_changed", "from": [k[0], k[1]], "to": [k[2], k[3]],
                            "before": la[k], "after": lb[k]})
    oa, ob = _outputs(na, la), _outputs(nb, lb)
    for nid in sorted(ob - oa, key=_sort_key):
        changes.append({"kind": "output_added", "node_id": nid, "node_type": nb[nid].get("type")})
    for nid in sorted(oa - ob, key=_sort_key):
        changes.append({"kind": "output_removed", "node_id": nid, "node_type": na[nid].get("type")})
    return changes


def _sort_key(s: str):
    return (0, int(s), "") if s.lstrip("-").isdigit() else (1, 0, s)


def _summarize(changes: List[Dict[str, Any]], subs: Dict[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for c in changes:
        out[c["kind"]] = out.get(c["kind"], 0) + 1
    for s in subs.values():
        for k, v in (s.get("summary") or {}).items():
            out[k] = out.get(k, 0) + v
    out["total"] = sum(v for k, v in out.items() if k != "total")
    return out


def diff_workflows(before: Dict[str, Any], after: Dict[str, Any], _depth: int = 0) -> Dict[str, Any]:
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise ValueError("before and after must be workflow objects")
    changes = _diff_graph(before, after)
    subs: Dict[str, Any] = {}
    da, db = _subgraph_defs(before), _subgraph_defs(after)
    for sid in sorted(set(db) - set(da)):
        changes.append({"kind": "subgraph_added", "subgraph_id": sid, "name": db[sid].get("name")})
    for sid in sorted(set(da) - set(db)):
        changes.append({"kind": "subgraph_removed", "subgraph_id": sid, "name": da[sid].get("name")})
    if _depth < MAX_DEPTH:
        for sid in sorted(set(da) & set(db)):
            inner = diff_workflows(da[sid], db[sid], _depth + 1)
            iface = [k for k in ("inputs", "outputs") if _iface(da[sid].get(k)) != _iface(db[sid].get(k))]
            if inner["changes"] or inner["subgraphs"] or iface:
                changes.append({"kind": "subgraph_changed", "subgraph_id": sid, "name": db[sid].get("name"),
                                "interface_changed": iface})
                subs[sid] = inner
    return {"summary": _summarize(changes, subs), "changes": changes, "subgraphs": subs}


def _iface(items: Any) -> List[Tuple[Any, Any]]:
    return [(i.get("name"), i.get("type")) for i in (items or []) if isinstance(i, dict)]


# ------------------------------------------------------------- saved workflows
def workflows_root() -> Optional[str]:
    try:
        import folder_paths  # type: ignore
        return os.path.join(folder_paths.get_user_directory(), "default", "workflows")
    except Exception:
        return None


def load_saved(rel: str, root: Optional[str] = None) -> Dict[str, Any]:
    """Read a saved workflow by path relative to the user workflows folder. Refuses traversal, absolute paths,
    non-.json files and files over MAX_SAVED_BYTES."""
    root = root or workflows_root()
    if not root:
        raise FileNotFoundError("workflows folder unavailable")
    if not isinstance(rel, str) or not rel or os.path.isabs(rel) or not rel.lower().endswith(".json"):
        raise PermissionError("saved must be a relative .json path")
    base = os.path.realpath(root)
    full = os.path.realpath(os.path.join(base, rel))
    if os.path.commonpath([base, full]) != base:
        raise PermissionError("path outside the workflows folder")
    if not os.path.isfile(full):
        raise FileNotFoundError(rel)
    if os.path.getsize(full) > MAX_SAVED_BYTES:
        raise PermissionError("file too large")
    with open(full, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("saved file is not a workflow object")
    return data


def register_diff_route(routes: Any) -> None:
    from aiohttp import web

    @routes.post("/c2c/doctor/diff")
    async def _diff(req: "web.Request") -> "web.Response":
        try:
            from ._local_ui_guard import refuse_remote
        except Exception:  # noqa: BLE001 - loaded outside the package (tests)
            from _local_ui_guard import refuse_remote  # type: ignore
        deny = refuse_remote(req, "Workflow diff")
        if deny is not None:
            return deny
        try:
            body = await req.json()
        except Exception:
            body = {}
        if not isinstance(body, dict) or not isinstance(body.get("after"), dict):
            return web.json_response({"success": False, "error": "missing_after"}, status=400)
        before = body.get("before")
        if body.get("saved") is not None:
            try:  # file read + json parse off the event loop (saved workflows can be tens of MB)
                before = await asyncio.get_running_loop().run_in_executor(None, load_saved, body.get("saved"))
            except PermissionError as e:
                return web.json_response({"success": False, "error": "forbidden", "message": str(e)}, status=403)
            except FileNotFoundError:
                return web.json_response({"success": False, "error": "not_found"}, status=404)
            except ValueError as e:
                return web.json_response({"success": False, "error": "bad_saved", "message": str(e)}, status=400)
        if not isinstance(before, dict):
            return web.json_response({"success": False, "error": "missing_before"}, status=400)
        try:
            data = diff_workflows(before, body["after"])
        except Exception as e:  # noqa: BLE001
            return web.json_response({"success": False, "error": "diff_failed", "message": str(e)}, status=500)
        log.info("[workflow_change_tracker] diff: %d change(s)", data["summary"].get("total", 0))
        return web.json_response({"success": True, "data": data})
