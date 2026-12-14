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
model_changed (widget value looks like a model / LoRA file), link_added, link_removed, output_added, output_removed
(output = node with no outgoing links whose type name looks like a save / preview node), subgraph_added,
subgraph_removed, subgraph_changed (nested diff under data.subgraphs[id]). Node ids are compared by id; a node whose
id is reused with a different type reports node_type_changed.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

MODEL_EXTS = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft", ".onnx")
_OUTPUT_HINTS = ("save", "preview", "output", "write", "export")
MAX_DEPTH = 8
MAX_SAVED_BYTES = 64 * 1024 * 1024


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


def _widgets(n: Dict[str, Any]) -> List[Any]:
    w = n.get("widgets_values")
    if isinstance(w, dict):  # some nodes serialise named widgets
        return [w[k] for k in sorted(w)]
    return list(w) if isinstance(w, list) else []


def _widget_keys(n: Dict[str, Any]) -> List[str]:
    w = n.get("widgets_values")
    if isinstance(w, dict):
        return sorted(str(k) for k in w)
    return [str(i) for i in range(len(w) if isinstance(w, list) else 0)]


def _is_model_value(v: Any) -> bool:
    return isinstance(v, str) and v.lower().endswith(MODEL_EXTS)


def _outgoing(links: Dict[Tuple[str, int, str, int], Any]) -> set:
    return {k[0] for k in links}


def _outputs(nodes: Dict[str, Dict[str, Any]], links) -> set:
    has_out = _outgoing(links)
    res = set()
    for nid, n in nodes.items():
        t = str(n.get("type") or "").lower()
        if nid not in has_out and any(h in t for h in _OUTPUT_HINTS):
            res.add(nid)
    return res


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
        wa, wb = _widgets(x), _widgets(y)
        keys = _widget_keys(y) if len(wb) >= len(wa) else _widget_keys(x)
        for i in range(max(len(wa), len(wb))):
            va = wa[i] if i < len(wa) else None
            vb = wb[i] if i < len(wb) else None
            if va != vb:
                kind = "model_changed" if (_is_model_value(va) or _is_model_value(vb)) else "widget_changed"
                changes.append({**base, "kind": kind, "widget": keys[i] if i < len(keys) else str(i),
                                "before": va, "after": vb})
    la, lb = _links(a), _links(b)
    for k in sorted(set(lb) - set(la), key=str):
        changes.append({"kind": "link_added", "from": [k[0], k[1]], "to": [k[2], k[3]], "type": lb[k]})
    for k in sorted(set(la) - set(lb), key=str):
        changes.append({"kind": "link_removed", "from": [k[0], k[1]], "to": [k[2], k[3]], "type": la[k]})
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
            try:
                before = load_saved(body.get("saved"))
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
        return web.json_response({"success": True, "data": data})
