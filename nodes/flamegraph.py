"""
flamegraph.py — Phase 3: Execution Flame Graph.

Reads the ring buffer maintained by `mec_diagnostics_api._BUFFER` (populated by
`insight.py`'s execute() hook) and exposes a route that returns a sorted list
of per-node timing rows ready to render as a horizontal bar chart.

Route
-----
GET /mec/diagnostics/flamegraph?limit=50&prompt_id=...
    Returns:
        {
            "success": true,
            "data": {
                "prompt_id":   "...",
                "total_ms":    <sum>,
                "node_count":  N,
                "rows": [
                    {"node_id":"5", "node_class":"KSampler", "elapsed_ms":1234.5,
                     "cpu_ms":..., "vram_delta_mb":..., "error":false},
                    ...
                ]
            }
        }

The frontend (`js/mec_diagnostics_sidebar.js`) renders the "Flame" tab from
this payload.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger("MEC.flamegraph")


def _events_snapshot() -> List[Dict[str, Any]]:
    """Take a thread-safe snapshot of the diagnostics ring buffer."""
    try:
        from . import mec_diagnostics_api as diag  # type: ignore
    except Exception as e:
        log.warning("[flamegraph] mec_diagnostics_api unavailable: %s", e)
        return []
    with diag._BUFFER_LOCK:
        return list(diag._BUFFER)


def _graph_of(entry: Any) -> Optional[Dict[str, Any]]:
    """The API prompt dict of a core queue item: (number, prompt_id, prompt, extra_data, outputs, ...). Core keeps it
    as a TUPLE (history[pid]["prompt"] and currently_running values); the old check accepted a list only, so no
    class was ever resolved (L9.595)."""
    if isinstance(entry, (list, tuple)) and len(entry) >= 3 and isinstance(entry[2], dict):
        return entry[2]
    return None


def _prompt_graph(prompt_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """L9.595: the API prompt of ``prompt_id`` - the running one first, then that history entry (one lookup, not a
    copy of the whole history). Keys are execution ids: a subgraph node is '12:5' (nested '12:7:5')."""
    if not prompt_id:
        return None
    try:
        import server as _comfy_server  # type: ignore
        ps = _comfy_server.PromptServer.instance
        queue = getattr(ps, "prompt_queue", None) if ps is not None else None
        if queue is None:
            return None
        for item in list((getattr(queue, "currently_running", None) or {}).values()):
            if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1] == prompt_id:
                return _graph_of(item)
        try:
            hist = queue.get_history(prompt_id=prompt_id)
        except TypeError:
            hist = queue.get_history()
        entry = (hist or {}).get(prompt_id)
        return _graph_of(entry.get("prompt")) if isinstance(entry, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _class_in(graph: Optional[Dict[str, Any]], node_id: Any) -> Optional[str]:
    node = graph.get(str(node_id)) if isinstance(graph, dict) else None
    ct = node.get("class_type") if isinstance(node, dict) else None
    return str(ct) if ct else None


_UNSET: Any = object()


def _resolve_node_class(node_id: Any, prompt_id: Optional[str] = None, graph: Any = _UNSET) -> str:
    """Look up the node's class name from ComfyUI's live PromptServer state.

    Insight events only carry node_id (an execution id: '12:5' inside a subgraph); ComfyUI keeps the prompt graph
    on PromptServer.instance.prompt_queue. Best effort: the event's own prompt first (``graph`` when the caller
    already has it), then the legacy last_prompt, then every history entry; the id itself when nothing knows it.
    """
    if node_id is None:
        return "unknown"
    ct = _class_in(_prompt_graph(prompt_id) if graph is _UNSET else graph, node_id)
    if ct:
        return ct
    try:
        import server as _comfy_server  # type: ignore
        ps = _comfy_server.PromptServer.instance
        if ps is None:
            return str(node_id)
        last_prompt = getattr(ps, "last_prompt", None) or getattr(ps, "prompt", None)
        ct = _class_in(last_prompt, node_id)
        if ct:
            return ct
        # Fallback: search queue items
        queue = getattr(ps, "prompt_queue", None)
        if queue is not None:
            try:
                hist = queue.get_history()
                for _pid, entry in (hist or {}).items():
                    prompt = entry.get("prompt") if isinstance(entry, dict) else None
                    ct = _class_in(_graph_of(prompt), node_id)
                    if ct:
                        return ct
            except Exception:
                pass
    except Exception:
        pass
    return str(node_id)


def build_flamegraph(prompt_id: Optional[str] = None,
                     limit: int = 50) -> Dict[str, Any]:
    """Aggregate the ring buffer into a sorted timing report."""
    events = _events_snapshot()

    # Filter to node_done / node_error events with a non-zero elapsed_ms
    rows: List[Dict[str, Any]] = []
    last_prompt_id: Optional[str] = None
    graphs: Dict[Any, Optional[Dict[str, Any]]] = {}
    for ev in events:
        etype = ev.get("type")
        if etype not in ("node_done", "node_error"):
            continue
        pid = ev.get("prompt_id")
        if pid:
            last_prompt_id = pid
        if prompt_id and pid and pid != prompt_id:
            continue
        node_id = ev.get("node_id")
        if pid not in graphs:                          # one prompt lookup per prompt, not per row
            graphs[pid] = _prompt_graph(pid)
        rows.append({
            "node_id":       node_id,
            "node_class":    _resolve_node_class(node_id, pid, graphs[pid]),
            "elapsed_ms":    float(ev.get("elapsed_ms") or 0.0),
            "cpu_ms":        float(ev.get("cpu_ms") or 0.0),
            "vram_delta_mb": float(ev.get("vram_delta_mb") or 0.0),
            "vram_peak_mb":  float(ev.get("vram_peak_mb") or 0.0),
            "ram_delta_mb":  float(ev.get("ram_delta_mb") or 0.0),
            "error":         etype == "node_error",
            "exc_type":      ev.get("exc_type"),
            "exc_msg":       ev.get("exc_msg"),
            "ts":            ev.get("ts"),
            "prompt_id":     pid,
        })

    # If no prompt_id was given, restrict to the most recent prompt
    if not prompt_id and last_prompt_id is not None:
        rows = [r for r in rows if r.get("prompt_id") == last_prompt_id]

    rows.sort(key=lambda r: r["elapsed_ms"], reverse=True)
    rows = rows[:max(1, int(limit))]

    total_ms = sum(r["elapsed_ms"] for r in rows)

    return {
        "prompt_id":  prompt_id or last_prompt_id,
        "total_ms":   round(total_ms, 2),
        "node_count": len(rows),
        "rows":       rows,
    }


def register_routes(server: Any) -> None:
    try:
        from aiohttp import web
    except Exception as e:
        log.warning("[flamegraph] aiohttp unavailable: %s", e)
        return

    routes = server.routes

    @routes.get("/mec/diagnostics/flamegraph")
    async def _flame(req: web.Request) -> web.Response:
        try:
            limit = int(req.query.get("limit", "50"))
        except ValueError:
            limit = 50
        prompt_id = req.query.get("prompt_id") or None

        try:
            data = build_flamegraph(prompt_id=prompt_id, limit=limit)
        except Exception as e:
            log.exception("[flamegraph] build failed")
            return web.json_response(
                {"success": False, "error": "build_failed", "message": str(e)},
                status=500,
            )
        return web.json_response({"success": True, "data": data})

    log.info("[flamegraph] Route registered: GET /mec/diagnostics/flamegraph")
