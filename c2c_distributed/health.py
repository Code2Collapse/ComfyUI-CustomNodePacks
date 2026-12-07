"""L9.82 slice 5: worker health (A20 Part 16) - a read-only, loopback-only route plus the payload builder.

GET /c2c/distributed/health returns live GPU memory / utilisation / queue (scheduling.live_snapshot), the per-worker
diagnostics of every live TileService (tasks.TileService.snapshot, without the event log) and the liveness of every
open ProcessRanks group (procrun.ProcessRanks.alive). Nothing is started, loaded or changed by a request; the payload
is built only when asked (no polling, no graph walk). Paths, user names and secret-looking values are redacted.

Requests from anything but the ComfyUI page on this machine get 403 (nodes/_local_ui_guard: socket peer + Host +
Origin). Remote, authenticated access is slice 7. Design: docs/research/l982_gpu_distributed_design_2026-12-07.md
(workspace root), "Worker health" and slice table row 5.
"""
from __future__ import annotations

import re
import time
import weakref
from typing import Any, Callable, Dict, List, Optional

HEALTH_API_VERSION = 1
ROUTE = "/c2c/distributed/health"

_services: "weakref.WeakSet" = weakref.WeakSet()
_ranks: "weakref.WeakSet" = weakref.WeakSet()


def track_service(svc) -> None:
    """Called by TileService.__init__; weak, so a finished service disappears by itself."""
    try:
        _services.add(svc)
    except TypeError:
        pass


def track_ranks(pr) -> None:
    """Called by ProcessRanks.__init__."""
    try:
        _ranks.add(pr)
    except TypeError:
        pass


# ── redaction ────────────────────────────────────────────────────────────────────────────────────────────────────

_SECRET_KEY = re.compile(r"(secret|token|passw|api[_-]?key|auth|cookie|credential|private|hmac|nonce)", re.I)
_WIN_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\)[^\s'\"<>|,;]*")
_POSIX_PATH = re.compile(r"(?<![\w.:/])/(?:[^\s'\"<>|,;/]+/)+[^\s'\"<>|,;]*")
_LONG_HEX = re.compile(r"\b(?:[A-Fa-f0-9]{32,}|(?:sk|hf|ghp|gho|xox[a-z])[-_][A-Za-z0-9_-]{8,})\b")


def redact_text(s: str) -> str:
    s = _WIN_PATH.sub("<path>", s)
    s = _POSIX_PATH.sub("<path>", s)
    return _LONG_HEX.sub("<redacted>", s)


def redact(obj: Any, _key: str = "") -> Any:
    if _key and _SECRET_KEY.search(_key):
        return "<redacted>"
    if isinstance(obj, dict):
        return {str(k): redact(v, str(k)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v) for v in obj]
    if isinstance(obj, str):
        return redact_text(obj)
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    return redact_text(str(obj))


# ── payload ──────────────────────────────────────────────────────────────────────────────────────────────────────

def _gpu_list() -> List[dict]:
    from . import inventory
    return [{"index": g.get("index"), "name": g.get("name"), "memory_gb": g.get("memory_gb")}
            for g in inventory.gpus()]


def _service_entry(svc) -> dict:
    snap = svc.snapshot()
    workers = {}
    for wid, w in snap.get("workers", {}).items():
        workers[wid] = {k: v for k, v in w.items() if k != "log"}
        workers[wid]["healthy"] = bool(w.get("alive")) and not w.get("stuck")
    return {"api_version": snap.get("api_version"), "workers": workers, "pending": snap.get("pending"),
            "running": snap.get("running"), "jobs": snap.get("jobs")}


def _ranks_entry(pr) -> dict:
    try:
        alive = list(pr.alive())
    except Exception as exc:  # noqa: BLE001
        alive, err = None, f"{type(exc).__name__}"
    else:
        err = None
    return {"world": getattr(pr, "world", None), "backend": getattr(pr, "backend", None),
            "device_kind": getattr(pr, "device_kind", None), "closed": bool(getattr(pr, "closed", False)),
            "alive": alive, "error": err}


def payload(gpu_list: Optional[Callable[[], List[dict]]] = None) -> dict:
    """Build the health payload once. Every collector fails soft into ``notes``."""
    from . import enabled
    notes: List[str] = []
    try:
        gl = (gpu_list or _gpu_list)()
    except Exception as exc:  # noqa: BLE001
        gl = []
        notes.append(f"gpus: {type(exc).__name__}")
    try:
        from . import scheduling
        live = scheduling.live_snapshot(gl)
        notes.extend(live.pop("notes", []))
    except Exception as exc:  # noqa: BLE001
        live = None
        notes.append(f"live snapshot: {type(exc).__name__}")
    services = []
    for svc in list(_services):
        try:
            services.append(_service_entry(svc))
        except Exception as exc:  # noqa: BLE001
            notes.append(f"service: {type(exc).__name__}")
    ranks = [_ranks_entry(pr) for pr in list(_ranks) if not getattr(pr, "closed", False)]
    workers = [w for s in services for w in s["workers"].values()]
    procs = [a for r in ranks for a in (r["alive"] or [])]
    summary = {"services": len(services), "workers": len(workers),
               "workers_healthy": sum(1 for w in workers if w["healthy"]),
               "process_groups": len(ranks), "processes_alive": sum(1 for a in procs if a),
               "processes": len(procs)}
    return redact({"api_version": HEALTH_API_VERSION, "time": time.time(), "enabled": bool(enabled()),
                   "gpus": gl, "live": live, "services": services, "process_groups": ranks,
                   "summary": summary, "notes": notes})


# ── route ────────────────────────────────────────────────────────────────────────────────────────────────────────

def _refuse_remote(request):
    try:
        from ..nodes import _local_ui_guard as G
    except ImportError:                         # imported as a top-level package (tests, tools)
        from nodes import _local_ui_guard as G
    return G.refuse_remote(request, "The C2C Distributed health route")


async def handle(request):
    from aiohttp import web
    refused = _refuse_remote(request)
    if refused is not None:
        return refused
    import asyncio
    data = await asyncio.get_running_loop().run_in_executor(None, payload)
    return web.json_response(data, headers={"Cache-Control": "no-store"})


def register_routes(server) -> None:
    server.routes.get(ROUTE)(handle)


__all__ = ["HEALTH_API_VERSION", "ROUTE", "payload", "redact", "register_routes", "track_ranks", "track_service"]
