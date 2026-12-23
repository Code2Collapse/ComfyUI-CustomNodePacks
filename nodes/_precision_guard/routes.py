"""L9.605 routes (NEON_CONTRACT section 2): GET/POST /c2c/precision/config, GET /c2c/precision/last (S1),
GET /c2c/precision/registry, POST /c2c/precision/classes (S3). L9.618: GET /last takes an optional
``workflow_id`` (the root graph id, contract v1.3.1).

POST /config, GET /last, GET /registry and POST /classes refuse non-local clients
(``nodes/_local_ui_guard.refuse_remote``, fail closed). GET /config stays open as the contract says (it carries no
node data; the same body is broadcast on change). Routes only read copies made under a lock, stage config, or write
the one user deny file; they never walk the filesystem.
"""
from __future__ import annotations

from . import advisor, config, hooks, records, registry, rescue, universal


def _refuse(request, what):
    try:
        from .._local_ui_guard import refuse_remote
    except Exception:  # noqa: BLE001 - no guard: refuse (fail closed)
        from aiohttp import web
        return web.json_response({"error": "unavailable"}, status=503)
    return refuse_remote(request, what)


def config_body():
    return config.config_body(hooks.HOOKS, any(v for k, v in hooks.HOOKS.items()))


def registry_body():
    """Contract 2 ``GET /registry``. ``allow`` = the S4 repair recipes (rescue.allow_body)."""
    return {"version": 1, "registry_version": registry.REGISTRY_VERSION, "allow": rescue.allow_body(),
            "deny": registry.effective_deny(), "by_design": sorted(registry.BY_DESIGN), "io": advisor.io_body(),
            "lanczos_callers": sorted(registry.LANCZOS_CALLERS),
            # L9.643 (appended): universal repair - learned class states, excluded classes seen so far, limits
            "universal": universal.body()}


def register_routes(server) -> None:
    from aiohttp import web
    routes = server.routes

    @routes.get("/c2c/precision/config")
    async def _get_config(_request):  # noqa: ANN001
        return web.json_response(config_body())

    @routes.post("/c2c/precision/config")
    async def _post_config(request):  # noqa: ANN001
        denied = _refuse(request, "Precision Guard settings")
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"error": "invalid JSON", "field": ""}, status=400)
        _changed, err = config.stage(body)
        if err is not None:
            return web.json_response(err[1], status=err[0])
        out = config_body()
        try:
            server.send_sync("c2c.precision.config", out, None)     # broadcast
        except Exception:  # noqa: BLE001
            pass
        return web.json_response(out)

    @routes.get("/c2c/precision/last")
    async def _get_last(request):  # noqa: ANN001
        denied = _refuse(request, "Precision Guard records")
        if denied is not None:
            return denied
        pid = request.query.get("prompt_id") or None
        wid = request.query.get("workflow_id") or None          # L9.618 (contract v1.3.1); absent = unchanged
        if wid is not None and len(wid) > records.MAX_WORKFLOW_ID:
            return web.json_response({"error": "workflow_id too long", "field": "workflow_id"}, status=400)
        data = records.last(pid, wid)
        if data is None and pid is None and wid is not None:
            # L9.633 (contract v1.3.2): a fresh graph asks by workflow_id before its first run - nothing to show yet,
            # not an error (the 404 logged a console error on every new workflow). prompt_id lookups keep the 404.
            return web.json_response({"last": None, "workflow_id": wid})
        if data is None:
            return web.json_response({"error": "unknown_prompt"}, status=404)
        return web.json_response(data)

    @routes.get("/c2c/precision/registry")
    async def _get_registry(request):  # noqa: ANN001
        denied = _refuse(request, "Precision Guard registry")
        if denied is not None:
            return denied
        return web.json_response(registry_body())

    @routes.post("/c2c/precision/classes")
    async def _post_classes(request):  # noqa: ANN001
        denied = _refuse(request, "Precision Guard class lists")
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"error": "invalid JSON", "field": ""}, status=400)
        parsed, err = registry.validate_classes_body(body)
        if err is not None:
            return web.json_response(err, status=400)
        try:
            registry.update_user_deny(*parsed)
        except ValueError as exc:
            return web.json_response({"error": str(exc), "field": ""}, status=400)  # either list may overflow
        except OSError as exc:
            return web.json_response({"error": f"could not write the class list: {exc}", "field": ""}, status=500)
        return web.json_response(registry_body())

    @routes.post("/c2c/precision/universal")
    async def _post_universal(request):  # noqa: ANN001
        """L9.643: ``{"forget": [class_type...] | "all"}`` drops learned universal states (qualified / vetoed / no gain /
        non-deterministic), so those node types are qualified again. Local clients only."""
        denied = _refuse(request, "Precision Guard universal repair")
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"error": "invalid JSON", "field": ""}, status=400)
        names, err = universal.validate_forget(body)
        if err is not None:
            return web.json_response(err, status=400)
        n = universal.forget(names)
        out = registry_body()
        out["forgotten"] = n
        return web.json_response(out)
