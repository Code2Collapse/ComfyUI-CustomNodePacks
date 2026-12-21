"""L9.605 S1 routes (NEON_CONTRACT section 2): GET/POST /c2c/precision/config, GET /c2c/precision/last.

POST /config and GET /last refuse non-local clients (``nodes/_local_ui_guard.refuse_remote``, fail closed).
GET /config stays open as the contract says (it carries no node data; the same body is broadcast on change).
/registry and /classes come with the S3 advisor. Routes only read copies made under a lock or stage config; they
never walk the filesystem.
"""
from __future__ import annotations

from . import config, hooks, records


def _refuse(request, what):
    try:
        from .._local_ui_guard import refuse_remote
    except Exception:  # noqa: BLE001 - no guard: refuse (fail closed)
        from aiohttp import web
        return web.json_response({"error": "unavailable"}, status=503)
    return refuse_remote(request, what)


def config_body():
    return config.config_body(hooks.HOOKS, any(v for k, v in hooks.HOOKS.items()))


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
        data = records.last(pid)
        if data is None:
            return web.json_response({"error": "unknown_prompt"}, status=404)
        return web.json_response(data)
