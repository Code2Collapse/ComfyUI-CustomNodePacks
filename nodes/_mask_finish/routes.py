"""L9.632 route: GET /c2c/mask_finish/config (core mirrors every ``server.routes`` route under ``/api``, READ:
server.py ``api_routes`` in core 0.46.3; the front end calls ``api.fetchApi("/c2c/mask_finish/config")``).
Open like GET /c2c/precision/config: it carries no node data."""
from __future__ import annotations

from . import finish, hooks


def config_body():
    return {"version": 1, "installed": hooks.installed(), "disabled": hooks.killed(),
            "modes": list(finish.MODES), "apply_to": list(finish.APPLY_TO), "hooks": dict(hooks.HOOKS),
            "expand_px_max": finish.EXPAND_MAX, "feather_px_max": finish.FEATHER_MAX}


def register_routes(server) -> None:
    from aiohttp import web

    @server.routes.get("/c2c/mask_finish/config")
    async def _get_config(_request):  # noqa: ANN001
        return web.json_response(config_body())
