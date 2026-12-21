"""C2C Farm dashboard REST routes (/c2c/farm/*) served by the local ComfyUI PromptServer.

Registered once at pack import (the Model-Browser lesson: routes that are
never registered are just 404s). All responses are JSON; role enforcement
(admin vs user) happens server-side from C2C_USER_NAME + users.json.
"""

from __future__ import annotations

import json
import logging
import os


def _c2c_refuse_remote(req, what: str = "This"):
    """agy review 2026-11-28: 403 unless the request comes from the ComfyUI page on this machine
    (nodes/_local_ui_guard.py) - this route reads / writes files, downloads, spends keys or changes server state."""
    try:
        from ._local_ui_guard import refuse_remote
    except ImportError:
        try:
            from ..nodes._local_ui_guard import refuse_remote          # renderfarm/ (pack root sibling of nodes/)
        except (ImportError, ValueError):
            from _local_ui_guard import refuse_remote                  # loaded by file path (tests / tools)
    return refuse_remote(req, what)

log = logging.getLogger("C2C.Farm.api")
_registered = False

_SHOT_ACTIONS = ("resume", "pause", "cancel")


def farm_action(body: dict, action: str, qm, sm, can_control) -> tuple[dict, int]:
    """Logic of POST /c2c/farm/{cancel,pause,resume,bump} -> (json, http status). No PromptServer needed (tests).

    {"job_id": ...}  the job verbs as before (resume = un-pause a locally queued job). L9.578: when that job is a
                     chunk of a shot and cannot simply be un-paused, resume falls through to the SHOT.
    {"shot_id": ...} cancel / pause / resume a whole shot; resume re-scans the shot folder and spools chunks only
                     for the frames that are missing or broken on disk.
    can_control(owner) -> bool decides permission (admins: anyone's; users: their own)."""
    shot_id = body.get("shot_id") or ""
    job_id = body.get("job_id") or ""
    if not shot_id:
        job = qm.get(job_id)
        if job is None:
            return {"ok": False, "error": f"unknown job {job_id}"}, 404
        if not can_control(job.user):
            return {"ok": False, "error": "permission denied — only admins can control "
                                          "other users' jobs (see config/users.json)"}, 403
        if action == "bump":
            ok = qm.bump(job_id, int(body.get("priority", job.priority + 1)))
        else:
            ok = getattr(qm, action)(job_id)
        if ok or action != "resume" or not getattr(job, "shot_id", "") or sm is None:
            return {"ok": bool(ok)}, 200
        shot_id = job.shot_id
    if action not in _SHOT_ACTIONS:
        return {"ok": False, "error": f"{action} is not a shot action (use one of {list(_SHOT_ACTIONS)})"}, 400
    shot = sm.get(shot_id) if sm is not None else None
    if shot is None:
        return {"ok": False, "error": f"unknown shot {shot_id}"}, 404
    if not can_control(shot.user):
        return {"ok": False, "error": "permission denied — only admins can control "
                                      "other users' shots (see config/users.json)"}, 403
    try:
        return getattr(sm, action)(shot_id), 200
    except (RuntimeError, ValueError) as exc:          # e.g. the courier upload failed on resume
        return {"ok": False, "shot_id": shot_id, "error": str(exc)[:500]}, 400


def register_routes():
    global _registered
    if _registered:
        return
    from aiohttp import web
    from server import PromptServer

    routes = PromptServer.instance.routes

    def _actor() -> dict:
        """Current local user (never raises — dashboard must render even
        when C2C_USER_NAME is unset; submits still fail loudly)."""
        from .user_config import get_user
        try:
            return get_user()
        except RuntimeError as exc:
            return {"name": os.environ.get("C2C_USER_NAME", ""), "role": "unset",
                    "error": str(exc), "projects": [], "max_concurrent_jobs": 0}

    def _qm():
        from .spooler.queue_manager import get_queue_manager
        return get_queue_manager()

    def _can_control(job_user: str) -> bool:
        from .user_config import can_control
        a = _actor()
        return bool(a.get("name")) and can_control(a["name"], job_user)

    @routes.get("/c2c/farm/user")
    async def farm_user(request):
        return web.json_response(_actor())

    @routes.get("/c2c/farm/jobs")
    async def farm_jobs(request):
        snap = _qm().snapshot()
        snap["actor"] = _actor()
        return web.json_response(snap)

    @routes.get("/c2c/farm/history")
    async def farm_history(request):
        from .logging.audit_db import get_audit_db
        q = request.rel_url.query
        rows = get_audit_db().query(
            user=q.get("user") or None, project=q.get("project") or None,
            status=q.get("status") or None, limit=int(q.get("limit", "200")))
        return web.json_response({"rows": rows})

    @routes.get("/c2c/farm/cluster")
    async def farm_cluster(request):
        import asyncio
        from .backends import get_adapter
        from .user_config import list_backends

        def probe(cfg):
            try:
                return get_adapter(cfg["name"]).capacity()
            except Exception as exc:  # noqa: BLE001
                return {"backend": cfg.get("name"), "reachable": False,
                        "error": str(exc)[:200]}

        cfgs = list_backends(enabled_only=False)
        results = await asyncio.gather(
            *(asyncio.to_thread(probe, c) for c in cfgs if c.get("enabled")),
            return_exceptions=False)
        disabled = [{"backend": c.get("name"), "reachable": False, "disabled": True}
                    for c in cfgs if not c.get("enabled")]
        return web.json_response({"backends": list(results) + disabled})

    @routes.get("/c2c/farm/preview/{job_id}")
    async def farm_preview(request):
        job = _qm().get(request.match_info["job_id"])
        if job is None or not job.remote_id:
            return web.json_response({"preview": None}, status=404)
        try:
            from .backends import get_adapter
            preview = get_adapter(job.backend_name).get_preview(job.remote_id)
        except Exception:  # noqa: BLE001
            preview = None
        return web.json_response({"preview": preview})

    async def _job_action(request, fn_name: str):
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            body = {}
        if not isinstance(body, dict):
            body = {}
        sm = None
        _j = _qm().get(body.get("job_id") or "") if not body.get("shot_id") else None
        if body.get("shot_id") or getattr(_j, "shot_id", ""):
            from .shots import get_shot_manager
            sm = get_shot_manager()
        payload, code = farm_action(body, fn_name, _qm(), sm, lambda owner: _can_control(owner))
        return web.json_response(payload, status=code)

    @routes.post("/c2c/farm/cancel")
    async def farm_cancel(request):
        _deny = _c2c_refuse_remote(request, "This action")
        if _deny is not None:
            return _deny
        return await _job_action(request, "cancel")

    @routes.post("/c2c/farm/pause")
    async def farm_pause(request):
        _deny = _c2c_refuse_remote(request, "This action")
        if _deny is not None:
            return _deny
        return await _job_action(request, "pause")

    @routes.post("/c2c/farm/resume")
    async def farm_resume(request):
        _deny = _c2c_refuse_remote(request, "This action")
        if _deny is not None:
            return _deny
        return await _job_action(request, "resume")

    @routes.post("/c2c/farm/bump")
    async def farm_bump(request):
        _deny = _c2c_refuse_remote(request, "This action")
        if _deny is not None:
            return _deny
        return await _job_action(request, "bump")

    # ── L9.578: shots (a frame range split into chunk jobs; resume skips frames already on disk) ──────────
    @routes.post("/c2c/farm/shot")
    async def farm_shot_create(request):
        _deny = _c2c_refuse_remote(request, "This action")
        if _deny is not None:
            return _deny
        import asyncio
        from .shots import submit_shot
        try:
            b = await request.json()
            shot = await asyncio.to_thread(
                submit_shot, b.get("prompt"), str(b.get("backend", "")), str(b.get("compute_profile", "")),
                int(b.get("priority", 5)), str(b.get("project_name", "")), int(b["frame_first"]),
                int(b["frame_last"]), int(b.get("chunk_size", 10)), str(b.get("frame_start_input", "")),
                str(b.get("frame_count_input", "")), str(b.get("prefix_input", "") or ""))
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            return web.json_response({"ok": False, "error": str(exc)[:500]}, status=400)
        from .shots import get_shot_manager
        return web.json_response({"ok": True, **get_shot_manager().status(shot.shot_id)})

    @routes.get("/c2c/farm/shots")
    async def farm_shots(request):
        _deny = _c2c_refuse_remote(request, "This list")
        if _deny is not None:
            return _deny
        from .shots import get_shot_manager
        return web.json_response({"shots": get_shot_manager().list()})

    @routes.get("/c2c/farm/shot/{shot_id}")
    async def farm_shot_status(request):
        _deny = _c2c_refuse_remote(request, "This list")
        if _deny is not None:
            return _deny
        from .shots import get_shot_manager
        sm = get_shot_manager()
        sid = request.match_info["shot_id"]
        if sm.get(sid) is None:
            return web.json_response({"ok": False, "error": f"unknown shot {sid}"}, status=404)
        return web.json_response({"ok": True, **sm.status(sid)})

    _registered = True
    log.info("C2C Farm dashboard routes registered under /c2c/farm/*")
