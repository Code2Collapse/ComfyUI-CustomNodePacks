"""MaskPlacementMEC Phase 2 (L9.537): prompt-free track preview route, local only (same pattern as the body-mask
routes, CONTRACT L).

  POST /c2c/mask_placement/track_preview
       {"key"|"preview": K (32 hex, the clip store / the Studio preview folder, as /c2c/body_mask/*),
        "anchor": F, "mode": "1-point"|"2-point"|"4-point", "points": [[x, y], ...] frame px (empty = from quad),
        "quad": [[x, y] x4 TL,TR,BR,BL] frame px (needed when points is empty), "window_px": 31,
        "start": 0, "end": n-1}
    -> {"ok", "key", "mode", "frames": [t...], "points": [[[x, y]...] per frame], "quads": [[[x, y] x4] per frame],
        "status": [str per frame], "held_frames", "total_frames", "cancelled"}
Errors use the body-mask shape {"ok": false, "code", "error", "fix"}. A request from another machine is refused with
403 before any work. Nothing is written; the key/preview resolve only inside the clip store / preview root (32 hex
names, never a path). ComfyUI's Stop ends a run between frames. Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from . import _mask_placement_track as mpt

MAX_FRAMES = 2000


def do_track_preview(body: dict, preview_root: Optional[str] = None, clip_root: Optional[str] = None) -> dict:
    from . import _body_clip_store as clips
    from ._body_mask_routes import RouteError, resolve, tick

    key, fw, fh = resolve(body, preview_root, clip_root)
    clip = clips.Clip(key, clip_root)
    mode = body.get("mode", "4-point")
    if mode not in mpt.POINTS_NEEDED:
        raise RouteError("bad_request", f"mode must be one of {list(mpt.POINTS_NEEDED)}.")
    try:
        n = int(clip.n)
        start = int(body.get("start", 0))
        end = int(body.get("end", n - 1))
        anchor = int(body.get("anchor", start))
        window = int(body.get("window_px", 31))
    except (TypeError, ValueError):
        raise RouteError("bad_request", "anchor, start, end and window_px must be whole numbers.") from None
    start, end = max(0, start), min(n - 1, end)
    if not start <= anchor <= end:
        raise RouteError("bad_request", f"anchor {anchor} must be inside start..end ({start}..{end}) of the clip "
                                        f"({n} frames).")
    if end - start + 1 > MAX_FRAMES:
        raise RouteError("bad_request", f"At most {MAX_FRAMES} frames per preview; set start/end.")
    if not 7 <= window <= 201:
        raise RouteError("bad_request", "window_px must be 7..201.")
    quad = body.get("quad")
    try:
        q = np.asarray(quad, np.float64).reshape(4, 2) if quad is not None else None
    except (TypeError, ValueError):
        raise RouteError("bad_request", "quad must be 4 [x, y] points (TL, TR, BR, BL) in frame pixels.") from None
    pts_in = body.get("points") or []
    if not pts_in and q is None:
        raise RouteError("bad_request", "Send points, or the quad to take them from.")
    import json
    try:
        pts = mpt.parse_track_points(json.dumps(pts_in) if pts_in else "", mode,
                                     q if q is not None else np.zeros((4, 2)), fw, fh)
    except ValueError as exc:
        raise RouteError("bad_request", str(exc)) from None

    # stored frames may be smaller than the plate: track in stored pixels, answer in frame pixels
    full = bool(getattr(clip, "full", False))
    f0 = clip.frame(start, full=full)
    sx, sy = f0.shape[1] / float(fw), f0.shape[0] / float(fh)
    S = np.diag([sx, sy, 1.0])
    Si = np.linalg.inv(S)
    pts_s = pts * [sx, sy]
    mats, status, where = mpt.point_track(lambda t: clip.frame(start + t, full=full), end - start + 1,
                                          anchor - start, mode, pts_s, max(7, int(round(window * sx))), tick)
    quads = []
    for m in mats:
        if q is None:
            quads.append(None)
            continue
        M = Si @ np.asarray(m, np.float64) @ S
        quads.append(np.round(cv2.perspectiveTransform(q[None], M)[0], 2).tolist())
    pts_frame = [[[round(p[0] / sx, 2), round(p[1] / sy, 2)] for p in f] for f in where]
    return {"key": key, "mode": mode, "frames": list(range(start, end + 1)), "points": pts_frame, "quads": quads,
            "status": status, "held_frames": sum(s.startswith("held") for s in status), "total_frames": n,
            "cancelled": False}


def register_routes(server) -> None:
    import asyncio

    from aiohttp import web

    from ._body_mask_routes import answer, clear_stale_interrupt, error
    from ._local_ui_guard import refuse_remote

    @server.routes.post("/c2c/mask_placement/track_preview")
    async def _track_preview(request):
        if refuse_remote(request, "Mask Placement tracking") is not None:
            got = error("local_only", "Mask Placement tracking works only from the ComfyUI page on this machine.")
            got["fix"] = {"widget": "", "action": "focus", "label": "Open ComfyUI on this machine", "value": None}
            return web.json_response(got, status=403)
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            body = None
        if not isinstance(body, dict):
            got = error("bad_request", "Send a JSON object.")
        else:
            clear_stale_interrupt(server)
            got = await asyncio.get_running_loop().run_in_executor(None, answer, lambda: do_track_preview(body))
        code = 200 if got["ok"] else {"clip_gone": 404, "bad_request": 400, "interrupted": 409,
                                      "low_memory": 507}.get(got["code"], 500)
        return web.json_response(got, status=code, headers={"Cache-Control": "no-store"})
