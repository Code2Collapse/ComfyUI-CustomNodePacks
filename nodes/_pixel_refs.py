"""L9.402 / L9.409: exact float pixel on click, shared by the Video Frame Player and the Video Comparer.
Moved verbatim from nodes/video_frame_player.py (which re-exports every name); the route stays GET /c2c/vfp/pixel.

License: Apache-2.0
"""
from __future__ import annotations

import torch


# L9.402 (2026-12-01): exact float pixel on click. The node keeps only a WEAK reference to the frames it was run on
# (no copy, no float cache: zero extra RAM; the tensor lives as long as ComfyUI's own cache keeps it), keyed by a random
# per-run token sent in the UI payload. Bounded to _PIXEL_REFS_MAX tokens; a lookup is one indexed read (O(1)).
import re as _re
import secrets as _secrets
import threading as _threading
import weakref as _weakref
from collections import OrderedDict as _OrderedDict

_PIXEL_REFS_MAX = 32
_PIXEL_REFS: "_OrderedDict[str, _weakref.ref]" = _OrderedDict()
_PIXEL_LOCK = _threading.Lock()
_PIXEL_TOKEN_RE = _re.compile(r"^[0-9a-f]{16}$")


def _pixel_register(frames: torch.Tensor) -> str:
    """Remember a weak reference to ``frames``; returns the token the browser sends back."""
    with _PIXEL_LOCK:
        for tok, ref in _PIXEL_REFS.items():          # same live tensor again (a re-run): same token, one entry
            if ref() is frames:
                _PIXEL_REFS.move_to_end(tok)
                return tok
        tok = _secrets.token_hex(8)
        _PIXEL_REFS[tok] = _weakref.ref(frames)
        while len(_PIXEL_REFS) > _PIXEL_REFS_MAX:
            _PIXEL_REFS.popitem(last=False)
    return tok


def _pixel_lookup(token, frame, x, y):
    """(http_status, json_body) for one pixel. Every parameter is validated; nothing touches the disk."""
    token = str(token or "")
    if not _PIXEL_TOKEN_RE.match(token):
        return 400, {"error": "invalid token"}
    try:
        frame, x, y = int(str(frame)), int(str(x)), int(str(y))
    except (TypeError, ValueError):
        return 400, {"error": "frame, x, y must be integers"}
    with _PIXEL_LOCK:
        ref = _PIXEL_REFS.get(token)
    t = ref() if ref is not None else None
    if t is None:
        return 410, {"error": "frames no longer in memory; re-run the node"}
    B, H, W, C = (int(v) for v in t.shape)
    if not (0 <= frame < B and 0 <= x < W and 0 <= y < H):
        return 400, {"error": f"out of range (frames {B}, size {W}x{H})"}
    vals = t[frame, y, x, :].detach().float().cpu().tolist()
    return 200, {"frame": frame, "x": x, "y": y, "channels": C, "dtype": str(t.dtype).replace("torch.", ""),
                 "value": [float(v) for v in vals]}


def register_pixel_routes(server) -> None:
    """GET /c2c/vfp/pixel?token=<16 hex>&frame=&x=&y= -> {frame, x, y, channels, dtype, value:[float...]}."""
    from aiohttp import web

    @server.routes.get("/c2c/vfp/pixel")
    async def _vfp_pixel(request):
        q = request.rel_url.query
        status, body = _pixel_lookup(q.get("token"), q.get("frame"), q.get("x"), q.get("y"))
        return web.json_response(body, status=status)
