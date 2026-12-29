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


# 2026-12-02 (measured live): a weak reference alone is not enough - core's cache dropped the input tensors right after
# the run, so every click answered 410. The most recent CPU tensors are now also kept STRONGLY, newest first, up to a
# byte budget (C2C_PIXEL_KEEP_MB, default 256; 0 = weak only). A tensor larger than the budget, or on a GPU, stays weak
# only (never hold VRAM or a whole 4K clip for a readout).
import os as _os

_KEEP: "_OrderedDict[str, torch.Tensor]" = _OrderedDict()


def _keep_budget() -> int:
    """Env C2C_PIXEL_KEEP_MB wins, else the C2C setting c2c.video.pixelKeepMB, else 256 (L9.356)."""
    try:
        try:
            from . import _c2c_saved_setting as _SS
        except ImportError:  # loaded top-level (tests)
            import _c2c_saved_setting as _SS  # type: ignore
        return max(0, int(float(_SS.get("c2c.video.pixelKeepMB", 256, env="C2C_PIXEL_KEEP_MB",
                                        parse=float)) * 1024 * 1024))
    except Exception:  # noqa: BLE001 - a broken setting never breaks the readout
        try:
            return max(0, int(float(_os.environ.get("C2C_PIXEL_KEEP_MB", "256")) * 1024 * 1024))
        except ValueError:
            return 256 * 1024 * 1024


def _nbytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def _keep(tok: str, frames: torch.Tensor) -> None:
    """Hold ``frames`` strongly under the budget (lock held by the caller); evict the oldest kept ones first."""
    budget = _keep_budget()
    if budget <= 0 or frames.device.type != "cpu" or _nbytes(frames) > budget:
        return
    _KEEP[tok] = frames
    _KEEP.move_to_end(tok)
    total = sum(_nbytes(t) for t in _KEEP.values())
    while _KEEP and total > budget:
        _, old = _KEEP.popitem(last=False)
        total -= _nbytes(old)


def _pixel_register(frames: torch.Tensor) -> str:
    """Remember ``frames`` (weakly, plus strongly within the keep budget); returns the token the browser sends back."""
    with _PIXEL_LOCK:
        for tok, ref in _PIXEL_REFS.items():          # same live tensor again (a re-run): same token, one entry
            if ref() is frames:
                _PIXEL_REFS.move_to_end(tok)
                _keep(tok, frames)
                return tok
        tok = _secrets.token_hex(8)
        _PIXEL_REFS[tok] = _weakref.ref(frames)
        _keep(tok, frames)
        while len(_PIXEL_REFS) > _PIXEL_REFS_MAX:
            old, _ = _PIXEL_REFS.popitem(last=False)
            _KEEP.pop(old, None)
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


def _pixel_frame(token, frame):
    """(200, one frame as an [H,W,C] float32 CPU copy) or (status, {"error"}). For the comparer's full-precision
    Erase / Align (L9.589 U3); the same token rules as _pixel_lookup."""
    token = str(token or "")
    if not _PIXEL_TOKEN_RE.match(token):
        return 400, {"error": "invalid token"}
    with _PIXEL_LOCK:
        ref = _PIXEL_REFS.get(token)
    t = ref() if ref is not None else None
    if t is None:
        return 410, {"error": "frames no longer in memory; re-run the node"}
    if isinstance(frame, bool) or not isinstance(frame, int) or not 0 <= frame < int(t.shape[0]):
        return 400, {"error": f"out of range (frames {int(t.shape[0])})"}
    return 200, t[frame].detach().to("cpu", torch.float32, copy=True)


def register_pixel_routes(server) -> None:
    """GET /c2c/vfp/pixel?token=<16 hex>&frame=&x=&y= -> {frame, x, y, channels, dtype, value:[float...]}."""
    from aiohttp import web

    @server.routes.get("/c2c/vfp/pixel")
    async def _vfp_pixel(request):
        q = request.rel_url.query
        status, body = _pixel_lookup(q.get("token"), q.get("frame"), q.get("x"), q.get("y"))
        return web.json_response(body, status=status)
