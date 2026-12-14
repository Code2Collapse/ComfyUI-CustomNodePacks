"""Body-mask routes of the Studio Window (L9.519 CONTRACT): find, click, track and status without a prompt.

The window's Find / Click / Track used to run as a prompt of the node (edit_json {"probe": 1, "do": ...}); that path keeps
working. These routes do the same work on the clip the window already has (the clip store key, or the key of the
window's preview folder, whose p*.jpg frames are stored into the clip store once), off the event loop, one tracker job
at a time (the lock inside _body_auto). Local only: a request from another machine is refused before any work.

  POST /c2c/body_mask/find    {"key"|"preview": K, "words": "", "finder": "auto"}
       -> {"ok", "key", "candidates": [{"id", "label", "score", "bbox": [x0,y0,x1,y1] frame px, "frame", "thumb_url",
           "object"}], "finder_model", "frame_w", "frame_h", "note"}
  POST /c2c/body_mask/click   {"key"|"preview": K, "frame": F, "object": OBJ | "x","y" frame px, "label": 1|0, "id": 1,
                               "model": "auto"}
       -> {"ok", "key", "id", "masks", "frame", "area", "tracker_model", "mask_url", "object"}
  POST /c2c/body_mask/track   {"key"|"preview": K, "object": OBJ | "objects": [OBJ], "model": "auto"}
       -> {"ok", "key", "tracks": [...], "area_per_frame": [0..1], "iou_to_prev": [0..1], "tracked_frames",
           "total_frames", "cancelled", "tracker_model"}    ComfyUI's Stop (POST /interrupt) ends it between frames
  GET  /c2c/body_mask/status?key=K[&masks=MID]
       -> {"ok", "key", "masks", "tracker_model", "finder_model", "model" (old joined "finder + tracker"),
           "total_frames", "tracked_frames", "mask_urls": {"<frame>": url}, "empty": [[a, b]]}
  GET  /c2c/body_mask/thumb?key=K&frame=F&box=x0,y0,x1,y1 (0..1)   small image/webp crop of a candidate
  GET  /c2c/mask_preview/frame?id=K.MID&frame=F&kind=alpha|overlay&max_dim=256   small image/webp for onion-skin

Every error: {"ok": false, "code", "error", "fix": {"widget", "action": "focus"|"set_widget", "label", "value"},
"models": [ids a Get button can fetch]}. The last track of a clip is kept in its folder (body_mask_last.json), so status
after Close/reopen (or a server restart, while the clip is stored) shows it again. Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

import json
import os
import re
import threading
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from . import _body_auto as auto
from . import _body_clip_store as clips

HEX32 = re.compile(r"^[0-9a-f]{32}$")
LAST = "body_mask_last.json"
_last_lock = threading.Lock()

FIX = {
    "no_tracker": ("model", "set_widget", "Get SAM 2.1"),
    "no_finder": ("finder", "set_widget", "Get a finder"),
    "finder_failed": ("finder", "set_widget", "Use the other finder"),
    "words": ("find_words", "focus", "Change the words"),
    "nothing_found": ("subject", "focus", "Click the subject"),
    "clip_gone": ("frames", "focus", "Get frames again"),
    "bad_request": ("subject", "focus", "Mark the subject"),
    "low_memory": ("model", "set_widget", "Use SAM 2.1 Small"),
    "interrupted": ("track", "focus", "Track again"),
    "failed": ("model", "focus", "See ComfyUI's log"),
}


class RouteError(ValueError):
    def __init__(self, code: str, text: str, models=()):
        super().__init__(text)
        self.code, self.models = code, list(models)


def error(code: str, text: str, models=()) -> dict:
    widget, action, label = FIX.get(code, FIX["failed"])
    value = None
    if code == "low_memory":
        value = "sam2.1_small"
    elif models:
        value = models[0]
        label = next((f"Get {auto.models.CATALOG[m].title}" for m in models if m in auto.models.CATALOG), label)
    return {"ok": False, "code": code, "error": text, "models": list(models),
            "fix": {"widget": widget, "action": action, "label": label, "value": value}}


def _interrupted() -> bool:
    try:
        import comfy.model_management as mm
        return bool(mm.processing_interrupted())
    except Exception:  # noqa: BLE001 - tests without ComfyUI
        return False


def _is_interrupt(exc: BaseException) -> bool:
    try:
        import comfy.model_management as mm
        return isinstance(exc, mm.InterruptProcessingException)
    except Exception:  # noqa: BLE001
        return False


def clear_stale_interrupt(server=None) -> None:
    """A Stop pressed while no prompt ran leaves the flag up (core clears it when the next prompt starts); a route job
    must not stop at once because of it. A running prompt keeps its flag."""
    try:
        import comfy.model_management as mm
        q = getattr(server, "prompt_queue", None)
        running = getattr(q, "currently_running", None) if q is not None else None
        if not running and mm.processing_interrupted():
            mm.interrupt_current_processing(False)
    except Exception:  # noqa: BLE001
        pass


def tick() -> None:
    """After each frame: Stop goes through as ComfyUI's exception."""
    if _interrupted():
        import comfy.model_management as mm
        raise mm.InterruptProcessingException()


def answer(work: Callable[[], dict]) -> dict:
    try:
        return {"ok": True, **work()}
    except RouteError as exc:
        return error(exc.code, str(exc), exc.models)
    except auto.AutoError as exc:
        return error(exc.code, str(exc), exc.fix)
    except clips.ClipGone as exc:
        return error("clip_gone", str(exc))
    except BaseException as exc:  # noqa: BLE001 - also Stop (an Exception or not, by core version)
        if _is_interrupt(exc):
            return error("interrupted", "Stopped. The frames finished until then are kept.")
        if not isinstance(exc, Exception):
            raise
        if auto._no_memory(exc):
            return error("low_memory", "There is not enough memory for this step. Choose a smaller model.")
        auto.log.exception("[C2C] body_mask route failed")
        text = (str(exc) or type(exc).__name__).splitlines()[0][:300]
        return error("failed", f"This step failed: {text} The whole error is in ComfyUI's log.")


# ── the clip ──────────────────────────────────────────────────────────────────────────────────────────────────
def _preview_root() -> str:
    from ._body_resize_run import _root
    return _root()


def resolve(body: dict, preview_root: Optional[str] = None, clip_root: Optional[str] = None) -> Tuple[str, int, int]:
    """(clip key, frame width, frame height) of a request. "key" = a clip store key; "preview" = the window's preview
    folder: its small frames go into the clip store once (same pixels = same key). Width/height are the plate's."""
    body = body if isinstance(body, dict) else {}
    key, prev = body.get("key"), body.get("preview")
    if isinstance(key, str) and HEX32.match(key):
        clip = clips.Clip(key, clip_root)
        return key, int(clip.w), int(clip.h)
    if not (isinstance(prev, str) and HEX32.match(prev)):
        raise RouteError("bad_request", "Send key (the stored clip) or preview (the window's preview), 32 hex digits.")
    folder = os.path.join(preview_root or _preview_root(), prev)
    try:
        with open(os.path.join(folder, "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        raise clips.ClipGone("The window's preview frames are gone. Press Refresh frames.") from None
    if not meta.get("has_image"):
        raise RouteError("clip_gone", "This preview has no picture. Connect image to the body node.")
    import torch
    pics = []
    for t in range(int(meta["n"])):
        im = cv2.imread(os.path.join(folder, f"p{t:05d}.jpg"), cv2.IMREAD_COLOR)
        if im is None:
            raise clips.ClipGone(f"Frame {t} of the preview is gone. Press Refresh frames.")
        pics.append(im[..., ::-1].astype(np.float32) / 255.0)
    key = clips.put(torch.from_numpy(np.stack(pics)), None, clip_root)
    return key, int(meta["w"]), int(meta["h"])


def _last_path(key: str, clip_root: Optional[str] = None) -> str:
    return os.path.join(clips.Clip(key, clip_root).path, LAST)


def _read_last(key: str, clip_root: Optional[str] = None) -> dict:
    try:
        with open(_last_path(key, clip_root), encoding="utf-8") as fh:
            got = json.load(fh)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_last(key: str, clip_root: Optional[str] = None, **kv) -> None:
    with _last_lock:
        got = _read_last(key, clip_root)
        got.update(kv)
        path = _last_path(key, clip_root)
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(got, fh)
            os.replace(path + ".tmp", path)
        except OSError as exc:
            auto.log.warning("[C2C] body_mask: the last track could not be kept: %s", exc)


def mask_url(key: str, mid: str, frame: int, kind: str = "alpha") -> str:
    return f"/c2c/mask_preview/frame?id={key}.{mid}&frame={int(frame)}&kind={kind}"


# ── the jobs ──────────────────────────────────────────────────────────────────────────────────────────────────
def do_find(body: dict, clip_root=None, preview_root=None) -> dict:
    key, W, H = resolve(body, preview_root, clip_root)
    got = auto.find(key, str(body.get("words") or ""), str(body.get("finder") or "auto"), tick)
    cands = []
    for o in got["objects"]:
        chip = o.get("chip") or {}
        x0, y0, x1, y1 = chip.get("box") or (0, 0, 1, 1)
        box = [round(x0 * W, 1), round(y0 * H, 1), round(x1 * W, 1), round(y1 * H, 1)]
        f = int(chip.get("frame", 0))
        cands.append({"id": o["id"], "label": o["label"], "score": float(chip.get("score") or 0.0), "bbox": box,
                      "frame": f, "is": o.get("is"),
                      "thumb_url": f"/c2c/body_mask/thumb?key={key}&frame={f}&box={x0},{y0},{x1},{y1}",
                      "object": {k: v for k, v in o.items() if k != "chip"}})
    finder = got.get("title") or got.get("finder")
    _write_last(key, clip_root, finder_model=finder)
    return {"key": key, "candidates": cands, "finder_model": finder, "frame_w": W, "frame_h": H,
            "note": got.get("note", ""), "more": got.get("more", 0)}


def _object(body: dict, W: int, H: int) -> dict:
    obj = body.get("object")
    if isinstance(obj, dict):
        return obj
    f, x, y = body.get("frame"), body.get("x"), body.get("y")
    if type(f) is not int or not all(isinstance(v, (int, float)) for v in (x, y)):
        raise RouteError("bad_request", "Send object, or frame with x and y in frame pixels.")
    lab = 0 if body.get("label") == 0 else 1
    return {"id": int(body.get("id") or 1), "label": str(body.get("name") or "Subject"),
            "keys": {str(f): {"boxes": [], "points": [{"x": min(1.0, max(0.0, x / W)),
                                                         "y": min(1.0, max(0.0, y / H)), "label": lab}]}}}


def do_click(body: dict, clip_root=None, preview_root=None) -> dict:
    key, W, H = resolve(body, preview_root, clip_root)
    if type(body.get("frame")) is not int:
        raise RouteError("bad_request", "The click has no frame number.")
    obj = _object(body, W, H)
    got = auto.cut(key, obj, body["frame"], str(body.get("model") or "auto"))
    return {"key": key, "id": got["id"], "masks": got["masks"], "frame": got["frame"], "area": got["area"],
            "tracker_model": got["title"], "model_file": got["model"], "object": obj,
            "mask_url": mask_url(key, got["masks"], got["frame"])}


def health(masks, n: int) -> Tuple[list, list]:
    """(area share per frame, IoU with the previous frame) of stored small masks; 0 where a frame is not known."""
    known = masks.known()
    area, iou, prev = [], [], None
    for t in range(n):
        m = masks.read(t) if known[t] else None
        area.append(round(float(m.mean()), 5) if m is not None else 0.0)
        if t == 0 or m is None or prev is None:
            iou.append(1.0 if t == 0 and m is not None else 0.0)
        else:
            union = np.logical_or(m, prev).sum()
            iou.append(round(float(np.logical_and(m, prev).sum() / union), 5) if union else 1.0)
        prev = m
    return area, iou


def do_track(body: dict, clip_root=None, preview_root=None) -> dict:
    key, W, H = resolve(body, preview_root, clip_root)
    objs = body.get("objects") if isinstance(body.get("objects"), list) else (
        [body["object"]] if isinstance(body.get("object"), dict) else None)
    if not objs:
        raise RouteError("bad_request", "Mark a subject first, then track.")
    if len({auto._number(o) for o in objs}) != len(objs):
        raise RouteError("bad_request", "Two subjects have the same number.")
    model = str(body.get("model") or "auto")
    tracks = [auto.track(key, o, model, tick, _interrupted) for o in objs]
    clip = clips.Clip(key, clip_root)
    first = tracks[0]
    area, iou = health(clip.masks(first["masks"]), clip.n)
    done = int(first["done"])
    _write_last(key, clip_root, masks=first["masks"], tracker_model=first["title"], id=first["id"],
                ids={str(t["id"]): t["masks"] for t in tracks})
    return {"key": key, "tracks": tracks, "area_per_frame": area, "iou_to_prev": iou, "tracked_frames": done,
            "total_frames": clip.n, "cancelled": any(t["cancelled"] for t in tracks), "tracker_model": first["title"]}


def do_status(key: str, mid: Optional[str] = None, clip_root=None) -> dict:
    if not (isinstance(key, str) and HEX32.match(key)):
        raise RouteError("bad_request", "key must be the stored clip (32 hex digits).")
    clip = clips.Clip(key, clip_root)
    last = _read_last(key, clip_root)
    mid = mid or last.get("masks")
    tracker, finder = last.get("tracker_model") or "", last.get("finder_model") or ""
    out = {"key": key, "masks": mid, "tracker_model": tracker, "finder_model": finder,
           "model": " + ".join(x for x in (finder, tracker) if x), "total_frames": clip.n, "tracked_frames": 0,
           "mask_urls": {}, "empty": []}
    if mid and HEX32.match(str(mid)):
        masks = auto._stored(clip, mid)
        if masks is not None:
            known, empty = masks.state()
            out["tracked_frames"] = int(np.asarray(known).sum())
            out["empty"] = auto.ranges(empty)
            out["mask_urls"] = {str(t): mask_url(key, mid, t) for t in np.flatnonzero(known).tolist()}
    return out


# ── pictures ──────────────────────────────────────────────────────────────────────────────────────────────────
def _webp(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, 80])
    if not ok:
        ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def _fit(img: np.ndarray, max_dim: int, nearest: bool = False) -> np.ndarray:
    h, w = img.shape[:2]
    k = max_dim / max(h, w)
    if k >= 1:
        return img
    return cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))),
                      interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def preview_frame(ident: str, frame: int, kind: str = "alpha", max_dim: int = 256, clip_root=None) -> Optional[bytes]:
    """Small mask picture for onion-skin: alpha = grey mask; overlay = transparent picture, mask in colour."""
    key, _, mid = str(ident or "").partition(".")
    if not (HEX32.match(key) and HEX32.match(mid)) or kind not in ("alpha", "overlay"):
        raise RouteError("bad_request", "id must be <clip key>.<masks>, kind alpha or overlay.")
    clip = clips.Clip(key, clip_root)
    masks = auto._stored(clip, mid) if 0 <= frame < clip.n else None
    if masks is None or not masks.known()[frame]:
        return None
    m = masks.read(frame).astype(np.uint8) * 255
    max_dim = max(16, min(2048, int(max_dim)))
    if kind == "alpha":
        return _webp(_fit(m, max_dim, True))
    rgba = np.zeros((*m.shape, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 96, 48, 255                 # BGR: the house hot red-magenta
    rgba[..., 3] = (m.astype(np.uint16) * 160 // 255).astype(np.uint8)
    return _webp(_fit(rgba, max_dim))


def thumb(key: str, frame: int, box: str, max_dim: int = 160, clip_root=None) -> bytes:
    if not HEX32.match(str(key or "")):
        raise RouteError("bad_request", "key must be the stored clip.")
    clip = clips.Clip(key, clip_root)
    try:
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box.split(","))
    except ValueError:
        raise RouteError("bad_request", "box must be x0,y0,x1,y1 from 0 to 1.") from None
    if not 0 <= frame < clip.n:
        raise RouteError("bad_request", f"Frame {frame} is outside the clip ({clip.n} frames).")
    im = clip.frame(frame)
    h, w = im.shape[:2]
    a, b = int(x0 * w), int(y0 * h)
    crop = im[b:max(b + 1, int(y1 * h)), a:max(a + 1, int(x1 * w))]
    return _webp(_fit(np.ascontiguousarray(crop[..., ::-1]), max(16, min(512, int(max_dim)))))


# ── routes ────────────────────────────────────────────────────────────────────────────────────────────────────
def register_routes(server) -> None:
    import asyncio

    from aiohttp import web

    from ._local_ui_guard import refuse_remote

    async def off_loop(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    def status_of(got: dict) -> int:
        if got["ok"]:
            return 200
        return {"clip_gone": 404, "bad_request": 400, "interrupted": 409, "low_memory": 507}.get(got["code"], 500 if
                                                                                                   got["code"] == "failed" else 409)

    def deny(request):
        d = refuse_remote(request, "The body mask window")
        if d is None:
            return None
        got = error("local_only", "The body mask window works only from the ComfyUI page on this machine.")
        got["fix"] = {"widget": "", "action": "focus", "label": "Open ComfyUI on this machine", "value": None}
        return web.json_response(got, status=403)

    def post(path, work):
        @server.routes.post(path)
        async def _route(request):
            d = deny(request)
            if d is not None:
                return d
            try:
                body = await request.json()
            except Exception:  # noqa: BLE001
                body = None
            if not isinstance(body, dict):
                got = error("bad_request", "Send a JSON object.")
            else:
                clear_stale_interrupt(server)
                got = await off_loop(answer, lambda: work(body))
            return web.json_response(got, status=status_of(got), headers={"Cache-Control": "no-store"})
        return _route

    post("/c2c/body_mask/find", do_find)
    post("/c2c/body_mask/click", do_click)
    post("/c2c/body_mask/track", do_track)

    @server.routes.get("/c2c/body_mask/status")
    async def _status(request):
        d = deny(request)
        if d is not None:
            return d
        q = request.query
        got = await off_loop(answer, lambda: do_status(q.get("key", ""), q.get("masks") or None))
        return web.json_response(got, status=status_of(got), headers={"Cache-Control": "no-store"})

    def _int(v, default):
        return int(v) if re.fullmatch(r"[0-9]{1,6}", str(v or "")) else default

    async def _picture(request, make):
        d = deny(request)
        if d is not None:
            return d
        holder = {}

        def work():
            holder["img"] = make()
            return {}
        got = await off_loop(answer, work)
        if not got["ok"]:
            return web.json_response(got, status=status_of(got))
        img = holder.get("img")
        if img is None:
            return web.json_response(error("bad_request", "This frame has no mask yet."), status=404)
        kind = "image/webp" if img[:4] == b"RIFF" else "image/png"
        return web.Response(body=img, content_type=kind, headers={"Cache-Control": "no-store"})

    @server.routes.get("/c2c/body_mask/thumb")
    async def _thumb(request):
        q = request.query
        return await _picture(request, lambda: thumb(q.get("key", ""), _int(q.get("frame"), -1), q.get("box", ""),
                                                     _int(q.get("max_dim"), 160)))

    @server.routes.get("/c2c/mask_preview/frame")
    async def _frame(request):
        q = request.query
        return await _picture(request, lambda: preview_frame(q.get("id", ""), _int(q.get("frame"), -1),
                                                             q.get("kind", "alpha"), _int(q.get("max_dim"), 256)))
