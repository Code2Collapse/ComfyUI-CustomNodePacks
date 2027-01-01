"""Creatures of Face Guide GNM (C2C) for its panel (L9.692). Read only, local only.

  GET /c2c/gnm/creatures
    -> 200 {"ok": true, "creatures": [Creature], "sliders": [Slider], "folder": str}
       Creature {"id", "name", "group", "lip_quality", "has_skin", "has_teeth", "turn_ok_deg", "licence", "credit", "link",
                 "warning", "usable", "thumb"};  Slider {"key", "label", "min", "max", "step", "default"}
       A damaged file stays in the list with usable = false and the reason in warning.
  GET /c2c/gnm/creatures/thumb?id=<Creature.id>
    -> 200 image/png, 256 x 256, with an ETag (the file's hash); 304 when it did not change
  Errors: JSON {"ok": false, "code", "error", "fix": {"widget", "action", "label", "value"}}, the shape of the
  Face Landmarks preview route.

The texts come out of files that can be made by anyone: show them as text, never as HTML. Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Tuple
from urllib.parse import quote

_REGISTERED = False
_THUMBS: "OrderedDict[str, bytes]" = OrderedDict()                      # file hash -> PNG
GROUPS = ("apes", "cats", "hoofed", "fantasy", "mine", "dogs", "bears", "rodents", "reptiles", "birds")
QUALITY = ("high", "medium", "low", "jaw_only")


class RouteError(ValueError):
    def __init__(self, status: int, code: str, text: str, label: str, widget: str = "creature", action: str = "focus", value=None):
        super().__init__(text)
        self.status, self.code = status, code
        self.fix = {"widget": widget, "action": action, "label": label, "value": value}

    def payload(self) -> dict:
        return {"ok": False, "code": self.code, "error": str(self), "fix": self.fix}


def _entry(cid: str, path: str) -> dict:
    from .gnm_guide import creature as CR, weights as WT

    mine = cid.startswith("user:")
    out = {"id": cid, "name": cid.split(":", 1)[1], "group": "mine" if mine else "fantasy", "lip_quality": "low", "has_skin": False,
           "has_teeth": False, "turn_ok_deg": None, "licence": "", "credit": "", "link": "", "warning": "", "usable": False,
           "thumb": "/c2c/gnm/creatures/thumb?id=" + quote(cid, safe="")}
    try:
        d = CR.describe(path, WT.FILES["head"].sha256)
    except CR.CreatureError as exc:
        return {**out, "warning": str(exc)}
    except Exception as exc:  # noqa: BLE001 - one file never empties the whole list
        return {**out, "warning": f"Face Guide GNM: this creature file cannot be read ({type(exc).__name__})."}
    m = d["meta"]
    text = lambda k: m.get(k) or ""                                                                # noqa: E731
    turn = m["turn_ok_deg"]
    link = text("link")
    out.update(name=text("name") or out["name"], lip_quality=m.get("lip_quality") if m.get("lip_quality") in QUALITY else "low",
               has_skin=True, has_teeth=d["has_mouth"], turn_ok_deg=turn, licence=text("licence"), credit=text("author"),
               link=link if link.startswith("https://") else "", usable=True,
               warning="" if turn is None or turn >= 10 else f"Tried only up to {turn:g} degrees of head turn.")
    if not mine and m.get("group") in GROUPS:
        out["group"] = m["group"]
    return out


def creature_list() -> dict:
    from .gnm_guide import creature as CR

    return {"ok": True, "creatures": [_entry(i, p) for i, p in CR.available().items()], "sliders": CR.slider_list(),
            "folder": CR.user_dir()}


def thumb(cid: str, known: str = "") -> Tuple[Optional[bytes], str]:
    """(PNG, etag); PNG is None when `known` (If-None-Match) is still right."""
    from .gnm_guide import creature as CR

    try:
        path = CR.find(cid)
    except CR.CreatureError as exc:
        raise RouteError(404, "missing", str(exc), "Choose another creature") from exc
    try:
        key = CR.file_hash(path)
        etag = f'"{key[:32]}"'
        if etag in [k.strip().removeprefix("W/") for k in known.split(",")]:
            return None, etag
        png = _THUMBS.get(key)
        if png is None:
            png = _THUMBS[key] = CR.thumbnail(path)
            while len(_THUMBS) > 64:
                _THUMBS.popitem(last=False)
        return png, etag
    except CR.CreatureError as exc:
        raise RouteError(422, exc.code, str(exc), "Choose another creature") from exc
    except OSError as exc:
        raise RouteError(404, "missing", f"Face Guide GNM: the file of {cid[:80]!r} cannot be read ({exc.strerror}).",
                         "Choose another creature") from exc


def register_routes(server=None) -> bool:
    global _REGISTERED
    if _REGISTERED:
        return True
    try:
        import asyncio

        from aiohttp import web
        if server is None:
            import server as _srv
            server = getattr(_srv.PromptServer, "instance", None)
        routes = getattr(server, "routes", None)
        if routes is None:
            return False
    except Exception:  # noqa: BLE001 - outside ComfyUI
        return False
    from ._local_ui_guard import refuse_remote

    def fail(e: RouteError):
        return web.json_response(e.payload(), status=e.status, headers={"Cache-Control": "no-store"})

    async def answer(request, work):
        if refuse_remote(request, "The creature list") is not None:
            return fail(RouteError(403, "local_only", "The creature list works only from ComfyUI on this machine.",
                                   "Open ComfyUI on this machine", ""))
        try:
            return await asyncio.get_running_loop().run_in_executor(None, work)
        except RouteError as e:
            return fail(e)
        except Exception as exc:  # noqa: BLE001
            return fail(RouteError(500, "failed", f"{type(exc).__name__}: {exc}", "See ComfyUI's log", ""))

    @routes.get("/c2c/gnm/creatures")
    async def _list(request):
        return await answer(request, lambda: web.json_response(creature_list(), headers={"Cache-Control": "no-store"}))

    @routes.get("/c2c/gnm/creatures/thumb")
    async def _thumb(request):
        cid, known = request.rel_url.query.get("id", ""), request.headers.get("If-None-Match", "")

        def work():
            png, etag = thumb(cid, known)
            head = {"ETag": etag, "Cache-Control": "no-cache"}
            return web.Response(status=304, headers=head) if png is None else web.Response(body=png, content_type="image/png", headers=head)
        return await answer(request, work)

    _REGISTERED = True
    return True
