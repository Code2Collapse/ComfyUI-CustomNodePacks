"""Backend HTTP routes for Live-Action Movie Completion FX clips (MP4 / WebM / MOV / GIF).

Lets artists drop or upload real live-action movie clips (e.g. Spider-Man green-screen swings,
transparent VP9 WebM characters, action scenes) into ComfyUI/user/c2c_completion_clips/ and play
them at 60fps with real-time WebGL2 chroma-key / alpha / screen / cinema-letterbox compositing.
"""
from __future__ import annotations

import logging
import mimetypes
import os
import re
from pathlib import Path

from aiohttp import web

_LOG = logging.getLogger("C2C.CompletionClips")
_ALLOWED_EXTS = {".mp4", ".webm", ".mov", ".m4v", ".gif", ".webp"}
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def _clips_dirs() -> list[Path]:
    dirs: list[Path] = []
    try:
        import folder_paths  # type: ignore
        u_dir = Path(folder_paths.get_user_directory()) / "c2c_completion_clips"
        u_dir.mkdir(parents=True, exist_ok=True)
        dirs.append(u_dir)
    except Exception:
        fallback = Path.home() / "Desktop" / "ComfyUI" / "comfyui" / "user" / "c2c_completion_clips"
        try:
            fallback.mkdir(parents=True, exist_ok=True)
            dirs.append(fallback)
        except Exception:
            pass
    pkg_dir = Path(__file__).resolve().parent.parent / "completion_clips"
    if pkg_dir.is_dir():
        dirs.append(pkg_dir)
    return dirs


def _guess_key_mode(name: str) -> str:
    low = name.lower()
    if low.endswith(".webm") or low.endswith(".gif") or low.endswith(".webp") or "alpha" in low or "transparent" in low:
        return "alpha_webm"
    if "green" in low or "greenscreen" in low or "chroma" in low:
        return "chroma_green"
    if "blue" in low or "bluescreen" in low:
        return "chroma_blue"
    if "black" in low or "screen" in low or "vfx" in low or "spark" in low or "portal" in low:
        return "screen_black"
    return "cinema_letterbox"


def _find_clip(filename: str) -> Path | None:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return None
    for d in _clips_dirs():
        p = d / filename
        if p.is_file() and p.suffix.lower() in _ALLOWED_EXTS:
            return p
    return None


def register_routes(prompt_server=None) -> bool:
    if prompt_server is None:
        try:
            from server import PromptServer  # type: ignore
            prompt_server = PromptServer.instance
        except Exception:
            return False
    if prompt_server is None or getattr(prompt_server, "_c2c_completion_clips_routes", False):
        return False

    routes = prompt_server.routes

    @routes.get("/c2c/completion_fx/clips")
    async def _list_clips(request):
        dirs = _clips_dirs()
        seen = set()
        clips = []
        for d in dirs:
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if not p.is_file() or p.suffix.lower() not in _ALLOWED_EXTS or p.name in seen:
                    continue
                seen.add(p.name)
                clips.append({
                    "id": f"clip:{p.name}",
                    "name": p.name,
                    "label": p.stem.replace("_", " ").replace("-", " ").strip(),
                    "ext": p.suffix.lower(),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                    "suggested_key": _guess_key_mode(p.name),
                    "url": f"/c2c/completion_fx/file/{p.name}",
                })
        return web.json_response({
            "clips": clips,
            "folder": str(dirs[0]) if dirs else "",
        })

    @routes.get("/c2c/completion_fx/file/{filename}")
    async def _serve_clip(request):
        fn = request.match_info.get("filename", "")
        p = _find_clip(fn)
        if p is None:
            return web.Response(status=404, text="Clip not found")
        mime, _ = mimetypes.guess_type(str(p))
        return web.FileResponse(path=p, headers={"Content-Type": mime or "application/octet-stream", "Cache-Control": "public, max-age=3600"})

    @routes.post("/c2c/completion_fx/upload")
    async def _upload_clip(request):
        dirs = _clips_dirs()
        if not dirs:
            return web.json_response({"ok": False, "error": "No writable clip folder"}, status=500)
        target_dir = dirs[0]
        target_dir.mkdir(parents=True, exist_ok=True)
        reader = await request.multipart()
        saved = []
        while True:
            part = await reader.next()
            if part is None:
                break
            raw_name = part.filename or ""
            ext = Path(raw_name).suffix.lower()
            if ext not in _ALLOWED_EXTS:
                continue
            clean = _SAFE_NAME_RE.sub("_", Path(raw_name).stem).strip("._ ") or "movie_clip"
            dest = target_dir / f"{clean}{ext}"
            with open(dest, "wb") as f:
                while True:
                    chunk = await part.read_chunk(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
            saved.append({"id": f"clip:{dest.name}", "name": dest.name, "suggested_key": _guess_key_mode(dest.name)})
        return web.json_response({"ok": bool(saved), "saved": saved, "folder": str(target_dir)})

    @routes.delete("/c2c/completion_fx/file/{filename}")
    async def _delete_clip(request):
        fn = request.match_info.get("filename", "")
        dirs = _clips_dirs()
        if not dirs or not fn or "/" in fn or "\\" in fn or ".." in fn:
            return web.json_response({"ok": False}, status=400)
        p = dirs[0] / fn
        if p.is_file():
            try:
                p.unlink()
                return web.json_response({"ok": True})
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=500)
        return web.json_response({"ok": False, "error": "Not found"}, status=404)

    prompt_server._c2c_completion_clips_routes = True
    _LOG.info("[C2C] Completion FX live-action clip routes registered (folder=%s)", _clips_dirs()[0] if _clips_dirs() else "none")
    return True
