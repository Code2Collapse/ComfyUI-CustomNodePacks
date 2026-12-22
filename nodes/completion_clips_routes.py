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
import uuid
from pathlib import Path, PurePath, PureWindowsPath

from aiohttp import web

_LOG = logging.getLogger("C2C.CompletionClips")
_ALLOWED_EXTS = {".mp4", ".webm", ".mov", ".m4v", ".gif", ".webp"}
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_USER_DIR: Path | None = None        # L9.607 X6: computed (and created) once, never a home-folder guess


def _refuse_remote(request, what: str):
    """L9.607 X3: 403 unless the request comes from the ComfyUI page on this machine (nodes/_local_ui_guard.py)."""
    try:
        from ._local_ui_guard import refuse_remote
    except ImportError:
        from _local_ui_guard import refuse_remote                  # loaded by file path (tests / tools)
    return refuse_remote(request, what)


def _upload_helpers():
    try:
        from .c2c_video import media_upload as MU
    except ImportError:
        from c2c_video import media_upload as MU                   # loaded by file path (tests / tools)
    return MU


def _plain_clip_name(name: str) -> str | None:
    """L9.607 X1: a bare file name with an allowed clip extension, or None. Refuses folders, '..', drive-relative
    names (``C:x.mp4`` makes pathlib drop the clip folder on Windows), NTFS streams (``x.mp4:ads``), UNC/absolute
    names and Windows device names."""
    fn = str(name or "")
    if not fn or fn != os.path.basename(fn) or "/" in fn or "\\" in fn or ":" in fn or ".." in fn:
        return None
    for pp in (PurePath(fn), PureWindowsPath(fn)):
        if pp.drive or pp.anchor or len(pp.parts) != 1:
            return None
    if fn.strip(" .") != fn or fn.split(".", 1)[0].lower() in _RESERVED:
        return None
    if Path(fn).suffix.lower() not in _ALLOWED_EXTS:
        return None
    return fn


def _inside(folder: Path, fn: str) -> Path | None:
    """The real path of ``folder/fn`` when it stays directly inside ``folder`` (no link escapes it), else None."""
    try:
        root = folder.resolve()
        p = (folder / fn).resolve()
        if os.path.commonpath([str(root), str(p)]) != str(root) or p.parent != root:
            return None
        return p
    except (OSError, ValueError):
        return None


def _user_clip_dir() -> Path | None:
    """ComfyUI/user/c2c_completion_clips (created once), or None outside ComfyUI - never a guessed home path."""
    global _USER_DIR
    if _USER_DIR is None:
        try:
            import folder_paths  # type: ignore
            u_dir = Path(folder_paths.get_user_directory()) / "c2c_completion_clips"
            u_dir.mkdir(parents=True, exist_ok=True)
            _USER_DIR = u_dir
        except Exception:  # noqa: BLE001 - no ComfyUI user folder: no writable clip folder (no invented path)
            return None
    return _USER_DIR


def _clips_dirs() -> list[Path]:
    dirs: list[Path] = []
    u_dir = _user_clip_dir()
    if u_dir is not None:
        dirs.append(u_dir)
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
    fn = _plain_clip_name(filename)
    if fn is None:
        return None
    for d in _clips_dirs():
        p = _inside(d, fn)
        if p is not None and p.is_file() and p.suffix.lower() in _ALLOWED_EXTS:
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
            "folder": "user/c2c_completion_clips" if _user_clip_dir() is not None else "",   # X6: no absolute path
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
        refused = _refuse_remote(request, "Uploading a completion clip")
        if refused is not None:
            return refused
        target_dir = _user_clip_dir()
        if target_dir is None:
            return web.json_response({"ok": False, "error": "No writable clip folder",
                                      "message": "No writable clip folder"}, status=500)
        MU = _upload_helpers()
        reader = await request.multipart()
        saved = []
        while True:
            part = await reader.next()
            if part is None:
                break
            raw_name = os.path.basename(str(part.filename or "").replace("\\", "/"))
            ext = Path(raw_name).suffix.lower()
            if ext not in _ALLOWED_EXTS:
                continue
            clean = _SAFE_NAME_RE.sub("_", Path(raw_name).stem).strip("._ ") or "movie_clip"
            if clean.split(".", 1)[0].lower() in _RESERVED:
                clean = f"{clean}_clip"
            dest = target_dir / f"{clean}{ext}"
            # L9.607 X2: the media_upload writer - size cap (413), magic-byte check (415), .part file moved into
            # place only when complete, and a free name instead of overwriting a clip with the same name.
            tmp = target_dir / f".{uuid.uuid4().hex}.part"
            w = MU._Writer(str(tmp), ext, raw_name)
            try:
                while True:
                    chunk = await part.read_chunk(1024 * 256)
                    if not chunk:
                        break
                    w.write(chunk)
                w.finish()
                final = Path(MU._free_name(str(dest))) if dest.exists() else dest
                os.replace(str(tmp), str(final))
            except MU.UploadError as exc:
                # L9.603 N5: same keys as before; "message" (the same text) and the error's extra fields are added
                body = {**getattr(exc, "extra", {}), "ok": False, "error": exc.message, "saved": saved,
                        "message": exc.message}
                return web.json_response(body, status=exc.status)
            finally:
                w.close()
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass
            saved.append({"id": f"clip:{final.name}", "name": final.name, "suggested_key": _guess_key_mode(final.name)})
        return web.json_response({"ok": bool(saved), "saved": saved, "folder": "user/c2c_completion_clips"})

    @routes.delete("/c2c/completion_fx/file/{filename}")
    async def _delete_clip(request):
        refused = _refuse_remote(request, "Deleting a completion clip")
        if refused is not None:
            return refused
        fn = _plain_clip_name(request.match_info.get("filename", ""))
        u_dir = _user_clip_dir()
        if u_dir is None or fn is None:
            return web.json_response({"ok": False}, status=400)
        p = _inside(u_dir, fn)                       # X1: only the user clip folder, only clip extensions
        if p is not None and p.is_file():
            try:
                p.unlink()
                return web.json_response({"ok": True})
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=500)
        return web.json_response({"ok": False, "error": "Not found"}, status=404)

    prompt_server._c2c_completion_clips_routes = True
    _dirs = _clips_dirs()
    _LOG.info("[C2C] Completion FX live-action clip routes registered (folder=%s)", _dirs[0] if _dirs else "none")
    return True
