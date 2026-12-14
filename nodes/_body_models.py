"""The models of the body node: what each is for, its size and licence, installed or not, and getting it (L9.519 S1;
helper, not a node).

    listing()             -> [{id, job, title, use, size_mb, licence, licence_note, licence_url, nc, installed, file,
                               folder, can_download, note}]          job = "find" | "cut"; file = the installed one
    path_of(id)           -> absolute path of the installed file, or None
    await start(id)       -> {"status": "installed"} or {"status", "job"}         raises Refused(code, sentence)
    fix(id)               -> {"id", "label", "size_mb"}: one button that repairs a "model is missing" message

ROUTES
  GET  /c2c/body_resize/models            {"models": listing(), "never_download": bool}
  POST /c2c/body_resize/models/get {id}   {"ok": true, "status", "job"} | {"ok": false, "code", "error"}
       The browser sends an id of CATALOG and nothing else counts: no address, folder or hash comes from it. Refused for
       another machine (code local_only), for an unknown id, for SAM 3.1 (code not_here: never downloaded here) and
       while "Never download models" is on.
  Progress, pause, resume and cancel are the Model Browser's: /c2c/models/downloads and /{job}/{pause|resume|cancel}.

The download itself (folder check, .part file, SHA-256, retry) is model_browser_routes + model_download_manager.
Nothing here loads a model. Sizes, hashes and licences read on Hugging Face, 2026-12-11. Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import _download_policy as policy

log = logging.getLogger("C2C.BodyModels")
DISK_SPARE = 1024 ** 3


@dataclass(frozen=True)
class Entry:
    id: str
    job: str                       # find = says what is where; cut = click, box and tracking
    title: str
    use: str
    folder: str                    # folder_paths key
    files: Tuple[str, ...]         # accepted file names, best first; files[0] is the one start() gets
    repo: str
    path: str                      # inside the repo
    size: int
    sha256: str
    licence: str
    licence_url: str
    licence_note: str = ""
    nc: bool = False               # True = weights for non-commercial use only: shown as a badge


def _sam2(key: str, title: str, use: str, size: int, sha: str, *files: str) -> Entry:
    return Entry(f"sam2.1_{key}", "cut", title, use, "sam2", files, "Kijai/sam2-safetensors", files[0], size, sha,
                 "Apache-2.0", "https://github.com/facebookresearch/sam2/blob/main/LICENSE")


NEVER_GET = frozenset({"sam3.1"})   # owner rule (L9.519): shown and used when present, never downloaded here


CATALOG: Dict[str, Entry] = {e.id: e for e in (
    Entry("sam3.1", "find", "SAM 3.1", "Finds anything by word: vulture, snake, hand.", "sam3.1",
          ("sam3.1_multiplex_fp16.safetensors",), "Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors",
          1745546848, "9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03",
          "SAM License", "https://huggingface.co/Comfy-Org/sam3.1/blob/main/LICENSE",
          "Commercial use allowed. No military use."),
    Entry("rtdetr", "find", "RT-DETR (light finder)",
          "People and 10 common animals (bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe). No snakes.",
          "diffusion_models", ("rt_detr_v4-x-hgnet_fp16.safetensors", "rt_detr_v4-x-hgnet_fp32.safetensors"),
          "Comfy-Org/RT-DETR", "diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors", 123968978,
          "581f9af9bbabb664d1891cbccd823308b176ecd409146f954dfa39af3bec2476",
          "Apache-2.0", "https://github.com/RT-DETRs/RT-DETRv4"),
    _sam2("large", "SAM 2.1 Large", "Cuts by click or box and tracks. Best edges.", 897893808,
          "da2b64780d0226cf37773b88a050d6df64552971b4bf97a90d39728377309ebb",
          "sam2.1_hiera_large.safetensors", "sam2.1_hiera_large-fp16.safetensors", "sam2_hiera_large.safetensors"),
    _sam2("base_plus", "SAM 2.1 Base+", "Cuts by click or box and tracks. In the middle.", 323474320,
          "eb4b5f725c8b68205aa05bbe6b27efc628b18b4b9c7b9bb8218991b86b9a4932", "sam2.1_hiera_base_plus.safetensors",
          "sam2.1_hiera_base_plus-fp16.safetensors", "sam2_hiera_base_plus.safetensors"),
    _sam2("small", "SAM 2.1 Small", "Cuts by click or box and tracks. Faster, less memory.", 184303872,
          "43f9470dfbc28217c9dc7e3e2941e05b05901457ca17b96809170ee2db11c69b",
          "sam2.1_hiera_small.safetensors", "sam2.1_hiera_small-fp16.safetensors", "sam2_hiera_small.safetensors"),
    _sam2("tiny", "SAM 2.1 Tiny", "Cuts by click or box and tracks. Smallest.", 77980668,
          "d1d2ce29ab41b11621df259292b4dac23036ad2e726f3efcbcfcdf3f95ddeb85", "sam2.1_hiera_tiny-fp16.safetensors",
          "sam2.1_hiera_tiny.safetensors", "sam2_hiera_tiny.safetensors"),
)}


class Refused(ValueError):
    """A download that does not start. code: unknown | never_download | disk | failed."""

    def __init__(self, code: str, text: str):
        super().__init__(text)
        self.code = code


# ── what is on this PC ────────────────────────────────────────────────────────────────────────────────────────
def _complete(path: str) -> bool:
    """A safetensors file that is as long as its own header says (a copy or download that stopped is shorter)."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            if not 2 <= n <= size - 8:
                return False
            head = json.loads(fh.read(n))
        return size >= 8 + n + max((v["data_offsets"][1] for k, v in head.items() if k != "__metadata__"), default=0)
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return False


def _register(folder: str) -> None:
    """Make models/<folder> a known model folder. Core ComfyUI has no "sam2" key: it came only from another pack, so on a
    PC with just this pack an installed SAM 2.1 was never found (live check L9.519, 2026-12-14)."""
    import folder_paths
    if folder in getattr(folder_paths, "folder_names_and_paths", {}):
        return
    try:
        folder_paths.add_model_folder_path(folder, os.path.join(folder_paths.models_dir, folder))
    except Exception as exc:  # noqa: BLE001 - an old core without the helper: the lookup below just finds nothing
        log.debug("register %s: %s", folder, exc)


def _files(entry: Entry) -> List[str]:
    """Paths of the entry's files on this PC, best name first, also from subfolders and extra model folders."""
    if entry.id == "sam3.1":                                           # the viewer's rule: sam3.1/, sam3/, checkpoints/
        try:
            from .c2c_viewer.detect import sam_checkpoints
            return [p for _tag, p in sam_checkpoints()]
        except Exception as exc:  # noqa: BLE001
            log.debug("sam checkpoints: %s", exc)
            return []
    import folder_paths
    _register(entry.folder)
    try:
        names = list(folder_paths.get_filename_list(entry.folder))
    except Exception:  # noqa: BLE001 - a bare test has no folder_paths keys
        names = []
    got = []
    for want in entry.files:
        for name in names:
            if name.replace("\\", "/").rsplit("/", 1)[-1].lower() == want:
                p = folder_paths.get_full_path(entry.folder, name)
                if p and os.path.isfile(p):
                    got.append(p)
    return got


def files_of(model_id: str) -> List[str]:
    """Every whole file of the entry on this PC, best name first."""
    return [p for p in _files(CATALOG[model_id]) if _complete(p)]


def path_of(model_id: str) -> Optional[str]:
    return next(iter(files_of(model_id)), None)


def _target(entry: Entry) -> str:
    """The folder a download goes to. "diffusion_models" lists models/unet first; the folder with the key's name wins."""
    import folder_paths
    _register(entry.folder)
    try:
        dirs = list(folder_paths.get_folder_paths(entry.folder))
    except Exception:  # noqa: BLE001
        dirs = []
    return next((d for d in dirs if os.path.basename(os.path.normpath(d)) == entry.folder),
                dirs[0] if dirs else os.path.join(folder_paths.models_dir, entry.folder))


def _free(path: str) -> int:
    while not os.path.isdir(path) and os.path.dirname(path) != path:
        path = os.path.dirname(path)
    return shutil.disk_usage(path).free


def listing() -> List[dict]:
    off, rows = policy.never_download(), []
    for e in CATALOG.values():
        files = _files(e)
        have = next((p for p in files if _complete(p)), None)
        note = "" if have or not files else f"{os.path.basename(files[0])} is incomplete. Get it again."
        if not have and off:
            note = (note + " " if note else "") + "Downloads are off in the C2C settings (Never download models)."
        rows.append({"id": e.id, "job": e.job, "title": e.title, "use": e.use, "size_mb": size_mb(e), "licence": e.licence,
                     "licence_note": e.licence_note, "licence_url": e.licence_url, "nc": e.nc, "installed": bool(have),
                     "file": os.path.basename(have) if have else e.files[0], "folder": f"models/{e.folder}",
                     "can_download": not have and not off and e.id not in NEVER_GET, "note": note})
    return rows


def size_mb(e: Entry) -> int:
    return int(round(e.size / 1e6))


def size_text(e: Entry) -> str:
    return f"{e.size / 1e9:.2f} GB" if e.size >= 1e9 else f"{size_mb(e)} MB"


def fix(model_id: str) -> dict:
    e = CATALOG[model_id]
    return {"id": e.id, "label": f"Get {e.title}", "size_mb": size_mb(e)}


# ── getting one ───────────────────────────────────────────────────────────────────────────────────────────────
async def start(model_id) -> dict:
    """Queue the download of a CATALOG entry. Call it on the server's event loop, after the user pressed the button."""
    e = CATALOG.get(model_id) if isinstance(model_id, str) else None
    if e is None:
        raise Refused("unknown", "This model is not on the body node's list.")
    if path_of(e.id):
        return {"status": "installed"}
    if e.id in NEVER_GET:
        raise Refused("not_here", f"{e.title} is not downloaded by this node. Put {e.files[0]} in models/{e.folder} "
                                  f"yourself if you want it: https://huggingface.co/{e.repo}")
    folder = _target(e)
    if policy.never_download():
        raise Refused("never_download", f"Downloads are off (C2C setting Never download models). Turn it off, or put "
                                        f"{e.files[0]} in models/{e.folder} yourself: https://huggingface.co/{e.repo}")
    free = _free(folder)
    if free < e.size + DISK_SPARE:
        raise Refused("disk", f"{e.title} needs {size_text(e)} and 1 GB to spare, but only {free / 1e9:.1f} GB is free "
                              "on the model disk. Free some space and try again.")
    from . import model_browser_routes as browser
    try:
        job = await browser._download_model("huggingface", e.repo, e.path, folder, sha256=e.sha256)
    except (OSError, ValueError) as exc:
        raise Refused("failed", f"The download of {e.title} could not start: {exc}") from exc
    return {"status": job["status"], "job": job["job"]}


def register_routes(server) -> None:
    import asyncio

    from aiohttp import web

    from ._local_ui_guard import refuse_remote

    @server.routes.get("/c2c/body_resize/models")
    async def _models(request):
        deny = refuse_remote(request, "The model list")
        if deny is not None:
            return web.json_response({"ok": False, "code": "local_only", "error": json.loads(deny.text)["message"]}, status=403)
        rows = await asyncio.get_running_loop().run_in_executor(None, listing)
        return web.json_response({"models": rows, "never_download": policy.never_download()})

    @server.routes.post("/c2c/body_resize/models/get")
    async def _get(request):
        deny = refuse_remote(request, "Getting a model")
        if deny is not None:                                           # in the form of this route's other refusals
            return web.json_response({"ok": False, "code": "local_only", "error": json.loads(deny.text)["message"]}, status=403)
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            body = None
        try:
            return web.json_response({"ok": True, **await start(body.get("id") if isinstance(body, dict) else None)})
        except Refused as exc:
            return web.json_response({"ok": False, "code": exc.code, "error": str(exc)},
                                     status=409 if exc.code == "disk" else 403 if exc.code in ("never_download", "not_here") else 400)
