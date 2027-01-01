"""
Model Browser backend routes — P2.1
Routes:
  GET  /c2c/models/search?source=civitai|huggingface&q=...&type=...&page=N
  POST /c2c/models/download   {"source","modelId","fileId","destDir","sha256"?} -> a download job
  GET  /c2c/models/downloads  (jobs: progress, speed, ETA, status)
  POST /c2c/models/downloads/<id>/pause|resume|cancel   (and /<any>/clear: drop finished jobs)
  GET  /c2c/models/dest_dirs
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import urllib.parse
from pathlib import Path
from typing import Any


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

log = logging.getLogger("C2C.ModelBrowser")

# L5.02: overridable (a mirror or a corporate proxy); the defaults are the public endpoints, verified live earlier.
_CIVITAI_BASE = os.environ.get("C2C_CIVITAI_API_BASE", "https://civitai.com/api/v1").rstrip("/")
_CIVITAI_DL_BASE = os.environ.get("C2C_CIVITAI_DOWNLOAD_BASE", "https://civitai.com/api/download").rstrip("/")
_HF_API_BASE  = os.environ.get("C2C_HF_API_BASE", "https://huggingface.co/api").rstrip("/")
_HF_BASE = os.environ.get("C2C_HF_BASE", "https://huggingface.co").rstrip("/")
_SEARCH_RETRIES = 2                       # search is interactive: 3 tries in all, short waits
_SEARCH_BACKOFF_S = (1.0, 3.0)
_SEARCH_MAX_WAIT_S = 8.0
_sleep = asyncio.sleep                    # tests replace it

# Local-source type → folder_paths key fragments. Lets the type filter
# narrow LOCAL browsing (e.g. "Checkpoint" -> only the checkpoints dir).
_TYPE_TO_FOLDER = {
    "checkpoint":         ["checkpoints"],
    "lora":               ["loras"],
    "vae":                ["vae"],
    "controlnet":         ["controlnet"],
    "textualinversion":   ["embeddings"],
    "upscaler":           ["upscale_models"],
}

# 5-minute in-memory cache keyed by (source, q, type, page)
_search_cache: dict[tuple, tuple[float, Any]] = {}
_CACHE_TTL = 300.0

# ── helpers ──────────────────────────────────────────────────────────────────

def _now() -> float:
    import time
    return time.monotonic()


def _cache_get(key: tuple) -> Any | None:
    hit = _search_cache.get(key)
    if hit and _now() - hit[0] < _CACHE_TTL:
        return hit[1]
    return None


def _cache_set(key: tuple, val: Any) -> None:
    _search_cache[key] = (_now(), val)


# Civitai's API sits behind Cloudflare, which 403-blocks the default
# `Python/aiohttp` User-Agent with a human-check page, and 401s restricted
# content without a token. Always send a browser-like UA, attach the user's
# CIVITAI_API_KEY when present, and translate the common failures into plain
# English so the panel shows something actionable instead of "HTTP 403".
_BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")


def _friendly_http_error(status: int, url: str) -> str:
    host = urllib.parse.urlparse(url).netloc
    if "civitai" in host:
        if status in (401, 403):
            return ("Civitai blocked the request (HTTP %d — Cloudflare/auth). "
                    "Create an API key at civitai.com → Account Settings → API Keys, "
                    "then set the CIVITAI_API_KEY environment variable and restart ComfyUI."
                    % status)
        if status == 429:
            return "Civitai rate limit hit (HTTP 429). Wait a minute and try again."
    if "huggingface" in host and status in (401, 403):
        return ("HuggingFace denied the request (HTTP %d). For gated models set the "
                "HF_TOKEN environment variable and restart ComfyUI." % status)
    return f"HTTP {status} from {host}"


class SiteBusy(RuntimeError):
    """HTTP 429: the site asks us to wait `retry_after` seconds (None when it does not say how long)."""

    def __init__(self, text: str, retry_after: float | None):
        super().__init__(text)
        self.retry_after = retry_after


def _failed(web, exc: Exception):
    """A site's failure as JSON; a rate limit also says how long to wait, for the panel's countdown."""
    if isinstance(exc, SiteBusy):
        return web.json_response({"error": str(exc), "retry_after_s": exc.retry_after}, status=429)
    return web.json_response({"error": str(exc)}, status=502)


def _belongs(url: str, domains: tuple, bases: tuple) -> bool:
    """True when ``url`` is on one of ``domains`` (the host itself or a subdomain) or under a configured base (same
    host, path prefix). L3 S6: a substring test sent the token to e.g. civitai.example.net or huggingface.co.evil.io."""
    u = urllib.parse.urlparse(url)
    host = (u.hostname or "").lower()
    if any(host == d or host.endswith("." + d) for d in domains):
        return True
    for base in bases:
        b = urllib.parse.urlparse(base)
        if b.hostname and host == b.hostname.lower() and (u.path or "/").startswith(b.path or "/"):
            return True
    return False


def _auth_header(url: str) -> dict:
    """The user's token for the site this URL belongs to (the configured base counts as that site)."""
    if _belongs(url, ("civitai.com",), (_CIVITAI_BASE, _CIVITAI_DL_BASE)):
        key = os.environ.get("CIVITAI_API_KEY", "").strip()
        return {"Authorization": f"Bearer {key}"} if key else {}
    if _belongs(url, ("huggingface.co", "hf.co"), (_HF_API_BASE, _HF_BASE)):
        tok = os.environ.get("HF_TOKEN", "").strip()
        return {"Authorization": f"Bearer {tok}"} if tok else {}
    return {}


async def _http_get(url: str, headers: dict | None = None) -> Any:
    """GET JSON (see _http_fetch)."""
    return (await _http_fetch(url, headers))[0]


async def _http_fetch(url: str, headers: dict | None = None, as_text: bool = False) -> tuple[Any, str]:
    """GET JSON (or text) -> (data, Link header). 429 / 5xx / network errors retry twice with a short backoff (Retry-After honoured, capped): a
    search must stay interactive. Other failures raise with a plain-English message."""
    import aiohttp
    hdrs = {"User-Agent": _BROWSER_UA, "Accept": "application/json", **_auth_header(url)}
    if headers:
        hdrs.update(headers)
    last, busy, asked = "", False, None
    for attempt in range(_SEARCH_RETRIES + 1):
        wait = None
        try:
            async with aiohttp.ClientSession() as sess:
                async with sess.get(url, headers=hdrs, timeout=aiohttp.ClientTimeout(total=15)) as r:
                    if r.status == 200:
                        link = r.headers.get("Link", "")
                        if as_text:
                            return await r.text(errors="replace"), link
                        try:
                            return await r.json(content_type=None), link
                        except Exception:
                            # Cloudflare human-check pages return HTML with a 200 on some paths
                            raise RuntimeError(_friendly_http_error(403, url)) from None
                    if r.status != 429 and r.status < 500:
                        raise RuntimeError(_friendly_http_error(r.status, url))
                    last = _friendly_http_error(r.status, url)
                    ra = r.headers.get("Retry-After", "")
                    wait = float(ra) if ra.isdigit() else None
                    busy, asked = r.status == 429, wait
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last, busy = f"{type(exc).__name__} reaching {urllib.parse.urlparse(url).netloc}", False
        if attempt < _SEARCH_RETRIES:
            await _sleep(min(wait if wait is not None else _SEARCH_BACKOFF_S[attempt], _SEARCH_MAX_WAIT_S))
    if busy:
        raise SiteBusy(last + " (tried 3 times)", asked)
    raise RuntimeError(last + " (tried 3 times)")


# ── Civitai search ────────────────────────────────────────────────────────────

# Civitai rejects `page` combined with `query` (HTTP 400: "Cannot use page param
# with query search. Use cursor-based pagination.") and silently IGNORES `page`
# on browse (page 2 returns page-1 items). So ALL Civitai paging is cursor-based:
# page 1 sends no cursor, and each response's metadata.nextCursor is remembered so
# the panel's Next button reaches page N sequentially.
_civitai_cursors: dict[tuple, str] = {}   # (q, type, filters, page) -> cursor that REACHES that page

# L5.03: the filters of GET /api/v1/models, as developer.civitai.com/site/reference/models documents them (checked
# 2026-11-12). Any other sort / period value is a 400 there, so they are checked here first.
CIVITAI_SORTS = ("Highest Rated", "Most Downloaded", "Most Liked", "Most Discussed", "Most Collected",
                 "Most Images", "Newest", "Oldest")
CIVITAI_PERIODS = ("AllTime", "Year", "Month", "Week", "Day")


class SearchRefused(ValueError):
    """A filter value Civitai would reject, or one that needs a token the user has not set."""


def civitai_filters(raw: dict) -> dict:
    """Validated Civitai filters from a request's query: sort, period, baseModels (list), tag, username, nsfw,
    favorites. Unknown values are refused with the allowed list instead of a 400 from Civitai."""
    f: dict[str, Any] = {}
    sort = (raw.get("sort") or "").strip()
    if sort:
        if sort not in CIVITAI_SORTS:
            raise SearchRefused(f"sort must be one of: {', '.join(CIVITAI_SORTS)}")
        f["sort"] = sort
    period = (raw.get("period") or "").strip()
    if period:
        if period not in CIVITAI_PERIODS:
            raise SearchRefused(f"period must be one of: {', '.join(CIVITAI_PERIODS)}")
        f["period"] = period
    bases = [b.strip() for b in str(raw.get("base") or "").split(",") if b.strip()]
    if bases:
        f["baseModels"] = bases
    for key, out in (("tag", "tag"), ("user", "username")):
        v = (raw.get(key) or "").strip()
        if v:
            f[out] = v[:100]
    if str(raw.get("nsfw") or "").lower() in ("1", "true", "yes"):
        f["nsfw"] = "true"
    if str(raw.get("favorites") or "").lower() in ("1", "true", "yes"):
        if not os.environ.get("CIVITAI_API_KEY", "").strip():
            raise SearchRefused("Favorites needs your Civitai API key: set CIVITAI_API_KEY and restart ComfyUI.")
        f["favorites"] = "true"
    return f


def _filters_key(f: dict) -> tuple:
    return tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in f.items()))


async def _civitai_search(q: str, model_type: str, page: int, filters: dict | None = None) -> dict:
    filters = filters or {}
    params: dict[str, Any] = {
        "limit": 20,
        "primaryFileOnly": "true",     # the file a "Download" button means; others stay on the detail view
    }
    if not q:
        params["sort"] = "Most Downloaded"   # with a query Civitai ranks by match when no sort is sent
    params.update(filters)
    if q:
        params["query"] = q
    fk = _filters_key(filters)
    if page > 1:
        # (Never `page` with `query`: Civitai returns 400 for that pair.)
        cur = await _cursor_for(_civitai_cursors, (q, model_type, fk), page,
                                lambda p: _civitai_search(q, model_type, p, filters))
        if cur is None:
            return {"items": [], "total": 0, "has_next": False}
        params["cursor"] = cur
    if model_type:
        params["types"] = model_type
    qs = urllib.parse.urlencode(params, doseq=True)   # baseModels repeats: baseModels=SDXL%201.0&baseModels=...
    url = f"{_CIVITAI_BASE}/models?{qs}"
    data = await _http_get(url)
    items = data.get("items", [])
    meta = data.get("metadata", {}) or {}
    if meta.get("nextCursor"):
        _civitai_cursors[(q, model_type, fk, page + 1)] = str(meta["nextCursor"])
    return {"items": items, "total": meta.get("totalItems", len(items)), "has_next": bool(meta.get("nextCursor"))}


_MAX_WALK = 10


async def _cursor_for(known: dict, key: tuple, page: int, fetch) -> str | None:
    """The cursor that reaches `page`. After a restart the recorded cursors are gone: walk forward from the last page
    that is known instead of showing page 1 under another number. None = the list ends before `page`."""
    have = page
    while have > 1 and key + (have,) not in known:
        have -= 1
    if page - have > _MAX_WALK:
        raise RuntimeError(f"Page {page} is too far to open directly; go there with Next.")
    for p in range(have, page):
        await fetch(p)
        if key + (p + 1,) not in known:
            return None
    return known[key + (page,)]


_ENUMS_CACHE: dict[str, Any] = {}


async def civitai_base_models() -> list:
    """Civitai's BaseModel values (GET /api/v1/enums), cached for a day; a short fallback list when offline."""
    hit = _ENUMS_CACHE.get("base")
    if hit and _now() - hit[0] < 86400:
        return hit[1]
    try:
        data = await _http_get(f"{_CIVITAI_BASE}/enums")
        values = list((data or {}).get("BaseModel") or [])
        if values:
            _ENUMS_CACHE["base"] = (_now(), values)
            return values
    except Exception as exc:  # noqa: BLE001 - the filter still works with the fallback list
        log.info("Civitai enums unavailable: %s", exc)
    return ["SD 1.5", "SDXL 1.0", "Pony", "Illustrious", "Flux.1 D", "Flux.1 S", "SD 3.5", "Wan Video", "Other"]


# ── HuggingFace search ────────────────────────────────────────────────────────

_HF_TYPE_TAGS = {
    "Checkpoint": "stable-diffusion",
    "LORA": "lora",
    "VAE": "vae",
    "ControlNet": "controlnet",
    "TextualInversion": "textual-inversion",
    "Upscaler": "upscaler",
}

HF_SORTS = {"downloads": "downloads", "likes": "likes", "trending": "trendingScore", "updated": "lastModified",
            "newest": "createdAt"}
HF_FORMATS = ("safetensors", "gguf", "onnx")
_hf_cursors: dict[tuple, str] = {}        # (q, type, filters, page) -> cursor that REACHES that page


def hf_filters(raw: dict) -> dict:
    """Validated Hugging Face filters: sort, format, tag (one repo tag, e.g. comfyui), base (owner/repo of the base
    model)."""
    f: dict[str, Any] = {}
    sort = (raw.get("sort") or "").strip()
    if sort:
        if sort not in HF_SORTS:
            raise SearchRefused(f"sort must be one of: {', '.join(HF_SORTS)}")
        f["sort"] = sort
    fmt = (raw.get("format") or "").strip()
    if fmt:
        if fmt not in HF_FORMATS:
            raise SearchRefused(f"format must be one of: {', '.join(HF_FORMATS)}")
        f["format"] = fmt
    tag = (raw.get("tag") or "").strip()
    if tag:
        f["tag"] = tag[:100]
    base = (raw.get("base") or "").strip()
    if base:
        if not _HF_REPO_RE.fullmatch(base):
            raise SearchRefused("base must be a repo name, owner/repo")
        f["base"] = base
    return f


async def _hf_search(q: str, model_type: str, page: int, filters: dict | None = None) -> dict:
    """One page of repos. The site ignores `offset` (every page was page 1); the next page is the cursor in its Link
    header."""
    from . import hf_detail
    filters = filters or {}
    params: dict[str, Any] = {"limit": 20, "sort": HF_SORTS[filters.get("sort", "downloads")], "direction": -1,
                              "full": "true"}
    tags = [_HF_TYPE_TAGS.get(model_type), filters.get("format"), filters.get("tag"),
            f"base_model:{filters['base']}" if filters.get("base") else None]
    tags = [t for t in tags if t]
    if tags:
        params["filter"] = tags
    if q:
        params["search"] = q
    key = (q, model_type, _filters_key(filters))
    if page > 1:
        cur = await _cursor_for(_hf_cursors, key, page, lambda p: _hf_search(q, model_type, p, filters))
        if cur is None:
            return {"items": [], "total": None, "has_next": False}
        params["cursor"] = cur
    data, link = await _http_fetch(f"{_HF_API_BASE}/models?{urllib.parse.urlencode(params, doseq=True)}")
    nxt = hf_detail.next_cursor(link)
    if nxt:
        _hf_cursors[key + (page + 1,)] = nxt
    items = []
    for m in (data if isinstance(data, list) else []):
        repo = m.get("modelId") or m.get("id")
        files = hf_detail.model_files(m.get("siblings"))
        media = hf_detail.repo_media(_HF_BASE, repo, m.get("siblings"))
        items.append({
            "id"           : repo,
            "name"         : repo,
            "type"         : model_type or "Model",
            "image"        : None,
            "preview"      : media[0] if media else None,
            "description"  : m.get("description", ""),
            "stats"        : {"downloadCount": m.get("downloads", 0)},
            "siblings"     : [{"rfilename": f["path"]} for f in files],      # model files only
            "files"        : files,
            "file_count"   : len(files),
            "modelVersions": [],
            "_source"      : "huggingface",
            **hf_detail.facts(m),
        })
    return {"items": items, "total": None, "has_next": bool(nxt)}       # the site does not say how many there are


async def _hf_model(repo: str) -> dict:
    from . import hf_detail
    if not _HF_REPO_RE.fullmatch(repo):
        raise SearchRefused("model must be owner/repo")
    m = await _http_get(f"{_HF_API_BASE}/models/{repo}?blobs=true")
    name = m.get("id") or repo                                             # a renamed repo redirects
    try:
        readme = (await _http_fetch(f"{_HF_BASE}/{name}/raw/main/README.md", {"Accept": "text/plain"}, True))[0]
    except RuntimeError as exc:                                            # no card, or the licence is not accepted
        log.info("no model card for %s: %s", name, exc)
        readme = ""
    return hf_detail.detail(m, readme, _HF_BASE)


# ── Local (on-disk) search ───────────────────────────────────────────────────
# The OFFLINE source: lists models already in ComfyUI's model folders via
# folder_paths.get_filename_list. No network, no API key, no Cloudflare —
# so it ALWAYS works. This is the default source, which is why opening the
# browser no longer shows a "loading error" when Civitai/HF are unreachable.
async def _local_search(q: str, model_type: str, page: int) -> dict:
    try:
        import folder_paths
    except Exception:
        return {"items": [], "total": 0}
    q_lower = q.lower() if q else ""
    items: list[dict] = []
    for key, _paths in folder_paths.folder_names_and_paths.items():
        if key in _NOT_MODEL_KEYS:                      # e.g. custom_nodes: not models (L5.02 live check)
            continue
        # Type filter: narrow folders by the type→folder map (loose match).
        if model_type:
            frags = _TYPE_TO_FOLDER.get(model_type.lower(), [model_type.lower()])
            if not any(f in key.lower() for f in frags):
                continue
        try:
            files = folder_paths.get_filename_list(key)
        except Exception:
            files = []
        for fn in files:
            if q_lower and q_lower not in fn.lower():
                continue
            items.append({
                "id"          : fn,
                "name"        : fn,
                "type"        : key,
                "image"       : None,
                "description" : f"{key}/{fn}",
                "stats"       : {"downloadCount": 0},
                "siblings"    : [],
                "modelVersions": [],
                "_source"     : "local",
            })
    per_page = 20
    total = len(items)
    start = (page - 1) * per_page
    shown = items[start:start + per_page]

    def look():                                         # only the files on this page; small reads, off the event loop
        from . import model_index
        paths = [folder_paths.get_full_path(it["type"], it["name"]) if hasattr(folder_paths, "get_full_path") else None
                 for it in shown]
        for it, facts in zip(shown, model_index.local_facts(paths)):
            it.update(facts)
    await asyncio.to_thread(look)
    return {"items": shown, "total": total, "has_next": start + per_page < total}


# ── ComfyUI dest dirs ─────────────────────────────────────────────────────────

_NOT_MODEL_KEYS = {"custom_nodes"}      # registered in folder_paths but not a place for model files


def _get_comfyui_model_dirs() -> list[str]:
    """The download destinations: every folder_paths model folder, relative to the ComfyUI root when inside it,
    else absolute - exactly what resolve_dest_dir accepts (the old parents[1] arithmetic turned an extra_model_paths
    folder into a wrong relative path)."""
    try:
        import folder_paths
        base = _comfy_base().resolve()
        dirs = []
        for key, paths in folder_paths.folder_names_and_paths.items():
            if key in _NOT_MODEL_KEYS:
                continue
            for p in paths[0]:
                ap = Path(p).resolve()
                try:
                    dirs.append(ap.relative_to(base).as_posix())
                except ValueError:
                    dirs.append(ap.as_posix())
        return sorted(set(dirs)) if dirs else _default_dirs()
    except Exception:
        return _default_dirs()


def _disk_bytes(dirs: list[str], what: str = "free") -> dict:
    """{folder: "free" or "total" bytes of its disk}; a folder that does not exist yet counts as the nearest parent that does."""
    import shutil
    out = {}
    for d in dirs:
        p = _comfy_base() / d
        while not p.exists() and p != p.parent:
            p = p.parent
        try:
            out[d] = getattr(shutil.disk_usage(p), what)
        except OSError:                                  # an unplugged or refused drive
            out[d] = None
    return out


def _gpu() -> dict | None:
    """{name, vram_total, vram_free} of the device ComfyUI runs models on, None on a CPU-only machine."""
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
        if dev.type == "cpu":
            return None
        return {"name": mm.get_torch_device_name(dev), "vram_total": int(mm.get_total_memory(dev)),
                "vram_free": int(mm.get_free_memory(dev))}
    except Exception as exc:  # noqa: BLE001 - only a hint for the page
        log.debug("no GPU facts: %s", exc)
        return None


def _default_dirs() -> list[str]:
    return [
        "models/checkpoints",
        "models/loras",
        "models/vae",
        "models/controlnet",
        "models/embeddings",
        "models/upscale_models",
        "models/ipadapter",
    ]


# ── Download ─────────────────────────────────────────────────────────────────

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_SAFE_NAME_RE = re.compile(r"^[\w][\w .()+-]*\.[A-Za-z0-9]{1,12}$")


class DownloadRefused(ValueError):
    """A download request that would write outside the model folders, or with an id that is not an id."""


def _model_roots() -> list[Path]:
    """Every folder ComfyUI stores models in (folder_paths), plus models_dir: a download may only land inside one."""
    roots: list[Path] = []
    try:
        import folder_paths
        roots.append(Path(folder_paths.models_dir).resolve())
        for paths in folder_paths.folder_names_and_paths.values():
            for p in paths[0]:
                roots.append(Path(p).resolve())
    except Exception:
        pass
    return roots


def _comfy_base() -> Path:
    try:
        import folder_paths
        return Path(folder_paths.models_dir).parent
    except Exception:
        return Path(__file__).parents[3]  # ComfyUI root


def resolve_dest_dir(dest_dir: str, roots: list[Path] | None = None, base: Path | None = None) -> Path:
    """The absolute folder for a download, refused unless it is inside one of ComfyUI's model folders (L5.01: the
    request body used to be joined to the ComfyUI root unchecked - '../..' or an absolute path wrote anywhere)."""
    roots = _model_roots() if roots is None else roots
    base = _comfy_base() if base is None else base
    raw = str(dest_dir or "").strip()
    if not raw or "\x00" in raw:
        raise DownloadRefused("destDir is empty")
    cand = Path(raw)
    abs_dest = (cand if cand.is_absolute() else base / cand).resolve()
    for r in roots:
        if abs_dest == r or r in abs_dest.parents:
            return abs_dest
    raise DownloadRefused(f"destDir '{raw}' is not inside a ComfyUI model folder; pick one from /c2c/models/dest_dirs")


_CIVITAI_FILE_KEYS = ("type", "format", "size", "fp")


async def _civitai_file(model_id: str, file_id: str, version_id: str = "") -> dict:
    """{version, query, name, sha256} of a Civitai file. The download address takes the VERSION id, and a second file
    of that version is chosen by type / format / size / fp; the file id itself is not an address (it used to be sent
    as one, which asked for whatever model has that version number)."""
    for what, v in (("modelId", model_id), ("fileId", file_id), ("versionId", version_id or "0")):
        if not str(v).isdigit():
            raise DownloadRefused(f"Civitai {what} must be a number")
    if version_id:
        versions = [await _http_get(f"{_CIVITAI_BASE}/model-versions/{version_id}")]
    else:
        versions = (await _http_get(f"{_CIVITAI_BASE}/models/{model_id}")).get("modelVersions") or []
    for v in versions:
        for f in v.get("files") or []:
            if str(f.get("id")) == str(file_id):
                q = urllib.parse.parse_qs(urllib.parse.urlparse(f.get("downloadUrl") or "").query)
                return {"version": str(v["id"]), "query": {k: q[k][0] for k in _CIVITAI_FILE_KEYS if q.get(k)},
                        "name": f.get("name") or "", "sha256": (f.get("hashes") or {}).get("SHA256") or ""}
    raise DownloadRefused(f"Civitai does not list file {file_id} in model {model_id} any more; open the model again.")


def _plain_name(name: str) -> str:
    """A site's file name as a plain one for every OS, or '' when nothing usable is left."""
    name = re.sub(r"[^\w .()+-]+", "_", str(name).replace("\\", "/").rsplit("/", 1)[-1]).strip(" ._")
    stem, dot, ext = name.rpartition(".")
    name = f"{stem[:150]}{dot}{ext}"
    return name if _SAFE_NAME_RE.fullmatch(name) else ""


def _free_name(taken, name: str, mark: str) -> str:
    """`name`, or `name` with `mark` when another model already has it: a download never replaces a different model
    (diffusion_pytorch_model.safetensors is in thousands of repos)."""
    if not taken(name):
        return name
    stem, _, ext = name.rpartition(".")
    mark = re.sub(r"[^\w.-]+", "_", mark)
    out, n = f"{stem}_{mark}.{ext}", 2
    while taken(out):
        out, n = f"{stem}_{mark}_{n}.{ext}", n + 1
    return out


def download_plan(source: str, model_id: str, file_id: str) -> tuple[str, dict, str]:
    """(url, headers, file name) for a model file. For Civitai `file_id` is the VERSION id (see _civitai_file). Secrets go in headers only - never in the URL, the response or
    the log (the Civitai token used to ride in ?token= and was returned to the browser)."""
    hdrs = {"User-Agent": _BROWSER_UA}
    if source == "civitai":
        if not str(file_id).isdigit():
            raise DownloadRefused("Civitai fileId must be a number")
        if not re.fullmatch(r"[\w-]{1,64}", str(model_id)):
            raise DownloadRefused("Civitai modelId must be an id")
        key = os.environ.get("CIVITAI_API_KEY", "").strip()
        if key:
            hdrs["Authorization"] = f"Bearer {key}"
        return f"{_CIVITAI_DL_BASE}/models/{file_id}", hdrs, f"{model_id}_{file_id}.safetensors"
    if source == "huggingface":
        if not _HF_REPO_RE.fullmatch(str(model_id)):
            raise DownloadRefused("Hugging Face modelId must be 'owner/repo'")
        parts = str(file_id).split("/")
        if not file_id or any(x in ("", ".", "..") for x in parts):
            raise DownloadRefused("Hugging Face fileId must be a file path inside the repo")
        name = parts[-1]
        if not _SAFE_NAME_RE.fullmatch(name):
            raise DownloadRefused(f"file name '{name}' is not a plain model file name")
        tok = os.environ.get("HF_TOKEN", "").strip()
        if tok:
            hdrs["Authorization"] = f"Bearer {tok}"
        url = f"{_HF_BASE}/{model_id}/resolve/main/" + "/".join(urllib.parse.quote(x) for x in parts)
        return url, hdrs, name
    raise DownloadRefused(f"Unknown source: {source}")


_SHA_RE = re.compile(r"^[0-9a-fA-F]{64}$")


async def _hf_lfs_sha256(model_id: str, file_id: str) -> str | None:
    """The SHA-256 Hugging Face publishes for an LFS file (tree listing), or None. Best effort, never fatal."""
    try:
        folder = file_id.rsplit("/", 1)[0] if "/" in file_id else ""
        url = f"{_HF_API_BASE}/models/{model_id}/tree/main" + (f"/{urllib.parse.quote(folder)}" if folder else "")
        for e in await asyncio.wait_for(_http_get(url), timeout=15) or []:
            if isinstance(e, dict) and e.get("path") == file_id:
                oid = (e.get("lfs") or {}).get("oid") or (e.get("lfs") or {}).get("sha256")
                return oid if oid and _SHA_RE.match(oid) else None
    except Exception as exc:  # noqa: BLE001 - verification is a bonus, the download still runs
        log.info("no published SHA-256 for %s/%s: %s", model_id, file_id, exc)
    return None


_META_KEYS = {"civitai_model_id": int, "civitai_version_id": int, "model_name": str, "model_type": str,
              "version_name": str, "base_model": str, "trained_words": list, "page": str}


def clean_meta(raw) -> dict:
    """Sidecar metadata sent by the panel: known keys, right types, short strings (it is only written to a JSON file
    next to the model, never executed, but it is untrusted)."""
    out: dict = {}
    if not isinstance(raw, dict):
        return out
    for k, typ in _META_KEYS.items():
        v = raw.get(k)
        if v is None:
            continue
        if typ is int:
            try:
                out[k] = int(v)
            except (TypeError, ValueError):
                continue
        elif typ is list and isinstance(v, list):
            out[k] = [str(x)[:200] for x in v[:50]]
        elif typ is str and isinstance(v, str):
            if k == "page" and not v.startswith("https://civitai.com/"):
                continue
            out[k] = v[:300]
    return out


def _record_finished(job) -> None:
    """Download manager hook: index the finished file by SHA-256 and write its sidecar (L5.06)."""
    from . import model_index
    sha = job.sha256 or model_index.sha256_file(job.dest)
    model_index.record(job.dest, sha, job.meta or None)


async def _download_model(source: str, model_id: str, file_id: str, dest_dir: str,
                          sha256: str | None = None, meta: dict | None = None, version_id: str = "",
                          keep_existing: bool = False) -> dict:
    """Queue a download in the download manager (Civitai: numeric file id; Hugging Face: path in the repo).
    Raises DownloadRefused for a destination outside the model folders or a malformed id. `sha256` = the hash the
    site publishes (Civitai file hashes.SHA256); it is looked up when not given. `keep_existing` (the browser page):
    the same file already there is not fetched again, and a different file of that name is not replaced."""
    from .model_download_manager import get_manager

    abs_dest = resolve_dest_dir(dest_dir)
    if sha256 and not _SHA_RE.match(str(sha256)):
        raise DownloadRefused("sha256 must be 64 hex characters")
    if source == "civitai":
        f = await _civitai_file(model_id, file_id, version_id or str((meta or {}).get("civitai_version_id") or ""))
        url, hdrs, fname = download_plan(source, model_id, f["version"])
        if f["query"]:
            url += "?" + urllib.parse.urlencode(f["query"])
        fname = _plain_name(f["name"]) or fname
        sha256 = sha256 or (f["sha256"] if _SHA_RE.match(f["sha256"]) else None)
        mark = f["version"]
    else:
        url, hdrs, fname = download_plan(source, model_id, file_id)
        mark = str(model_id)
    if not sha256 and source == "huggingface":
        sha256 = await _hf_lfs_sha256(model_id, file_id)
    abs_dest.mkdir(parents=True, exist_ok=True)
    mgr = get_manager()
    mgr.on_done = _record_finished
    if keep_existing:
        from . import model_index
        if (abs_dest / fname).is_file() and sha256 and await asyncio.to_thread(model_index.cached_sha256, abs_dest / fname) == sha256.lower():
            return {"status": "exists", "job": None, "dest": str(abs_dest / fname), "verify": True}
        busy = {j.dest for j in getattr(mgr, "jobs", {}).values()
                if j.status in ("queued", "running", "paused") and j.url != url}
        fname = _free_name(lambda n: (abs_dest / n).exists() or abs_dest / n in busy, fname, mark)
    job = mgr.add(url, abs_dest / fname, hdrs, sha256=sha256, label=f"{model_id} / {fname}",
                  meta=clean_meta(meta) if source == "civitai" else {"hf_repo": model_id, "hf_file": file_id})
    return {"status": job.status, "job": job.id, "dest": str(job.dest), "verify": bool(job.sha256)}


# ── Route registration ────────────────────────────────────────────────────────

def register_routes(server) -> None:
    from aiohttp import web

    @server.routes.get("/c2c/models/search")
    async def model_search(request: web.Request) -> web.Response:
        source = request.rel_url.query.get("source", "local").lower()
        q      = request.rel_url.query.get("q", "").strip()
        mtype  = request.rel_url.query.get("type", "").strip()
        try:
            read = {"civitai": civitai_filters, "huggingface": hf_filters}.get(source)
            filters = read(dict(request.rel_url.query)) if read else {}
        except SearchRefused as exc:
            return web.json_response({"error": str(exc)}, status=400)
        try:
            page = max(1, int(request.rel_url.query.get("page", "1")))
        except ValueError:
            page = 1

        cache_key = (source, q, mtype, page, _filters_key(filters))
        cached = _cache_get(cache_key)
        if cached is not None:
            return web.json_response(cached, headers={"X-C2C-Cache": "hit"})

        try:
            if source == "local":
                result = await _local_search(q, mtype, page)
            elif source == "civitai":
                result = await _civitai_search(q, mtype, page, filters)
            elif source == "huggingface":
                result = await _hf_search(q, mtype, page, filters)
            else:
                return web.json_response({"error": f"Unknown source: {source}"}, status=400)
            _cache_set(cache_key, result)
            return web.json_response(result)
        except Exception as exc:
            log.error("Model search error: %s", exc, exc_info=True)
            return _failed(web, exc)

    @server.routes.post("/c2c/models/download")
    async def model_download(request: web.Request) -> web.Response:
        _deny = _c2c_refuse_remote(request, "This action")
        if _deny is not None:
            return _deny
        try:
            body    = await request.json()
            source  = body.get("source", "civitai")
            model_id = str(body.get("modelId", ""))
            file_id  = str(body.get("fileId", ""))
            dest_dir = body.get("destDir", "models/checkpoints")
            if not model_id or not file_id:
                return web.json_response({"error": "modelId and fileId required"}, status=400)
            result = await _download_model(source, model_id, file_id, dest_dir, sha256=body.get("sha256") or None,
                                           meta=body.get("meta"), version_id=str(body.get("versionId") or ""),
                                           keep_existing=True)
            return web.json_response(result)
        except DownloadRefused as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            log.error("Model download error: %s", exc, exc_info=True)
            return web.json_response({"error": str(exc)}, status=500)

    @server.routes.get("/c2c/models/downloads")
    async def model_downloads(_request: web.Request) -> web.Response:
        from .model_download_manager import get_manager
        return web.json_response({"jobs": get_manager().list()})

    @server.routes.post("/c2c/models/downloads/{job_id}/{action}")
    async def model_download_action(request: web.Request) -> web.Response:
        _deny = _c2c_refuse_remote(request, "This action")
        if _deny is not None:
            return _deny
        from .model_download_manager import get_manager
        mgr, job_id, action = get_manager(), request.match_info["job_id"], request.match_info["action"]
        if action == "clear":
            return web.json_response({"ok": True, "cleared": mgr.clear_finished()})
        fn = {"pause": mgr.pause, "resume": mgr.resume, "cancel": mgr.cancel}.get(action)
        if fn is None:
            return web.json_response({"error": f"unknown action {action!r}"}, status=400)
        ok = fn(job_id)
        return web.json_response({"ok": ok, **({} if ok else {"error": f"cannot {action} job {job_id} now"})},
                                 status=200 if ok else 409)

    @server.routes.get("/c2c/models/civitai/model/{model_id}")
    async def civitai_model(request: web.Request) -> web.Response:
        """L5.04 detail view: the model, its versions and the first version's files / words / images."""
        from .civitai_detail import model_detail
        mid = request.match_info["model_id"]
        if not mid.isdigit():
            return web.json_response({"error": "model id must be a number"}, status=400)
        nsfw = request.rel_url.query.get("nsfw", "") in ("1", "true")
        try:
            return web.json_response(model_detail(await _http_get(f"{_CIVITAI_BASE}/models/{mid}"), nsfw))
        except Exception as exc:  # noqa: BLE001 - shown in the panel
            return _failed(web, exc)

    @server.routes.get("/c2c/models/huggingface/model/{owner}/{repo}")
    async def huggingface_model(request: web.Request) -> web.Response:
        """L9.699 detail view: every model file with size / format / quant / SHA-256, the card and its pictures."""
        name = f"{request.match_info['owner']}/{request.match_info['repo']}"
        key = ("hf_model", name)
        try:
            out = _cache_get(key)
            if out is None:
                out = await _hf_model(name)
                _cache_set(key, out)
            return web.json_response(out)
        except SearchRefused as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:  # noqa: BLE001 - shown in the panel
            return _failed(web, exc)

    @server.routes.get("/c2c/models/huggingface_options")
    async def huggingface_options(_request: web.Request) -> web.Response:
        return web.json_response({"sorts": list(HF_SORTS), "formats": list(HF_FORMATS),
                                  "token_set": bool(os.environ.get("HF_TOKEN", "").strip())})

    @server.routes.get("/c2c/models/civitai/version/{version_id}")
    async def civitai_version(request: web.Request) -> web.Response:
        from .civitai_detail import version_detail
        vid = request.match_info["version_id"]
        if not vid.isdigit():
            return web.json_response({"error": "version id must be a number"}, status=400)
        nsfw = request.rel_url.query.get("nsfw", "") in ("1", "true")
        try:
            return web.json_response(version_detail(await _http_get(f"{_CIVITAI_BASE}/model-versions/{vid}"), nsfw))
        except Exception as exc:  # noqa: BLE001
            return _failed(web, exc)

    @server.routes.post("/c2c/models/installed")
    async def models_installed(request: web.Request) -> web.Response:
        _deny = _c2c_refuse_remote(request, "This action")
        if _deny is not None:
            return _deny
        """L5.06: which of these SHA-256s are on disk (from the index; never a folder walk)."""
        from . import model_index
        body = await request.json()
        shas = [s for s in (body.get("sha256") or []) if isinstance(s, str) and _SHA_RE.match(s)][:500]
        return web.json_response({"installed": await asyncio.to_thread(model_index.installed, shas)})

    @server.routes.post("/c2c/models/identify")
    async def models_identify(request: web.Request) -> web.Response:
        _deny = _c2c_refuse_remote(request, "This action")
        if _deny is not None:
            return _deny
        """L5.06: hash ONE local model (cached), look it up on Civitai by hash, write its sidecar."""
        from . import model_index
        body = await request.json()
        folder, name = str(body.get("folder") or ""), str(body.get("name") or "")
        try:
            import folder_paths
            full = folder_paths.get_full_path(folder, name) if folder not in model_index.NOT_MODEL_KEYS else None
        except Exception:
            full = None
        if not full or not os.path.isfile(full):
            return web.json_response({"error": f"{name} is not a model ComfyUI lists in {folder}"}, status=404)
        sha = await asyncio.to_thread(model_index.cached_sha256, Path(full))
        try:
            v = await _http_get(f"{_CIVITAI_BASE}/model-versions/by-hash/{sha}")
        except RuntimeError as exc:
            if "404" in str(exc):
                return web.json_response({"sha256": sha, "found": False,
                                          "message": "Civitai does not know this file (not uploaded there, or "
                                                     "changed after download)."})
            return web.json_response({"sha256": sha, "error": str(exc)}, status=502)
        meta = model_index.civitai_meta(v or {})
        await asyncio.to_thread(model_index.record, Path(full), sha, meta)
        return web.json_response({"sha256": sha, "found": True, **meta})

    @server.routes.get("/c2c/models/civitai_options")
    async def civitai_options(_request: web.Request) -> web.Response:
        return web.json_response({"sorts": list(CIVITAI_SORTS), "periods": list(CIVITAI_PERIODS),
                                  "base_models": await civitai_base_models(),
                                  "favorites_available": bool(os.environ.get("CIVITAI_API_KEY", "").strip())})

    @server.routes.get("/c2c/models/dest_dirs")
    async def model_dest_dirs(_request: web.Request) -> web.Response:
        dirs = _get_comfyui_model_dirs()
        return web.json_response({"dirs": dirs, "gpu": _gpu(),
                                  "free_bytes": await asyncio.to_thread(_disk_bytes, dirs),
                                  "total_bytes": await asyncio.to_thread(_disk_bytes, dirs, "total")})

    log.info("Model browser routes registered (/c2c/models/*).")
