"""Hugging Face data for the Model Browser (L9.699): which files of a repo are models, their size / format / quant /
SHA-256, and the detail page (model card, example pictures, licence, access).

Shapes read from the live API on 2027-01-01: `GET /api/models?full=true` lists `siblings[].rfilename` (names only);
`GET /api/models/{repo}?blobs=true` adds `size` and, for LFS files, `lfs.sha256`. Paging is a `cursor` in the `Link`
header; `offset` is ignored by the site.
"""
from __future__ import annotations

import html
import posixpath
import re
from urllib.parse import parse_qs, quote, urljoin, urlparse

from .civitai_detail import sanitize_html

MODEL_EXTS = {".safetensors": "safetensors", ".sft": "safetensors", ".gguf": "gguf", ".ckpt": "pickle",
              ".pt": "pickle", ".pth": "pickle", ".bin": "pickle", ".onnx": "onnx"}
# training leftovers that share a model extension
_NOT_MODELS = re.compile(r"^(training_args|optimizer|scheduler|rng_state.*|scaler|trainer_state)\.(bin|pt|pth)$", re.I)
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.[A-Za-z]+$")
# the longest name first: int8_convrot must not be reported as int8
_QUANTS = re.compile(
    r"(?<![A-Za-z0-9])(nvfp4_awq|nvfp4|int8_convrot|int8|int4|w\da\d|fp8_e4m3fn_scaled|fp8_e4m3fn|fp8_e5m2|fp8_scaled|"
    r"fp8|bf16|fp16|fp32|awq|gptq|nf4|IQ\d(?:_[A-Z]+)*|Q\d(?:_K)?(?:_[0SML]{1,2})?)(?![A-Za-z0-9])", re.I)
_PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".gif")
_MOVIES = (".mp4", ".webm")
# first folder of a ComfyUI-style repo -> the folder_paths key; anything else gives no suggestion
_FOLDERS = {"diffusion_models": "diffusion_models", "unet": "diffusion_models", "text_encoders": "text_encoders",
            "clip": "text_encoders", "vae": "vae", "loras": "loras", "lora": "loras", "checkpoints": "checkpoints",
            "controlnet": "controlnet", "embeddings": "embeddings", "upscale_models": "upscale_models",
            "clip_vision": "clip_vision", "model_patches": "model_patches", "audio_encoders": "audio_encoders"}
README_CHARS = 20000
MAX_MEDIA = 12


def next_cursor(link_header: str) -> str:
    """The `cursor` of the rel="next" address in a Link header, or ''."""
    for part in (link_header or "").split(", "):
        m = re.match(r'\s*<([^>]+)>\s*;(.*)', part)
        if m and 'rel="next"' in m.group(2):
            return (parse_qs(urlparse(m.group(1)).query).get("cursor") or [""])[0]
    return ""


def model_file(sib: dict) -> dict | None:
    """One sibling as {path, name, folder, size, format, quant, sha256, shard}, or None when it is not a model."""
    path = str(sib.get("rfilename") or "")
    name = path.rsplit("/", 1)[-1]
    fmt = MODEL_EXTS.get(posixpath.splitext(name)[1].lower())
    if not fmt or _NOT_MODELS.match(name):
        return None
    q = _QUANTS.findall(posixpath.splitext(name)[0])
    shard = _SHARD.search(name)
    lfs = sib.get("lfs") or {}
    size = sib.get("size")
    top = path.split("/", 1)[0] if "/" in path else ""
    if top in ("split_files", "ComfyUI", "models") and path.count("/") > 1:
        top = path.split("/")[1]
    return {"path": path, "name": name, "folder": _FOLDERS.get(top, ""),
            "size": size if isinstance(size, int) else lfs.get("size"), "format": fmt, "quant": q[-1] if q else "",
            "sha256": lfs.get("sha256") or "",
            "shard": {"index": int(shard.group(1)), "count": int(shard.group(2))} if shard else None}


def model_files(siblings) -> list[dict]:
    return [f for f in (model_file(s) for s in siblings or [] if isinstance(s, dict)) if f]


def _tag_value(tags, prefix: str) -> str:
    # "base_model:finetune:x/y" repeats "base_model:x/y": take the plain one
    vals = [t[len(prefix):] for t in tags if t.startswith(prefix)]
    plain = [v for v in vals if ":" not in v]
    return (plain or vals or [""])[0]


def facts(m: dict) -> dict:
    """What both the card and the detail page show about a repo."""
    tags = [t for t in (m.get("tags") or []) if isinstance(t, str)]
    card = m.get("cardData") if isinstance(m.get("cardData"), dict) else {}
    lic = str(card.get("license_name") or _tag_value(tags, "license:") or "")
    return {"author": m.get("author") or str(m.get("id") or "").split("/")[0], "gated": m.get("gated") or False,
            "license": lic, "likes": m.get("likes") or 0, "downloads": m.get("downloads") or 0,
            "updated": m.get("lastModified") or "", "base_model": _tag_value(tags, "base_model:"),
            "pipeline_tag": m.get("pipeline_tag") or "",
            "tags": [t for t in tags if ":" not in t][:20]}


def file_url(base: str, repo: str, path: str) -> str:
    return f"{base}/{repo}/resolve/main/" + "/".join(quote(p) for p in path.split("/"))


def _media_kind(path: str) -> str:
    low = path.lower()
    return "image" if low.endswith(_PICTURES) else "video" if low.endswith(_MOVIES) else ""


def repo_media(base: str, repo: str, siblings) -> list[dict]:
    """Pictures and movies stored in the repo, as {url, kind, size}."""
    out = []
    for s in siblings or []:
        path = str(s.get("rfilename") or "") if isinstance(s, dict) else ""
        if _media_kind(path):
            out.append({"url": file_url(base, repo, path), "kind": _media_kind(path), "size": s.get("size")})
    return out[:MAX_MEDIA]


# ── model card ────────────────────────────────────────────────────────────────────────────────────────────────

def _inline(t: str) -> str:
    """Bold, italic, code and links of one line. HTML already in the card passes through to the sanitiser."""
    codes: list[str] = []

    def keep(m):
        codes.append(f"<code>{html.escape(m.group(1), quote=False)}</code>")
        return f"\x00{len(codes) - 1}\x00"
    t = re.sub(r"`([^`]+)`", keep, t.replace("\x00", ""))
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)                                    # pictures are listed apart
    t = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)[^)]*\)", lambda m: f'<a href="{html.escape(m.group(2))}">{m.group(1)}</a>', t)
    t = re.sub(r"""(?<!["'=>])(https?://[^\s<>"')]+)""", lambda m: f'<a href="{html.escape(m.group(1))}">{m.group(1)}</a>', t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![*\w])\*([^*\s][^*]*)\*(?![*\w])", r"<em>\1</em>", t)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], t)


def card_html(md: str) -> str:
    """A model card as safe HTML: headings, lists, tables, code and paragraphs. Everything goes through the same
    allow-list as the Civitai descriptions, so it may be put into innerHTML."""
    md = re.sub(r"\A---\r?\n.*?\r?\n---\r?\n", "", md or "", flags=re.S)[:README_CHARS]
    out: list[str] = []
    para: list[str] = []
    lst = ""

    def flush():
        nonlocal lst
        if para:
            out.append("<p>" + " ".join(_inline(x) for x in para) + "</p>")
            para.clear()
        if lst:
            out.append(f"</{lst}>")
            lst = ""

    lines = md.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        i += 1
        fence = re.match(r"(```+|~~~+)", s)
        if fence:
            flush()
            body = []
            while i < len(lines) and not lines[i].strip().startswith(fence.group(1)):
                body.append(lines[i])
                i += 1
            i += 1
            out.append("<pre>" + html.escape("\n".join(body), quote=False) + "</pre>")
            continue
        if not s:
            flush()
            continue
        head = re.match(r"(#{1,6})\s+(.*)", s)
        if head:
            flush()
            n = min(len(head.group(1)), 5)
            out.append(f"<h{n}>{_inline(head.group(2).rstrip('# '))}</h{n}>")
            continue
        if re.fullmatch(r"([-*_])(\s*\1){2,}", s):
            flush()
            out.append("<hr>")
            continue
        if s.startswith("|") and i < len(lines) and re.fullmatch(r"[\s|:-]*-[\s|:-]*", lines[i]):
            flush()
            rows = [s]
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            out.append("<table>")
            for k, r in enumerate(rows):
                c = "th" if k == 0 else "td"
                out.append("<tr>" + "".join(f"<{c}>{_inline(x.strip())}</{c}>" for x in r.strip("|").split("|")) + "</tr>")
            out.append("</table>")
            continue
        item = re.match(r"([-*+]|\d+[.)])\s+(.*)", s)
        if item:
            want = "ol" if item.group(1)[0].isdigit() else "ul"
            if lst != want or para:
                flush()
                out.append(f"<{want}>")
                lst = want
            out.append(f"<li>{_inline(item.group(2))}</li>")
            continue
        if lst:
            flush()
        para.append(s)
    flush()
    return sanitize_html("\n".join(out))


def card_media(md: str, base: str, repo: str, card: dict | None = None) -> list[dict]:
    """Example pictures / movies named by the card, only from the site itself: a card must not make the browser call
    a server of the author's choice."""
    found = re.findall(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)", md or "")
    found += re.findall(r"""<(?:img|video|source)\b[^>]*?\bsrc\s*=\s*["']([^"']+)""", md or "", re.I)
    for w in (card or {}).get("widget") or []:
        url = (w.get("output") or {}).get("url") if isinstance(w, dict) and isinstance(w.get("output"), dict) else None
        if isinstance(url, str):
            found.append(url)
    root = f"{base}/{repo}/resolve/main/"
    out, seen = [], set()
    for u in found:
        url = urljoin(root, u.strip()).replace(f"/{repo}/blob/", f"/{repo}/resolve/")
        p = urlparse(url)
        host = (p.hostname or "").lower()
        ok = host == urlparse(base).hostname or host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))
        if p.scheme != "https" or not ok or url in seen or not _media_kind(p.path):
            continue
        seen.add(url)
        out.append({"url": url, "kind": _media_kind(p.path), "size": None})
    return out[:MAX_MEDIA]


def detail(m: dict, readme: str, base: str) -> dict:
    repo = str(m.get("id") or m.get("modelId") or "")
    card = m.get("cardData") if isinstance(m.get("cardData"), dict) else {}
    files = model_files(m.get("siblings"))
    media = card_media(readme, base, repo, card)
    known = {x["url"] for x in media}
    media += [x for x in repo_media(base, repo, m.get("siblings")) if x["url"] not in known]
    sizes = [f["size"] for f in files]
    word = card.get("instance_prompt")
    return {"id": repo, "name": repo, "page": f"{base}/{repo}", **facts(m), "files": files,
            "total_size": sum(sizes) if files and all(isinstance(s, int) for s in sizes) else None,
            "trained_words": [word[:200]] if isinstance(word, str) and word.strip() else [],
            "readme_html": card_html(readme), "images": media[:MAX_MEDIA]}
