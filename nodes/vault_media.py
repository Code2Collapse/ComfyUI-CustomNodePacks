"""C2C Vault - file pickers for media loaders inside a vault (2026-11-30).

When a vault's author promotes the file control of a loader (core Load Video / Load Image / Load Audio, VHS, Load
Video (C2C), ...), the vault must not ship the AUTHOR's file list (stale on another machine, and it names their
files). Such a control is a "media" control: the manifest carries its kind (video / image / audio) and no choices;
the vault node fills the picker from the RUNNER's own input folder (`list_media`) and offers an upload; at run time
`check_value` accepts only a file of that kind inside the runner's input folder (image sequences such as
`shot.####.png` count as video).

Written for CNP (Apache-2.0); no code shared with other packs.
"""
from __future__ import annotations

import os
import re

KINDS = {
    "video": (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gif", ".mpg", ".mpeg", ".wmv", ".flv"),
    "image": (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".exr"),
    "audio": (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"),
}
_FRAME = re.compile(r"^(.*?)(\d{2,9})(\.[A-Za-z0-9]+)$")
_PATTERN = re.compile(r"^(.*?)(#{2,9})(\.[A-Za-z0-9]+)$")
LIST_LIMIT = 5000


def _input_root() -> str:
    import folder_paths
    return os.path.realpath(folder_paths.get_input_directory())


def list_media(kind: str) -> list[str]:
    """Files of `kind` in the input folder and one sub-folder level, newest first; image sequences (2+ numbered
    frames in a sub-folder) appear as `<folder>/<prefix>####<ext>` for video. Bounded, no deep walk."""
    if kind not in KINDS:
        raise ValueError("unknown kind")
    root = _input_root()
    exts = KINDS[kind]
    found: list[tuple[float, str]] = []
    try:
        top = list(os.scandir(root))
    except OSError:
        return []
    for e in top:
        if len(found) >= LIST_LIMIT:
            break
        if e.is_file() and e.name.lower().endswith(exts):
            found.append((e.stat().st_mtime, e.name))
        elif e.is_dir() and not e.name.startswith("."):
            seqs: dict[str, list] = {}
            try:
                for f in os.scandir(e.path):
                    if not f.is_file():
                        continue
                    low = f.name.lower()
                    if low.endswith(exts):
                        found.append((f.stat().st_mtime, f"{e.name}/{f.name}"))
                    elif kind == "video" and low.endswith(KINDS["image"]):
                        m = _FRAME.match(f.name)
                        if m:
                            key = f"{e.name}/{m[1]}{'#' * len(m[2])}{m[3]}"
                            entry = seqs.setdefault(key, [0, 0.0])
                            entry[0] += 1
                            entry[1] = max(entry[1], f.stat().st_mtime)
            except OSError:
                continue
            found += [(t, key) for key, (n, t) in seqs.items() if n >= 2]
    found.sort(reverse=True)
    return [name for _t, name in found]


def check_value(value, kind: str, label: str = "a file control") -> str:
    """The runner's chosen file, if it is a `kind` file inside their input folder; otherwise a refusal in words."""
    s = value if isinstance(value, str) else ""
    parts = re.split(r"[\\/]", s)
    bad = (not s or "\x00" in s or s.startswith(("/", "\\")) or bool(re.match(r"^[A-Za-z]:", s)) or "[" in s
           or ".." in parts)
    seq = _PATTERN.match(parts[-1]) if (kind == "video" and s) else None
    if seq and not s.lower().endswith(KINDS["image"]):
        seq = None
    if bad or kind not in KINDS or not (s.lower().endswith(KINDS[kind]) or seq):
        raise ValueError(f"{label!r} needs a {kind} file from your input folder. Pick or upload one.")
    root = _input_root()
    full = os.path.realpath(os.path.join(root, s))
    if os.path.commonpath([root, full]) != root:
        raise ValueError(f"{label!r}: that file is not in your input folder. Pick or upload one.")
    if seq:
        folder, n = os.path.dirname(full), len(seq[2])
        frame = re.compile(re.escape(seq[1]) + r"\d{" + str(n) + r"}" + re.escape(seq[3]) + "$")
        ok = os.path.isdir(folder) and any(frame.match(f) for f in os.listdir(folder))
    else:
        ok = os.path.isfile(full)
    if not ok:
        raise ValueError(f"{label!r}: {s} is not in your input folder. Pick or upload one.")
    return s


def check_params(plain: dict, params: dict) -> dict:
    """Validate every promoted media control's value from the vault's public interface (no-op for other params)."""
    iface = plain.get("interface") if isinstance(plain, dict) else None
    for p in (iface or {}).get("params") or []:
        if not isinstance(p, dict) or p.get("media") not in KINDS:
            continue
        key = str(p.get("key"))
        if key in params:
            params[key] = check_value(params[key], p["media"], str(p.get("name") or "a file control"))
    return params
