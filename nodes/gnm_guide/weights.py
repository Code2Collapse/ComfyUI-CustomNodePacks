"""The three model files of Face Guide GNM: where they live, what they must hash to, how they are fetched.

Google GNM v4 head + GLR v4 small landmark model, both Apache-2.0, pinned to a commit and a SHA-256. Downloaded only with
the node's allow_download (nodes/_download_policy.py), into models/gnm; the .npz is read with allow_pickle=False.
"""
from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

try:
    import folder_paths  # ComfyUI
except Exception:  # pragma: no cover - outside ComfyUI
    folder_paths = None

LOG = logging.getLogger("C2C.GNM")
FOLDER = "gnm"


@dataclass(frozen=True)
class ModelFile:
    key: str
    rel: str            # path below models/gnm
    repo: str
    revision: str
    repo_path: str
    sha256: str
    size: int           # bytes
    what: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.repo_path}"

    @property
    def size_text(self) -> str:
        return f"{self.size / 1e6:.0f} MB" if self.size >= 1e6 else f"{self.size / 1e3:.0f} KB"


_GNM = ("google/gnm-v4", "8d61589a34a9d2edbaf29a36bf280421f3aab632")
_GLR = ("google/glr-v4", "e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a")
FILES: Dict[str, ModelFile] = {f.key: f for f in (
    ModelFile("head", "gnm_head.npz", *_GNM, "v4_0/gnm_head.npz",
              "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44", 53838789, "GNM v4 head model"),
    ModelFile("landmarks", "glr_head_small/model.tflite", *_GLR, "v4_0/tflite/glr_head_small/model.tflite",
              "3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174", 33359088,
              "GLR v4 small landmark model"),
    ModelFile("landmarks_meta", "glr_head_small/metadata.json", *_GLR, "v4_0/tflite/glr_head_small/metadata.json",
              "6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2", 74506,
              "GLR v4 small landmark model description"),
)}

if folder_paths is not None:
    try:
        folder_paths.add_model_folder_path(FOLDER, os.path.join(folder_paths.models_dir, FOLDER), is_default=True)
    except Exception:  # pragma: no cover - a test stub or an old core
        pass

_CHECKED: Dict[str, tuple] = {}         # path -> (size, mtime_ns) whose SHA-256 was right in this process


def folders() -> List[str]:
    if folder_paths is None:
        return []
    try:
        return list(folder_paths.get_folder_paths(FOLDER))
    except Exception:  # noqa: BLE001
        base = getattr(folder_paths, "models_dir", None)
        return [os.path.join(base, FOLDER)] if base else []


def find(key: str) -> Optional[str]:
    """An installed copy (size right), or None. Looks only."""
    f = FILES[key]
    for d in folders():
        p = os.path.join(d, *f.rel.split("/"))
        try:
            if os.path.getsize(p) == f.size:
                return p
        except OSError:
            continue
    return None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _verified(path: str, f: ModelFile) -> str:
    st = os.stat(path)
    sig = (st.st_size, st.st_mtime_ns)
    if _CHECKED.get(path) != sig:
        got = sha256_file(path)
        if got != f.sha256:
            raise RuntimeError(
                f"{path} is not the {f.what} this node was built for (SHA-256 {got[:12]}..., expected "
                f"{f.sha256[:12]}...). Delete the file, then tick allow_download or fetch it again from {f.url}")
        _CHECKED[path] = sig
    return path


def _download(f: ModelFile, target: str, check=None) -> str:
    dst = os.path.join(target, *f.rel.split("/"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = f"{dst}.{os.getpid()}.part"
    LOG.info("Face Guide GNM: downloading %s (%s) from %s", f.what, f.size_text, f.url)
    try:
        req = urllib.request.Request(f.url, headers={"User-Agent": "python-urllib"})
        h = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
            while True:
                if check is not None:
                    check()
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != f.sha256:
            raise RuntimeError(f"The download of {f.what} failed its SHA-256 check ({f.url}); nothing was kept. "
                               "Run again to retry.")
        os.replace(part, dst)
    finally:
        try:
            os.remove(part)
        except OSError:
            pass
    return dst


def ensure(key: str, check=None) -> str:
    """The path of an installed, SHA-256 checked file; downloads it when the node may, else says what is missing."""
    from .._download_policy import ModelNotDownloaded, downloads_allowed, note_found

    f = FILES[key]
    found = find(key)
    if found:
        note_found(found)
        return _verified(found, f)
    dirs = folders()
    target = dirs[0] if dirs else os.path.abspath(FOLDER)
    if not downloads_allowed():
        parts = f.rel.split("/")
        raise ModelNotDownloaded(f"{f.what}, {f.size_text}, Apache-2.0", target=os.path.join(target, *parts[:-1]),
                                 source=f.url, file_name=parts[-1])
    dst = _download(f, target, check)
    return _verified(dst, f)


def missing() -> List[str]:
    return [k for k in FILES if find(k) is None]
