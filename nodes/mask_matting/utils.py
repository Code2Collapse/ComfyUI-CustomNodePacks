"""Shared utilities for MaskMattingMEC backends."""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .._value_range import SDR_RANGE, value_range

try:
    import c2c_rust_core as _c2c_rs
    _HAS_C2C_RUST = True
except Exception:
    _c2c_rs = None
    _HAS_C2C_RUST = False


def _rs_parity() -> bool:
    """L9.607 X12: the native primitives replace the Python ones only when the installed c2c_rust_core is a parity
    build (PARITY_VERSION >= 2: same values as the Python reference). Older wheels clamp where Python does not, so
    with them (and without any wheel) the Python path runs."""
    return bool(_HAS_C2C_RUST) and int(getattr(_c2c_rs, "PARITY_VERSION", 0) or 0) >= 2

import folder_paths

logger = logging.getLogger("MEC.MaskMatting")


# ──────────────────────────────────────────────────────────────────────
# Folder registration. Each backend gets its own subfolder under
# ComfyUI/models/ so users can drop weights in once and forget.
# ──────────────────────────────────────────────────────────────────────
_BACKEND_FOLDERS: Dict[str, str] = {
    "sam3":           "sam3",
    "sam3.1":         "sam3.1",
    "sec":            "sec",
    "vitmatte":       "vitmatte",
    "rvm":            "rvm",
    "matanyone":      "matanyone",
    "birefnet":       "BiRefNet",
    "rmbg":           "RMBG",
    # L9.429 (masking wave 2): MIT / Apache-2.0 weights. RMBG-3.0 / VRMBG-3.0 have no entry on purpose: they are
    # found in ComfyUI's own diffusion_models / text_encoders / vae folders and in models/RMBG/VRMBG-3.0.
    "birefnet_hr":    "BiRefNet",
    "lucida":         "lucida",
    "feynobg":        "FeyNoBg",
    "multimatte":     "multimatte",        # L9.437 (wave 3): feyninc/multimatte
    "finegrain":      "finegrain",
    "grounding-dino": "grounding-dino",
    "videomama":      "videomama",
    "inspyrenet":     "inspyrenet",
    "cutie":          "cutie",
    "dis":            "dis",
    "xmem":           "xmem",
    "bgmattingv2":    "bgmattingv2",
    "dino":           "dino",
}

# Shared / alternate ComfyUI model folders where users commonly store weights (checked in addition to primary folder).
# Each entry is (subfolder, filename_substrings_or_None). Only files matching one of the substrings are picked from
# shared folders so unrelated weights (e.g. SeC inside models/sams/) never pollute SAM 3's list.
_BACKEND_EXTRA_FOLDERS: Dict[str, Tuple[Tuple[str, Optional[Tuple[str, ...]]], ...]] = {
    "sam3.1":      (("sam3", ("sam3",)), ("sams", ("sam3",)), ("checkpoints", ("sam3.1", "sam3"))),
    "sam3":        (("sam3.1", ("sam3",)), ("sams", ("sam3",)), ("checkpoints", ("sam3.1", "sam3"))),
    "sec":         (("sams", ("sec",)),),
    "birefnet":    (("background_removal", ("birefnet",)),),
    "birefnet_hr": (("background_removal", ("birefnet",)),),
    "lucida":      (("background_removal", ("lucida",)),),
    "rmbg":        (("background_removal", ("rmbg",)),),
}


def _models_root() -> Optional[str]:
    """ComfyUI's models folder, or None when nothing can anchor it."""
    # `models_dir` first, then `base_path`, and only then the module's own
    # location. `__file__` is not guaranteed to exist — a namespace package, a
    # frozen build or a stubbed folder_paths has none, and reaching for it
    # unguarded raises AttributeError at IMPORT time, which takes MaskOps,
    # MaskTemporal and every segmenter and matter out of the menu at once.
    # Found by a test whose harness supplies exactly such a stub.
    models_root = getattr(folder_paths, "models_dir", None)
    if not models_root:
        base = getattr(folder_paths, "base_path", None)
        if base:
            models_root = os.path.join(base, "models")
    if not models_root:
        here = getattr(folder_paths, "__file__", None)
        models_root = (os.path.join(os.path.dirname(here), "models")
                       if here else None)
    return models_root


def _register_backend_folders() -> None:
    """Tell ``folder_paths`` about each backend's models dir.

    Safe to call multiple times; uses ``add_model_folder_path`` if available
    and falls back to mutating ``folder_names_and_paths`` directly.
    """
    models_root = _models_root()
    if not models_root:
        # Nothing to anchor to. Registering nothing is correct here: the
        # backends fall back to their own search paths and report a missing
        # model when asked to load, rather than the whole package vanishing.
        return
    for key, sub in _BACKEND_FOLDERS.items():
        # Registered, not created (owner 2026-10-12): ComfyUI finds files a user puts there without the pack making
        # 16 empty folders at every start; a folder is created only when weights are saved into it.
        abs_dir = os.path.join(models_root, sub)
        try:
            folder_paths.add_model_folder_path(key, abs_dir, is_default=False)
        except (AttributeError, TypeError):
            # older ComfyUI: mutate the registry directly
            try:
                table = folder_paths.folder_names_and_paths
                exts = {".pt", ".pth", ".safetensors", ".bin", ".onnx"}
                if key in table:
                    paths, e = table[key]
                    if abs_dir not in paths:
                        paths.append(abs_dir)
                    table[key] = (paths, e | exts)
                else:
                    table[key] = ([abs_dir], exts)
            except Exception:
                pass


_register_backend_folders()


# ──────────────────────────────────────────────────────────────────────
# Quiet HF/transformers progress bars in the ComfyUI console. The default
# unicode block characters render as garbage in cmd.exe ("â-^â-^…") and
# spam the log. Disable them once at import time.
# ──────────────────────────────────────────────────────────────────────
def _quiet_progress_bars() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "warning")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        from huggingface_hub.utils import disable_progress_bars  # type: ignore
        disable_progress_bars()
    except Exception:
        pass
    try:
        # transformers ships its own tqdm wrapper for from_pretrained etc.
        # This is the source of the "Loading weights: 100%|ΓûêΓûê...|" garbage
        # that mojibakes inside cmd.exe. Disable just transformers' bar so
        # sampler / other progress bars keep working.
        from transformers.utils import logging as _tlog  # type: ignore
        _tlog.disable_progress_bar()
        _tlog.set_verbosity_warning()
    except Exception:
        pass


_quiet_progress_bars()


# ──────────────────────────────────────────────────────────────────────
# Curated downloadable presets per backend. Shown in the model dropdown
# as ``[preset:<key>] <filename>``; ``auto_download=True`` fetches them
# on demand into the backend's models folder.
# ──────────────────────────────────────────────────────────────────────
_PRESETS: Dict[str, List[Dict[str, str]]] = {
    "sam3": [
        {"name": "sam3.safetensors",
         # L9.192: facebook/sam3 is gated and has no sam3.safetensors (401). 1038lab/sam3 serves the identical file
         # (same 1465-tensor header as the registry's former source, checked 2026-11-11) with the SAM licence tag.
         "url":  "https://huggingface.co/1038lab/sam3/resolve/main/sam3.safetensors"},
    ],
    "sam3.1": [
        # Comfy-Org reupload (extra-dependency-free re-implementation, single-file).
        {"name": "sam3.1_multiplex_fp16.safetensors",
         "url":  "https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors"},
        # L9.192: no public fp32 SAM 3.1 safetensors exists (Comfy-Org/sam3.1 ships fp16 only - this URL was a 404;
        # facebook/sam3.1 is gated, .pt only). Kept so saved workflows that chose it still load; a file you place
        # yourself under this name still works.
        {"name": "sam3.1_multiplex_fp32.safetensors", "url": "",
         "unavailable": "There is no public fp32 SAM 3.1 .safetensors to download (Comfy-Org/sam3.1 ships fp16 only). "
                        "Pick '[preset:sam3.1] sam3.1_multiplex_fp16.safetensors', or put your own fp32 file in the "
                        "sam3.1 models folder under this name."},
        # 1038lab reupload — same architecture, native key format. Used by comfyui-sam3.
        {"name": "sam3.pt",
         "url":  "https://huggingface.co/1038lab/sam3/resolve/main/sam3.pt"},
    ],
    "sec": [
        # L9.152 / L9.192: SeC-4B is a sharded Transformers repo (this single file was a 404); the segmenter loads the
        # whole model through model_manager "sec_4b" (installed copy, or a download with auto_download)
        {"name": "SeC-4B.safetensors", "url": "", "repo": "OpenIXCLab/SeC-4B"},
    ],
    "vitmatte": [
        # L9.192: ViTMatte loads only as a whole Transformers folder (config + preprocessor + weights), never from one
        # file - a lone file made the backend silently fall back to the small model (base chose small). These name
        # their repo: the backend loads it through resolve_transformers_repo (MaskOps' auto_download consent).
        {"name": "vitmatte-small-composition-1k.safetensors", "url": "", "repo": "hustvl/vitmatte-small-composition-1k"},
        {"name": "vitmatte-base-composition-1k.safetensors", "url": "", "repo": "hustvl/vitmatte-base-composition-1k"},
    ],
    "rvm": [
        {"name": "rvm_mobilenetv3.pth",
         "url":  "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3.pth"},
        {"name": "rvm_resnet50.pth",
         "url":  "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50.pth"},
    ],
    "matanyone": [
        # Primary: GitHub release (public, no token). This is the original
        # weight file shipped with v1.0.0 and used by the vendored
        # MatAnyone2 hugging_face/app.py.
        {"name": "matanyone.pth",
         "url":  "https://github.com/pq-yang/MatAnyone/releases/download/v1.0.0/matanyone.pth"},
        # Alt: HF mirror — same weights re-published as safetensors on the
        # public PeiqingYang/MatAnyone repo (141 MB, 'model.safetensors').
        # Saved under the matanyone backend root with its original HF name.
        {"name": "model.safetensors",
         "url":  "https://huggingface.co/PeiqingYang/MatAnyone/resolve/main/model.safetensors"},
    ],
    "birefnet": [
        # L9.192: the salient backend loads the whole Transformers repo (AutoModelForImageSegmentation), never a lone
        # .pth - the single-file download (first a 404, then 400 MB never read) is replaced by the repo itself.
        {"name": "BiRefNet-general-epoch_244.pth", "url": "", "repo": "ZhengPeng7/BiRefNet"},
    ],
    "rmbg": [
        # L9.192: same as BiRefNet - the backend loads the repo (gated: accept the licence + huggingface-cli login)
        {"name": "RMBG-2.0.safetensors", "url": "", "repo": "briaai/RMBG-2.0"},
    ],
    "grounding-dino": [
        {"name": "groundingdino_swint_ogc.pth",
         "url":  "https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth"},
    ],
    "inspyrenet": [
        {"name": "InSPyReNet_SwinB.pth",
         "url":  "https://huggingface.co/Plachta/InSPyReNet/resolve/main/InSPyReNet_SwinB.pth"},
    ],
}


def list_backend_presets(key: str) -> List[Dict[str, str]]:
    return list(_PRESETS.get(key, []))


def get_preset_url(key: str, name: str) -> Optional[str]:
    for p in _PRESETS.get(key, []):
        if p.get("name") == name:
            return p.get("url")
    return None


def _is_access_denied(exc: BaseException) -> bool:
    """A gated / private / vanished Hugging Face repo (L9.192): 401 / 403 / GatedRepoError / RepositoryNotFound."""
    name = type(exc).__name__
    code = getattr(getattr(exc, "response", None), "status_code", None)
    return name in ("GatedRepoError", "RepositoryNotFoundError") or code in (401, 403)


def _gated_message(repo: str, name: str) -> str:
    return (f"{name}: Hugging Face refused the download from {repo} (gated, private or removed). For a gated model "
            f"(e.g. briaai/RMBG-2.0), open https://huggingface.co/{repo}, accept its licence, then log in on this "
            f"computer (`huggingface-cli login`) and run again - or download the file yourself into the backend's "
            f"models folder.")


def preset_repo(key: str, name: str) -> Optional[str]:
    """The Transformers repo a whole-folder preset stands for (L9.192), else None."""
    base = os.path.basename(str(name or "")).split("] ", 1)[-1]
    return next((p.get("repo") for p in _PRESETS.get(key, []) if p.get("name") == base and p.get("repo")), None)


def download_preset(key: str, name: str, *, force: bool = False) -> str:
    """Download preset ``name`` for backend ``key`` into its models folder."""
    if preset_repo(key, name):                     # L9.192: the backend fetches the whole repo, with the same consent
        return backend_first_root(key)
    url = get_preset_url(key, name)
    if not url:
        why = next((p.get("unavailable") for p in _PRESETS.get(key, []) if p.get("name") == name), None)
        raise ValueError(why or f"No preset '{name}' registered for backend '{key}'.")
    dst_dir = backend_first_root(key)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, name)
    if os.path.exists(dst) and not force:
        return dst
    logger.info("[MaskMatting] downloading preset %s/%s from %s", key, name, url)
    tmp = dst + ".part"
    try:
        if "huggingface.co" in url:
            try:
                from huggingface_hub import hf_hub_download  # type: ignore
                _, after = url.split("huggingface.co/", 1)
                parts = after.split("/resolve/")
                repo = parts[0]
                rel = parts[1].split("/", 1)[1] if "/" in parts[1] else parts[1]
                cached = hf_hub_download(repo_id=repo, filename=rel)
                import shutil
                shutil.copy2(cached, dst)
                return dst
            except Exception as e:
                if _is_access_denied(e):
                    raise PermissionError(_gated_message(repo, name)) from e
                logger.warning("[MaskMatting] hf_hub_download failed (%s); falling back to urllib", e)
        import urllib.error
        import urllib.request
        try:
            resp_ctx = urllib.request.urlopen(url, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) and "huggingface.co" in url:
                raise PermissionError(_gated_message(url.split("huggingface.co/", 1)[1].split("/resolve/")[0],
                                                     name)) from e
            raise RuntimeError(f"Downloading preset {key}/{name} failed: HTTP {e.code} for {url}") from e
        with resp_ctx as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp, dst)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    return dst


_WEIGHT_EXTS = (".pt", ".pth", ".safetensors", ".bin", ".onnx", ".ckpt")
_SKIP_FRAGMENTS = (".cache", "/cache/", "\\cache\\", ".metadata", ".lock",
                   ".gitignore", ".gitattributes", "incomplete", "/.locks/",
                   "\\.locks\\", "/snapshots/", "\\snapshots\\", "blobs/")


def _scan_extra_files(key: str) -> List[Tuple[str, str]]:
    """Scan shared/alternate ComfyUI folders for backend `key`. Returns [(display_name, abs_path), ...]."""
    root = _models_root()
    found: List[Tuple[str, str]] = []
    for sub, needles in _BACKEND_EXTRA_FOLDERS.get(key, ()):
        for base in _extra_folder_bases(root, sub):
            try:
                entries = sorted(os.listdir(base))
            except OSError:
                continue
            for fname in entries:
                low = fname.lower()
                if any(s in low for s in _SKIP_FRAGMENTS) or not low.endswith(_WEIGHT_EXTS):
                    continue
                if needles and not any(nd in low for nd in needles):
                    continue
                full = os.path.join(base, fname)
                if os.path.isfile(full):
                    found.append((fname, full))
    return found


def _extra_folder_bases(root: Optional[str], sub: str) -> List[str]:
    """Folders to scan for shared folder ``sub``: <models>/<sub> plus, for checkpoints, every folder ComfyUI
    registered (extra_model_paths.yaml). L9.547 gpu96: a checkpoints dir outside models/ was missed."""
    bases: List[str] = [os.path.join(root, sub)] if root else []
    if sub == "checkpoints":
        try:
            bases.extend(str(p) for p in (folder_paths.get_folder_paths("checkpoints") or []))
        except Exception:  # noqa: BLE001 - folder_paths stubbed or missing in tests
            pass
    out: List[str] = []
    seen: set = set()
    for b in bases:
        k = os.path.normcase(os.path.abspath(b))
        if k not in seen and os.path.isdir(b):
            seen.add(k)
            out.append(b)
    return out


def list_backend_files(key: str) -> List[str]:
    """Return real installed weight filenames for the given backend key.

    Filters out HF cache subdirs, ``.metadata``/``.lock`` siblings,
    ``.gitignore`` files, etc. Only keeps files whose extension matches a
    known weight format. Also checks shared ComfyUI folders (e.g. models/sam3,
    models/sams, models/background_removal) so weights installed by other packs
    are discovered automatically without duplicating multi-GB files.
    """
    out: List[str] = []
    seen: set = set()
    try:
        raw = list(folder_paths.get_filename_list(key))
    except Exception:
        raw = []
    for f in raw:
        low = f.lower().replace("\\", "/")
        if any(s in low for s in _SKIP_FRAGMENTS):
            continue
        if not low.endswith(_WEIGHT_EXTS):
            continue
        if f not in seen:
            seen.add(f)
            out.append(f)
    for fname, _full in _scan_extra_files(key):
        if fname not in seen:
            seen.add(fname)
            out.append(fname)
    return out


def rank_sam31_candidates(names: List[str]) -> List[str]:
    """L9.547 P0-1: SAM 3.1 / multiplex files first (stable order otherwise), so "(auto)" does not pick a
    plain ``sam3.safetensors`` (e.g. 1038lab's, which ComfyUI's SAM 3 cannot load) over an installed SAM 3.1."""
    def _is31(n: str) -> bool:
        low = os.path.basename(str(n)).lower()
        return "sam3.1" in low or "multiplex" in low
    return [n for n in names if _is31(n)] + [n for n in names if not _is31(n)]


def resolve_backend_weight(key: str, name: str) -> Optional[str]:
    """Resolve ``name`` against backend folder ``key`` (and shared alternate folders); returns absolute path or None."""
    if not name:
        return None
    if os.path.isabs(name) and os.path.isfile(name):
        return name
    try:
        p = folder_paths.get_full_path(key, name)
        if p and os.path.isfile(p):
            return p
    except Exception:
        pass
    base_name = os.path.basename(str(name))
    for fname, full in _scan_extra_files(key):
        if fname == name or fname == base_name:
            return full
    return None


def backend_first_root(key: str) -> str:
    """Return the first registered root folder for backend ``key``."""
    try:
        roots = folder_paths.get_folder_paths(key)
        if roots:
            return roots[0]
    except Exception:
        pass
    # Same anchor as the registration above; a stubbed / partial folder_paths has no models_dir (it raised here).
    return os.path.join(_models_root() or "models", _BACKEND_FOLDERS.get(key, key))


# ──────────────────────────────────────────────────────────────────────
# Tensor helpers
# ──────────────────────────────────────────────────────────────────────
def _as_bhwc(image: torch.Tensor) -> torch.Tensor:
    t = image
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.shape[-1] not in (1, 3, 4) and t.shape[1] in (1, 3, 4):
        t = t.permute(0, 2, 3, 1).contiguous()
    return t


def to_bhwc(image: torch.Tensor) -> torch.Tensor:
    """Coerce IMAGE input to (B,H,W,C) float in [0,1]: what the AI models and the measurements read. RGB outputs are
    made from to_bhwc_plate (L9.655), so an HDR plate keeps its range."""
    return _as_bhwc(image).clamp(0, 1).float()


def to_bhwc_plate(image: torch.Tensor, sdr: Optional[torch.Tensor] = None
                  ) -> Tuple[torch.Tensor, Tuple[float, float]]:
    """L9.655: (plate, (lo, hi)) for the RGB outputs: float32 (B,H,W,C) with the plate's own range. An SDR plate gives
    ``sdr`` itself (the clamped copy the caller already holds: no second clip copy, same values as before); an HDR
    plate gives its own private copy, +-inf brought to the plate's finite extremes."""
    lo, hi = value_range(_as_bhwc(image))
    if (lo, hi) == SDR_RANGE:
        return (sdr if sdr is not None else to_bhwc(image)), SDR_RANGE
    return _as_bhwc(image).clamp(lo, hi).float(), (lo, hi)


def to_mask(mask: torch.Tensor) -> torch.Tensor:
    """Coerce MASK input to (B,H,W) float in [0,1]."""
    m = mask
    if m.ndim == 4:
        if m.shape[1] == 1:
            m = m.squeeze(1)
        elif m.shape[-1] == 1:
            m = m.squeeze(-1)
        else:
            m = m.mean(dim=1)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    return m.clamp(0, 1).float()


def np_to_bhwc(img_np: np.ndarray) -> torch.Tensor:
    if img_np.ndim == 3:
        img_np = img_np[None, ...]
    return torch.from_numpy(np.ascontiguousarray(img_np.astype(np.float32))).clamp(0, 1)


# ──────────────────────────────────────────────────────────────────────
# Prompt parsing — supports both KJ-Nodes and MEC point schemas.
# ──────────────────────────────────────────────────────────────────────
def parse_points(points_json: str) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Return (positive_points, negative_points) in pixel coords.

    Accepts either:
      * KJ format: ``{"positive": [[x,y],...], "negative": [[x,y],...]}``
      * MEC format: ``[{"x":N,"y":N,"label":1|0}, ...]``
    """
    pos: List[Tuple[float, float]] = []
    neg: List[Tuple[float, float]] = []
    if not points_json:
        return pos, neg
    try:
        data = json.loads(points_json) if isinstance(points_json, str) else points_json
    except (json.JSONDecodeError, TypeError):
        return pos, neg
    if isinstance(data, dict) and ("positive" in data or "negative" in data):
        for p in data.get("positive", []) or []:
            try:
                pos.append((float(p[0]), float(p[1])))
            except (IndexError, TypeError, ValueError):
                continue
        for p in data.get("negative", []) or []:
            try:
                neg.append((float(p[0]), float(p[1])))
            except (IndexError, TypeError, ValueError):
                continue
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                # plain [x, y] pairs - the form the positive_coords tooltip documents; all positive
                try:
                    pos.append((float(item[0]), float(item[1])))
                except (TypeError, ValueError):
                    pass
                continue
            if not isinstance(item, dict):
                continue
            try:
                x = float(item.get("x", item.get("X", 0)))
                y = float(item.get("y", item.get("Y", 0)))
            except (TypeError, ValueError):
                continue
            label = int(item.get("label", item.get("type", 1) or 1))
            (pos if label != 0 else neg).append((x, y))
    return pos, neg


def parse_bbox(bbox: Any) -> Optional[Tuple[int, int, int, int]]:
    """Return (x0,y0,x1,y1) or None. Accepts BBOX list, JSON string, dict.

    Convention: a flat list / JSON list is CORNERS [x0, y0, x1, y1]; dicts may say {"x","y","w","h"} or
    {"x0","y0","x1","y1"}. Several C2C producers (SAM Mask Generator detected_bbox, Image Mask Editor primary_bbox,
    BBox From Mask) output [x, y, w, h] on the same socket type: a list whose corners are impossible (x1 <= x0 or
    y1 <= y0, with a positive 3rd and 4th value) is read as [x, y, w, h] and a warning says so (audit M-09)."""
    if bbox is None:
        return None
    try:
        if isinstance(bbox, str):
            bbox = json.loads(bbox)
    except json.JSONDecodeError:
        return None
    if isinstance(bbox, dict):
        if all(k in bbox for k in ("x", "y", "w", "h")):
            x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
            return int(x), int(y), int(x + w), int(y + h)
        if all(k in bbox for k in ("x0", "y0", "x1", "y1")):
            return tuple(int(bbox[k]) for k in ("x0", "y0", "x1", "y1"))
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        a, b, c, d = bbox[0], bbox[1], bbox[2], bbox[3]
        # Heuristic: xywh if c,d look like sizes (positive, smaller than 4096)
        try:
            if isinstance(a, (list, tuple)):  # nested list of bboxes
                a, b, c, d = a[0], a[1], a[2], a[3]
            a, b, c, d = int(a), int(b), int(c), int(d)
            if (c <= a or d <= b) and c > 0 and d > 0:
                logging.getLogger("MEC.MaskMatting").warning(
                    "Box %s is not [x0, y0, x1, y1] (x1 <= x0 or y1 <= y0): read as [x, y, width, height] = "
                    "corners %s. Box sockets take corners; [x, y, w, h] producers are read this way only when the "
                    "corners would be impossible.", [a, b, c, d], [a, b, a + c, b + d])
                return a, b, a + c, b + d
            return a, b, c, d
        except (TypeError, ValueError):
            return None
    return None


# ──────────────────────────────────────────────────────────────────────
# Morphological primitives (reflect-padded to prevent boundary artifacts)
# ──────────────────────────────────────────────────────────────────────
def _morph_pool(x: torch.Tensor, k: int, mode: str) -> torch.Tensor:
    """Reflect-padded morphological pool for a (B,1,H,W) tensor.

    Uses ``reflect`` padding instead of zero-padding to prevent erosion
    from eating into mask regions that touch the image boundary.
    Falls back to replicate padding when reflect would not fit (tiny dims).
    """
    if k <= 0:
        return x
    pad = int(k)
    h, w = x.shape[-2], x.shape[-1]
    if (_rs_parity() and x.device.type == "cpu" and x.dtype == torch.float32 and x.ndim == 4 and x.shape[1] == 1
            and pad < h and pad < w):
        arr = np.ascontiguousarray(x[:, 0].detach().float().numpy(), dtype=np.float32)
        res = _c2c_rs.morph_batch_rs(arr, pad, "max" if mode == "max" else "min")
        return torch.from_numpy(res).unsqueeze(1).to(dtype=x.dtype)
    size = 2 * int(k) + 1
    pad_mode = "reflect"
    if pad >= h or pad >= w:
        pad_mode = "replicate"
    x_padded = F.pad(x, (pad, pad, pad, pad), mode=pad_mode)
    # L9.547 triage #17: a square window's max = the max along rows, then along columns. Two 1-D pools cost O(k) per
    # pixel instead of O(k^2) and give the same values bit for bit (max is exact). Measured at 1920 px on CPU: one
    # dilation was 0.55 s (k=8) / 4.5 s (k=24) / 17 s (k=48) per frame - it, not the optical flow, made
    # motion_blur_band slow.
    if mode == "max":
        return _sep_max_pool(x_padded, size)
    return 1.0 - _sep_max_pool(1.0 - x_padded, size)


def _sep_max_pool(x: torch.Tensor, size: int) -> torch.Tensor:
    """size x size max pool (stride 1, no padding) as a row pass then a column pass."""
    return max_pool2d_exact(x, size, 0)


# L9.547 perf: morphology ran on the CPU at full plate size (1920 px owner shot: 18.4 s of a 98 s 48-frame run in
# torch.max_pool2d). Max is exact on every device, so the separable GPU result is bit-identical to the CPU square pool.
_MORPH_GPU_MIN_ELEMS = 1 << 20          # below ~1 MPix the copy costs more than it saves
_MORPH_GPU_CHUNK_BYTES = 256 << 20      # VRAM bound per chunk (input + two pass outputs)


from .._gpu_oom import is_gpu_oom  # noqa: E402  (L9.555: one shared OOM test)


def _morph_device(x: torch.Tensor) -> Optional[torch.device]:
    """The CUDA device to run a big CPU morphology on, or None (stay put). Off with C2C_MORPH_GPU=0 and in ComfyUI
    --cpu mode."""
    if x.device.type != "cpu" or x.numel() < _MORPH_GPU_MIN_ELEMS or not x.is_floating_point():
        return None
    if os.environ.get("C2C_MORPH_GPU", "1") == "0" or not torch.cuda.is_available():
        return None
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
    except Exception:
        dev = torch.device("cuda")
    return dev if getattr(dev, "type", "") == "cuda" else None


def max_pool2d_exact(x: torch.Tensor, kernel_size: int, padding: int = 0) -> torch.Tensor:
    """Drop-in for ``F.max_pool2d(x, kernel_size, stride=1, padding=padding)`` on a (N,C,H,W) tensor with a square
    kernel: same values bit for bit (a square window's max = row max then column max; out-of-range = -inf in both),
    O(k) instead of O(k^2) per pixel, and run on the GPU for big CPU tensors (result returned on x's device)."""
    k, p = int(kernel_size), int(padding)

    def _pool(t: torch.Tensor) -> torch.Tensor:
        if k <= 1:
            return F.max_pool2d(t, kernel_size=k, stride=1, padding=p) if p else t.clone()
        t = F.max_pool2d(t, kernel_size=(1, k), stride=1, padding=(0, p))
        return F.max_pool2d(t, kernel_size=(k, 1), stride=1, padding=(p, 0))

    dev = _morph_device(x)
    if dev is None:
        return _pool(x)
    n = x.shape[0]
    per = max(1, x[0:1].numel() * x.element_size() * 3)
    step = max(1, min(n, _MORPH_GPU_CHUNK_BYTES // per))
    try:
        outs = [_pool(x[i:i + step].to(dev)).cpu() for i in range(0, n, step)]
    except RuntimeError as exc:                      # OOM (another process may hold the card) -> same values on the CPU
        if not is_gpu_oom(exc):
            raise
        return _pool(x)
    return outs[0] if len(outs) == 1 else torch.cat(outs, 0)


def morph_erode(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Morphological erosion with reflect padding.  Accepts (B,H,W) or (B,1,H,W)."""
    m = to_mask(mask)
    squeezed = m.unsqueeze(1)
    out = _morph_pool(squeezed, radius, "min")
    return out.squeeze(1).clamp(0, 1)


def morph_dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Morphological dilation with reflect padding.  Accepts (B,H,W) or (B,1,H,W)."""
    m = to_mask(mask)
    squeezed = m.unsqueeze(1)
    out = _morph_pool(squeezed, radius, "max")
    return out.squeeze(1).clamp(0, 1)


def morph_open(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Morphological opening (erode → dilate).  Removes small bright spots."""
    return morph_dilate(morph_erode(mask, radius), radius)


def morph_close(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Morphological closing (dilate → erode).  Fills small dark holes."""
    return morph_erode(morph_dilate(mask, radius), radius)


def morph_gradient(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Morphological gradient (dilate − erode).  Highlights edges."""
    return (morph_dilate(mask, radius) - morph_erode(mask, radius)).clamp(0, 1)


# ──────────────────────────────────────────────────────────────────────
# Trimap generation
# ──────────────────────────────────────────────────────────────────────
def mask_to_trimap(mask: torch.Tensor, dilate: int = 8, erode: int = 8) -> torch.Tensor:
    """Build a 3-band trimap: 0=bg, 0.5=unknown, 1=fg from a binary mask.

    Uses reflect-padded morphological ops so boundary regions are handled
    correctly even when the subject touches the image edge.
    """
    m = to_mask(mask)
    if _rs_parity() and m.device.type == "cpu" and max(int(erode), int(dilate)) < min(int(m.shape[-2]), int(m.shape[-1])):
        arr = np.ascontiguousarray(m.detach().float().numpy(), dtype=np.float32)
        tri = _c2c_rs.trimap_batch_rs(arr, max(0, int(erode)), max(0, int(dilate)))
        return torch.from_numpy(tri).to(dtype=m.dtype)
    if m.ndim == 3 and int(m.shape[0]) > 1:
        # L9.646: one frame at a time - every step is per frame (the soft test only changes frames that have soft
        # pixels: elsewhere it multiplies by 1), so bit-identical, with one frame of temporaries instead of ~8 clips
        out = torch.empty(tuple(m.shape), dtype=torch.float32, device=m.device)
        for i in range(int(m.shape[0])):
            out[i:i + 1] = _trimap_frames(m[i:i + 1], dilate, erode)
        return out
    return _trimap_frames(m, dilate, erode)


def _trimap_frames(m: torch.Tensor, dilate: int, erode: int) -> torch.Tensor:
    b = (m > 0.5).float().unsqueeze(1)  # (B,1,H,W)

    fg = _morph_pool(b, int(erode), "min")       # eroded core
    outer = _morph_pool(b, int(dilate), "max")   # dilated outer
    unknown = (outer - fg).clamp(0, 1)
    # Audit M-14: an already-soft input lost every value below 0.5 (an all-0.45 matte gave an all-background
    # trimap). Soft pixels (strictly between 0 and 1) are unknown too; a binary mask gives the same trimap as before.
    soft = ((m > 0.01) & (m < 0.99)).float().unsqueeze(1)
    if bool(soft.any()):
        fg = fg * (1.0 - soft)
        unknown = torch.maximum(unknown, soft) * (1.0 - fg)
    trimap = fg + unknown * 0.5
    return trimap.squeeze(1).clamp(0, 1)


# ──────────────────────────────────────────────────────────────────────
# Interrupt-aware iteration (per project permanent rules)
# ──────────────────────────────────────────────────────────────────────
def interruptible_range(n: int, label: str = "frame"):
    """Yield 0..n-1, raising on user interrupt and printing ETA each step."""
    import time
    try:
        import comfy.model_management as mm
    except Exception:
        mm = None
    t0 = time.time()
    for i in range(n):
        if mm is not None:
            try:
                mm.throw_exception_if_processing_interrupted()
            except Exception:
                raise
        yield i
        elapsed = time.time() - t0
        rate = (i + 1) / max(elapsed, 1e-6)
        eta = (n - i - 1) / max(rate, 1e-6)
        if n > 1:
            logger.info(
                "[MaskMatting] %s %d/%d — %.2fs elapsed — ETA %.2fs — %.2f it/s",
                label, i + 1, n, elapsed, eta, rate,
            )


# ──────────────────────────────────────────────────────────────────────
# VRAM cleanup helper (for try/finally blocks)
# ──────────────────────────────────────────────────────────────────────
def unload_matter(matter) -> None:
    """L9.655: free a matter's model after its last frame (offload != "none"). Never fails the run."""
    fn = getattr(matter, "unload", None)
    if callable(fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            logger.warning("[MaskOps] could not unload the matter: %s", exc)
    free_vram()


def free_vram(unload_models: bool = False) -> None:
    import gc
    if unload_models:                           # L9.587 S6: a full unload also drops the pass-1 target cache
        try:
            from ._stage_cache import release_pass1
            release_pass1("free_vram(unload_models=True)")
        except Exception:  # noqa: BLE001
            pass
    try:
        import comfy.model_management as mm
        if unload_models:
            mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


# ──────────────────────────────────────────────────────────────────────
# Subject-aware trimap presets
# ──────────────────────────────────────────────────────────────────────
SUBJECT_PRESETS: Dict[str, Dict[str, int]] = {
    "custom":     {"dilate": 8,  "erode": 8,  "edge": 4},
    "hair":       {"dilate": 24, "erode": 4,  "edge": 12},
    "fur":        {"dilate": 32, "erode": 4,  "edge": 16},
    "cloth":      {"dilate": 6,  "erode": 6,  "edge": 3},
    "skin_face":  {"dilate": 4,  "erode": 4,  "edge": 2},
    "hard_edge":  {"dilate": 2,  "erode": 2,  "edge": 1},
    "soft_glow":  {"dilate": 16, "erode": 2,  "edge": 8},
}


def apply_subject_preset(name: str, dilate: int, erode: int, edge: int) -> Tuple[int, int, int]:
    if name == "custom" or name not in SUBJECT_PRESETS:
        return dilate, erode, edge
    p = SUBJECT_PRESETS[name]
    return p["dilate"], p["erode"], p["edge"]


# ──────────────────────────────────────────────────────────────────────
# Bbox helpers
# ──────────────────────────────────────────────────────────────────────
def bbox_from_mask(mask_2d: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask_2d > 0.05)
    if ys.size == 0 or xs.size == 0:
        return 0, 0, mask_2d.shape[1] - 1, mask_2d.shape[0] - 1
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def bbox_to_json(b: Tuple[int, int, int, int]) -> str:
    x0, y0, x1, y1 = b
    return json.dumps({"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0)})
