"""L9.605 S3 - L3 I/O advisor (design 2.1.3 loaders, 2.3, NEON_CONTRACT 2-3). Detect only: never changes data or nodes.

* **Readers** (``READERS``): the source file's bit depth is probed (PyAV: one container open, the first video stream's
  pixel format, same rule as core ``video_stream_bit_depth``; images: the S1 header probe). Directory loaders probe the
  FIRST file in sort order that matches the node's own extension filter (VHS ``Load Images``: ``os.listdir`` sorted +
  ``FolderOfImages.IMG_EXTENSIONS``, honouring ``skip_first_images``). One directory is listed, never walked. The probe
  runs on a worker thread with a 20 ms budget (``PROBE_BUDGET_S``): inside it the record carries the depth; above it the
  record goes out with ``source.kind:"unknown"`` and is RE-SENT when the probe finishes (``late:true``). Results are
  cached per (path, mtime, size).
* An 8-bit reader on a > 8-bit / HDR source -> ``io_8bit_reader`` (warn). Its OUTPUT provenance is ``bits:8`` (the data
  really is 8-bit now), so downstream nodes are not blamed for the reader's loss.
* **Writers** (``WRITERS``): ``io_hdr_clamp`` (integer writer, HDR input), ``fake_highbit`` (a > 8-bit pixel format fed
  8-bit data: VHS Video Combine without ``input_color_depth=16bit``, core SaveWEBM av1), ``io_8bit_writer`` (8-bit
  writer, deep input). Widget values come from the prompt inputs; VHS format JSONs are READ at run time, never copied
  (GPL-3.0).
* **Actions** (contract 3): ``replace_node`` / ``insert_after`` only for nodes registered in THIS ComfyUI
  (``nodes.NODE_CLASS_MAPPINGS`` at run time); ``set_widget`` only for a widget value that exists in the node's
  current options. Every flagged record ends with ``open_doc``.
"""
from __future__ import annotations

import concurrent.futures as _cf
import json
import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import provenance

log = logging.getLogger("C2C.PrecisionGuard")

PROBE_BUDGET_S = 0.020
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".exr", ".hdr", ".pfm"})
C2C_SEQ_EXTS = (".exr", ".png", ".tif", ".tiff", ".dpx", ".jpg", ".jpeg", ".webp", ".bmp")

# ── tables (data, Apache-2.0; class strings READ from the installed packs) ──────────────────────────────────────
# L9.618: the EXR writer is resolved at call time to the first one REGISTERED in this ComfyUI. SaveEXRMEC (CNP
# exr_io) registers only with C2C_LEGACY_EXR=1 since L7.65 P30; its saves migrate to NukeMax_EXRSequenceSave
# (nodes/_legacy_replacements.json). READ: ComfyUI-NukeMaxNodes nukemax/nodes/io/exr_sequence.py and write_exr_pro.py.
# None registered -> the first is named with ``verified: false`` in registry.io and no insert action is offered.
EXR = "@exr_writer"
EXR_WRITERS: Tuple[Tuple[str, str], ...] = (
    ("NukeMax_EXRSequenceSave", "EXR Sequence Write (Nuke)"),
    ("NukeMax_WriteEXRPro", "NukeMax Write EXR Pro"),
    ("SaveEXRMEC", "Save EXR (MEC)"),
)
# replacements: (node, display fallback, keeps)
_VID16 = [("LoadVideoC2C", "Load Video (C2C)", "16bit")]
READERS: Dict[str, Dict[str, Any]] = {
    # VHS 1.7.9 cv2 loaders: uint8 (load_video_nodes.py:77-151, VIDEO 3.2 MEASURED 254-256 of 880 levels)
    "VHS_LoadVideo": {"issue": "8bit", "path": "vhs_upload",
                      "replacements": _VID16 + [("VHS_LoadVideoFFmpeg", "Load Video FFmpeg (Upload)", "16bit")]},
    "VHS_LoadVideoPath": {"issue": "8bit", "path": "vhs_path",
                          "replacements": _VID16 + [("VHS_LoadVideoFFmpegPath", "Load Video FFmpeg (Path)", "16bit")]},
    # VHS Load Images: PIL convert("RGB") (load_images_nodes.py:63-68); takes a DIRECTORY -> first-file rule
    "VHS_LoadImages": {"issue": "8bit", "path": "vhs_dir_upload",
                       "replacements": [("LoadImagesPathC2C", "Load Images Path (C2C)", "float")]},
    "VHS_LoadImagesPath": {"issue": "8bit", "path": "vhs_dir_path",
                           "replacements": [("LoadImagesPathC2C", "Load Images Path (C2C)", "float")]},
    # KJ LoadAndResizeImage (image_nodes.py:3222, PIL 8-bit, PACKS row 31)
    "LoadAndResizeImage": {"issue": "8bit", "path": "annotated_image",
                           "replacements": [("LoadImage", "Load Image", "16bit")]},
    # high-bit loaders: provenance only (no issue)
    "VHS_LoadVideoFFmpeg": {"issue": None, "path": "vhs_upload", "cap_bits": 16, "keeps_hdr": False},
    "VHS_LoadVideoFFmpegPath": {"issue": None, "path": "vhs_path", "cap_bits": 16, "keeps_hdr": False},
    "LoadVideoC2C": {"issue": None, "path": "c2c_video", "cap_bits": 16, "keeps_hdr": False},
    "LoadImagesPathC2C": {"issue": None, "path": "c2c_dir", "cap_bits": 32, "keeps_hdr": True},
}

_IMG_FIX = [("SaveImageAdvanced", "Save Image (Advanced)", "16bit"), (EXR, "Save EXR", "float")]
_VID_FIX = [("SaveVideoC2C", "Save Video (C2C)", "16bit")]
WRITERS: Dict[str, Dict[str, Any]] = {
    "SaveImage": {"issue": "8bit", "check": "png8", "replacements": _IMG_FIX},
    "SaveImageWebsocket": {"issue": "8bit", "check": "png8", "replacements": _IMG_FIX},
    "SaveImageWithAlpha": {"issue": "8bit", "check": "png8", "replacements": _IMG_FIX},
    "SaveImageKJ": {"issue": "8bit", "check": "png8", "replacements": _IMG_FIX},
    "PixaromaSaveImage": {"issue": "8bit", "check": "png8", "replacements": _IMG_FIX},
    "SaveImageAdvanced": {"issue": "8bit", "check": "save_adv",
                          "replacements": [(EXR, "Save EXR", "float")]},
    "VHS_VideoCombine": {"issue": "fake_highbit", "check": "vhs_combine", "replacements": _VID_FIX},
    "SaveWEBM": {"issue": "fake_highbit", "check": "webm", "replacements": _VID_FIX},
    "CreateVideo": {"issue": "8bit", "check": "create_video", "replacements": []},
    "SaveVideoC2C": {"issue": "hdr_clamp", "check": "c2c_save",
                     "replacements": [(EXR, "Save EXR", "float")]},
}

_MSG = {
    "io_8bit_reader": "This loader reads only 8 bits of a {bits}-bit source; the extra detail is lost here.",
    "io_8bit_reader_hdr": "This loader reads 8-bit and clips the HDR (float) source to 0..1.",
    "io_8bit_writer": "Writes 8-bit; the {bits}-bit source detail is lost here.",
    "io_8bit_writer_x": "Writes 8-bit; finer input detail is lost here.",
    "io_hdr_clamp": "This saver clips HDR values (above 1 / below 0); save EXR to keep them.",
    "fake_highbit": "Writes a {pbits}-bit file but feeds the encoder only 8-bit data.",
}


# ── live ComfyUI lookups ──────────────────────────────────────────────────────────────────────────────────────────
def live_mappings() -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Core's ``nodes`` module (the one with ``init_extra_nodes``), never CNP's ``nodes`` package."""
    m = sys.modules.get("nodes")
    if m is None or not hasattr(m, "init_extra_nodes"):
        return {}, {}
    return getattr(m, "NODE_CLASS_MAPPINGS", {}) or {}, getattr(m, "NODE_DISPLAY_NAME_MAPPINGS", {}) or {}


def _display(node: str, fallback: str, disp: Dict[str, str]) -> str:
    try:
        d = disp.get(node)
        return d if isinstance(d, str) and d else fallback
    except Exception:  # noqa: BLE001
        return fallback


def exr_writer(ncm: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """(node id, display fallback) of the first REGISTERED EXR writer; the first of ``EXR_WRITERS`` when none is."""
    if ncm is None:
        ncm = live_mappings()[0]
    for n, d in EXR_WRITERS:
        if n in ncm:
            return n, d
    return EXR_WRITERS[0]


def _resolve(node: str, fallback: str, ncm: Dict[str, Any]) -> Tuple[str, str]:
    return exr_writer(ncm) if node == EXR else (node, fallback)


def replacements_body(entries) -> List[Dict[str, Any]]:
    ncm, disp = live_mappings()
    out = []
    for n, d, k in entries:
        n, d = _resolve(n, d, ncm)
        out.append({"node": n, "display": _display(n, d, disp), "verified": n in ncm, "keeps": k})
    return out


def io_body() -> Dict[str, Any]:
    """``registry.io`` (contract 2): issue entries only; ``verified`` = registered in this ComfyUI right now."""
    out: Dict[str, Any] = {}
    for ct, e in READERS.items():
        if e.get("issue"):
            out[ct] = {"kind": "reader", "issue": e["issue"], "replacements": replacements_body(e["replacements"])}
    for ct, e in WRITERS.items():
        out[ct] = {"kind": "writer", "issue": e["issue"], "replacements": replacements_body(e["replacements"])}
    return out


def is_reader(class_type: str) -> bool:
    return class_type in READERS


def is_writer(class_type: str) -> bool:
    return class_type in WRITERS


# ── actions ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _replace(node: str, fallback: str, keeps: str, uid: str) -> Optional[Dict[str, Any]]:
    ncm, disp = live_mappings()
    node, fallback = _resolve(node, fallback, ncm)
    if node not in ncm:
        return None
    return {"kind": "replace_node", "node": node, "display": _display(node, fallback, disp), "verified": True,
            "keeps": keeps, "target_node_id": str(uid)}


def _insert(node: str, fallback: str) -> Optional[Dict[str, Any]]:
    ncm, disp = live_mappings()
    node, fallback = _resolve(node, fallback, ncm)
    if node not in ncm:
        return None
    return {"kind": "insert_after", "node": node, "display": _display(node, fallback, disp), "verified": True}


def _set_widget(uid: str, widget: str, value: Any, label: str, options: Optional[List[Any]]) -> Optional[Dict]:
    if not options or not any(o == value or str(o) == str(value) for o in options):
        return None
    return {"kind": "set_widget", "target_node_id": str(uid), "widget": widget, "value": value, "label": label}


_IT_CACHE: "OrderedDict[Any, Tuple[float, Any]]" = OrderedDict()
_IT_TTL = 30.0
_IT_LOCK = threading.Lock()


def _input_types(cls) -> Dict[str, Any]:
    now = time.monotonic()
    with _IT_LOCK:
        hit = _IT_CACHE.get(cls)
        if hit is not None and now - hit[0] < _IT_TTL:
            return hit[1]
    try:
        it = cls.INPUT_TYPES() or {}
    except Exception:  # noqa: BLE001
        it = {}
    with _IT_LOCK:
        _IT_CACHE[cls] = (now, it)
        while len(_IT_CACHE) > 64:
            _IT_CACHE.popitem(last=False)
    return it


def combo_options(cls, name: str, prompt_inputs: Dict[str, Any]) -> Optional[List[Any]]:
    """Current options of a combo widget, V1 list / V3 ``COMBO`` / V3 dynamic combo (dotted ``format.bit_depth``:
    the options under the CURRENTLY selected parent value)."""
    def find(d, parts, prefix):
        for sec in ("required", "optional"):
            spec = (d.get(sec) or {}).get(parts[0]) if isinstance(d, dict) else None
            if spec is None:
                continue
            t = spec[0] if isinstance(spec, (list, tuple)) and spec else spec
            extra = spec[1] if isinstance(spec, (list, tuple)) and len(spec) > 1 and isinstance(spec[1], dict) else {}
            if isinstance(t, (list, tuple)):
                return list(t) if len(parts) == 1 else None
            tn = str.__str__(t) if isinstance(t, str) else ""
            if tn == "COMBO":
                return list(extra.get("options") or []) if len(parts) == 1 else None
            if tn == "COMFY_DYNAMICCOMBO_V3":
                opts = extra.get("options") or []
                if len(parts) == 1:
                    return [o.get("key") for o in opts if isinstance(o, dict)]
                cur = (prompt_inputs or {}).get(prefix + parts[0])
                sel = next((o for o in opts if isinstance(o, dict) and o.get("key") == cur), None)
                return find(sel.get("inputs") or {}, parts[1:], prefix + parts[0] + ".") if sel else None
            return None
        return None
    try:
        return find(_input_types(cls), name.split("."), "")
    except Exception:  # noqa: BLE001
        return None


def _finish(actions: List[Optional[Dict[str, Any]]], anchor: str) -> List[Dict[str, Any]]:
    out = [a for a in actions if a]
    out.append({"kind": "open_doc", "anchor": anchor})
    return out


# ── probes ──────────────────────────────────────────────────────────────────────────────────────────────────────
_POOL: Optional[_cf.ThreadPoolExecutor] = None
_POOL_LOCK = threading.Lock()
_PCACHE: "OrderedDict[tuple, Optional[Tuple[int, bool]]]" = OrderedDict()
_PCACHE_LOCK = threading.Lock()


def _pool() -> _cf.ThreadPoolExecutor:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = _cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="c2c-precision-probe")
        return _POOL


def _float_fmt(name: str) -> bool:
    return bool(re.search(r"f(16|32)(le|be)?$", name or ""))


def pix_fmt_bits(name: str) -> Optional[int]:
    """Bits per component of a pixel-format name (PyAV ``VideoFormat``; regex fallback)."""
    if not isinstance(name, str) or not name:
        return None
    try:
        import av  # type: ignore
        f = av.VideoFormat(name)
        bs = [c.bits for c in f.components]
        if bs:
            return max(bs)
    except Exception:  # noqa: BLE001
        pass
    if name in ("p010le", "p010be"):
        return 10
    m = re.search(r"(?:p|le|be|f)?(\d{2})(?:le|be)$", name)
    if m:
        return int(m.group(1))
    if name in ("rgb48le", "rgb48be", "rgba64le", "rgba64be"):
        return 16
    return 8


def probe_video(path: str) -> Optional[Tuple[int, bool]]:
    """(bits, hdr) of the first video stream: one container open, no decode."""
    import av  # type: ignore
    with av.open(path) as c:
        vs = list(c.streams.video)
        if not vs:
            return None
        s = vs[0]
        fmt = getattr(s, "format", None) or getattr(s.codec_context, "format", None)
        if fmt is None or not getattr(fmt, "components", None):
            name = getattr(s.codec_context, "pix_fmt", None)
            b = pix_fmt_bits(name)
            return (b, _float_fmt(name or "")) if b else None
        return max(comp.bits for comp in fmt.components), _float_fmt(getattr(fmt, "name", ""))


def _probe_file(path: str) -> Optional[Tuple[int, bool]]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dpx":
        return None                                   # no header reader here: unknown depth
    if ext in IMAGE_EXTS:
        bits, hdr = provenance.probe_file(path)
        return (bits, hdr) if bits is not None else None
    return probe_video(path)


def _first_file(directory: str, exts, skip: int = 0) -> Optional[str]:
    """First file in sort order with a matching extension (one directory listed, never walked)."""
    names = sorted(os.listdir(directory))
    k = 0
    for n in names:
        p = os.path.join(directory, n)
        if "." + n.rsplit(".", 1)[-1].lower() not in exts or not os.path.isfile(p):
            continue
        if k >= skip:
            return p
        k += 1
    return None


def _probe_impl(target: Tuple) -> Optional[Tuple[int, bool]]:
    kind = target[0]
    if kind == "file":
        return _probe_file(target[1])
    if kind == "dir":
        first = _first_file(target[1], target[2], target[3])
        return _probe_file(first) if first else None
    return None


def _cache_key(target: Tuple) -> Optional[tuple]:
    try:
        st = os.stat(target[1])
    except OSError:
        return None
    return target + (st.st_mtime_ns, st.st_size)


def probe_timed(target: Optional[Tuple], on_late: Optional[Callable[[Optional[Tuple[int, bool]]], None]] = None
                ) -> Tuple[Optional[Tuple[int, bool]], float, bool]:
    """(result, ms, late). ``late`` = over budget: the probe keeps running and ``on_late(result)`` is called on the
    probe thread when it ends. Errors are 'unknown depth', never raised."""
    t0 = time.perf_counter()
    if target is None:
        return None, 0.0, False
    key = _cache_key(target)
    if key is None:
        return None, (time.perf_counter() - t0) * 1000.0, False
    with _PCACHE_LOCK:
        if key in _PCACHE:
            return _PCACHE[key], (time.perf_counter() - t0) * 1000.0, False

    def run():
        try:
            r = _probe_impl(target)
        except Exception as exc:  # noqa: BLE001
            log.debug("[precision] probe failed for %s: %s", target[1], exc)
            r = None
        with _PCACHE_LOCK:
            _PCACHE[key] = r
            while len(_PCACHE) > 512:
                _PCACHE.popitem(last=False)
        return r
    fut = _pool().submit(run)
    try:
        res = fut.result(timeout=PROBE_BUDGET_S)
        return res, (time.perf_counter() - t0) * 1000.0, False
    except _cf.TimeoutError:
        if on_late is not None:
            def done(f):
                try:
                    on_late(f.result())
                except Exception as exc:  # noqa: BLE001
                    log.debug("[precision] late probe callback failed: %s", exc)
            fut.add_done_callback(done)
        return None, (time.perf_counter() - t0) * 1000.0, True


def clear_probe_cache() -> None:
    with _PCACHE_LOCK:
        _PCACHE.clear()


# ── reader path resolution ──────────────────────────────────────────────────────────────────────────────────────
def _strip(p: Any) -> str:
    p = (p if isinstance(p, str) else "").strip()
    if p.startswith('"'):
        p = p[1:]
    if p.endswith('"'):
        p = p[:-1]
    return p


def _annotated(name: str) -> Optional[str]:
    try:
        import folder_paths  # type: ignore
        return folder_paths.get_annotated_filepath(name)
    except Exception:  # noqa: BLE001
        return None


def _is_url(p: str) -> bool:
    return "://" in p[:12]


def _img_exts(cls) -> frozenset:
    try:
        mod = sys.modules.get(getattr(cls, "__module__", ""))
        foi = getattr(mod, "FolderOfImages", None)
        if foi is None:
            from comfy.k_diffusion.utils import FolderOfImages as foi  # type: ignore
        return frozenset(e.lower() for e in foi.IMG_EXTENSIONS)
    except Exception:  # noqa: BLE001
        return IMAGE_EXTS


def reader_target(class_type: str, prompt_inputs: Dict[str, Any], cls) -> Optional[Tuple]:
    e = READERS.get(class_type)
    if e is None:
        return None
    pi = prompt_inputs or {}
    how = e["path"]
    try:
        if how in ("vhs_upload", "annotated_image"):
            name = _strip(pi.get("video" if how == "vhs_upload" else "image"))
            p = _annotated(name) if name else None
            return ("file", p) if p and os.path.isfile(p) else None
        if how == "vhs_path":
            p = _strip(pi.get("video"))
            if not p or _is_url(p):
                return None
            return ("file", p) if os.path.isfile(p) else None
        if how in ("vhs_dir_upload", "vhs_dir_path"):
            d = _strip(pi.get("directory"))
            if not d:
                return None
            d = _annotated(d) if how == "vhs_dir_upload" else d
            skip = pi.get("skip_first_images", 0)
            skip = int(skip) if isinstance(skip, (int, float)) else 0
            return ("dir", d, _img_exts(cls), max(0, skip)) if d and os.path.isdir(d) else None
        if how == "c2c_video":
            if str(pi.get("location") or "") == "server path":
                p = _strip(pi.get("path"))
                if not p or _is_url(p) or any(c in p for c in "%#*"):
                    return None
            else:
                name = _strip(pi.get("video"))
                p = _annotated(name) if name else None
            if not p:
                return None
            if os.path.isdir(p):
                return ("dir", p, frozenset(C2C_SEQ_EXTS), 0)
            return ("file", p) if os.path.isfile(p) else None
        if how == "c2c_dir":
            d = _strip(pi.get("directory"))
            if not d or any(c in d for c in "%#*"):
                return None
            if not os.path.isabs(d):
                try:
                    import folder_paths  # type: ignore
                    d = os.path.join(folder_paths.get_input_directory(), d)
                except Exception:  # noqa: BLE001
                    return None
            skip = pi.get("skip_first_images", 0)
            skip = int(skip) if isinstance(skip, (int, float)) else 0
            return ("dir", d, frozenset(C2C_SEQ_EXTS), max(0, skip)) if os.path.isdir(d) else None
    except Exception:  # noqa: BLE001
        return None
    return None


def reader_provenance(class_type: str, probed: Optional[Tuple[int, bool]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(source record, OUTPUT provenance) for a reader. An 8-bit reader always outputs 8-bit data."""
    e = READERS[class_type]
    src = {"bits": probed[0], "hdr": bool(probed[1]), "kind": "file"} if probed else dict(provenance.UNKNOWN)
    if e.get("issue") == "8bit":
        return src, {"bits": 8, "hdr": False, "kind": "file"}
    if not probed:
        return src, dict(provenance.UNKNOWN)
    cap = int(e.get("cap_bits") or 16)
    return src, {"bits": min(int(probed[0]), cap), "hdr": bool(probed[1]) and bool(e.get("keeps_hdr")),
                 "kind": "file"}


def reader_verdict(class_type: str, src: Dict[str, Any], uid: str):
    """(verdict, severity, reason, message, actions) for an 8-bit reader on a deep source, else None."""
    e = READERS.get(class_type) or {}
    if e.get("issue") != "8bit":
        return None
    bits = src.get("bits") or 0
    if not (bits > 8 or src.get("hdr")):
        return None
    acts = [_replace(n, d, k, uid) for n, d, k in e["replacements"]]   # ``keeps`` states what each one really keeps
    msg = _MSG["io_8bit_reader_hdr"] if src.get("hdr") else _MSG["io_8bit_reader"].format(bits=bits)
    return "io_8bit_reader", "warn", "io_reader", msg, _finish(acts, "io_8bit_reader")


# ── writers ─────────────────────────────────────────────────────────────────────────────────────────────────────
class _Linked(Exception):
    """A widget value is a link: it cannot be read before execution -> no writer verdict."""


def _val(pi: Dict[str, Any], name: str, default: Any = None) -> Any:
    v = (pi or {}).get(name, default)
    if isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[1], int) and isinstance(v[0], (str, int)):
        raise _Linked(name)
    return v


_JSON_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_JSON_LOCK = threading.Lock()      # L9.654: probe threads and the executor read through the same cache


def _read_json(path: str) -> Optional[dict]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_mtime_ns, st.st_size)
    with _JSON_LOCK:
        hit = _JSON_CACHE.get(key)
    if hit is not None:
        return hit
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    with _JSON_LOCK:
        _JSON_CACHE[key] = data
        while len(_JSON_CACHE) > 64:
            _JSON_CACHE.popitem(last=False)
    return data


def _vhs_format(cls, fmt: str) -> Optional[dict]:
    name = fmt[len("video/"):]
    mod = sys.modules.get(getattr(cls, "__module__", ""))
    base = getattr(mod, "base_formats_dir", None)
    path = os.path.join(base, name + ".json") if isinstance(base, str) else None
    if not path or not os.path.isfile(path):
        try:
            import folder_paths  # type: ignore
            path = folder_paths.get_full_path("VHS_video_formats", name)
        except Exception:  # noqa: BLE001
            path = None
    return _read_json(path) if path else None


def _vhs_widget(item: Any, pi: Dict[str, Any]) -> Any:
    """Resolve a VHS format widget spec ``[name, options|TYPE, {default}]`` against the prompt (VHS
    ``apply_format_widgets`` default rule: explicit default, else the first option)."""
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item and isinstance(item[0], str):
        name = item[0]
        if name in (pi or {}):
            return _val(pi, name)
        if len(item) > 2 and isinstance(item[2], dict) and "default" in item[2]:
            return item[2]["default"]
        if len(item) > 1 and isinstance(item[1], list) and item[1]:
            return item[1][0]
    return None


def _vhs_pix(main_pass: list, pi: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """(pix_fmt, codec) of a VHS format: the top-level ``-pix_fmt`` resolved against the prompt; else the highest
    literal ``-pix_fmt`` found nested (ProRes profiles)."""
    codec = None
    pix = None
    for i, it in enumerate(main_pass or []):
        if it == "-c:v" and i + 1 < len(main_pass) and isinstance(main_pass[i + 1], str):
            codec = main_pass[i + 1]
        if it == "-pix_fmt" and i + 1 < len(main_pass):
            pix = _vhs_widget(main_pass[i + 1], pi)
    if pix is None:
        found: List[str] = []

        def walk(x):
            if isinstance(x, list):
                for j, y in enumerate(x):
                    if y == "-pix_fmt" and j + 1 < len(x) and isinstance(x[j + 1], str):
                        found.append(x[j + 1])
                    walk(y)
            elif isinstance(x, dict):
                for y in x.values():
                    walk(y)
        walk(main_pass)
        if found:
            pix = max(found, key=lambda n: pix_fmt_bits(n) or 0)
    return (str(pix) if pix is not None else None), codec


def _c2c_custom_exr(SM, pi: Dict[str, Any]) -> bool:
    """Whether SaveVideoC2C's five controls write EXR: a subformat fixes the codec (``SM.choice_for_subformat``), else
    the ``codec`` widget decides. EXR is a float file at both of its depths (16 = half, 32 = float)."""
    sub = _val(pi, "subformat", None)
    entry = (getattr(SM, "SUBFORMATS", {}) or {}).get(sub) if isinstance(sub, str) else None
    codec = entry["choice"].codec if entry else _val(pi, "codec", None)
    c = (getattr(SM, "CODECS", {}) or {}).get(codec) if isinstance(codec, str) else None
    return str(getattr(c, "enc", "")).startswith("oiio_exr")


def _writer_info(check: str, cls, pi: Dict[str, Any], uid: str) -> Optional[Dict[str, Any]]:
    """{'bits', 'float', 'clamps', 'fake', 'pbits', 'fix_8bit', 'fix_hdr', 'fix_fake'} or None (unknown format)."""
    if check == "png8":
        return {"bits": 8, "float": False, "clamps": True, "fake": False,
                "fix_8bit": [_replace("SaveImageAdvanced", "Save Image (Advanced)", "16bit", uid),
                             _insert(EXR, "Save EXR")],
                "fix_hdr": [_insert(EXR, "Save EXR"),
                            _replace("SaveImageAdvanced", "Save Image (Advanced)", "float", uid)]}
    if check == "save_adv":
        fmt = _val(pi, "format", "png")
        if fmt == "exr":
            return {"bits": 32, "float": True, "clamps": False, "fake": False}
        if fmt == "png":
            bd = _val(pi, "format.bit_depth", "8-bit")
            bits = 16 if str(bd).startswith("16") else 8
            fix8 = [_set_widget(uid, "format.bit_depth", "16-bit", "Save 16-bit PNG",
                                combo_options(cls, "format.bit_depth", pi))]
        elif fmt == "avif":
            bd = _val(pi, "format.bit_depth", "auto")
            cs = _val(pi, "format.input_color_space", "sRGB")
            bits = 10 if (str(bd).startswith("10") or (bd == "auto" and cs in ("HDR", "HDR PQ"))) else 8
            fix8 = [_set_widget(uid, "format.bit_depth", "10-bit YUV420", "Save 10-bit AVIF",
                                combo_options(cls, "format.bit_depth", pi))]
        else:
            return None
        return {"bits": bits, "float": False, "clamps": True, "fake": False, "fix_8bit": fix8,
                "fix_hdr": [_set_widget(uid, "format", "exr", "Save as EXR (keeps HDR)",
                                        combo_options(cls, "format", pi)),
                            _insert(EXR, "Save EXR")]}
    if check == "vhs_combine":
        fmt = _val(pi, "format", "image/gif")
        if not isinstance(fmt, str):
            return None
        fix_vid = [_replace("SaveVideoC2C", "Save Video (C2C)", "16bit", uid),
                   _set_widget(uid, "format", "video/ffv1-mkv", "Switch to FFV1 (lossless 16-bit)",
                               combo_options(cls, "format", pi))]
        fix_hdr = [_insert(EXR, "Save EXR"), _replace("SaveVideoC2C", "Save Video (C2C)", "float", uid)]
        if not fmt.startswith("video/"):
            return {"bits": 8, "float": False, "clamps": True, "fake": False, "fix_8bit": fix_vid, "fix_hdr": fix_hdr}
        vf = _vhs_format(cls, fmt)
        if not isinstance(vf, dict):
            return None
        pix, codec = _vhs_pix(vf.get("main_pass") or [], pi)
        pbits = pix_fmt_bits(pix) if pix else (10 if codec and codec.startswith("prores") else 8)
        icd_spec = vf.get("input_color_depth", "8bit")
        icd = _vhs_widget(icd_spec, pi) if isinstance(icd_spec, list) else icd_spec
        deep_in = str(icd) == "16bit"
        bits = min(pbits or 8, 16) if deep_in else 8
        fake = (pbits or 8) > 8 and not deep_in
        fix_fake = []
        if isinstance(icd_spec, list) and len(icd_spec) > 1 and isinstance(icd_spec[1], list):
            fix_fake.append(_set_widget(uid, "input_color_depth", "16bit", "Send 16-bit data to the encoder",
                                        icd_spec[1]))
        fix_fake += fix_vid
        return {"bits": bits, "float": False, "clamps": True, "fake": fake, "pbits": pbits,
                "fix_8bit": fix_vid, "fix_hdr": fix_hdr, "fix_fake": fix_fake}
    if check == "webm":
        codec = _val(pi, "codec", "vp9")
        fix = [_replace("SaveVideoC2C", "Save Video (C2C)", "16bit", uid)]
        return {"bits": 8, "float": False, "clamps": True, "fake": codec == "av1", "pbits": 10,
                "fix_8bit": fix, "fix_fake": fix,
                "fix_hdr": [_insert(EXR, "Save EXR"),
                            _replace("SaveVideoC2C", "Save Video (C2C)", "float", uid)]}
    if check == "create_video":
        bd = _val(pi, "bit_depth", "auto")
        cs = _val(pi, "color_space", "sRGB")
        bits = 10 if (str(bd) == "10" or (bd == "auto" and cs in ("HDR", "HDR PQ"))) else 8
        opts = combo_options(cls, "bit_depth", pi)
        ten = next((o for o in (opts or []) if str(o) == "10"), 10)
        # CreateVideo keeps tensors until a later encode; HDR clipping is judged at the saver, not here
        return {"bits": bits, "float": False, "clamps": False, "fake": False,
                "fix_8bit": [_set_widget(uid, "bit_depth", ten, "Encode at 10-bit", opts)]}
    if check == "c2c_save":
        label = _val(pi, "format", None)
        if not isinstance(label, str):
            return None
        mod = sys.modules.get(getattr(cls, "__module__", ""))
        SM = getattr(mod, "SM", None)
        if SM is None:
            return None
        if label == getattr(SM, "CUSTOM", None):
            bd = str(_val(pi, "bit_depth", getattr(getattr(SM, "DEFAULT_CHOICE", None), "bit_depth", "8")))
            is_float = "float" in bd or _c2c_custom_exr(SM, pi)      # L9.657: EXR "16" is half FLOAT, keeps HDR
            bits = 32 if is_float else int(re.match(r"\d+", bd).group(0)) if re.match(r"\d+", bd) else None
        else:
            spec = (getattr(SM, "FORMATS", {}) or {}).get(label.replace("  [unavailable]", "").strip())
            if spec is None:
                return None
            pf = str(getattr(spec, "pix_fmt", "") or "")
            is_float = str(getattr(spec, "codec", "")).startswith("oiio_exr") or pf == "float" or _float_fmt(pf)
            bits = 32 if is_float else int(getattr(spec, "bit_depth", 8) or 8)
        if bits is None:
            return None
        return {"bits": bits, "float": is_float, "clamps": not is_float, "fake": False, "fix_8bit": [],
                "fix_hdr": [_set_widget(uid, "format", "EXR sequence (float)", "Save an EXR sequence (float)",
                                        combo_options(cls, "format", pi)),
                            _insert(EXR, "Save EXR")]}
    return None


def file_side(in_stats: Optional[Dict[str, Any]], info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """L9.618 (c): what the WRITTEN FILE keeps of the writer's input, as ``{"grid", "range"}`` for the record's
    ``out_grid`` / ``out_range`` (a pass-through IMAGE output would say "fine -> fine" while the file is 8-bit).
    8-bit file, or a high-bit file fed 8-bit data -> "8bit"; a clamping format clips the range to 0..1."""
    if not in_stats:
        return None
    g = in_stats.get("grid", "none")
    if not info.get("float") and (info.get("bits") == 8 or info.get("fake")) and g == "fine":
        g = "8bit"
    r = in_stats.get("range")
    if r and info.get("clamps"):
        r = (min(max(r[0], 0.0), 1.0), min(max(r[1], 0.0), 1.0))
    return {"grid": g, "range": r}


def writer_verdict(class_type: str, cls, prompt_inputs: Dict[str, Any], in_stats: Optional[Dict[str, Any]],
                   src: Dict[str, Any], in_hdr: bool, uid: str, info_out: Optional[Dict[str, Any]] = None,
                   enc: Optional[Tuple[Optional[Tuple[float, float]], bool]] = None):
    """(verdict, severity, reason, message, actions) for a writer on the table, or None (not a writer / unknown
    format / a linked widget). ``info_out`` (L9.618) receives the format facts (bits / float / clamps / fake).
    ``enc`` (L9.605 S6 r4): ``(range the encoder received, output transform applied)`` reported by the writer
    (``hooks.note_writer``); HDR is then ``provenance.writer_hdr`` on it - the rule the writer's own warning uses."""
    e = WRITERS.get(class_type)
    if e is None:
        return None
    try:
        info = _writer_info(e["check"], cls, prompt_inputs or {}, uid)
    except _Linked:
        return None
    if info is None:
        return None
    if info_out is not None:
        info_out.update({k: info.get(k) for k in ("bits", "float", "clamps", "fake")})
    if enc is not None:
        in_hdr = provenance.writer_hdr(src.get("hdr"), enc[0], enc[1])
    bits = src.get("bits") or 0
    deep_bits = bits > 8
    fine_file = bool(in_stats) and in_stats.get("grid") == "fine" and src.get("kind") == "file"
    sev = "warn" if (deep_bits or in_hdr) else "info"
    if in_hdr and info.get("clamps"):
        return ("io_hdr_clamp", "warn", "io_format", _MSG["io_hdr_clamp"],
                _finish(info.get("fix_hdr") or [], "io_hdr_clamp"))
    if info.get("fake"):
        return ("fake_highbit", sev, "io_feed", _MSG["fake_highbit"].format(pbits=info.get("pbits") or 10),
                _finish(info.get("fix_fake") or [], "fake_highbit"))
    if info.get("bits") == 8 and (deep_bits or in_hdr or fine_file):
        msg = _MSG["io_8bit_writer"].format(bits=bits) if deep_bits else _MSG["io_8bit_writer_x"]
        return "io_8bit_writer", sev, "io_format", msg, _finish(info.get("fix_8bit") or [], "io_8bit_writer")
    return "ok", "none", None, None, []
