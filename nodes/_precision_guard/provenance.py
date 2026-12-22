"""L9.605 S1 - source provenance (design section 2.1.3).

Each node execution gets ``{bits, hdr, kind}`` kept per unique_id in an in-memory LRU (4096 entries), so cached
upstream nodes keep their last value. S1 sources:

* loaders on the S1 table (``registry.LOADERS``): header-only probe of the file the node names (PNG IHDR bit depth
  byte, TIFF BitsPerSample via a lazy PIL open, EXR = float/HDR, everything else = 8-bit). Cached per
  (path, mtime, size). The PyAV probe for video files, VHS loaders and the directory first-file rule are S3.
* a ``VIDEO`` input: core ``get_bit_depth()`` (one container open, ``video_types.py:515-519``).
* derived: ``bits = max(bits of linked IMAGE inputs)``, ``hdr = any(hdr)``.
* generated: no IMAGE input and not a loader.
* data-HDR fallback (no provenance): max > 1.5 or min < -0.5 (bicubic overshoot on SDR stays < 1.36, REVIEW e4).
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Any, Dict, Iterable, Optional, Tuple

from . import registry

LRU_MAX = 4096
HDR_HI = 1.5
HDR_LO = -0.5

_LOCK = threading.Lock()
_LRU: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_PROBE: "OrderedDict[tuple, Tuple[Optional[int], bool]]" = OrderedDict()

UNKNOWN = {"bits": None, "hdr": False, "kind": "unknown"}


def data_hdr(rng: Optional[Tuple[float, float]]) -> bool:
    return bool(rng) and (rng[1] > HDR_HI or rng[0] < HDR_LO)


def writer_hdr(src_hdr: Any, data_range: Optional[Tuple[float, float]], transformed: bool = False) -> bool:
    """L9.605 S6 r4: the one HDR rule at an integer writer, shared by the S3 advisor (``io_hdr_clamp``) and Save Video
    C2C's own warning. Design 2.6: provenance first, data fallback above HDR_HI / below HDR_LO. When the writer's
    output transform changed the values (``transformed``), ``data_range`` is the range the encoder received and decides
    alone: a log encode of linear HDR lands in 0..1 (nothing clipped); SDR pushed out of range by it is clipped."""
    if transformed:
        return data_hdr(data_range)
    return bool(src_hdr) or data_hdr(data_range)


def put(uid: str, class_type: str, prov: Dict[str, Any]) -> None:
    with _LOCK:
        _LRU[str(uid)] = dict(prov, class_type=class_type)
        _LRU.move_to_end(str(uid))
        while len(_LRU) > LRU_MAX:
            _LRU.popitem(last=False)


def get(uid: str) -> Dict[str, Any]:
    with _LOCK:
        p = _LRU.get(str(uid))
        return dict(p) if p else dict(UNKNOWN)


def clear() -> None:
    with _LOCK:
        _LRU.clear()
        _PROBE.clear()


def public(p: Dict[str, Any]) -> Dict[str, Any]:
    return {"bits": p.get("bits"), "hdr": bool(p.get("hdr")), "kind": p.get("kind") or "unknown"}


# ── file header probes (O(1): a few bytes, never a decode) ───────────────────────────────────────────────────────
def probe_file(path: str) -> Tuple[Optional[int], bool]:
    """(bits, hdr) from the file header. Unknown format -> (8, False) for raster formats PIL reads as 8-bit."""
    try:
        st = os.stat(path)
    except OSError:
        return None, False
    key = (path, st.st_mtime_ns, st.st_size)
    with _LOCK:
        hit = _PROBE.get(key)
    if hit is not None:
        return hit
    ext = os.path.splitext(path)[1].lower()
    res: Tuple[Optional[int], bool] = (8, False)
    try:
        if ext in (".exr", ".hdr", ".pfm"):
            res = (32, True)
        elif ext == ".png":
            with open(path, "rb") as fh:
                head = fh.read(26)
            if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
                res = (int(head[24]), False)
        elif ext in (".tif", ".tiff"):
            from PIL import Image  # lazy: reads the header only
            with Image.open(path) as im:
                bps = im.tag_v2.get(258) if hasattr(im, "tag_v2") else None
                if isinstance(bps, (tuple, list)):
                    bps = max(bps) if bps else None
                fmt = im.tag_v2.get(339) if hasattr(im, "tag_v2") else None   # SampleFormat 3 = float
                fmt = fmt[0] if isinstance(fmt, (tuple, list)) and fmt else fmt
                res = (int(bps) if bps else 8, fmt == 3)
    except Exception:  # noqa: BLE001 - a probe failure is "unknown depth", never an error
        res = (None, False)
    with _LOCK:
        _PROBE[key] = res
        while len(_PROBE) > 256:
            _PROBE.popitem(last=False)
    return res


def _loader_path(class_type: str, inputs: Dict[str, Any]) -> Optional[str]:
    name = inputs.get("image") if class_type == "LoadImage" else (
        inputs.get("path") or inputs.get("file") or inputs.get("filename"))
    if not isinstance(name, str) or not name:
        return None
    try:
        import folder_paths  # type: ignore
        if class_type == "LoadImage":
            return folder_paths.get_annotated_filepath(name)
    except Exception:  # noqa: BLE001
        return None
    return name if os.path.isabs(name) else None


def video_bits(v: Any) -> Tuple[Optional[int], str]:
    fn = getattr(v, "get_bit_depth", None)
    if not callable(fn):
        return None, "unknown"
    try:
        b = int(fn())
    except Exception:  # noqa: BLE001
        return None, "unknown"
    kind = "file" if "File" in type(v).__name__ else "derived"
    return b, kind


def for_node(class_type: str, prompt_inputs: Dict[str, Any], image_inputs: Iterable[str],
             video_values: Iterable[Any]) -> Dict[str, Any]:
    """Provenance of a node's IMAGE output, before data fallback. ``prompt_inputs`` = the node's prompt inputs
    (links are ``[src_id, slot]``)."""
    if class_type in registry.LOADERS:
        if class_type in registry.HDR_SOURCES:
            return {"bits": 32, "hdr": True, "kind": "file"}
        path = _loader_path(class_type, prompt_inputs or {})
        if path:
            bits, hdr = probe_file(path)
            if bits is not None:
                return {"bits": bits, "hdr": hdr, "kind": "file"}
        return dict(UNKNOWN)
    vids = [v for v in video_values if v is not None]
    if vids:
        bits_k = [video_bits(v) for v in vids]
        bs = [b for b, _ in bits_k if b is not None]
        if bs:
            kind = "file" if any(k == "file" for _, k in bits_k) else "derived"
            return {"bits": max(bs), "hdr": False, "kind": kind}
        return dict(UNKNOWN)
    names = list(image_inputs)
    if not names:
        return {"bits": None, "hdr": class_type in registry.HDR_SOURCES, "kind": "generated"}
    parents = []
    for n in names:
        link = (prompt_inputs or {}).get(n)
        if isinstance(link, (list, tuple)) and len(link) == 2:
            parents.append(get(str(link[0])))
    known = [p for p in parents if (p.get("kind") or "unknown") != "unknown"]
    if not known:
        return {"bits": None, "hdr": any(p.get("hdr") for p in parents), "kind": "unknown"}
    bs = [p["bits"] for p in known if p.get("bits") is not None]
    return {"bits": max(bs) if bs else None, "hdr": any(p.get("hdr") for p in parents) or
            class_type in registry.HDR_SOURCES, "kind": "derived"}
