"""C2C Farm shots - one frame range split into chunk jobs, with a resume that skips frames already rendered (L9.578).

A *shot* is a workflow plus a frame range (frame_first..frame_last, inclusive). It is split into chunk jobs of at
most `chunk_size` frames. Each chunk is the same workflow with the chunk's first frame and frame count written into
two inputs the user names ("<node_id>.<input>", e.g. "12.skip_first_frames" / "12.frame_load_cap"). An optional
prefix input ("20.filename_prefix") gets "_f<first>" so chunk outputs never collide on the backend.

When a chunk job completes, its outputs are copied (atomically: .part, fsync, then rename) into the shot folder:
    <root>/<shot_id>/frames/frame_<n:06d><ext>     one file per frame   (the chunk returned one file per frame)
    <root>/<shot_id>/segments/seg_<a:06d>_<b:06d><ext>   one file for the chunk (e.g. a video segment)
and recorded in <state_root>/<shot_id>/manifest.json. The shot itself (prompt, settings, chunk list) is
<state_root>/<shot_id>/shot.json, so a shot survives a ComfyUI restart. Production: <root> = input/c2c_farm_shots
(frames, where loaders find them), <state_root> = the core System User folder user/__c2c_farm/shots, which no HTTP
route serves (core /view serves input/output/temp; /userdata refuses "__" users). shot.json stores the prompt BEFORE
the courier ran: the courier (media upload + presigned URLs) runs again on every spool, so no signed URL is written.

Resume re-scans the DISK. A file the farm stored has its sha256 + size in manifest.json ("hashes", recorded at
collection time, after the presigned-URL scrub): it counts as rendered only if both still match (JPEG / uncompressed
EXR have no checksum, so a decode cannot prove them intact). Any other file must really decode (verify_output:
Pillow / OpenImageIO / PyAV, a strict second decode for JPEG, structure checks without the libraries; unknown formats
are "unverifiable", never valid by size) and is reported as "unverified". Only the missing / broken frames are spooled
again, grouped into chunks of at most chunk_size. Frames covered by a live (queued / running / paused / still being
collected) chunk of this shot are not spooled twice: the live set is taken BEFORE the disk scan, and live check, scan
and spool run under one per-shot lock (create holds it before the shot is visible), so two quick resumes, or a resume
racing create, cannot spool the same frames twice.

Collected files are scrubbed of presigned-URL signing values (renderfarm/redact.py) before they are renamed into the
served frames folder: core SaveImage writes the post-courier prompt into every PNG.

Shots are never re-dispatched automatically after a restart (same rule as the spooler's _reconcile_interrupted: a
remote render may still be running and billed). The operator resumes them deliberately (POST /c2c/farm/resume).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import shutil
import struct
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field

from .redact import scrub_file

log = logging.getLogger("C2C.Farm.shots")

_SHOT_ID = re.compile(r"^[0-9a-f]{12}$")
_LIVE = {"queued", "paused", "dispatching", "running"}
SHOT_STATES = ("rendering", "complete", "incomplete", "cancelled")


# ── output verification ───────────────────────────────────────────────────────────────────────────────────────────
def _check_png(head: bytes, tail: bytes) -> str | None:
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR" or len(head) < 24:
        return "not a PNG header"
    w, h = struct.unpack(">II", head[16:24])
    if w == 0 or h == 0:
        return "PNG with zero width / height"
    if tail[-8:-4] != b"IEND":
        return "PNG truncated (no IEND chunk)"
    return None


def _check_jpeg(head: bytes, tail: bytes) -> str | None:
    if head[:3] != b"\xff\xd8\xff":
        return "not a JPEG header"
    if tail.rstrip(b"\x00")[-2:] != b"\xff\xd9":
        return "JPEG truncated (no end-of-image marker)"
    return None


def _check_exr(head: bytes, tail: bytes) -> str | None:
    return None if head[:4] == b"\x76\x2f\x31\x01" and len(head) >= 8 else "not an OpenEXR header"


def _check_webp(head: bytes, tail: bytes, size: int) -> str | None:
    if head[:4] != b"RIFF" or head[8:12] != b"WEBP":
        return "not a WebP header"
    if struct.unpack("<I", head[4:8])[0] + 8 > size:
        return "WebP truncated (RIFF size larger than the file)"
    return None


def _check_tiff(head: bytes, tail: bytes) -> str | None:
    return None if head[:4] in (b"II*\x00", b"MM\x00*") else "not a TIFF header"


def _check_dpx(head: bytes, tail: bytes, size: int) -> str | None:
    if head[:4] not in (b"SDPX", b"XPDS"):
        return "not a DPX header"
    end = ">" if head[:4] == b"SDPX" else "<"
    declared = struct.unpack(end + "I", head[16:20])[0]
    if declared and declared != size:              # the generic header's total file size
        return f"DPX truncated (header says {declared} bytes, file has {size})"
    return None


def _check_bmp(head: bytes, tail: bytes, size: int) -> str | None:
    if head[:2] != b"BM" or len(head) < 6:
        return "not a BMP header"
    return None if struct.unpack("<I", head[2:6])[0] <= size else "BMP truncated"


def _check_isobmff(head: bytes, tail: bytes) -> str | None:        # mp4 / mov / m4v
    return None if head[4:8] in (b"ftyp", b"moov", b"wide", b"mdat", b"free", b"skip") else "not an MP4/MOV header"


def _check_ebml(head: bytes, tail: bytes) -> str | None:           # webm / mkv
    return None if head[:4] == b"\x1a\x45\xdf\xa3" else "not a WebM/MKV header"


def _check_gif(head: bytes, tail: bytes) -> str | None:
    if head[:6] not in (b"GIF87a", b"GIF89a"):
        return "not a GIF header"
    return None if tail[-1:] == b";" else "GIF truncated (no trailer)"


_CHECKS = {
    ".png": _check_png, ".jpg": _check_jpeg, ".jpeg": _check_jpeg, ".exr": _check_exr, ".tif": _check_tiff,
    ".tiff": _check_tiff, ".mp4": _check_isobmff, ".mov": _check_isobmff,
    ".m4v": _check_isobmff, ".webm": _check_ebml, ".mkv": _check_ebml, ".gif": _check_gif,
}
_SIZED_CHECKS = {".webp": _check_webp, ".bmp": _check_bmp, ".dpx": _check_dpx}
_PIL_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
_OIIO_EXTS = {".exr", ".tif", ".tiff", ".dpx"}
_ISOBMFF_EXTS = {".mp4", ".mov", ".m4v"}
_VIDEO_EXTS = _ISOBMFF_EXTS | {".webm", ".mkv"}
VERIFIABLE_EXTS = tuple(sorted(set(_CHECKS) | set(_SIZED_CHECKS)))


# deep checks: each returns None (decoded / structure intact) or a reason. ImportError -> the caller falls back.
PIL_TRUNCATED_ON = "unverifiable: Pillow LOAD_TRUNCATED_IMAGES is on"


def _deep_pil(path: str) -> str | None:
    """Full Pillow decode. Core node_helpers.pillow() switches ImageFile.LOAD_TRUNCATED_IMAGES on for the whole
    process while it retries a bad image; with it on, Pillow accepts truncated files. So the decode only counts when
    the switch was off before AND after it (waits up to ~1 s, then reports "unverifiable", which is not cached)."""
    from PIL import Image, ImageFile
    for _ in range(40):
        if ImageFile.LOAD_TRUNCATED_IMAGES:
            time.sleep(0.025)
            continue
        try:
            with Image.open(path) as im:
                im.load()                              # full decode; a truncated / corrupt stream raises
                if getattr(im, "n_frames", 1) > 1:     # animated GIF / WebP: the last frame must decode too
                    im.seek(im.n_frames - 1)
                    im.load()
        except Exception as exc:  # noqa: BLE001 - any decoder error = not a usable frame
            if ImageFile.LOAD_TRUNCATED_IMAGES:
                continue
            return f"does not decode ({exc.__class__.__name__}: {str(exc)[:120]})"
        if not ImageFile.LOAD_TRUNCATED_IMAGES:
            return None
    return f"{PIL_TRUNCATED_ON} (another node is retrying a bad image); check again later"


def _deep_jpeg_strict(path: str) -> str | None:
    """Second JPEG decode that sees libjpeg WARNINGS, which Pillow ignores ("Corrupt JPEG data: premature end of
    data segment" for a cut file with an end marker appended, bad entropy data). PyAV (FFmpeg mjpeg with
    err_detect=explode) raises on them; OpenImageIO reports them as an error. Each installed one runs; none
    installed: None (Pillow's result stands). Measured on 40 random 200-byte corruptions: Pillow caught 21,
    OpenImageIO 22, PyAV 40; no false alarm on baseline / progressive / optimized / 4:4:4 / gray / CMYK / restart
    marker JPEGs. JPEG has no checksum: zeroed entropy data can still decode cleanly, which is why frames the farm
    stored are checked by their manifest sha256 first (ShotManager.scan)."""
    try:
        import av
    except ImportError:
        av = None
    if av is not None:
        try:
            with av.open(path) as c:
                s = c.streams.video[0]
                s.codec_context.options = {"err_detect": "explode"}
                if not list(c.decode(s)):
                    return "corrupt JPEG data (no frame decoded)"
        except Exception as exc:  # noqa: BLE001
            return f"corrupt JPEG data ({exc.__class__.__name__}: {str(exc)[:120]})"
    try:
        import OpenImageIO as oiio
    except ImportError:
        return None
    inp = oiio.ImageInput.open(path)
    if inp is None:
        return f"does not open ({(oiio.geterror() or 'OpenImageIO refused it')[:160]})"
    try:
        spec = inp.spec()
        px = inp.read_image(0, 0, 0, spec.nchannels, "uint8")
        if px is None or inp.has_error:
            return f"corrupt JPEG data ({(inp.geterror() or oiio.geterror() or 'read failed')[:160]})"
    finally:
        inp.close()
    return None


def _deep_oiio(path: str) -> str | None:
    """Full read through OpenImageIO in strips of 64 scanlines (bounded memory, every pixel decoded)."""
    import OpenImageIO as oiio
    inp = oiio.ImageInput.open(path)
    if inp is None:
        return f"does not open ({(oiio.geterror() or 'OpenImageIO refused it')[:160]})"
    try:
        spec = inp.spec()
        if spec.tile_width:
            px = inp.read_image(0, 0, 0, spec.nchannels, "half")
            ok = px is not None
        else:
            ok = True
            y = spec.y
            while y < spec.y + spec.height:
                y2 = min(y + 64, spec.y + spec.height)
                if inp.read_scanlines(0, 0, y, y2, spec.z, 0, spec.nchannels, "half") is None:
                    ok = False
                    break
                y = y2
        if not ok or inp.has_error:
            return f"does not decode ({(inp.geterror() or oiio.geterror() or 'read failed')[:160]})"
    finally:
        inp.close()
    return None


_EXR_LINES_PER_CHUNK = {0: 1, 1: 1, 2: 1, 3: 16, 4: 32, 5: 16, 6: 32, 7: 32, 8: 32, 9: 256}


def _exr_structure(path: str, size: int) -> str | None:
    """No-library EXR check (single-part scanline files): every entry of the chunk offset table is set (OpenEXR
    writes the table as zeros first) and every chunk lies inside the file. Raises ImportError when it cannot judge
    (tiled / multipart / deep) so the caller reports the file as unverifiable."""
    with open(path, "rb") as fh:
        data_head = fh.read(min(size, 1 << 20))
        version = struct.unpack("<I", data_head[4:8])[0]
        if version & (0x200 | 0x800 | 0x1000):
            raise ImportError("tiled / deep / multipart EXR")
        i, attrs = 8, {}
        while True:
            j = data_head.index(b"\x00", i)
            name = data_head[i:j]
            if not name:
                i = j + 1
                break
            k = data_head.index(b"\x00", j + 1)
            n = struct.unpack("<i", data_head[k + 1:k + 5])[0]
            attrs[name] = data_head[k + 5:k + 5 + n]
            i = k + 5 + n
        if b"dataWindow" not in attrs or b"compression" not in attrs:
            return "EXR header without dataWindow / compression"
        _x0, y0, _x1, y1 = struct.unpack("<4i", attrs[b"dataWindow"][:16])
        lines = _EXR_LINES_PER_CHUNK.get(attrs[b"compression"][0])
        if lines is None:
            raise ImportError("unknown EXR compression")
        n_chunks = -(-(y1 - y0 + 1) // lines)
        fh.seek(i)
        table = fh.read(8 * n_chunks)
        if len(table) < 8 * n_chunks:
            return "EXR truncated (offset table cut off)"
        for off in struct.unpack(f"<{n_chunks}Q", table):
            if off == 0 or off + 8 > size:
                return "EXR truncated (chunk offset missing or past the end)"
            fh.seek(off)
            _y, n = struct.unpack("<ii", fh.read(8))
            if n < 0 or off + 8 + n > size:
                return "EXR truncated (a chunk runs past the end of the file)"
    return None


def _isobmff_structure(path: str, size: int) -> str | None:
    """Top-level MP4/MOV boxes must tile the file exactly and include moov + mdat (a cut file fails here)."""
    seen, pos = set(), 0
    with open(path, "rb") as fh:
        while pos < size:
            fh.seek(pos)
            hdr = fh.read(16)
            if len(hdr) < 8:
                return "MP4/MOV truncated (box header cut off)"
            n, kind = struct.unpack(">I", hdr[:4])[0], hdr[4:8]
            if n == 1:
                if len(hdr) < 16:
                    return "MP4/MOV truncated (box header cut off)"
                n = struct.unpack(">Q", hdr[8:16])[0]
            elif n == 0:
                n = size - pos                       # "to end of file"
            if n < 8 or pos + n > size:
                return f"MP4/MOV truncated ({kind.decode('latin-1')!r} box runs past the end of the file)"
            seen.add(kind)
            pos += n
    if b"moov" not in seen or b"mdat" not in seen:
        return "MP4/MOV incomplete (no moov or mdat box)"
    return None


def _ebml_vint(fh, is_id=False):
    b = fh.read(1)
    if not b or b[0] == 0:
        raise ValueError("bad EBML vint")
    n = 8 - b[0].bit_length() + 1
    rest = fh.read(n - 1)
    if len(rest) < n - 1:
        raise ValueError("EBML cut off")
    v = b[0] if is_id else b[0] & ((1 << (8 - n)) - 1)
    unknown = not is_id and v == (1 << (8 - n)) - 1 and all(x == 0xFF for x in rest)
    for x in rest:
        v = (v << 8) | x
    return v, unknown


def _ebml_structure(path: str, size: int) -> str | None:
    """WebM / MKV: the Segment element's declared size must fit the file (a cut file is shorter)."""
    try:
        with open(path, "rb") as fh:
            _id, _u = _ebml_vint(fh, True)
            n, _u = _ebml_vint(fh)
            fh.seek(n, 1)
            seg_id, _u = _ebml_vint(fh, True)
            if seg_id != 0x18538067:
                return "WebM/MKV without a Segment element"
            n, unknown = _ebml_vint(fh)
            if not unknown and fh.tell() + n > size:
                return f"WebM/MKV truncated (Segment needs {fh.tell() + n} bytes, file has {size})"
    except (OSError, ValueError) as exc:
        return f"WebM/MKV header unreadable ({exc})"
    return None


def _tag_seconds(v) -> float | None:
    """Matroska per-track DURATION tag, "HH:MM:SS.fffffffff"."""
    try:
        h, m, sec = str(v).split(":")
        return int(h) * 3600 + int(m) * 60 + float(sec)
    except (TypeError, ValueError):
        return None


def _deep_video(path: str) -> str | None:
    """PyAV: the container opens, the first frame decodes, and the packets near the end reach the declared
    duration (seek to the last ~2 s and decode there: bounded cost, no full decode)."""
    import av
    try:
        with av.open(path) as c:
            if not c.streams.video:
                return "no video stream"
            s = c.streams.video[0]
            tb = float(s.time_base) if s.time_base else 0.0
            first = next((f for f in c.decode(s)), None)
            if first is None:
                return "no decodable video frame"
            rate = float(s.average_rate or s.guessed_rate or 24) or 24.0
            start = (s.start_time or 0) * tb if tb else 0.0
            expected = None
            if s.duration and tb:
                expected = s.duration * tb + start
            elif _tag_seconds((s.metadata or {}).get("DURATION")) is not None:
                expected = _tag_seconds(s.metadata["DURATION"]) + start
            elif c.duration and len(c.streams) == 1:  # container duration is the video's only without other streams
                expected = c.duration / 1_000_000
            if expected is None:                      # no per-stream length: structure + first frame only
                return None
            c.seek(max(0, int((expected - 2.0) * 1_000_000)), backward=True, any_frame=False)
            last_end, decoded = None, 0
            for pkt in c.demux(s):
                if pkt.pts is None or not pkt.size:
                    continue
                end = (pkt.pts * tb + ((pkt.duration or 0) * tb or 1.0 / rate)) if tb else None
                if end is not None and (last_end is None or end > last_end):
                    last_end = end
                decoded += len(pkt.decode())
            if not decoded:
                return "the last seconds do not decode"
            tol = 0.75 / rate + 0.005
            if last_end is None or last_end + tol < expected:
                return f"video truncated (packets end at {last_end or 0:.2f}s, duration says {expected:.2f}s)"
    except Exception as exc:  # noqa: BLE001 - any demux / decode error = not a usable segment
        return f"does not decode ({exc.__class__.__name__}: {str(exc)[:120]})"
    return None


def _deep_check(path: str, ext: str, size: int) -> tuple[bool, str]:
    """(ok, reason) after the cheap header check passed."""
    if ext in _ISOBMFF_EXTS or ext in (".mkv", ".webm"):
        err = _isobmff_structure(path, size) if ext in _ISOBMFF_EXTS else _ebml_structure(path, size)
        if err:
            return False, err
    if ext in _OIIO_EXTS:
        try:
            err = _deep_oiio(path)
            return (False, err) if err else (True, "ok (decoded by OpenImageIO)")
        except ImportError:
            pass
        if ext == ".exr":
            try:
                err = _exr_structure(path, size)
                return (False, err) if err else (True, "ok (EXR chunk table intact; OpenImageIO not installed)")
            except ImportError as exc:
                return False, f"unverifiable: {exc} needs OpenImageIO (not installed)"
            except (ValueError, struct.error) as exc:
                return False, f"EXR header unreadable ({exc.__class__.__name__})"
        if ext == ".dpx":                          # header file size already matched the real size
            return True, "ok (DPX header size matches; OpenImageIO not installed)"
    if ext in _PIL_EXTS:
        try:
            err = _deep_pil(path)
        except ImportError:
            return False, "unverifiable: Pillow not installed"
        if not err and ext in (".jpg", ".jpeg"):
            err = _deep_jpeg_strict(path)
        return (False, err) if err else (True, "ok (decoded)")
    if ext in _VIDEO_EXTS:
        try:
            err = _deep_video(path)
            return (False, err) if err else (True, "ok (first + last frames decoded)")
        except ImportError:
            return True, "ok (container structure intact; PyAV not installed)"
    return False, f"unverifiable: no check for {ext}"


_verify_cache: dict[str, tuple[int, int, bool, str]] = {}
_verify_lock = threading.Lock()
_VERIFY_CACHE_MAX = 50_000


def verify_output(path: str) -> tuple[bool, str]:
    """(ok, reason). ok = the file exists, is > 0 bytes, its header is right AND it really decodes: Pillow full load
    for PNG / JPEG / GIF / WebP / BMP, OpenImageIO full read for EXR / TIFF / DPX (pure-Python EXR chunk-table and
    DPX size checks when OpenImageIO is missing), MP4/MOV box structure + PyAV first/last-frame decode for video.
    Unknown extensions are NOT valid: the reason starts with "unverifiable". Results are cached per (path, size,
    mtime) so status polls do not decode every frame again."""
    try:
        st = os.stat(path)
    except OSError:
        return False, "missing"
    size = st.st_size
    if size <= 0:
        return False, "0 bytes"
    key = os.path.abspath(path)
    with _verify_lock:
        hit = _verify_cache.get(key)
    if hit and hit[0] == size and hit[1] == st.st_mtime_ns:
        return hit[2], hit[3]
    ext = os.path.splitext(path)[1].lower()
    if ext not in _CHECKS and ext not in _SIZED_CHECKS:
        return False, (f"unverifiable: the farm cannot check {ext or 'files without an extension'} "
                       f"(verifiable: {', '.join(VERIFIABLE_EXTS)})")
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
            fh.seek(max(0, size - 64))
            tail = fh.read(64)
    except OSError as exc:
        return False, f"unreadable ({exc.__class__.__name__})"
    err = _CHECKS[ext](head, tail) if ext in _CHECKS else _SIZED_CHECKS[ext](head, tail, size)
    res = (False, err) if err else _deep_check(path, ext, size)
    if res[1].startswith(PIL_TRUNCATED_ON):        # a transient process state, not a property of the file
        return res
    with _verify_lock:
        if len(_verify_cache) >= _VERIFY_CACHE_MAX:
            _verify_cache.clear()
        _verify_cache[key] = (size, st.st_mtime_ns, res[0], res[1])
    return res


_hash_cache: dict[str, tuple[int, int, str]] = {}


def file_sha256(path: str) -> str:
    """sha256 hex of a file, cached per (path, size, mtime_ns) like verify_output."""
    st = os.stat(path)
    key = os.path.abspath(path)
    with _verify_lock:
        hit = _hash_cache.get(key)
    if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
        return hit[2]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    digest = h.hexdigest()
    with _verify_lock:
        if len(_hash_cache) >= _VERIFY_CACHE_MAX:
            _hash_cache.clear()
        _hash_cache[key] = (st.st_size, st.st_mtime_ns, digest)
    return digest


def check_recorded(path: str, rec: dict) -> tuple[bool, str]:
    """A file the farm stored itself: valid only if size AND sha256 match what was recorded at collection time.
    JPEG / uncompressed EXR / TIFF have no checksum, so a decode cannot prove they are intact; the hash can."""
    try:
        size = os.stat(path).st_size
    except OSError:
        return False, "missing"
    if size != rec.get("size"):
        return False, f"changed since the farm stored it (size {size}, manifest {rec.get('size')}): re-render"
    if file_sha256(path) != rec.get("sha256"):
        return False, "changed since the farm stored it (sha256 differs from the manifest): re-render"
    return True, "ok (sha256 matches the manifest)"


# ── chunk planning / prompt injection ─────────────────────────────────────────────────────────────────────────────
def plan_chunks(frames, chunk_size: int) -> list[tuple[int, int]]:
    """Contiguous runs of the sorted frame numbers, each split to at most chunk_size frames; [(first, last), ...]."""
    chunk_size = int(chunk_size)
    if chunk_size < 1:
        raise ValueError(f"C2C Farm: chunk_size must be >= 1, got {chunk_size}")
    out: list[tuple[int, int]] = []
    start = prev = None
    for f in sorted(set(int(x) for x in frames)):
        if start is not None and f == prev + 1 and f - start < chunk_size:
            prev = f
            continue
        if start is not None:
            out.append((start, prev))
        start = prev = f
    if start is not None:
        out.append((start, prev))
    return out


def parse_input_ref(ref: str) -> tuple[str, str]:
    s = (ref or "").strip()
    nid, dot, name = s.partition(".")
    if not dot or not nid or not name:
        raise ValueError(f"C2C Farm: input reference {ref!r} must look like '<node_id>.<input name>', "
                         f"e.g. '12.skip_first_frames'.")
    return nid, name


def _resolve(prompt: dict, ref: str, what: str) -> tuple[str, str]:
    nid, name = parse_input_ref(ref)
    node = prompt.get(nid)
    if not isinstance(node, dict):
        raise ValueError(f"C2C Farm: {what} {ref!r}: the workflow has no node {nid!r}.")
    inputs = node.get("inputs") or {}
    if name not in inputs:
        raise ValueError(f"C2C Farm: {what} {ref!r}: node {nid} ({node.get('class_type')}) has no input "
                         f"{name!r}. Inputs: {sorted(inputs)}.")
    v = inputs[name]
    if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int):
        raise ValueError(f"C2C Farm: {what} {ref!r} is connected to another node; the farm can only set a widget "
                         f"value. Use a plain widget for the frame start / count.")
    return nid, name


def build_chunk_prompt(prompt: dict, first: int, last: int, start_input: str, count_input: str,
                       prefix_input: str | None = None) -> dict:
    """The workflow for frames first..last (inclusive). The original prompt is not changed."""
    if int(last) < int(first):
        raise ValueError(f"C2C Farm: chunk {first}..{last} is empty.")
    s_nid, s_name = _resolve(prompt, start_input, "frame_start_input")
    c_nid, c_name = _resolve(prompt, count_input, "frame_count_input")
    p_ref = _resolve(prompt, prefix_input, "prefix_input") if prefix_input else None
    p = copy.deepcopy(prompt)
    p[s_nid]["inputs"][s_name] = int(first)
    p[c_nid]["inputs"][c_name] = int(last) - int(first) + 1
    if p_ref:
        base = p[p_ref[0]]["inputs"][p_ref[1]]
        p[p_ref[0]]["inputs"][p_ref[1]] = f"{base}_f{int(first):06d}"
    return p


# ── shot model ────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Shot:
    prompt: dict
    backend_name: str
    user: str
    frame_first: int
    frame_last: int
    chunk_size: int
    start_input: str
    count_input: str
    prefix_input: str = ""
    project_name: str = ""
    priority: int = 5
    compute_profile: str = ""
    shot_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = field(default_factory=time.time)
    status: str = "rendering"
    chunks: list = field(default_factory=list)      # [{job_id, first, last, status, error}]
    errors: list = field(default_factory=list)      # mapping problems (wrong output count, copy failure)

    @property
    def frames(self) -> list[int]:
        return list(range(int(self.frame_first), int(self.frame_last) + 1))


class ShotManager:
    """Shots on top of a QueueManager. Thread-safe; chunk completions arrive on spooler worker threads."""

    def __init__(self, qm, root: str, state_root: str | None = None, prepare=None):
        """root: frame / segment files. state_root: shot.json + manifest.json (default: root - tests and tools
        only; production passes a folder no HTTP route serves). prepare(prompt, backend_name) -> prompt: the
        courier, run on every spool (default: the prompt unchanged)."""
        self._qm = qm
        self.root = os.path.abspath(root)
        self.state_root = os.path.abspath(state_root) if state_root else self.root
        self._prepare = prepare
        self._lock = threading.RLock()
        self._spool_locks: dict[str, threading.Lock] = {}
        self._shots: dict[str, Shot] = {}
        self._closed = False
        os.makedirs(self.root, exist_ok=True)
        os.makedirs(self.state_root, exist_ok=True)
        self._load_all()

    # ── persistence ───────────────────────────────────────────────────
    @staticmethod
    def _sub(base: str, shot_id: str) -> str | None:
        if not isinstance(shot_id, str) or not _SHOT_ID.match(shot_id):
            return None
        d = os.path.join(base, shot_id)
        return d if os.path.dirname(os.path.abspath(d)) == base else None

    def _dir(self, shot_id: str) -> str | None:
        """The shot's frame folder (frames/, segments/)."""
        return self._sub(self.root, shot_id)

    def _sdir(self, shot_id: str) -> str | None:
        """The shot's state folder (shot.json, manifest.json)."""
        return self._sub(self.state_root, shot_id)

    def _spool_lock(self, shot_id: str) -> threading.Lock:
        with self._lock:
            return self._spool_locks.setdefault(shot_id, threading.Lock())

    def _load_all(self):
        for name in sorted(os.listdir(self.state_root)):
            d = self._sdir(name)
            if d is None or not os.path.isfile(os.path.join(d, "shot.json")):
                continue
            try:
                with open(os.path.join(d, "shot.json"), "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                shot = Shot(**{k: v for k, v in data.items() if k in Shot.__dataclass_fields__})
            except Exception as exc:  # noqa: BLE001 - one broken shot never hides the others
                log.warning("C2C Farm: could not load shot %s: %s", name, exc)
                continue
            # chunk jobs of a previous session are gone with its memory: never "live" here
            for c in shot.chunks:
                if c.get("status") in _LIVE:
                    c["status"], c["error"] = "lost", "ComfyUI restarted while this chunk was live"
            if shot.status == "rendering":
                shot.status = "incomplete"
            self._shots[shot.shot_id] = shot

    def _save(self, shot: Shot):
        d = self._sdir(shot.shot_id)
        os.makedirs(d, exist_ok=True)
        _atomic_write_json(os.path.join(d, "shot.json"), asdict(shot))

    def _manifest_path(self, shot_id: str) -> str:
        return os.path.join(self._sdir(shot_id), "manifest.json")

    def _read_manifest(self, shot_id: str) -> dict:
        try:
            with open(self._manifest_path(shot_id), "r", encoding="utf-8") as fh:
                m = json.load(fh)
        except (OSError, ValueError):
            m = {}
        m.setdefault("frames", {})
        m.setdefault("segments", [])
        m.setdefault("hashes", {})         # r2: {rel path: {sha256, size}} recorded when the farm stored the file
        return m

    # ── public API ────────────────────────────────────────────────────
    def create(self, *, prompt: dict, backend_name: str, user: str, frame_first: int, frame_last: int,
               chunk_size: int, start_input: str, count_input: str, prefix_input: str | None = None,
               project_name: str = "", priority: int = 5, compute_profile: str = "") -> Shot:
        frame_first, frame_last, chunk_size = int(frame_first), int(frame_last), int(chunk_size)
        if frame_first < 0 or frame_last < frame_first:
            raise ValueError(f"C2C Farm: frame range {frame_first}..{frame_last} is empty or negative.")
        if chunk_size < 1:
            raise ValueError(f"C2C Farm: chunk_size must be >= 1, got {chunk_size}.")
        if not isinstance(prompt, dict) or not prompt:
            raise ValueError("C2C Farm: a shot needs a workflow (API-format prompt).")
        build_chunk_prompt(prompt, frame_first, frame_first, start_input, count_input, prefix_input or None)
        shot = Shot(prompt=copy.deepcopy(prompt), backend_name=backend_name, user=user, frame_first=frame_first,
                    frame_last=frame_last, chunk_size=chunk_size, start_input=start_input, count_input=count_input,
                    prefix_input=prefix_input or "", project_name=project_name, priority=int(priority),
                    compute_profile=compute_profile)
        with self._spool_lock(shot.shot_id):   # r2: lock BEFORE the shot is visible: a resume waits for this spool
            with self._lock:
                self._shots[shot.shot_id] = shot
                self._save(shot)
            self._spool(shot, shot.frames)
        return shot

    def get(self, shot_id: str) -> Shot | None:
        if self._dir(shot_id) is None:
            return None
        with self._lock:
            return self._shots.get(shot_id)

    def list(self) -> list[dict]:
        with self._lock:
            ids = sorted(self._shots, key=lambda i: -self._shots[i].created_at)
        return [self.status(i) for i in ids]

    def scan(self, shot_id: str) -> dict:
        """Which frames are on disk and intact. {valid: [...], invalid: {frame: reason}, missing: [...],
        unverified: {frame: reason}}. A file the farm stored (hash in the manifest) is valid only if its size and
        sha256 still match (no decode needed). Any other file (no manifest hash, e.g. a shot stored before r2 or a
        frame dropped in by hand) must decode (verify_output) and is listed under "unverified"."""
        shot = self._need(shot_id)
        d = self._dir(shot_id)
        man = self._read_manifest(shot_id)
        seg_cover: dict[int, str] = {}
        for seg in man["segments"]:
            for f in range(int(seg["first"]), int(seg["last"]) + 1):
                seg_cover[f] = seg["path"]
        valid, invalid, missing, unverified = [], {}, [], {}
        fdir = os.path.join(d, "frames")
        for f in shot.frames:
            cands = []
            rel = man["frames"].get(str(f)) or seg_cover.get(f)
            if rel:
                cands.append(os.path.join(d, rel))
            if os.path.isdir(fdir):
                stem = f"frame_{f:06d}"
                cands += [os.path.join(fdir, n) for n in sorted(os.listdir(fdir))
                          if os.path.splitext(n)[0] == stem and not n.endswith(".part")]
            reason, unver = "missing", None
            for p in dict.fromkeys(cands):
                rec = man["hashes"].get(os.path.relpath(p, d).replace(os.sep, "/"))
                ok, why = check_recorded(p, rec) if rec else verify_output(p)
                if ok:
                    reason, unver = None, (None if rec else f"no farm hash; {why}")
                    break
                reason = why
            if reason is None:
                valid.append(f)
                if unver:
                    unverified[f] = unver
            else:
                missing.append(f)
                if reason != "missing":
                    invalid[f] = reason
        return {"valid": valid, "invalid": invalid, "missing": missing, "unverified": unverified}

    def status(self, shot_id: str) -> dict:
        shot = self._need(shot_id)
        with self._lock:                 # state FIRST, then the disk: a "complete" read here is never ahead of it
            chunks = [dict(c) for c in shot.chunks]
            for c in chunks:
                j = self._qm.get(c["job_id"]) if c.get("status") in _LIVE else None
                if j is not None and (j.status in _LIVE or j.done.is_set()):
                    c["status"], c["progress"] = j.status, j.progress
                elif j is not None:      # r3: terminal on the backend, frames still being collected: still live
                    c["progress"] = j.progress
            out = {k: v for k, v in asdict(shot).items() if k != "prompt"}
        scan = self.scan(shot_id)
        out.update(chunks=chunks, frames_total=len(shot.frames), frames_done=len(scan["valid"]),
                   frames_missing=scan["missing"], frames_invalid={str(k): v for k, v in scan["invalid"].items()},
                   frames_unverified={str(k): v for k, v in scan["unverified"].items()},
                   folder=self._dir(shot_id))
        return out

    def resume(self, shot_id: str) -> dict:
        """Un-pause this shot's paused chunks, then spool chunks for every frame that is not on disk (valid) and
        not covered by a live chunk. Frames already rendered are skipped."""
        shot = self._need(shot_id)
        unpaused = []
        with self._spool_lock(shot_id):   # scan -> live -> spool is one step: a second resume waits, then sees live
            with self._lock:
                for c in shot.chunks:
                    if c.get("status") == "paused" and self._qm.resume(c["job_id"]):
                        c["status"] = "queued"
                        unpaused.append(c["job_id"])
            # r2: live FIRST, then the disk. A chunk that is live now and collected during the scan is excluded
            # here; one that finished before this line is already on disk. (scan-then-live re-spooled a chunk that
            # finished in between: neither on disk at the scan nor live at the check.)
            live = self._live_frames(shot)
            scan = self.scan(shot_id)
            todo = [f for f in scan["missing"] if f not in live]
            jobs = self._spool(shot, todo) if todo else []
            with self._lock:   # from the chunk states NOW: chunks spooled above may already have finished
                if any(c.get("status") in _LIVE for c in shot.chunks):
                    shot.status = "rendering"
                else:
                    shot.status = "complete" if not self.scan(shot_id)["missing"] else "incomplete"
                self._save(shot)
        return {"ok": True, "shot_id": shot_id, "unpaused": unpaused, "spooled_jobs": jobs,
                "frames_spooled": todo, "frames_skipped": len(scan["valid"]),
                "frames_live": sorted(live), "frames_invalid": {str(k): v for k, v in scan["invalid"].items()},
                "frames_unverified": {str(k): v for k, v in scan["unverified"].items()}}

    def pause(self, shot_id: str) -> dict:
        shot = self._need(shot_id)
        paused = []
        with self._lock:
            for c in shot.chunks:
                if c.get("status") == "queued" and self._qm.pause(c["job_id"]):
                    c["status"] = "paused"
                    paused.append(c["job_id"])
            self._save(shot)
        return {"ok": bool(paused), "shot_id": shot_id, "paused": paused}

    def cancel(self, shot_id: str) -> dict:
        shot = self._need(shot_id)
        with self._lock:
            ids = [c["job_id"] for c in shot.chunks if c.get("status") in _LIVE]
            shot.status = "cancelled"
            self._save(shot)
        done = [i for i in ids if self._qm.cancel(i)]
        return {"ok": True, "shot_id": shot_id, "cancelled": done}

    def wait(self, shot_id: str, timeout: float | None = None, poll: float = 0.5) -> dict:
        t0 = time.time()
        while True:
            st = self.status(shot_id)
            if st["status"] in ("complete", "incomplete", "cancelled"):
                return st
            if timeout is not None and time.time() - t0 > timeout:
                raise TimeoutError(f"C2C Farm: shot {shot_id} still {st['status']} after {timeout}s "
                                   f"({st['frames_done']}/{st['frames_total']} frames)")
            time.sleep(poll)

    def output_paths(self, shot_id: str) -> list[str]:
        """Absolute paths of the stored frames (in frame order), then segments."""
        self._need(shot_id)
        d, man = self._dir(shot_id), self._read_manifest(shot_id)
        paths = [os.path.join(d, man["frames"][k]) for k in sorted(man["frames"], key=int)]
        return paths + [os.path.join(d, g["path"]) for g in sorted(man["segments"], key=lambda g: g["first"])]

    def close(self):
        """Detach: completions that arrive later (an old session's worker threads) are ignored."""
        self._closed = True

    # ── internals ─────────────────────────────────────────────────────
    def _need(self, shot_id: str) -> Shot:
        shot = self.get(shot_id)
        if shot is None:
            raise KeyError(f"C2C Farm: unknown shot {shot_id!r}")
        return shot

    def _live_frames(self, shot: Shot) -> set[int]:
        """Frames of chunks that are queued / running / paused, or finished on the backend but still being collected
        (job terminal, completion callback not done yet: its frames are not on disk yet)."""
        live = set()
        with self._lock:
            for c in shot.chunks:
                if c.get("status") in _LIVE:
                    j = self._qm.get(c["job_id"])
                    if j is not None and (j.status in _LIVE or not j.done.is_set()):
                        live.update(range(int(c["first"]), int(c["last"]) + 1))
        return live

    def _spool(self, shot: Shot, frames) -> list[str]:
        """Register EVERY chunk on the shot before the first one is submitted: a fast chunk that finishes while
        later chunks are still being planned must not see the shot as finished / incomplete."""
        from .spooler.queue_manager import Job
        plan = plan_chunks(frames, shot.chunk_size)
        if not plan:
            return []
        # the courier runs per spool on the stored (pre-courier) prompt: its upload map / signed URLs live only in
        # the jobs sent now, never on disk
        try:
            base = self._prepare(copy.deepcopy(shot.prompt), shot.backend_name) if self._prepare else shot.prompt
        except Exception as exc:
            msg = _redact(f"courier failed: {exc}")
            with self._lock:
                shot.errors.append(msg)
                if not any(c.get("status") in _LIVE for c in shot.chunks):
                    shot.status = "incomplete"
                self._save(shot)
            raise RuntimeError(f"C2C Farm: shot {shot.shot_id}: {msg}") from exc
        jobs = []
        for first, last in plan:
            p = build_chunk_prompt(base, first, last, shot.start_input, shot.count_input,
                                   shot.prefix_input or None)
            job = Job(prompt_json=p, backend_name=shot.backend_name, user=shot.user,
                      project_name=shot.project_name, priority=shot.priority,
                      compute_profile=shot.compute_profile, shot_id=shot.shot_id, frame_first=first,
                      frame_last=last)
            job.on_done = self._on_chunk_done
            jobs.append(job)
        with self._lock:
            for job in jobs:
                shot.chunks.append({"job_id": job.job_id, "first": job.frame_first, "last": job.frame_last,
                                    "status": "queued", "error": None})
            shot.status = "rendering"
            self._save(shot)
        for job in jobs:
            self._qm.submit(job)
        return [j.job_id for j in jobs]

    def _on_chunk_done(self, job):
        if self._closed:
            return
        shot = self.get(job.shot_id)
        if shot is None:
            return
        err = None
        if job.status == "complete":
            try:
                self._collect(shot, job)
            except Exception as exc:  # noqa: BLE001 - recorded on the shot, the frames stay missing
                err = f"chunk {job.frame_first}..{job.frame_last}: outputs not stored: {exc}"
                log.warning("C2C Farm: %s", err)
        with self._lock:
            if self._closed:
                return
            for c in shot.chunks:
                if c["job_id"] == job.job_id:
                    c["status"] = "complete" if job.status == "complete" and not err else (
                        "failed" if job.status == "complete" else job.status)
                    c["error"] = _redact(err or job.error)
            if err:
                shot.errors.append(_redact(err))
            if shot.status != "cancelled" and not any(c.get("status") in _LIVE for c in shot.chunks):
                shot.status = "complete" if not self.scan(shot.shot_id)["missing"] else "incomplete"
            self._save(shot)

    def _collect(self, shot: Shot, job):
        first, last = int(job.frame_first), int(job.frame_last)
        n = last - first + 1
        paths = sorted(job.result_paths or [])
        d = self._dir(shot.shot_id)
        if len(paths) == n:
            pairs = [(src, os.path.join("frames", f"frame_{first + i:06d}{os.path.splitext(src)[1].lower()}"))
                     for i, src in enumerate(paths)]
            seg = None
        elif len(paths) == 1:
            ext = os.path.splitext(paths[0])[1].lower()
            seg = os.path.join("segments", f"seg_{first:06d}_{last:06d}{ext}")
            pairs = [(paths[0], seg)]
        else:
            raise RuntimeError(f"the backend returned {len(paths)} file(s) for {n} frame(s); expected {n} (one per "
                               f"frame) or 1 (a segment). Check that the count input really limits the frames.")
        hashes = {}
        for src, rel in pairs:
            ok, why = verify_output(src)
            if not ok:
                raise RuntimeError(f"{os.path.basename(src)} is not a valid output ({why})")
            dst = os.path.join(d, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(src, "rb") as fi, open(dst + ".part", "wb") as fo:
                shutil.copyfileobj(fi, fo, 1 << 20)
                fo.flush()
                os.fsync(fo.fileno())           # the bytes are on disk before the name says the frame exists
            # r2: no presigned-URL value reaches the served frames folder (SaveImage metadata), whatever adapter /
            # queue manager delivered the source; then the hash of EXACTLY the stored bytes goes to the manifest
            scrub_file(dst + ".part")
            digest = file_sha256(dst + ".part")
            hashes[rel.replace(os.sep, "/")] = {"sha256": digest, "size": os.path.getsize(dst + ".part")}
            os.replace(dst + ".part", dst)
            st = os.stat(dst)                   # a rename keeps size + mtime: seed the cache, no second read
            with _verify_lock:
                _hash_cache.pop(os.path.abspath(dst + ".part"), None)
                _hash_cache[os.path.abspath(dst)] = (st.st_size, st.st_mtime_ns, digest)
        with self._lock:
            man = self._read_manifest(shot.shot_id)
            man["hashes"].update(hashes)
            if seg is None:
                for i, (_src, rel) in enumerate(pairs):
                    man["frames"][str(first + i)] = rel.replace(os.sep, "/")
            else:
                man["segments"] = [s for s in man["segments"] if not (s["first"] == first and s["last"] == last)]
                man["segments"].append({"first": first, "last": last, "path": seg.replace(os.sep, "/")})
            man["updated_at"] = time.time()
            _atomic_write_json(self._manifest_path(shot.shot_id), man)


_SIGNED_QUERY = re.compile(
    r"(?i)\b(sig|signature|x-amz-signature|x-amz-credential|x-amz-security-token|x-goog-signature|"
    r"x-goog-credential|sv|se|sp|st|skoid|sktid|skt|ske|sks|skv|key-pair-id|policy|token|access_token)=[^&\s\"']+")


def _redact(text):
    """Error texts may quote a presigned URL (backend / courier errors): drop the signing query values."""
    return _SIGNED_QUERY.sub(lambda m: f"{m.group(1)}=REDACTED", text) if isinstance(text, str) else text


def _atomic_write_json(path: str, data):
    tmp = f"{path}.{uuid.uuid4().hex[:6]}.part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# ── production wiring ─────────────────────────────────────────────────────────────────────────────────────────────
_sm_lock = threading.Lock()
_sm: ShotManager | None = None


def shots_root() -> str:
    """input/c2c_farm_shots: the rendered FRAMES (inside ComfyUI's input media root, next to c2c_farm_results, so
    loaders can read them). No state / prompt is written here: core /view serves this root."""
    try:
        import folder_paths
        base = folder_paths.get_input_directory()
    except Exception:  # noqa: BLE001 - tests / tools
        base = os.path.join(os.getcwd(), "input")
    return os.path.join(base, "c2c_farm_shots")


def shots_state_root() -> str:
    """user/__c2c_farm/shots: shot.json + manifest.json. A core System User folder ("__" prefix): /userdata refuses
    it, /view only serves input / output / temp."""
    try:
        import folder_paths
        if hasattr(folder_paths, "get_system_user_directory"):
            base = folder_paths.get_system_user_directory("c2c_farm")
        else:                                     # older core: same layout by hand
            base = os.path.join(folder_paths.get_user_directory(), "__c2c_farm")
    except Exception:  # noqa: BLE001 - tests / tools
        base = os.path.join(os.getcwd(), "user", "__c2c_farm")
    return os.path.join(base, "shots")


def _courier_prepare(prompt: dict, backend_name: str) -> dict:
    """The C2C Submit courier step (upload local media, rewrite to URLs) for one spool of a shot."""
    from . import courier
    from .user_config import get_backend
    new_prompt, _uploads = courier.prepare_prompt(prompt, get_backend(backend_name))
    return new_prompt


def get_shot_manager() -> ShotManager:
    global _sm
    with _sm_lock:
        if _sm is None:
            from .spooler.queue_manager import get_queue_manager
            _sm = ShotManager(get_queue_manager(), shots_root(), state_root=shots_state_root(),
                              prepare=_courier_prepare)
        return _sm


def submit_shot(prompt, backend: str, compute_profile: str, priority: int, project_name: str, frame_first: int,
                frame_last: int, chunk_size: int, start_input: str, count_input: str, prefix_input: str = "",
                sm: ShotManager | None = None) -> Shot:
    """POST /c2c/farm/shot: the checks C2C Submit does (user, backend, profile, project, frame inputs, pre-flight),
    then a chunked shot. The courier (media upload + URL rewrite) is NOT run here: the shot manager runs it on
    every spool, so the stored shot keeps the original prompt and no signed URL is written to disk. The C2C Submit
    node is unchanged and does not create shots."""
    from . import preflight
    from .backends import get_adapter
    from .user_config import get_backend, get_user, validate_profile

    user = get_user()                                    # fail-loud: C2C_USER_NAME must be set + declared
    backend_cfg = get_backend(backend)                   # fail-loud: unknown / disabled
    validate_profile(backend_cfg, compute_profile)
    projects = user.get("projects", [])
    if project_name and projects and "*" not in projects and project_name not in projects:
        raise RuntimeError(f"C2C Farm: user '{user['name']}' may not submit under project '{project_name}'. "
                           f"Allowed: {projects} (config/users.json).")
    if isinstance(prompt, str):
        prompt = json.loads(prompt)
    if isinstance(prompt, dict) and isinstance(prompt.get("prompt"), dict):
        prompt = prompt["prompt"]
    if not isinstance(prompt, dict) or not prompt:
        raise RuntimeError("C2C Farm: prompt is not a workflow. Export with 'Save (API Format)'.")
    # validate the frame inputs BEFORE anything is uploaded
    build_chunk_prompt(prompt, int(frame_first), int(frame_first), start_input, count_input, prefix_input or None)
    preflight.validate_backend_nodes(prompt, get_adapter(backend), backend)
    sm = sm or get_shot_manager()
    return sm.create(prompt=prompt, backend_name=backend, user=user["name"], frame_first=frame_first,
                     frame_last=frame_last, chunk_size=chunk_size, start_input=start_input,
                     count_input=count_input, prefix_input=prefix_input or None, project_name=project_name,
                     priority=priority, compute_profile=compute_profile)
