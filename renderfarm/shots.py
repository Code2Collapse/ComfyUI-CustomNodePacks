"""C2C Farm shots - one frame range split into chunk jobs, with a resume that skips frames already rendered (L9.578).

A *shot* is a workflow plus a frame range (frame_first..frame_last, inclusive). It is split into chunk jobs of at
most `chunk_size` frames. Each chunk is the same workflow with the chunk's first frame and frame count written into
two inputs the user names ("<node_id>.<input>", e.g. "12.skip_first_frames" / "12.frame_load_cap"). An optional
prefix input ("20.filename_prefix") gets "_f<first>" so chunk outputs never collide on the backend.

When a chunk job completes, its outputs are copied (atomically: .part then rename) into the shot folder:
    <root>/<shot_id>/frames/frame_<n:06d><ext>     one file per frame   (the chunk returned one file per frame)
    <root>/<shot_id>/segments/seg_<a:06d>_<b:06d><ext>   one file for the chunk (e.g. a video segment)
and recorded in <root>/<shot_id>/manifest.json. The shot itself (prompt, settings, chunk list) is <shot_id>/shot.json,
so a shot survives a ComfyUI restart.

Resume re-scans the DISK, not the manifest alone: a frame counts as rendered only if its file exists, is larger
than 0 bytes and has a decodable header (and, for PNG / JPEG, an intact trailer - a write killed halfway is caught).
Only the missing / broken frames are spooled again, grouped into chunks of at most chunk_size. Frames already covered
by a live (queued / running / paused) chunk of this shot are not spooled twice.

Shots are never re-dispatched automatically after a restart (same rule as the spooler's _reconcile_interrupted: a
remote render may still be running and billed). The operator resumes them deliberately (POST /c2c/farm/resume).
"""

from __future__ import annotations

import copy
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


def _check_dpx(head: bytes, tail: bytes) -> str | None:
    return None if head[:4] in (b"SDPX", b"XPDS") else "not a DPX header"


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
    ".tiff": _check_tiff, ".dpx": _check_dpx, ".mp4": _check_isobmff, ".mov": _check_isobmff,
    ".m4v": _check_isobmff, ".webm": _check_ebml, ".mkv": _check_ebml, ".gif": _check_gif,
}
_SIZED_CHECKS = {".webp": _check_webp, ".bmp": _check_bmp}


def verify_output(path: str) -> tuple[bool, str]:
    """(ok, reason). ok = the file exists, is > 0 bytes and its header (and trailer where the format has one) is
    intact. Unknown extensions are judged on size only (the reason says so)."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return False, "missing"
    if size <= 0:
        return False, "0 bytes"
    ext = os.path.splitext(path)[1].lower()
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
            fh.seek(max(0, size - 64))
            tail = fh.read(64)
    except OSError as exc:
        return False, f"unreadable ({exc.__class__.__name__})"
    if ext in _CHECKS:
        err = _CHECKS[ext](head, tail)
    elif ext in _SIZED_CHECKS:
        err = _SIZED_CHECKS[ext](head, tail, size)
    else:
        return True, f"size only (no header check for {ext or 'no extension'})"
    return (False, err) if err else (True, "ok")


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

    def __init__(self, qm, root: str):
        self._qm = qm
        self.root = os.path.abspath(root)
        self._lock = threading.RLock()
        self._shots: dict[str, Shot] = {}
        self._closed = False
        os.makedirs(self.root, exist_ok=True)
        self._load_all()

    # ── persistence ───────────────────────────────────────────────────
    def _dir(self, shot_id: str) -> str | None:
        if not isinstance(shot_id, str) or not _SHOT_ID.match(shot_id):
            return None
        d = os.path.join(self.root, shot_id)
        return d if os.path.dirname(os.path.abspath(d)) == self.root else None

    def _load_all(self):
        for name in sorted(os.listdir(self.root)):
            d = self._dir(name)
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
        d = self._dir(shot.shot_id)
        os.makedirs(d, exist_ok=True)
        _atomic_write_json(os.path.join(d, "shot.json"), asdict(shot))

    def _manifest_path(self, shot_id: str) -> str:
        return os.path.join(self._dir(shot_id), "manifest.json")

    def _read_manifest(self, shot_id: str) -> dict:
        try:
            with open(self._manifest_path(shot_id), "r", encoding="utf-8") as fh:
                m = json.load(fh)
        except (OSError, ValueError):
            m = {}
        m.setdefault("frames", {})
        m.setdefault("segments", [])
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
        """Which frames are on disk and decode. {valid: [...], invalid: {frame: reason}, missing: [...]}"""
        shot = self._need(shot_id)
        d = self._dir(shot_id)
        man = self._read_manifest(shot_id)
        seg_cover: dict[int, str] = {}
        for seg in man["segments"]:
            for f in range(int(seg["first"]), int(seg["last"]) + 1):
                seg_cover[f] = seg["path"]
        valid, invalid, missing = [], {}, []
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
            reason = "missing"
            for p in dict.fromkeys(cands):
                ok, why = verify_output(p)
                if ok:
                    reason = None
                    break
                reason = why
            if reason is None:
                valid.append(f)
            else:
                missing.append(f)
                if reason != "missing":
                    invalid[f] = reason
        return {"valid": valid, "invalid": invalid, "missing": missing}

    def status(self, shot_id: str) -> dict:
        shot = self._need(shot_id)
        with self._lock:                 # state FIRST, then the disk: a "complete" read here is never ahead of it
            chunks = [dict(c) for c in shot.chunks]
            for c in chunks:
                j = self._qm.get(c["job_id"]) if c.get("status") in _LIVE else None
                if j is not None:
                    c["status"], c["progress"] = j.status, j.progress
            out = {k: v for k, v in asdict(shot).items() if k != "prompt"}
        scan = self.scan(shot_id)
        out.update(chunks=chunks, frames_total=len(shot.frames), frames_done=len(scan["valid"]),
                   frames_missing=scan["missing"], frames_invalid={str(k): v for k, v in scan["invalid"].items()},
                   folder=self._dir(shot_id))
        return out

    def resume(self, shot_id: str) -> dict:
        """Un-pause this shot's paused chunks, then spool chunks for every frame that is not on disk (valid) and
        not covered by a live chunk. Frames already rendered are skipped."""
        shot = self._need(shot_id)
        unpaused = []
        with self._lock:
            for c in shot.chunks:
                if c.get("status") == "paused" and self._qm.resume(c["job_id"]):
                    c["status"] = "queued"
                    unpaused.append(c["job_id"])
        scan = self.scan(shot_id)
        live = self._live_frames(shot)
        todo = [f for f in scan["missing"] if f not in live]
        jobs = self._spool(shot, todo) if todo else []
        with self._lock:
            if not todo and not live and not scan["missing"]:
                shot.status = "complete"
            elif todo or live:
                shot.status = "rendering"
            self._save(shot)
        return {"ok": True, "shot_id": shot_id, "unpaused": unpaused, "spooled_jobs": jobs,
                "frames_spooled": todo, "frames_skipped": len(scan["valid"]),
                "frames_live": sorted(live), "frames_invalid": {str(k): v for k, v in scan["invalid"].items()}}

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
        live = set()
        with self._lock:
            for c in shot.chunks:
                if c.get("status") in _LIVE:
                    j = self._qm.get(c["job_id"])
                    if j is not None and j.status in _LIVE:
                        live.update(range(int(c["first"]), int(c["last"]) + 1))
        return live

    def _spool(self, shot: Shot, frames) -> list[str]:
        """Register EVERY chunk on the shot before the first one is submitted: a fast chunk that finishes while
        later chunks are still being planned must not see the shot as finished / incomplete."""
        from .spooler.queue_manager import Job
        jobs = []
        for first, last in plan_chunks(frames, shot.chunk_size):
            p = build_chunk_prompt(shot.prompt, first, last, shot.start_input, shot.count_input,
                                   shot.prefix_input or None)
            job = Job(prompt_json=p, backend_name=shot.backend_name, user=shot.user,
                      project_name=shot.project_name, priority=shot.priority,
                      compute_profile=shot.compute_profile, shot_id=shot.shot_id, frame_first=first,
                      frame_last=last)
            job.on_done = self._on_chunk_done
            jobs.append(job)
        if not jobs:
            return []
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
                    c["error"] = err or job.error
            if err:
                shot.errors.append(err)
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
        for src, rel in pairs:
            ok, why = verify_output(src)
            if not ok:
                raise RuntimeError(f"{os.path.basename(src)} is not a valid output ({why})")
            dst = os.path.join(d, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst + ".part")
            os.replace(dst + ".part", dst)
        with self._lock:
            man = self._read_manifest(shot.shot_id)
            if seg is None:
                for i, (_src, rel) in enumerate(pairs):
                    man["frames"][str(first + i)] = rel.replace(os.sep, "/")
            else:
                man["segments"] = [s for s in man["segments"] if not (s["first"] == first and s["last"] == last)]
                man["segments"].append({"first": first, "last": last, "path": seg.replace(os.sep, "/")})
            man["updated_at"] = time.time()
            _atomic_write_json(self._manifest_path(shot.shot_id), man)


def _atomic_write_json(path: str, data):
    tmp = f"{path}.{uuid.uuid4().hex[:6]}.part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    os.replace(tmp, path)


# ── production wiring ─────────────────────────────────────────────────────────────────────────────────────────────
_sm_lock = threading.Lock()
_sm: ShotManager | None = None


def shots_root() -> str:
    """input/c2c_farm_shots (inside ComfyUI's input media root, next to c2c_farm_results)."""
    try:
        import folder_paths
        base = folder_paths.get_input_directory()
    except Exception:  # noqa: BLE001 - tests / tools
        base = os.path.join(os.getcwd(), "input")
    return os.path.join(base, "c2c_farm_shots")


def get_shot_manager() -> ShotManager:
    global _sm
    with _sm_lock:
        if _sm is None:
            from .spooler.queue_manager import get_queue_manager
            _sm = ShotManager(get_queue_manager(), shots_root())
        return _sm


def submit_shot(prompt, backend: str, compute_profile: str, priority: int, project_name: str, frame_first: int,
                frame_last: int, chunk_size: int, start_input: str, count_input: str, prefix_input: str = "",
                sm: ShotManager | None = None) -> Shot:
    """The checks C2C Submit does (user, backend, profile, project, pre-flight, courier upload), then a chunked shot.
    Shared by the C2C Submit node (chunk_size > 0) and POST /c2c/farm/shot."""
    from . import courier, preflight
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
    prompt, _uploads = courier.prepare_prompt(prompt, backend_cfg)
    sm = sm or get_shot_manager()
    return sm.create(prompt=prompt, backend_name=backend, user=user["name"], frame_first=frame_first,
                     frame_last=frame_last, chunk_size=chunk_size, start_input=start_input,
                     count_input=count_input, prefix_input=prefix_input or None, project_name=project_name,
                     priority=priority, compute_profile=compute_profile)
