"""The decoded clip and its masks on disk, shared by the body window's jobs and Run (L9.519; helper, not a node).

put() writes a clip once. Every later click, track or Run of the same pictures reads the files, so the video is not
decoded again and no second copy of it sits in RAM. put() reads every byte of the clip to name it (about 50 ms per
1080p frame), so a click uses the key it got and opens ``Clip(key)``; it does not call put() again.

<temp>/c2c_body_clip/<key>/            key = 32 hex digits, the content of the clip
  meta.json     {v, key, n, w, h, pw, ph, full}        written last; a clip without it, or with a
                                        picture missing, is written again by the next put()
  p00000.jpg    960 px wide picture (same size and quality as the window's plate pictures)
  f00000.jpg    full size, only when the plate is larger than that and the disk has room ("full": true);
                                        a later put() adds them when there is room again
  o<32 hex>.bits                        masks of one subject, see Masks. The name is the recipe (clip + model + marks),
                                        never the subject's number: two windows, or a new search, count from 1 again
The browser reads the pictures through core /view (type=temp, subfolder=c2c_body_clip/<key>).

<user>/default/c2c_body_masks/<hash>/o1.bits           masks of a saved edit; hash = recipe_hash(clip, model, find)

Both folders have a size cap. Oldest use goes first; a folder inside ``with using(...)`` stays, and one the open window
asked for lately (``touch``) goes last. Only files with the names above are ever removed. Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger("C2C.BodyClip")
FOLDER = "c2c_body_clip"
MASK_FOLDER = "c2c_body_masks"
KEY_RE = re.compile(r"^[0-9a-f]{32}$")
PART_RE = re.compile(r"^[0-9a-f]{32}\.(part|gone)-[0-9a-f]{8}$")     # being written | being deleted
FILE_RE = re.compile(r"^(meta\.json|[pf]\d{5}\.jpg|o(\d{1,4}|[0-9a-f]{32})\.bits(\.[0-9a-f]{8})?)$")
GB = 1024 ** 3
CLIP_CAP = 4 * GB
MASK_CAP = 2 * GB
TRACK_CAP, TRACK_KEEP = GB // 2, 16   # masks of one clip: the newest 16 stay, older ones while they fit
DISK_SPARE = 2 * GB                     # leave this much of the disk free
HOLD_S = 2 * 3600                       # a clip the window used this recently is removed last
PART_OLD_S = 3600                       # an unfinished folder this old was left by a crash
PROXY_Q, FULL_Q = 92, 95
RAM_CAP = 64 * 1024 ** 2                # decoded small pictures kept in RAM, per Clip

_lock = threading.RLock()
_used: dict = {}                        # folder -> how many `using` blocks


class ClipGone(ValueError):
    """The stored clip was tidied away or never written."""


class Damaged(ValueError):
    """A mask file that cannot be used."""


# ── folders ───────────────────────────────────────────────────────────────────────────────────────────────────
def clip_root() -> str:
    import folder_paths
    return os.path.join(folder_paths.get_temp_directory(), FOLDER)


def mask_root() -> str:
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), "default", MASK_FOLDER)


def _dir(root: str, key: str) -> str:
    if not isinstance(key, str) or not KEY_RE.match(key):
        raise ClipGone("This is not a stored clip. Press Get frames again.")
    return os.path.join(root, key)


def _size(path: str) -> int:
    return sum(f.stat().st_size for f in os.scandir(path) if f.is_file(follow_symlinks=False))


def _move(a: str, b: str, replace: bool = False) -> None:
    """Rename; a virus scanner on Windows may hold a fresh file for a moment, so it is tried for up to 0.2 s."""
    for left in (4, 3, 2, 1, 0):
        try:
            return os.replace(a, b) if replace else os.rename(a, b)
        except PermissionError:
            if not left:
                raise
            time.sleep(0.05)


def _remove(path: str) -> bool:
    """Delete one of our folders: all of it or nothing. It is renamed first; Windows refuses that while one of its files
    is open, and then it stays as it is. Foreign files are kept, in a folder of the old name."""
    ours, foreign = [], False
    for f in os.scandir(path):
        if FILE_RE.match(f.name) and f.is_file(follow_symlinks=False):
            ours.append(f.name)
        else:
            foreign = True
    if foreign and not ours:
        return False
    gone = path if PART_RE.match(os.path.basename(path)) else f"{path}.gone-{uuid.uuid4().hex[:8]}"
    try:
        if gone != path:
            os.rename(path, gone)
        for name in ours:
            os.remove(os.path.join(gone, name))
        if not foreign:
            os.rmdir(gone)
        elif gone != path:
            os.rename(gone, path)
    except OSError as exc:                                             # the next tidy() deletes what is left
        log.debug("remove: %s", exc)
        return False
    return not foreign


def tidy(root: str, cap: int, need: int = 0, keep: Optional[str] = None, written: int = 0) -> int:
    """Remove the oldest folders until everything plus ``need`` fits ``cap`` and the disk (``written`` of it is on the
    disk already). Returns the bytes left."""
    if not os.path.isdir(root):
        return 0
    with _lock:
        now, rows = time.time(), []
        for e in os.scandir(root):
            if not e.is_dir(follow_symlinks=False) or os.path.realpath(e.path) != os.path.join(os.path.realpath(root), e.name):
                continue                                               # a link or junction is not ours
            try:
                age = now - e.stat().st_mtime
                if PART_RE.match(e.name):
                    if ".gone-" in e.name or (age > PART_OLD_S and e.path not in _used):
                        _remove(e.path)
                elif KEY_RE.match(e.name):
                    rows.append((age <= HOLD_S, -age, e.path, _size(e.path)))
            except OSError as exc:
                log.debug("tidy: %s", exc)
        total = sum(r[3] for r in rows)
        for _held, _age, path, size in sorted(rows):
            if total + need <= cap and _free(root) - (need - written) >= DISK_SPARE:
                break
            if path in _used or os.path.basename(path) == keep:
                continue
            try:
                if _remove(path):
                    total -= size
            except OSError as exc:
                log.debug("tidy: %s", exc)
        return total


@contextlib.contextmanager
def using(key: str, root: Optional[str] = None):
    """The clip (or mask folder) is not tidied away inside this block."""
    path = _dir(root or clip_root(), key)
    with _lock:
        _used[path] = _used.get(path, 0) + 1
    try:
        yield path
    finally:
        with _lock:
            _used[path] -= 1
            if not _used[path]:
                del _used[path]


def touch(key: str, root: Optional[str] = None) -> bool:
    """The window still works with this clip. False when it is gone."""
    path = _dir(root or clip_root(), key)
    try:
        os.utime(path)
        return True
    except OSError:
        return False


# ── the clip ──────────────────────────────────────────────────────────────────────────────────────────────────
def _jpg(path: str, rgb: np.ndarray, quality: int) -> int:
    """rgb = float 0..1. Written by Python, because cv2.imwrite fails on Windows paths with other alphabets."""
    u8 = (np.clip(rgb[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
    ok, data = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError("The picture could not be written as JPEG.")
    with open(path, "wb") as fh:
        fh.write(data)
    return len(data)


def clip_key(images, tick=None) -> str:
    """Every byte counts (a sampled hash could miss a small paint-out). One frame at a time, so a batch that is not
    contiguous is never copied whole; importing mask_matting._stage_cache.fingerprint would load every matting engine."""
    h = hashlib.blake2b(f"{tuple(images.shape[:3])}|{images.dtype}|".encode(), digest_size=16)
    for im in images:
        h.update(memoryview(im[..., :3].detach().float().cpu().contiguous().numpy()).cast("B"))
        if tick is not None:
            tick()
    return h.hexdigest()


def _meta(path: str) -> Optional[dict]:
    """The clip's meta.json, or None when it is missing or damaged."""
    try:
        with open(os.path.join(path, "meta.json"), encoding="utf-8") as fh:
            m = json.load(fh)
        return m if m["v"] == 1 and m["full"] in (True, False) and all(
            type(m[k]) is int and m[k] > 0 for k in ("n", "w", "h", "pw", "ph")) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _whole(path: str) -> bool:
    """meta.json is readable and no picture is missing or empty."""
    m = _meta(path)
    if m is None:
        return False
    try:
        have = {f.name for f in os.scandir(path) if f.stat().st_size > 0}
    except OSError:
        return False
    return all(f"{c}{t:05d}.jpg" in have for c in ("pf" if m["full"] else "p") for t in range(m["n"]))


def _same(a: str, b: str) -> bool:
    try:
        with open(a, "rb") as fa, open(b, "rb") as fb:
            return fa.read() == fb.read()
    except OSError:
        return False


def _settle(part: str, path: str) -> None:
    """The finished folder ``part`` becomes ``path``. When a broken copy is there, its pictures are replaced one by one
    (meta.json last), so the masks in it are kept and a file somebody has open does not stop the repair."""
    full = _meta(part)["full"]
    if _whole(path) and (_meta(path)["full"] or not full):
        return                                                         # another job stored the same clip first
    if not os.path.isdir(path):
        return _move(part, path)
    for name in sorted(os.listdir(part), key=lambda f: f == "meta.json"):
        a, b = os.path.join(part, name), os.path.join(path, name)
        try:
            _move(a, b, replace=True)
        except PermissionError:
            if not _same(a, b):
                raise OSError(f"{name} of this clip is in use by another program. Close that program and press "
                              "Get frames again.") from None
    if not full:                                                       # left over from the copy that broke
        for f in list(os.scandir(path)):
            if FILE_RE.match(f.name) and f.name[0] == "f":
                with contextlib.suppress(OSError):
                    os.remove(f.path)


def _drop_pictures(path: str) -> None:
    """Free the room of a broken clip's pictures (they are being written again). Its masks stay."""
    with _lock, contextlib.suppress(OSError):
        if _whole(path):
            return
        for f in sorted(os.scandir(path), key=lambda f: f.name != "meta.json"):        # no clip any more, then empty
            if FILE_RE.match(f.name) and not f.name.startswith("o"):
                with contextlib.suppress(OSError):
                    os.remove(f.path)


def put(images, tick=None, root: Optional[str] = None, cap: int = CLIP_CAP) -> str:
    """Store an IMAGE tensor [n,h,w,3+]. Returns the key; the same pictures are written only once (a
    clip that lost a file is written again). tick() may raise to cancel (nothing is left behind). It runs up to 2 n
    times: after each frame that is read to name the clip, and after each frame that is written."""
    from ._body_resize_run import proxy_size
    if getattr(images, "ndim", 0) != 4 or images.shape[-1] < 3 or not images.shape[0]:
        raise ValueError(f"image must be [frames, height, width, 3]; this one has shape {tuple(images.shape)}.")
    root = root or clip_root()
    os.makedirs(root, exist_ok=True)
    key = clip_key(images, tick)
    with using(key, root) as path:                                     # a broken copy holds the user's masks: never tidied
        n, h, w = (int(v) for v in images.shape[:3])
        small = proxy_size(w, h)
        with _lock:
            whole = _whole(path) and touch(key, root)
            if whole and (small == (w, h) or _meta(path)["full"]):
                return key
        return _write(images, key, path, root, cap, tick, (n, h, w), small, whole)


def _write(images, key: str, path: str, root: str, cap: int, tick, shape, small, whole: bool) -> str:
    """whole: the clip is there with its small pictures only. It gets the full-size ones, or stays as it is."""
    (n, h, w), (pw, ph) = shape, small
    part = f"{path}.part-{uuid.uuid4().hex[:8]}"
    os.makedirs(part)
    with _lock:
        _used[part] = 1
    try:
        written, full, estimate = 0, (pw, ph) != (w, h), 0
        for t in range(n):
            rgb = images[t, ..., :3].detach().float().cpu().numpy()
            written += _jpg(os.path.join(part, f"p{t:05d}.jpg"),
                            rgb if (pw, ph) == (w, h) else cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA), PROXY_Q)
            if full:
                written += _jpg(os.path.join(part, f"f{t:05d}.jpg"), rgb, FULL_Q)
            if t % 25 == 0:                                            # the first frame tells how big the clip gets
                estimate = written * n // (t + 1)
                if whole and not _room(root, cap, path, part, estimate, written):
                    return key                                         # still no room: no other clip is removed for it
                tidy(root, cap, estimate, None, written)
                if _free(root) - (estimate - written) < DISK_SPARE:
                    _drop_pictures(path)                               # of the broken copy; its masks stay
                if full and (estimate > cap or _free(root) - (estimate - written) < DISK_SPARE):
                    if whole:
                        return key
                    full = False                                       # small pictures only
                    for f in os.scandir(part):
                        if f.name[0] == "f":
                            written -= f.stat().st_size
                            os.remove(f.path)
                    estimate = written * n // (t + 1)
                    log.warning("[C2C] Not enough disk for the full-size frames of this clip; small ones are kept.")
                if _free(root) - (estimate - written) < DISK_SPARE // 4:
                    raise OSError(f"The disk of ComfyUI's temp folder is full: the editor needs about "
                                  f"{max(1, (estimate >> 20))} MB for this clip. Free some space and try again.")
            if tick is not None:
                tick()
        with open(os.path.join(part, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"v": 1, "key": key, "n": n, "w": w, "h": h, "pw": pw, "ph": ph, "full": full}, fh)
        with _lock:
            _settle(part, path)
        tidy(root, cap, 0, key)
        return key
    finally:
        with _lock:
            _used.pop(part, None)
            if os.path.isdir(part):
                _remove(part)


def _room(root: str, cap: int, path: str, part: str, estimate: int, written: int) -> bool:
    """Would ``estimate`` bytes fit once every clip that is not in use is removed?"""
    if estimate > cap:
        return False
    others = 0
    with _lock:
        for e in os.scandir(root):
            if KEY_RE.match(e.name) and e.path not in (path, part) and e.path not in _used and e.is_dir(follow_symlinks=False):
                with contextlib.suppress(OSError):
                    others += _size(e.path)
    return _free(root) + others - (estimate - written) >= DISK_SPARE


def _free(root: str) -> int:
    return shutil.disk_usage(root).free


class Clip:
    """A stored clip. frame(t) = [h,w,3] uint8 RGB, read from disk; a few small ones stay in RAM."""

    def __init__(self, key: str, root: Optional[str] = None):
        self.root = root or clip_root()
        self.key, self.path = key, _dir(self.root, key)
        m = _meta(self.path)
        if m is None:
            raise ClipGone("The stored frames of this clip are gone. Press Get frames again.")
        self.n, self.w, self.h, self.pw, self.ph, self.full = (m[k] for k in ("n", "w", "h", "pw", "ph", "full"))
        self._seen: "OrderedDict[int, np.ndarray]" = OrderedDict()
        touch(key, self.root)

    def __len__(self) -> int:
        return self.n

    def frame(self, t: int, full: bool = False) -> np.ndarray:
        """full=True gives the plate's size when it is stored (``self.full``), else the small picture."""
        t = int(t)
        if not 0 <= t < self.n:
            raise IndexError(t)
        big = full and self.full
        if not big and t in self._seen:
            self._seen.move_to_end(t)
            return self._seen[t]
        data = im = None
        try:
            data = np.fromfile(os.path.join(self.path, f"{'f' if big else 'p'}{t:05d}.jpg"), np.uint8)
            im = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except OSError:
            pass
        if im is None:
            if data is not None:                                       # damaged: the next put() must not trust this clip
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(self.path, "meta.json"))
            raise ClipGone(f"Frame {t} of the stored clip is gone. Press Get frames again.")
        im = im[..., ::-1].copy()
        im.flags.writeable = False                                     # shared: a caller that paints must copy
        if not big:
            self._seen[t] = im
            while len(self._seen) * im.nbytes > RAM_CAP:
                self._seen.popitem(last=False)
        return im

    def masks(self, name, create: bool = False) -> Optional["Masks"]:
        """The small-size masks of one recipe (32 hex digits); None when there are none yet. create=True also replaces
        a damaged file, and removes the oldest masks of this clip when there are too many."""
        got = _masks(self.path, name, (self.n, self.ph, self.pw), create)
        if got is not None:
            with contextlib.suppress(OSError):
                os.utime(got.path)                                     # in use: removed last
        if create:
            self._prune(got.path)
        return got

    def _prune(self, keep: str) -> None:
        with _lock:
            rows = sorted(((f.stat().st_mtime, f.stat().st_size, f.path) for f in os.scandir(self.path)
                           if re.fullmatch(r"o[0-9a-f]{32}\.bits", f.name) and f.path != keep), reverse=True)
            total = os.path.getsize(keep)
            for i, (_at, size, path) in enumerate(rows, 2):
                total += size
                if i > TRACK_KEEP and total > TRACK_CAP:
                    with contextlib.suppress(OSError):
                        os.remove(path)


# ── masks, one bit per pixel ──────────────────────────────────────────────────────────────────────────────────
class Masks:
    """<path>: 32 byte head (b"C2CB", version, n, h, w), n bytes "this frame is known", then n packed frames. One
    frame can be written without touching the others, so a cancelled track keeps what it has. Files are opened and
    created under the module's lock: threads never create one twice, and save_masks never meets an open file."""
    HEAD = 32

    def __init__(self, path: str, shape=None, fresh: bool = False):
        self.path = path
        with _lock:
            if shape is not None and (fresh or not os.path.isfile(path)):
                n, h, w = (int(v) for v in shape)
                tmp = f"{path}.{uuid.uuid4().hex[:8]}"
                with self._open("wb", tmp) as fh:
                    fh.write(b"C2CB" + np.array([1, n, h, w], "<u4").tobytes())
                    fh.truncate(self.HEAD + n + n * h * ((w + 7) // 8))
                _move(tmp, path, replace=True)
            with self._open("rb") as fh:
                head = fh.read(self.HEAD)
                size = os.fstat(fh.fileno()).st_size
        v = np.frombuffer(head[4:20], "<u4") if len(head) == self.HEAD else np.zeros(4, "<u4")
        self.n, self.h, self.w = (int(x) for x in v[1:])
        self.row = (self.w + 7) // 8
        self.step = self.h * self.row
        if head[:4] != b"C2CB" or v[0] != 1 or size != self.HEAD + self.n + self.n * self.step:
            raise Damaged("This mask file is damaged.")
        if shape is not None and tuple(int(x) for x in shape) != (self.n, self.h, self.w):
            raise Damaged(f"The stored masks are {self.n} x {self.w} x {self.h}, not this clip's size.")

    @contextlib.contextmanager
    def _open(self, mode: str, path: Optional[str] = None):
        with _lock:
            try:
                fh = open(path or self.path, mode)
            except FileNotFoundError:
                raise ClipGone("These masks are gone. Track the object again.") from None
            with fh:
                yield fh

    def known(self) -> np.ndarray:
        """[n] bool: tracked or painted. An empty mask on a known frame means "not visible"."""
        with self._open("rb") as fh:
            fh.seek(self.HEAD)
            return np.frombuffer(fh.read(self.n), np.uint8) == 1

    def state(self):
        """(known, empty) as [n] bool: empty = tracked, but the object is not on that frame."""
        with self._open("rb") as fh:
            fh.seek(self.HEAD)
            known = np.frombuffer(fh.read(self.n), np.uint8) == 1
            some = np.array([bool(k) and any(fh.read(self.step)) if k else bool(fh.seek(self.step, 1)) and False
                             for k in known], bool)
        return known, known & ~some

    def _at(self, t: int) -> int:
        t = int(t)
        if not 0 <= t < self.n:
            raise IndexError(t)
        return t

    def write(self, t: int, mask) -> None:
        """mask [h,w], bool or 0..1 (cut at 0.5). NumPy or torch."""
        t = self._at(t)
        m = mask.detach().cpu().float().numpy() if hasattr(mask, "detach") else np.asarray(mask)
        if m.shape != (self.h, self.w):
            raise ValueError(f"The mask is {m.shape}, the clip needs {(self.h, self.w)}.")
        bits = np.packbits(m > (0.5 if m.dtype.kind == "f" else 0), axis=1)
        with self._open("r+b") as fh:
            fh.seek(self.HEAD + self.n + t * self.step)
            fh.write(bits.tobytes())
            fh.flush()
            fh.seek(self.HEAD + t)
            fh.write(b"\x01")

    def read(self, t: int) -> np.ndarray:
        """[h,w] bool (all False when the frame is not known)."""
        t = self._at(t)
        with self._open("rb") as fh:
            fh.seek(self.HEAD + self.n + t * self.step)
            bits = np.frombuffer(fh.read(self.step), np.uint8).reshape(self.h, self.row)
        return np.unpackbits(bits, axis=1, count=self.w).astype(bool)

    def stack(self, out: Optional[np.ndarray] = None) -> np.ndarray:
        """All frames as [n,h,w] float32 0 / 1, into ``out`` when given (for example from _big_output)."""
        out = np.empty((self.n, self.h, self.w), np.float32) if out is None else out
        for t in range(self.n):
            out[t] = self.read(t)
        return out


def _masks(folder: str, name, shape, create: bool) -> Optional[Masks]:
    """name: a recipe (32 hex digits) or an object's number 0..9999."""
    if not (KEY_RE.fullmatch(name) if isinstance(name, str) else 0 <= int(name) <= 9999):
        raise ValueError("Masks are named by 32 hex digits or a number from 0 to 9999.")
    path = os.path.join(folder, f"o{name if isinstance(name, str) else int(name)}.bits")
    if not create and not os.path.isfile(path):
        return None
    try:
        return Masks(path, shape)
    except Damaged:
        if not create:
            raise
        log.warning("[C2C] A damaged mask file was replaced by an empty one.")
        return Masks(path, shape, fresh=True)


def recipe_hash(clip_key: str, model: str, find: dict) -> str:
    """Name of the masks of a saved edit: same clip, same model file, same clicks = same name."""
    rest = {k: v for k, v in (find or {}).items() if k != "masks"}
    text = json.dumps([clip_key, model, rest], sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def save_masks(name: str, masks: dict, root: Optional[str] = None, cap: int = MASK_CAP) -> None:
    """masks = {object id: Masks or [n,h,w] array}. Stored whole or not at all."""
    root = root or mask_root()
    path = _dir(root, name)
    part = f"{path}.part-{uuid.uuid4().hex[:8]}"
    os.makedirs(part)
    with _lock:
        _used[part] = 1
    try:
        for obj, m in masks.items():
            _ic_check()  # L9.525: Stop button
            if isinstance(m, Masks):
                shape, frame = (m.n, m.h, m.w), m.read
            else:
                shape, frame = m.shape, m.__getitem__
            to = _masks(part, obj, shape, True)
            for t in range(shape[0]):
                to.write(t, frame(t))
        need = _size(part)
        tidy(root, cap, need, name, need)
        with _lock:
            old = f"{path}.part-{uuid.uuid4().hex[:8]}" if os.path.isdir(path) else None
            if old:
                _move(path, old)
            try:
                _move(part, path)
            except OSError:
                if old:
                    _move(old, path)                                   # the masks from before stay
                raise
            if old:
                _remove(old)
    finally:
        with _lock:
            _used.pop(part, None)
            if os.path.isdir(part):
                _remove(part)


def load_masks(name: str, root: Optional[str] = None) -> Optional[dict]:
    """{object id: Masks}, or None when this PC does not have them (track again from the recipe)."""
    root = root or mask_root()
    try:
        with _lock:
            if not touch(name, root):
                return None
            got = {int(f.name[1:-5]): Masks(f.path) for f in os.scandir(_dir(root, name))
                   if re.match(r"^o\d+\.bits$", f.name)}
    except (OSError, ValueError) as exc:
        log.warning("[C2C] Stored masks cannot be read, they are tracked again: %s", exc)
        return None
    return got or None
