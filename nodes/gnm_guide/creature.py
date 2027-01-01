"""Creature head for Face Guide GNM: the creature file, its shape on the tracked head, and its lips (L9.692).

New code. A creature file is one .npz made on the vertices of the GNM v4 head, so it fits every actor. It holds data only:
it is read without pickle, and everything in it is checked before use.

    meta         uint8, JSON: format, version, id, name, licence ..., and `lips` / `inside` (numbers, see below)
    offset       (V, 3) creature minus human, in the axes of the head joint, in units of the actor's eye distance
    spread       (V, 58) how far each vertex follows a push on each of the 29 upper, then 29 lower lip points
    uv           (V, 2) place in the skin picture, 0..1; -1 = this vertex is not drawn
    skin         uint8, a PNG with alpha (8 or 16 bit); alpha = the creature's own outline. End it just under the lower lip:
                 a video model copies chin skin, and it wipes out the beard of the reference picture (seen on 2 seeds)
    chin         optional, uint8, a PNG with alpha of the size of skin: its alpha is a second outline, with the whole chin
    mouth        optional, uint8, a PNG with alpha: one picture of an open mouth (teeth, tongue, shade). `inside` says where
                 the lips are on it. Its upper part hangs on the upper lip, its lower part on the lower lip.
    thumb        optional, uint8, a PNG with alpha for the picker; without it the picker shows the skin
    part_points, part_tri, part_uv, part_on     optional, together: ears, horns, tusks, a mane. Extra meshes of n points:
                 (n, 3) place from the head vertex it hangs on, axes and units of offset; (m, 3) whole numbers, the triangles,
                 wound like those of the head; (n, 2) place in the skin picture; (n,) whole numbers, that head vertex. A part
                 that hangs on a lip moves with the lip.

Sizes on the picture are written in "reference pixels": the eye distance (on a head seen from the front) is REF of them.
The lips carry the OPENING measured on the plate, column by column. How far the lips are pushed forward is not measured.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import io
import json
import math
import os
import re
import struct
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple
import zipfile

import cv2
import numpy as np

from .head import HeadModel
from .lips import CONTACT_ROW

FORMAT, VERSION = "c2c_creature", 1
REF = 412.0
COLUMNS = 29
VERTICES = 17821                            # of the GNM v4 head (weights.py pins that file by its hash)
MAX_FILE = 32 << 20
MAX_UNPACKED = 64 << 20
MAX_SIDE = 4096
_REQUIRED = ("meta", "offset", "spread", "uv", "skin")
_OPTIONAL = ("mouth", "chin", "thumb")      # pictures
_PARTS = ("part_points", "part_tri", "part_uv", "part_on")
MAX_PARTS = 60000                           # points and triangles of the extra meshes
MAX_META = 1 << 20
_TEXTS = ("id", "name", "source", "author", "licence", "link", "changes")

UPPER = np.array(CONTACT_ROW[:COLUMNS])
LOWER = np.array(CONTACT_ROW[:COLUMNS - 1:-1])

# reach: how far the opening goes from the actor's corners towards the creature's (0..1); up: share of a push the upper lip
# takes; narrow: how far the left / right corner comes in on a full "oo", reference px; pivot: the point between the corners
# (0..1) that stays; pucker: mouth width / the actor's resting width at which narrowing starts and is complete; full: how far
# a full "oo" pushes the lower edge of the lower lip out, the height of that lip, half the width of the push, reference px.
# carry: 1 = the skin round the lips follows the actor's lip line alone (through `spread`), 0 = every vertex its own movement.
# A muzzle needs 1: the actor's lips roll in and out, and on lips of another form that would turn triangles over.
LIPS = {"reach": 0.65, "up": 0.35, "narrow": [30.0, 30.0], "pivot": 0.5, "pucker": [0.93, 0.87], "full": [0.0, 52.0, 95.0],
        "carry": 0.0}
# The mouth picture. upper_edge / lower_edge: [x, y] of the lips on it, picture px; scale: picture px per reference px; rows:
# height of the upper and of the lower teeth, reference px: these parts keep their size and follow their lip, what lies
# between them is stretched. touch: places along the opening (0..1) between which the rows close up when the plate shows
# teeth that touch: from, fully, fully, to. dark: sRGB of the empty mouth, dim: share of the picture left in a dark mouth.
INSIDE = {"upper_edge": [[0.0, 1.0], [0.0, 0.0]], "lower_edge": [[0.0, 1.0], [0.0, 0.0]], "scale": 1.0, "rows": [30.0, 37.0],
          "touch": [0.22, 0.34, 0.85, 0.93], "dark": [0.085, 0.055, 0.055], "dim": 0.12}
# depth: how far behind the lips the skin is still drawn, eye distances. A long snout needs more than a flat face.
DRAW = {"depth": 1.1}


class CreatureError(ValueError):
    """A creature that is missing or whose file is not usable. `code` is for the panel."""

    def __init__(self, code: str, text: str):
        super().__init__("Face Guide GNM: " + text)
        self.code = code


# ── file ────────────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Creature:
    meta: Dict
    offset: np.ndarray                          # (V, 3) float32
    spread: np.ndarray                          # (V, 58) float32
    uv: np.ndarray                              # (V, 2) float32
    skin: np.ndarray                            # (h, w, 4) float32 RGBA 0..1
    mouth: Optional[np.ndarray] = None          # (h, w, 4) float32 RGBA 0..1
    hash: str = ""                              # SHA-256 of the file: part of the node's cache key
    chin: Optional[np.ndarray] = None           # (h, w) float32 0..1, the outline with the whole chin
    parts: Optional[Dict[str, np.ndarray]] = None           # points (n, 3), tri (m, 3), uv (n, 2), on (n,)

    @property
    def name(self) -> str:
        return str(self.meta.get("name", ""))

    def with_chin(self) -> "Creature":
        """The same creature inside its second outline. Itself when the file has none."""
        if self.chin is None:
            return self
        return replace(self, skin=np.concatenate([self.skin[..., :3], self.chin[..., None]], 2))


def _numbers(given, base: Dict, what: str, bad) -> Dict:
    """`base` with the values of `given`; same keys, same shapes, finite numbers only."""
    if given is None:
        return json.loads(json.dumps(base))
    if not isinstance(given, dict) or set(given) - set(base):
        raise bad(f"unknown settings in {what!r}.")
    out = json.loads(json.dumps(base))
    for k, v in given.items():
        try:
            a, b = np.asarray(v, np.float64), np.asarray(base[k], np.float64)
        except (TypeError, ValueError, OverflowError):      # OverflowError: a whole number too large for a float
            a = np.zeros(0)
            b = np.asarray(base[k], np.float64)
        curve = b.ndim == 2                     # [places, values]: any number of points from 2 to 32
        ok = a.ndim == b.ndim and a.size and np.isfinite(a).all() and np.abs(a).max() <= 1e6
        ok = ok and ((a.shape[0] == 2 and 2 <= a.shape[1] <= 32 and (np.diff(a[0]) > 0).all()) if curve else a.shape == b.shape)
        if not ok:
            raise bad(f"wrong value for {what}.{k}.")
        out[k] = a.tolist()
    return out


def _clean(v) -> str:
    """A text of the file on one line, short, and without half characters that no report or JSON reply can carry."""
    t = str(v or "")[:2000].encode("utf-8", "replace").decode("utf-8")
    return " ".join("".join(c if c.isprintable() else " " for c in t).split())[:300]


def _read_meta(raw: np.ndarray, bad) -> Dict:
    """The text of a creature file, checked."""
    if raw.dtype != np.uint8 or raw.ndim != 1:
        raise bad("meta has the wrong type.")
    if raw.size > MAX_META:
        raise bad("its text is too long.")
    try:
        meta = json.loads(raw.tobytes().decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise bad("meta is not readable.") from exc
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise bad("not a creature file.")
    if meta.get("version") != VERSION:
        raise bad(f"made for version {str(meta.get('version'))[:20]!r} of the creature format; this pack reads version {VERSION}.")
    meta.update({k: _clean(meta[k]) for k in _TEXTS if k in meta})
    turn = meta.get("turn_ok_deg")
    if turn is not None and (isinstance(turn, bool) or not isinstance(turn, (int, float)) or not 0 <= turn <= 180):
        raise bad("turn_ok_deg must be a number from 0 to 180, or be left out.")
    meta["turn_ok_deg"] = None if turn is None else float(turn)
    meta["lips"], meta["inside"] = (_numbers(meta.get(k), b, k, bad) for k, b in (("lips", LIPS), ("inside", INSIDE)))
    if "draw" in meta:
        meta["draw"] = _numbers(meta["draw"], DRAW, "draw", bad)
        if not 0.1 <= meta["draw"]["depth"] <= 20:
            raise bad("draw.depth is out of range.")
    lips, ins = meta["lips"], meta["inside"]
    if not (0.05 <= ins["scale"] <= 64 and min(ins["rows"]) > 0 and 0 < lips["pivot"] < 1
            and lips["pucker"][0] > lips["pucker"][1] and lips["full"][0] >= 0 and min(lips["full"][1:]) > 0
            and 0 <= lips["carry"] <= 1):
        raise bad("a value in lips or inside is out of range.")
    return meta


def png_encode(rgba: np.ndarray, bits: int = 8) -> np.ndarray:
    """(h, w, 4) 0..1 -> PNG bytes as a uint8 array."""
    top, kind = (65535, np.uint16) if bits == 16 else (255, np.uint8)
    x = (np.clip(rgba, 0, 1) * top).round().astype(kind)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(x, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise CreatureError("bad_file", "the picture could not be written as PNG.")
    return np.frombuffer(buf.tobytes(), np.uint8)


def png_decode(raw: np.ndarray, what: str) -> np.ndarray:
    """PNG with alpha -> (h, w, 4) float32 0..1. The size is read from the header first, so a bomb is never unpacked."""
    b = raw.tobytes()
    if len(b) < 33 or b[:8] != b"\x89PNG\r\n\x1a\n" or b[12:16] != b"IHDR":
        raise CreatureError("bad_file", f"{what} in the creature file is not a PNG.")
    w, h, bits, kind = struct.unpack(">IIBB", b[16:26])
    if not (8 <= w <= MAX_SIDE and 8 <= h <= MAX_SIDE) or bits not in (8, 16) or kind != 6:
        raise CreatureError("bad_file", f"{what} in the creature file is {w} x {h}, {bits} bit, type {kind}; it must be an "
                                        f"RGBA PNG of 8 or 16 bit with sides from 8 to {MAX_SIDE}.")
    x = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    if x is None or x.shape != (h, w, 4):
        raise CreatureError("bad_file", f"{what} in the creature file is damaged.")
    return cv2.cvtColor(x, cv2.COLOR_BGRA2RGBA).astype(np.float32) / (65535 if x.dtype == np.uint16 else 255)


def load(path: str, vertices: int, head_sha256: str = "") -> Creature:
    """Reads and checks a creature file. vertices: of the head model in use; head_sha256: of its file, '' = not compared."""
    bad = lambda t: CreatureError("bad_file", f"{os.path.basename(path)}: {t}")                    # noqa: E731
    try:
        if os.path.getsize(path) > MAX_FILE:
            raise bad(f"larger than {MAX_FILE >> 20} MB.")
        with open(path, "rb") as fh:
            raw = fh.read(MAX_FILE + 1)
    except OSError as exc:
        raise CreatureError("missing", f"the creature file {os.path.basename(path)} cannot be read ({exc.strerror}).") from exc
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            info = z.infolist()
            names = [i.filename[:-4] if i.filename.endswith(".npy") else "?" + i.filename for i in info]
            if len(set(names)) != len(names) or set(names) - {*_REQUIRED, *_OPTIONAL, *_PARTS} or set(_REQUIRED) - set(names):
                raise bad("not a creature file (its parts are " + ", ".join(sorted(n[:40] for n in names)[:12]) + ").")
            if sum(i.file_size for i in info) > MAX_UNPACKED:
                raise bad(f"unpacks to more than {MAX_UNPACKED >> 20} MB.")
            for i in info:                      # the array header must not promise more than the file holds
                with z.open(i) as fh:
                    kind = np.lib.format.read_magic(fh)
                    head = np.lib.format.read_array_header_1_0 if kind == (1, 0) else np.lib.format.read_array_header_2_0
                    shape, _order, dtype = head(fh)
                if dtype.hasobject or math.prod(shape) * dtype.itemsize > i.file_size:
                    raise bad("an array in it is not plain numbers of the size it says.")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            d = {n: z[n] for n in names}
    except CreatureError:
        raise
    except Exception as exc:  # noqa: BLE001 - zip, header, checksum and pickle errors all mean the same to the user
        raise bad(f"damaged, or not a creature file ({type(exc).__name__}).") from exc
    for n in ("skin", *_OPTIONAL):
        if n in d and (d[n].dtype != np.uint8 or d[n].ndim != 1):
            raise bad(f"{n} has the wrong type.")
    meta = _read_meta(d["meta"], bad)
    if head_sha256 and meta.get("head_sha256") and meta["head_sha256"] != head_sha256:
        raise bad("made for another head model file.")
    for n, cols, most in (("offset", 3, 5.0), ("spread", 2 * COLUMNS, 4.0), ("uv", 2, 1.0)):
        a = d[n]
        if a.shape != (vertices, cols) or a.dtype.kind != "f":
            raise bad(f"{n} is {a.dtype} {a.shape}, expected numbers of shape ({vertices}, {cols}).")
        a = a.astype(np.float32)
        if not np.isfinite(a).all() or np.abs(a).max() > most:
            raise bad(f"{n} has values that are not finite or too large.")
        d[n] = a
    if (d["uv"][np.r_[UPPER, LOWER]] < 0).any():
        raise bad("the lips have no place in the skin picture.")
    parts = _read_parts(d, vertices, bad)
    ins = meta["inside"]
    pics = {n: png_decode(d[n], n) for n in ("skin", *_OPTIONAL) if n in d}
    if "mouth" in pics:
        h, w = pics["mouth"].shape[:2]
        up, low = (np.asarray(ins[k]) for k in ("upper_edge", "lower_edge"))
        if up[0, 0] != low[0, 0] or up[0, -1] != low[0, -1]:
            raise bad("the two lip edges of the mouth picture must start and end at the same places.")
        x = np.unique(np.r_[up[0], low[0]])
        if min(up.min(), low.min()) < 0 or x[-1] > w or max(up[1].max(), low[1].max()) > h \
                or (np.interp(x, *low) < np.interp(x, *up)).any():
            raise bad("the lip edges do not fit the mouth picture.")
    if "chin" in pics and pics["chin"].shape != pics["skin"].shape:
        raise bad("chin must be as large as the skin picture.")
    return Creature(meta, d["offset"], d["spread"], d["uv"], pics["skin"], pics.get("mouth"), hashlib.sha256(raw).hexdigest(),
                    pics["chin"][..., 3].copy() if "chin" in pics else None, parts)


def _read_parts(d: Dict, vertices: int, bad) -> Optional[Dict[str, np.ndarray]]:
    """The extra meshes of a creature file, checked. None when it has none."""
    have = [n for n in _PARTS if n in d]
    if not have:
        return None
    if len(have) != len(_PARTS):
        raise bad("its extra meshes are not complete.")
    p, tri, uv, on = (d[n] for n in _PARTS)
    n = len(p) if p.ndim == 2 else 0
    if not 3 <= n <= MAX_PARTS or p.shape != (n, 3) or uv.shape != (n, 2) or on.shape != (n,) or tri.ndim != 2 \
            or tri.shape[1] != 3 or not 1 <= len(tri) <= MAX_PARTS or p.dtype.kind + uv.dtype.kind != "ff" \
            or tri.dtype.kind not in "iu" or on.dtype.kind not in "iu":
        raise bad("its extra meshes have the wrong type or size.")
    p, uv = p.astype(np.float32), uv.astype(np.float32)
    if not (np.isfinite(p).all() and np.isfinite(uv).all()) or np.abs(p).max() > 5 or uv.min() < 0 or uv.max() > 1 \
            or tri.min() < 0 or tri.max() >= n or on.min() < 0 or on.max() >= vertices:
        raise bad("its extra meshes have values out of range.")
    on = on.astype(np.int64)
    if (d["uv"][on] < 0).any():
        raise bad("an extra mesh hangs on a vertex that is not drawn.")
    return {"points": p, "tri": tri.astype(np.int64), "uv": uv, "on": on}


def save(path: str, meta: Dict, offset, spread, uv, skin, mouth=None, bits: int = 8, chin=None, thumb=None,
         parts: Optional[Dict] = None) -> None:
    """Writes a creature file (over a temporary file, so a broken write leaves the old one) and reads it back. chin (h, w):
    the outline with the whole chin. thumb (h, w, 4): for the picker. parts: points, tri, uv, on, see the top."""
    d = {"meta": np.frombuffer(json.dumps({**meta, "format": FORMAT, "version": VERSION}).encode(), np.uint8),
         "offset": np.asarray(offset, np.float16), "spread": np.asarray(spread, np.float16),
         "uv": np.asarray(uv, np.float32), "skin": png_encode(skin, bits)}
    if mouth is not None:
        d["mouth"] = png_encode(mouth, bits)
    if chin is not None:
        chin = np.asarray(chin, np.float32)
        d["chin"] = png_encode(np.dstack([np.zeros((*chin.shape, 3), np.float32), chin]), bits)
    if thumb is not None:
        d["thumb"] = png_encode(thumb)
    if parts is not None:
        for n, kind in (("points", np.float16), ("tri", np.int32), ("uv", np.float32), ("on", np.int32)):
            d["part_" + n] = np.asarray(parts[n], kind)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **d)
        load(tmp, len(d["offset"]))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


_SEEN: Dict[Tuple, object] = {}                 # (path, head) -> (size, time, vertices), {meta, has_mouth} or CreatureError


def describe(path: str, head_sha256: str = "") -> Dict:
    """What the picker shows: {meta, has_mouth}. The file is checked by load(), as in a run, so a file that a run refuses is
    not offered. The answer is kept until the size or time of the file changes. The run alone can find a shape or an outline
    that draws nothing: that needs the head model."""
    try:
        st = os.stat(path)
    except OSError as exc:
        raise CreatureError("missing", f"the creature file {os.path.basename(path)} cannot be read ({exc.strerror}).") from exc
    key, sig = (path, head_sha256), (st.st_size, st.st_mtime_ns, VERTICES)
    if _SEEN.get(key, (None,))[0] != sig:
        try:
            c = load(path, VERTICES, head_sha256)
            found = {"meta": c.meta, "has_mouth": c.mouth is not None}
        except CreatureError as exc:
            if exc.code != "bad_file":          # not readable now, perhaps in a moment
                raise
            found = CreatureError(exc.code, str(exc).removeprefix("Face Guide GNM: "))      # without the pictures in its trace
        _SEEN[key] = sig, found
    found = _SEEN[key][1]
    if isinstance(found, CreatureError):
        raise CreatureError(found.code, str(found).removeprefix("Face Guide GNM: "))
    return found


def thumbnail(path: str, side: int = 256) -> bytes:
    """PNG (side x side) of the creature's own small picture, or of the skin inside its outline, on dark grey."""
    try:
        if os.path.getsize(path) > MAX_FILE:
            raise CreatureError("bad_file", f"{os.path.basename(path)}: larger than {MAX_FILE >> 20} MB.")
        with zipfile.ZipFile(path) as z:
            name = "thumb.npy" if "thumb.npy" in z.namelist() else "skin.npy"
            if z.getinfo(name).file_size > MAX_UNPACKED:
                raise CreatureError("bad_file", f"{os.path.basename(path)}: its picture is too large.")
            raw = np.load(io.BytesIO(z.read(name)), allow_pickle=False)
        if raw.dtype != np.uint8 or raw.ndim != 1:
            raise CreatureError("bad_file", f"{os.path.basename(path)}: skin has the wrong type.")
        x = png_decode(raw, "skin")
    except CreatureError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise CreatureError("bad_file", f"{os.path.basename(path)}: damaged ({type(exc).__name__}).") from exc
    ys, xs = np.nonzero(x[..., 3] > .02)
    if len(ys):
        x = x[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = x.shape[:2]
    k = side / max(h, w)
    size = max(1, round(w * k)), max(1, round(h * k))
    x = cv2.resize(np.concatenate([x[..., :3] * x[..., 3:], x[..., 3:]], 2), size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    out = np.full((side, side, 3), .13, np.float32)
    a, b = (side - size[1]) // 2, (side - size[0]) // 2
    out[a:a + size[1], b:b + size[0]] = x[..., :3] + .13 * (1 - x[..., 3:])
    ok, buf = cv2.imencode(".png", (np.clip(out[..., ::-1], 0, 1) * 255).round().astype(np.uint8))
    if not ok:
        raise CreatureError("bad_file", "the thumbnail could not be written.")
    return buf.tobytes()


_HASHES: Dict[str, Tuple[Tuple[int, int], str]] = {}


def file_hash(path: str) -> str:
    """SHA-256 of the file; read again only after its size or time changed."""
    st = os.stat(path)
    sig = st.st_size, st.st_mtime_ns
    if _HASHES.get(path, (None,))[0] != sig:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for part in iter(lambda: fh.read(1 << 20), b""):
                h.update(part)
        _HASHES[path] = sig, h.hexdigest()
    return _HASHES[path][1]


# ── where they are ──────────────────────────────────────────────────────────────────────────────────────────────────
def user_dir() -> str:
    """The user's own creatures: outside the pack, so an update cannot delete them. Not created here."""
    d = os.environ.get("C2C_CREATURES_DIR", "").strip()
    if d:
        return d
    try:
        import folder_paths
        return os.path.join(folder_paths.get_user_directory(), "default", "c2c", "creatures")
    except Exception:  # noqa: BLE001 - outside ComfyUI
        return ""


def shipped_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "creatures")


def available() -> Dict[str, str]:
    """id -> path: 'c2c:<file>' for shipped ones, 'user:<file>' for the user's own."""
    out = {}
    for kind, d in (("c2c", shipped_dir()), ("user", user_dir())):
        if d and os.path.isdir(d):
            for n in sorted(os.listdir(d)):
                if n.lower().endswith(".npz") and re.fullmatch(r"[\w .\-]{1,80}", n[:-4]):
                    out[f"{kind}:{n[:-4]}"] = os.path.join(d, n)
    return out


def find(name: str) -> str:
    """The file of a creature. There is no fallback: a missing creature stops the run."""
    have = available()
    if isinstance(name, str) and name in have:
        return have[name]
    raise CreatureError("missing", f"creature {str(name)[:80]!r} is not on this machine. Available: "
                        + (", ".join(have) or "none") + f". Put its .npz file into {user_dir() or 'the creatures folder'}, "
                        "or choose another creature.")


# ── corrections made by hand ────────────────────────────────────────────────────────────────────────────────────────
def parse_keys(text, frames: int, width: Optional[int] = None) -> Dict[int, Dict]:
    """creature_keys: {"46": {"ends": [left x, right x], "pucker": 0..1, "jaw": px}}, in pixels of the clip.
    ends: where the opening ends on the plate; jaw: dark gap between the rows of teeth (-1 = touching). width: of the clip, to
    refuse ends that lie outside the picture. An entry "width": N says that the numbers were written on a picture N px wide (the
    same framing, another size); ends and jaw are then scaled to the clip."""
    if not str(text or "").strip():
        return {}
    bad = lambda t: CreatureError("bad_keys", "creature_keys: " + t)                               # noqa: E731
    try:
        d = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise bad(f"not valid JSON ({exc}).") from exc
    if not isinstance(d, dict):
        raise bad('write {"frame": {...}}.')
    out = {}
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e5       # nan, inf and huge: no  # noqa: E731
    scale = 1.0
    if "width" in d:
        made = d.pop("width")
        if not num(made) or made < 16:
            raise bad("width must be the width in pixels of the picture the numbers were written on.")
        scale = width / made if width else 1.0
    for k, v in d.items():
        if not re.fullmatch(r"\d{1,7}", k) or not isinstance(v, dict) or set(v) - {"ends", "pucker", "jaw"}:
            raise bad(f"{k[:20]!r} must be a frame number with ends, pucker or jaw.")
        e = v.get("ends")
        if "ends" in v and not (isinstance(e, list) and len(e) == 2 and all(map(num, e)) and e[1] - e[0] >= 1):
            raise bad(f"ends of frame {k} must be [left x, right x].")
        if scale != 1.0:
            v = dict(v)
            if e:
                e = v["ends"] = [x * scale for x in e]
            if num(v.get("jaw")) and v["jaw"] > 0:
                v["jaw"] = v["jaw"] * scale
        if e and width is not None and (e[1] <= 0 or e[0] >= width):
            raise bad(f"ends of frame {k} are {e[0]:g} and {e[1]:g}, outside the picture ({width} px wide). Write them in pixels "
                      "of this clip.")
        if not all(num(v[n]) for n in ("pucker", "jaw") if n in v) or not 0 <= v.get("pucker", 0) <= 1:
            raise bad(f"a number of frame {k} is wrong.")
        if int(k) < frames:
            out[int(k)] = v
    return out


# ── sliders ─────────────────────────────────────────────────────────────────────────────────────────────────────────
# Python owns this list; the panel reads it from GET /c2c/gnm/creatures. Ears and fangs are not in it: this slice cannot
# draw them, and a slider that does nothing would be a lie.
SLIDERS = (("muzzle_forward", "Muzzle forward"), ("muzzle_width", "Muzzle width"), ("mouth_width", "Mouth width"),
           ("upper_lip", "Upper lip"), ("lower_lip", "Lower lip"), ("brow", "Brow"), ("nose_length", "Nose length"),
           ("nose_width", "Nose width"), ("chin", "Chin"), ("jaw_width", "Jaw width"))


def slider_list() -> List[Dict]:
    return [{"key": k, "label": n, "min": -1.0, "max": 1.0, "step": 0.02, "default": 0.0} for k, n in SLIDERS]


def parse_adjust(text) -> Dict[str, float]:
    """creature_adjust: {"muzzle_width": 0.3}, each value -1..1; zeros are left out."""
    if not str(text or "").strip():
        return {}
    bad = lambda t: CreatureError("bad_adjust", "creature_adjust: " + t)                           # noqa: E731
    try:
        d = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise bad(f"not valid JSON ({exc}).") from exc
    known = [k for k, _ in SLIDERS]
    if not isinstance(d, dict):
        raise bad('write {"slider": value}.')
    for k, v in d.items():
        if k not in known:
            raise bad(f"there is no slider {k[:40]!r}. Sliders: {', '.join(known)}.")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not -1 <= v <= 1:
            raise bad(f"{k} must be a number from -1 to 1.")
    return {k: float(d[k]) for k in known if d.get(k)}


def slider_offset(head: HeadModel, adjust: Dict[str, float]) -> np.ndarray:
    """(V, 3) in the axes of the head joint, in eye distances: smooth bumps round the places of the head model's own face."""
    v = head.template.numpy()
    out = np.zeros_like(v)
    if not adjust:
        return out
    E = float(np.linalg.norm(v[head.group("left_eye")].mean(0) - v[head.group("right_eye")].mean(0)))
    lips = v[np.r_[UPPER, LOWER]]
    M = lips.mean(0)
    p = (v - M) / E                                                     # x to the side, y up, z forward; mouth at 0
    half = float(np.ptp(lips[:, 0])) / 2 / E
    nose = p[head.group("nose_region")]
    tip = nose[nose[:, 2].argmax()] if len(nose) else np.float32([0, .6, .3])
    x, y = p[:, 0], p[:, 1]
    front = _step((p[:, 2] + 1.0) / .5)                                 # not the back of the head
    bump = lambda cx, cy, sx, sy: np.exp(-((x - cx) / sx) ** 2 - ((y - cy) / sy) ** 2) * front      # noqa: E731
    lobe = lambda d: np.where(d > 0, d * np.exp(1 - np.maximum(d, 0)), 0)       # 0 on the lip line, 1 at d = 1    # noqa: E731
    brows = p[head.group("left_brow_region", "right_brow_region") if "left_brow_region" in head.groups else head.group("left_eye")]
    by = float(brows[:, 1].mean())
    # key: (axis, amount). Amounts are where the lips still carry the opening and no new triangles turn over (measured).
    f = {"muzzle_forward": [(2, .22 * bump(0, 0, .75, .55))],
         "muzzle_width": [(0, .30 * x * bump(0, 0, .80, .60))],
         "mouth_width": [(0, .28 * x * bump(0, 0, 2.2 * half, .30))],
         "upper_lip": [(1, .045 * lobe(y / .16) * bump(0, 0, 1.6 * half, 9)), (2, .06 * lobe(y / .16) * bump(0, 0, 1.6 * half, 9))],
         "lower_lip": [(1, -.04 * lobe(-y / .18) * bump(0, 0, 1.6 * half, 9)), (2, .06 * lobe(-y / .18) * bump(0, 0, 1.6 * half, 9))],
         "brow": [(2, .16 * np.exp(-(np.maximum(np.abs(x) - .35, 0) / .3) ** 2 - ((y - by) / .18) ** 2) * front)],
         "nose_length": [(2, .20 * bump(tip[0], tip[1], .25, .25)), (1, -.08 * bump(tip[0], tip[1], .25, .25))],
         "nose_width": [(0, .45 * x * bump(0, tip[1], .38, .24))],
         "chin": [(1, -.12 * bump(0, -.55, .45, .28)), (2, .06 * bump(0, -.55, .45, .28))],
         "jaw_width": [(0, .17 * x * (1 - np.exp(-(x / .4) ** 2)) * np.exp(-((y + .45) / .45) ** 2) * front)]}
    for k, a in adjust.items():
        for axis, w in f[k]:
            out[:, axis] += (a * w).astype(out.dtype)
    return out


# ── geometry ────────────────────────────────────────────────────────────────────────────────────────────────────────
class Camera(NamedTuple):
    fx: float
    fy: float
    cx: float
    cy: float

    def project(self, v: np.ndarray) -> np.ndarray:
        return v[..., :2] / v[..., 2:] * np.float32([self.fx, self.fy]) + np.float32([self.cx, self.cy])


@dataclass
class Shape:
    """The creature on one frame. Pixels are those of the clip."""
    v: np.ndarray                               # (n, 3) camera space, the vertices of Bound.ids, then the extra meshes
    px: float                                   # clip pixels per reference pixel
    axis: np.ndarray                            # (2,) along the mouth
    down: np.ndarray                            # (2,) from the upper to the lower lip
    along: np.ndarray                           # (29,) where each wanted opening lies, along `axis`
    want: np.ndarray                            # (29,) px
    got: np.ndarray                             # (29,) px, read back from the finished shape at the same places
    miss: float                                 # px, largest error at the creature's own 29 lip columns
    pucker: float                               # 0 = as wide as at rest, 1 = a full "oo"
    keyed: bool                                 # the ends of the opening come from a hand correction
    folds: int                                  # triangles near the mouth turned over by the lips and the corners
    own_folds: int                              # and by the creature's shape alone (creases of its lips)
    rel: np.ndarray = None                      # (29,) `along` with the actor's corners at 0 and 1

    @property
    def opening(self) -> float:
        return float(self.want.max())


class Mouth(NamedTuple):
    """The opening of one moment without its place in the picture: for a mouth that is drawn on another frame's head."""
    rel: np.ndarray                             # (29,) Shape.rel
    want: np.ndarray                            # (29,) reference px
    pucker: float


def mix_mouths(m: List[Tuple[float, Mouth]]) -> Mouth:
    """Weighted mean of a few moments; weights add up to 1 and may be below 0. The mean of closed mouths is closed."""
    want = np.maximum(sum(w * x.want for w, x in m), 0)
    open_ = [(max(w, 0) * float(x.want.max()), x) for w, x in m]        # only an open mouth says where its opening ends
    total = sum(w for w, _ in open_)
    rel = sum(w * x.rel for w, x in open_) / total if total > 0 else m[0][1].rel
    return Mouth(rel, want, float(np.clip(sum(w * x.pucker for w, x in m), 0, 1)))


def ends_on_mouth(v: np.ndarray, cam: Camera, ends) -> bool:
    """Do hand-made ends lie on the actor's mouth, or less than a quarter of its width beside it? v: the actor's mesh."""
    x = cam.project(v[np.r_[UPPER, LOWER]])[:, 0]
    room = float(np.ptp(x)) / 4
    return bool(x.min() - room <= ends[0] and ends[1] <= x.max() + room)


def _step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _down(p: np.ndarray) -> np.ndarray:
    """Unit normal of the mouth-corner axis, pointing down the face. p (29, 2)."""
    x = p[COLUMNS - 2] - p[1]
    n = np.array([-x[1], x[0]], np.float32) / max(float(np.linalg.norm(x)), 1e-6)
    return n


def idle_sliders(c: Creature, head: HeadModel, adjust: Dict[str, float]) -> List[str]:
    """The sliders in use that move nothing inside this creature's own outline (less than 1 % of the eye distance)."""
    h, w = c.skin.shape[:2]
    xy = np.clip((c.uv * (w, h)).astype(int), 0, (w - 1, h - 1))
    seen = (c.uv >= 0).all(1) & (c.skin[xy[:, 1], xy[:, 0], 3] > .1)
    edge = drawn_edge(c, head)
    return [k for k, v in adjust.items() if not (np.abs(slider_offset(head, {k: v}) * edge)[seen] > .01).any()]


def drawn_edge(c: Creature, head: HeadModel) -> np.ndarray:
    """(V, 1) 1 on the creature, 0 at the rim of its drawn vertices, so a slider never tears the rim from the rest."""
    drawn = (c.uv >= 0).all(1)
    tri = head.triangles.numpy()
    w = drawn.astype(np.float32)
    for _ in range(6):                          # rings of triangles
        low = w[tri].min(1)
        near = np.ones(len(w), np.float32)
        for k in range(3):
            np.minimum.at(near, tri[:, k], low)
        near[np.r_[UPPER, LOWER]] = 1.0         # the lip line is a hole in the mesh, not its rim
        w = np.minimum(w, .5 * (w + near))
    return w[:, None]


class Bound:
    """A creature put on one actor (one identity)."""

    def __init__(self, c: Creature, head: HeadModel, identity: np.ndarray, strength: float = 1.0,
                 adjust: Optional[Dict[str, float]] = None):
        self.creature = c
        base = head.template.numpy() + np.einsum("i,inc->nc", np.asarray(identity, np.float32), head.id_basis.numpy())
        eyes = [head.group(g) for g in ("left_eye", "right_eye")]
        if not all(e.any() for e in eyes):
            raise CreatureError("bad_head", "the head model has no eyes; a creature cannot be sized.")
        self.eye = float(np.linalg.norm(base[eyes[0]].mean(0) - base[eyes[1]].mean(0)))
        self.eye_ids = np.flatnonzero(eyes[0] | eyes[1])
        self.rest_width = base[UPPER[-1]] - base[UPPER[0]]
        self.base = base
        drawn = (c.uv >= 0).all(1)
        ring = np.zeros(len(drawn), bool)
        ring[np.r_[UPPER, LOWER]] = True
        tri = head.triangles.numpy()
        tri = tri[drawn[tri].all(1) & ~ring[tri].all(1)]
        self.ids = np.flatnonzero(drawn)
        new = np.full(len(drawn), -1)
        new[self.ids] = np.arange(len(self.ids))
        self.tri = new[tri]
        self.up, self.lo = new[UPPER], new[LOWER]
        self.offset = c.offset[self.ids] * float(strength) * self.eye
        if adjust:
            self.offset = self.offset + (slider_offset(head, adjust) * drawn_edge(c, head))[self.ids] * self.eye
        self.spread = c.spread[self.ids]
        self.uv = c.uv[self.ids]
        self.near = (np.abs(self.spread).sum(1) > 0.05)[self.tri].all(1)            # triangles the lips move
        if not self.near.any():
            raise CreatureError("bad_file", f"creature {c.name!r}: its lips move no skin (spread is empty round the mouth).")
        nose = head.group("nose_region")[self.ids]
        self.nose = np.flatnonzero(nose)
        self.draw_tri, self.draw_uv, self.hang = self.tri, self.uv, None        # with the extra meshes, for the drawing
        if c.parts is not None:
            self.hang = new[c.parts["on"]]
            self.hung = c.parts["points"] * (self.eye * min(max(float(strength), 0.0), 1.5))
            self.draw_tri = np.r_[self.tri, c.parts["tri"] + len(self.ids)]
            self.draw_uv = np.r_[self.uv, c.parts["uv"]]
        self.deep = "draw" in c.meta            # a snout: what lies behind the open lips is hidden by the mouth
        self.depth = float(c.meta.get("draw", DRAW)["depth"])
        self.chain: List[int] = []
        j = head.joint_names.index("head") if "head" in head.joint_names else head.num_joints - 1
        while j >= 0:
            self.chain.insert(0, j)
            j = head.parents[j]

    def head_rotation(self, rot: np.ndarray) -> np.ndarray:
        """World rotation of the head joint from the local ones (J, 3, 3)."""
        R = np.eye(3, dtype=np.float32)
        for j in self.chain:
            R = R @ rot[j]
        return R

    def _carried(self, v: np.ndarray, R: np.ndarray, share: float) -> np.ndarray:
        """What to add so that the skin round the lips moves with the actor's lip line instead of with its own vertices."""
        steady = (v[self.eye_ids] @ R - self.base[self.eye_ids]).mean(0)
        moved = lambda i: v[i] @ R - self.base[i] - steady                                          # noqa: E731
        own = self.spread.sum(1, keepdims=True)
        return ((self.spread @ moved(np.r_[UPPER, LOWER]) - own * moved(self.ids)) * share @ R.T).astype(v.dtype)

    def shape(self, v: np.ndarray, rot: np.ndarray, cam: Camera, is_open: bool, key: Optional[Dict] = None,
              rounds: int = 16, given: Optional[Mouth] = None) -> Shape:
        """v (V, 3): the actor's mesh of this frame in camera space, its lips already on the measured opening.
        given: the opening comes from here instead (a mouth of another moment on this head)."""
        L, key = self.creature.meta["lips"], key or {}
        R, f = self.head_rotation(rot), np.array([cam.fx, cam.fy], np.float32)
        z = float(v[self.eye_ids, 2].mean())
        s = self.eye * cam.fx / z / REF
        pu, pl = cam.project(v[UPPER]), cam.project(v[LOWER])
        mid = (pu + pl) / 2
        n = _down(mid)
        ax = np.array([n[1], -n[0]], np.float32)
        g = np.maximum(((pl - pu) * n).sum(1), 0) if is_open else np.zeros(COLUMNS, np.float32)
        g[[0, -1]] = 0
        along = mid @ ax
        corners = along[0], max(along[-1] - along[0], 1e-6)
        rest = max(float(np.linalg.norm((R @ self.rest_width)[:2] * f / z)), 1e-6)
        a, b = L["pucker"]
        pucker = float(_step((a - np.linalg.norm(pu[-1] - pu[0]) / rest) / (a - b)))
        pucker = float(key.get("pucker", pucker))
        ends = key.get("ends") if g.max() > 0 else None
        if ends is not None:                    # the opening of a narrow mouth, as wide as it is on the plate
            order = np.argsort(mid[:, 0])
            l, r = (float(np.interp(e, mid[order, 0], along[order])) for e in ends)
            u = np.linspace(-1, 1, COLUMNS)
            g = (g.max() * np.maximum(1 - np.abs(u) ** 2.2, 0) ** 0.9).astype(np.float32)
            along = (l + r) / 2 + u * (r - l) / 2
        if given is not None:
            pucker, ends = given.pucker, None
            g = (given.want * s).astype(np.float32)
            along = (along[0] + given.rel * (along[-1] - along[0])).astype(np.float32)
        x = v[self.ids] + self.offset @ R.T
        if L["carry"] > 0:
            x = x + self._carried(v, R, L["carry"])
        q = cam.project(x)
        centre = (q[self.up] + q[self.lo]) / 2
        t = centre @ ax
        t = (t - t[0]) / (t[-1] - t[0])
        c0 = L["pivot"]
        come = np.where(t < c0, L["narrow"][0] * (1 - t / c0), -L["narrow"][1] * (t - c0) / (1 - c0)) * pucker * s
        if ends is None and given is None and g.max() > 0:        # a wider mouth: the opening goes part of the way to the creature's corners
            l, r = (float(centre[i] @ ax + come[i]) for i in (0, -1))
            l, r = along[0] + L["reach"] * (l - along[0]), along[-1] + L["reach"] * (r - along[-1])
            along = l + (along - along[0]) / (along[-1] - along[0]) * (r - l)
        plain = q
        push = come[:, None] * ax
        x[:, :2] += (self.spread @ np.concatenate([push, push])).astype(np.float32) * x[:, 2:] / f
        for _ in range(rounds):
            q = cam.project(x)
            centre = (q[self.up] + q[self.lo]) / 2
            m = _down(centre)
            w = np.interp(centre @ ax, along, g, left=0, right=0)
            w[[0, -1]] = 0
            e = w[:, None] * m - (q[self.lo] - q[self.up])
            if g.max() > 0:                     # an open lip may slide along the mouth, a closed one may not
                straight = (e * m).sum(1, keepdims=True) * m
                e = straight + (e - straight) * np.maximum(0, 1 - w[:, None] / (12 * s))
            if np.abs(e).max() < .02:           # px; usually after 5 rounds, longer where the opening ends steeply
                break
            push = np.concatenate([-L["up"] * e, (1 - L["up"]) * e])
            x[:, :2] += (self.spread @ push).astype(np.float32) * x[:, 2:] / f
        push, high, wide = (k * s for k in L["full"])
        if push > 0 and pucker > 0:             # an "oo" makes the lower lip tall and round; the opening itself does not move
            q = cam.project(x)
            line, m = q[self.lo], _down((q[self.up] + q[self.lo]) / 2)
            order, at = np.argsort(line @ ax), q @ ax
            below = q @ m - np.interp(at, (line @ ax)[order], (line @ m)[order])
            near = np.exp(-((at - (along[0] + along[-1]) / 2) / wide) ** 4)
            more = push * pucker * near * _step(below / high) * (1 - _step(below / high / 2.1 - 1))
            x[:, :2] += (more[:, None] * m).astype(np.float32) * x[:, 2:] / f
        if g.max() <= 0:                        # closed is closed: the same points, not nearly the same
            x[self.lo] = x[self.up]
        q = cam.project(x)
        centre = (q[self.up] + q[self.lo]) / 2
        here = ((q[self.lo] - q[self.up]) * _down(centre)).sum(1)
        w = np.interp(centre @ ax, along, g, left=0, right=0)
        w[[0, -1]] = 0
        got = np.interp(along, centre @ ax, here)
        folds = self.folds(q, plain, s), self.folds(plain, cam.project(v[self.ids]), s)
        if self.hang is not None:
            x = np.concatenate([x, (x[self.hang] + self.hung @ R.T).astype(x.dtype)])
        return Shape(x, s, ax, n, along, g, got, float(np.abs(here - w).max()), pucker, ends is not None,
                     *folds, (along - corners[0]) / corners[1])

    def folds(self, q: np.ndarray, before: np.ndarray, s: float) -> int:
        """Triangles near the mouth that face the camera with the points `before` and are turned over with q."""
        def area(p):
            a, b, c = (p[self.tri[self.near, i]] for i in range(3))
            return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        h, c = area(before), area(q)
        sign = np.sign(h.sum())
        return int(((h * sign > 0.5 * s * s) & (c * sign < -0.5 * s * s)).sum())


# ── what the plate shows inside the mouth ───────────────────────────────────────────────────────────────────────────
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
SKIN = 0.26                                     # nose brightness of the one clip the numbers below were set on
BRIGHT = (0.18, 0.225)                          # inside of the mouth: no teeth seen at the first, teeth at the second


class Inside(NamedTuple):
    bright: float                               # brightness of the open mouth, nan = closed
    skin: float                                 # brightness of the nose
    profile: Optional[Tuple[np.ndarray, np.ndarray]]    # (depth, columns) brightness below the upper lip, (columns,) height


def look_inside(frame: np.ndarray, v: np.ndarray, cam: Camera, s: float, is_open: bool, nose: np.ndarray) -> Inside:
    """frame (H, W, 3) 0..1; v: the ACTOR's mesh. Only the mouth is read."""
    H, W = frame.shape[:2]
    p = cam.project(v[nose]).round().astype(int)
    p = p[(p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)]
    skin = float(np.median(frame[p[:, 1], p[:, 0]] @ LUMA)) if len(p) else float("nan")
    pu, pl = cam.project(v[UPPER]), cam.project(v[LOWER])
    n = _down((pu + pl) / 2)
    ax = np.array([n[1], -n[0]], np.float32)
    if not is_open or ((pl - pu) * n).sum(1).max() < 4 * s:
        return Inside(float("nan"), skin, None)
    both = np.r_[pu, pl]
    x0, y0 = np.maximum(np.floor(both.min(0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(both.max(0)).astype(int) + 3, (W, H))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return Inside(float("nan"), skin, None)
    y = (frame[y0:y1, x0:x1] @ LUMA).astype(np.float32)
    m = np.zeros(y.shape, np.uint8)
    cv2.fillPoly(m, [(np.r_[pu[4:25], pl[4:25][::-1]] - (x0, y0)).round().astype(np.int32)], 1)
    bright = float(np.percentile(y[m > 0], 85)) if m.any() else float("nan")
    place = np.linspace(0, 1, 121)[52:87]
    tu, tl = (pu - pu[0]) @ ax, (pl - pu[0]) @ ax
    q = place * tu[-1]
    u, low = np.interp(q, tu, (pu - pu[0]) @ n), np.interp(q, tl, (pl - pu[0]) @ n)
    d = np.arange(0, 141) * s
    at = pu[0] + q[None, :, None] * ax + (u[None] + d[:, None])[..., None] * n - (x0, y0)
    y = cv2.remap(y, at[..., 0].astype(np.float32), at[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE)
    return Inside(bright, skin, (y, (low - u) / s))


def read_teeth(p: Tuple[np.ndarray, np.ndarray], k: float) -> Tuple[float, float, float]:
    """(upper cutting edge, top of the lower teeth, contrast of the dark gap), the first two in reference px below the
    upper lip, nan = not seen. k: brightness factor to the clip the limits were set on."""
    y, height = p
    out = []
    for c in range(2, y.shape[1] - 2, 2):
        h = height[c]
        if h < 14:
            continue
        a = np.convolve(np.pad(y[:, c - 2:c + 3].mean(1) * k, 2, "edge"), [.1, .2, .4, .2, .1], "valid")[:int(h) + 1]
        n = len(a)
        top = 2 + int(a[2:min(n - 2, 34)].argmax())
        best = None
        for m in range(top + 3, n - 6):         # the deepest valley between the upper teeth and something bright below
            lo = float(a[m + 1:].max())
            d = min(a[top], lo) - a[m]
            if best is None or d > best[0]:
                best = (d, m, lo)
        if best is None or a[top] < 0.14:
            out.append((np.nan, np.nan, 0.0))
            continue
        d, m, lo = best
        i = j = m
        while i > top and a[i] < (a[top] + a[m]) / 2:
            i -= 1
        while j < n - 1 and a[j] < (lo + a[m]) / 2:
            j += 1
        out.append((i + .5, j - .5, d))
    if not out or np.isnan([o[0] for o in out]).all():
        return float("nan"), float("nan"), 0.0
    return tuple(float(np.nanmedian([o[i] for o in out])) for i in range(3))


@dataclass
class Plan:
    """Everything about the clip that is decided before drawing. One entry per frame."""
    open: np.ndarray                            # bool
    keys: Dict[int, Dict] = field(default_factory=dict)
    light: np.ndarray = None                    # 0 = a dark mouth on the plate, 1 = teeth seen
    jaw: np.ndarray = None                      # reference px, gap between the rows (-1 = touching)
    blur: np.ndarray = None                     # bool: lips so fast that the frame is drawn as a short exposure
    unsure: List[int] = field(default_factory=list)     # open, teeth seen, but whether they touch could not be read
    narrow: List[int] = field(default_factory=list)     # narrow "oo" (or right beside one) without a hand correction: may
    #                                                     be drawn too wide
    off: List[int] = field(default_factory=list)        # hand-made ends beside the mouth, not used


def shots(frames: int, cuts: Sequence[int]) -> np.ndarray:
    """(T,) number of the shot of every frame. cuts: first frames of new shots."""
    return np.searchsorted(np.sort(np.asarray(cuts, int)), np.arange(frames), side="right")


def plan(is_open: np.ndarray, drawn: np.ndarray, opening: np.ndarray, pucker: np.ndarray, px: np.ndarray,
         inside: List[Optional[Inside]], keys: Dict[int, Dict], cuts: Sequence[int] = ()) -> Plan:
    """opening (T,) px of the clip, pucker (T,), px (T,) clip px per reference px (nan where not drawn). cuts: first frames
    of new shots; nothing is mixed across them."""
    T = len(is_open)
    shot = shots(T, cuts)
    keys = {t: dict(k) for t, k in keys.items()}
    want = is_open & drawn & (pucker > 0.5)
    ends = sorted(t for t in keys if "ends" in keys[t])
    for a, b in zip(ends[:-1], ends[1:]):       # between two corrected frames of the same narrow mouth
        if b - a > 1 and shot[a] == shot[b] and want[a + 1:b].all():
            for t in range(a + 1, b):
                w = (t - a) / (b - a)
                keys.setdefault(t, {})["ends"] = [(1 - w) * x + w * y for x, y in zip(keys[a]["ends"], keys[b]["ends"])]
    skin = [i.skin for i in inside if i is not None and np.isfinite(i.skin)]
    k = SKIN / max(float(np.median(skin)), 1e-3) if skin else 1.0
    bright = np.array([np.nan if i is None else i.bright for i in inside], np.float64) * k
    light = _step((np.nan_to_num(bright) - BRIGHT[0]) / (BRIGHT[1] - BRIGHT[0]))
    jaw, unsure = np.full(T, -1.0), []
    for t, i in enumerate(inside):
        if i is None or i.profile is None:
            continue
        up, low, con = read_teeth(i.profile, k)
        if np.isfinite(up):
            jaw[t] = -1 + 1.5 * max(0.0, low - up - 8) * _step((con - .05) / .09)
        if light[t] > .5 and (not np.isfinite(up) or con < .012) and "jaw" not in keys.get(t, ()):
            unsure.append(t)
    for t, c in keys.items():
        if "jaw" in c and np.isfinite(px[t]):
            jaw[t] = c["jaw"] / px[t]
    blur = np.zeros(T, bool)
    for t in range(1, T - 1):
        if drawn[t - 1:t + 2].all() and shot[t - 1] == shot[t + 1]:
            o = opening[t - 1:t + 2] / px[t]
            blur[t] = abs(o[2] - o[0]) / 2 > 16 and o[1] > 8 and np.abs(np.diff(pucker[t - 1:t + 2])).max() < .2
    free = np.array([t not in keys or "ends" not in keys[t] for t in range(T)])
    todo = want & free                          # the frame before and after such a mouth is often narrow on the plate too
    beside = np.r_[todo[1:], False] | np.r_[False, todo[:-1]]
    return Plan(is_open, keys, light, jaw, blur, unsure, np.flatnonzero(todo | beside & free & is_open & drawn).tolist())
