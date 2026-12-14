"""Video in, mask out: find the subject, name it, track it, keep the masks (L9.519 S1; helper, not a node).

WHO CALLS WHAT. Model work runs inside a ComfyUI prompt (the node), never in a route. Nothing loads on import, on
opening the window, or through a route.

1. The node, Run without the window
     auto_on(image, target_mask, pose_keypoint, find)      True only with an image, no wired mask, no wired pose and
                                                           find other than "Off". Wired inputs never start a model.
     auto_run(image, find_mode="Auto", words="") -> Auto   .masks [n,h,w] float32 at the image's size (subject_mask)
                                                           .subject {id, label, is}     .objects = the chips
                                                           .pin "body" | "middle" | "feet"     .status = one line for
                                                           the node     .report = dict for the report output
     fingerprint(kwargs of IS_CHANGED)                     "" unless auto work is on, then the model files Auto takes
2. The node, a job of the open window: edit_json {"probe":1, "do":..., "key":..., ...}
     store(image)                                          do = "plate": needs the image, writes the clip store;
                                                           {"ok": true, ...} as GET clip below
     job({"do": "find",  "key": K, "words": "", "finder": "auto"})           -> find()
     job({"do": "click", "key": K, "object": OBJ, "frame": F, "model": M})   -> cut()
     job({"do": "track", "key": K, "objects": [OBJ, ...], "model": M})       -> {"tracks": [track(), ...]}
     They need no image, so the prompt can leave the links out. Every answer is {"ok": true, ...} or
     {"ok": false, "code", "error", "fix": [{"id", "label", "size_mb"}]}; a fix id goes to POST
     /c2c/body_resize/models/get. Codes: no_finder, finder_failed, words, no_tracker, nothing_found, clip_gone,
     bad_request, low_memory, failed. ComfyUI's own Cancel goes through as its exception; the frames finished until then
     stay in the store.
3. The browser
     GET  /c2c/body_resize/clip?key=K                {"ok", "key", "n", "w", "h", "pw", "ph", "full"}
     POST /c2c/body_resize/masks {"key", "objects": [OBJ, ...], "model": M}
                                                     {"ok", "masks": {"1": {"id": MID, "known": [[0,57]], "empty":
                                                      [[50,53]]}}}: MID of each subject, also before its first track, and
                                                     the frames stored under it. Ask again during a track: the timeline
                                                     bar can grow while it runs. Loads no model
     GET  /c2c/body_resize/mask?key=K&masks=MID&frame=40     the mask as a grey PNG, pw x ph; 404 while it is not known
     All errors: {"ok": false, "code", "error"}.
     Pictures of the clip: core /view (see _body_clip_store). Models: see _body_models.

MID, 32 hex digits, names the masks by what made them: clip + model file + marks ("keys"). cut() and track() return it as
"masks". The subject's number is not part of it, so masks never change under a window: another window, a new search (find()
always counts from 1) or an Auto Run with other marks writes under another MID. Changed marks or another model = another MID,
which has no masks until it is clicked or tracked; the old marks still have theirs. When a new search goes beside subjects
that are already there, the window gives the new ones free numbers: "id" must differ only inside one track job.

OBJ has the form of the saved edit's find.objects (design section 7): {"id": 1, "label": "Bird", "is": "bird",
"keys": {"40": {"boxes": [{"box": [x0,y0,x1,y1], "label": 1}], "points": [{"x","y","label": 1|0}]}}}, all 0..1. Other
fields are ignored. A frame with a box or a + marks the subject on its own; a - beside them keeps a part out. A frame
with only - points CUTS FROM THE TRACKED MASK: it takes the part under each - out of the mask that frame has from the
other marks, and the track carries that to both sides up to the next marked frame. "click" shows it at once; when those other
marks are not tracked yet, it tracks them first. Several such frames are cut one after the other, by their "turn"
("keys": {"70": {"points": [...], "turn": 2}}, a whole number, without it 0), then by frame number: give each new cut a
higher turn than the last, and it works on the picture the user saw. Each cut is one more pass over the clip; passes
already in the store are not done again. A + added to such a frame makes it a frame that marks the subject on its own.
A subject with no box and no + anywhere, or a cut on a frame where it has no mask, is bad_request. find() adds "chip": {"score", "word", "sure", "frame", "box", "cut_off"}; leave "chip" out of the
saved edit.
  label  Person / Bird / Snake / Creature, or the typed word; look-alikes get a letter: Bird A, Bird B
  is     person | bird | snake | four | any     (front and ignore are the user's choice)
  sure   false = the light finder saw something, but its names for it disagree

FINDERS. SAM 3.1 finds by word: without words it looks for person, bird, snake and animal, one search per word. RT-DETR
knows 80 names and no snake; a word it does not know is refused with the SAM 3.1 button, never skipped. "words" in the
answer lists every word with how often it was found. Auto takes SAM 3.1 when it is installed, else RT-DETR.

TRACKING is always _sam2_engine on the stored small pictures, one session per subject. A finished track is also kept
under its recipe (clip + model file + keys), so the same keys load no model the next time. Finder and tracker are never
in memory together. Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import _body_clip_store as clips
from . import _body_models as models

log = logging.getLogger("C2C.BodyAuto")

AUTO_WORDS = ("person", "bird", "snake", "animal")
MAX_PER_WORD = 8
MAX_CHIPS = 8
MAX_WORDS = 16
SURE = 0.5                    # the finder's own default threshold (core RTDETR_detect and SAM3_Detect)
ASKED = 0.35                  # RT-DETR, when the user typed the word
FAINT = 0.15                  # RT-DETR boxes below this are noise
AGREE = 0.85                  # share of one kind among all votes, else the light finder is not sure
LARGE_VRAM = 6 * 1024 ** 3    # Auto takes SAM 2.1 Large from here

KIND = {"person": "person", "bird": "bird", "snake": "snake", "animal": "any",
        **{w: "four" for w in ("cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe")}}
NAME = {"person": "Person", "bird": "Bird", "snake": "Snake", "four": "Creature", "any": "Creature"}
PIN = {"person": "feet", "bird": "body", "four": "body", "any": "body", "snake": "middle"}
# typed word -> the finder word that covers it
SAME = {w: k for k, ws in {
    "person": "people man men woman women boy girl child children kid actor actress dancer human",
    "bird": "vulture eagle hawk falcon condor crane egret heron owl crow raven pigeon dove parrot duck goose swan "
            "chicken rooster hen peacock stork gull",
    "snake": "python cobra viper serpent boa anaconda rattlesnake",
    "dog": "puppy pup hound doggy", "cat": "kitten kitty", "horse": "pony foal stallion mare"}.items() for w in ws.split()}


class AutoError(ValueError):
    """code and fix (buttons) for the window; the text alone is complete for the node."""

    def __init__(self, code: str, text: str, fix: Sequence[str] = ()):
        super().__init__(text)
        self.code, self.fix = code, [models.fix(i) for i in fix]


# ── when ──────────────────────────────────────────────────────────────────────────────────────────────────────
def auto_on(image=None, target_mask=None, pose_keypoint=None, find="Auto", **_kw) -> bool:
    return image is not None and target_mask is None and pose_keypoint is None and str(find or "Auto") != "Off"


def fingerprint(kw: dict) -> str:
    """For IS_CHANGED(**kw). Core passes a wired input as None and leaves an unwired one out."""
    if "image" not in kw or "target_mask" in kw or "pose_keypoint" in kw or str(kw.get("find") or "Auto") == "Off":
        return ""
    names = []
    for pick in (_finder_file, _tracker_file):
        try:
            names.append(os.path.basename(pick("auto")[1]))
        except AutoError:
            names.append("none")
    return "|".join(names)


# ── finders ───────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Seen:
    """One thing on one frame. votes = {finder word: score}; box 0..1; mask [h,w] bool when the finder cuts."""
    box: Tuple[float, float, float, float]
    votes: Dict[str, float]
    mask: Optional[np.ndarray] = None

    @property
    def score(self) -> float:
        return max(self.votes.values())

    @property
    def together(self) -> float:
        """How sure all names together are that something is here."""
        return 1 - math.prod(1 - min(1.0, v) for v in self.votes.values())


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _cross(a, b) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _iou(a, b) -> float:
    c = _cross(a, b)
    return c / max(1e-9, _area(a) + _area(b) - c)


def _sides(b) -> int:
    """How many picture edges the box touches."""
    return sum((b[0] < 0.015, b[1] < 0.015, b[2] > 0.985, b[3] > 0.985))


class LightFinder:
    """RT-DETR v4 through ComfyUI's own loader (comfy.sd, comfy/ldm/rt_detr; run-time calls, no code copied)."""
    title, samples = "RT-DETR", 9

    def __init__(self, path: str):
        import comfy.sd
        from comfy.ldm.rt_detr.rtdetr_v4 import COCO_CLASSES
        self.names = COCO_CLASSES
        self.patcher = comfy.sd.load_diffusion_model(path)

    def look(self, rgb: np.ndarray, words: Sequence[str], tick: Callable[[], None]) -> List[Seen]:
        import comfy.model_management as mm
        import comfy.utils
        import torch
        tick()
        mm.load_models_gpu([self.patcher])
        x = torch.from_numpy(rgb.copy()).float()[None].movedim(-1, 1) / 255
        x = comfy.utils.common_upscale(x, 640, 640, "bilinear", crop="disabled")       # as core's RTDETR_detect
        with torch.no_grad():
            d = self.patcher.model.diffusion_model(x, (1, 1))[0]
        keep = d["scores"] > FAINT
        rows = zip(d["scores"][keep].float().tolist(), d["labels"][keep].tolist(), d["boxes"][keep].float().tolist())
        return group(((s, self.names[int(k)], [min(1.0, max(0.0, v)) for v in b]) for s, k, b in rows), words)

    def close(self) -> None:
        patcher, self.patcher = self.patcher, None
        if patcher is not None:
            patcher.detach()


def group(rows, words: Sequence[str] = ()) -> List[Seen]:
    """RT-DETR gives one score per name, so one animal comes as several boxes: they become one Seen with all its votes.
    A box of the same kind that lies inside a stronger one is a part of it and goes."""
    out: List[Seen] = []
    for score, word, box in sorted(rows, key=lambda r: -r[0]):
        if _area(box) <= 0:
            continue
        twin = next((s for s in out if _iou(s.box, box) > 0.7), None)
        if twin is not None:
            twin.votes[word] = max(score, twin.votes.get(word, 0))
        elif not any(KIND.get(word, word) in {KIND.get(v, v) for v in s.votes} and _cross(s.box, box) > 0.8 * _area(box)
                     for s in out):
            out.append(Seen(tuple(box), {word: score}))
    return [s for s in out if not words or any(s.votes.get(w, 0) >= ASKED for w in words)]


class WordFinder:
    """SAM 3.1 (or 3) through _core_sam3: one detect() per word, so every word is searched."""
    samples = 3

    def __init__(self, path: str, tag: str):
        from .mask_matting.segmenters import _core_sam3
        self.core = _core_sam3.get(tag, path)
        self.title = "SAM 3.1" if "3.1" in tag or "31" in tag else "SAM 3"

    def look(self, rgb: np.ndarray, words: Sequence[str], tick: Callable[[], None]) -> List[Seen]:
        import torch
        h, w = rgb.shape[:2]
        pic, got = rgb.astype(np.float32) / 255, []
        for word in words or AUTO_WORDS:
            tick()
            with torch.no_grad():
                rows = self.core.detect(pic, word, [], [], [])
            for r in sorted(rows, key=lambda r: -r["score"])[:MAX_PER_WORD]:
                m = np.asarray(r["mask"]) > 0.5
                if m.any():
                    ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
                    box = (xs[0] / w, ys[0] / h, (xs[-1] + 1) / w, (ys[-1] + 1) / h)
                    got.append(Seen(tuple(float(v) for v in box), {word: float(r["score"])}, m))
        return same_body(got)

    def close(self) -> None:
        from .mask_matting.segmenters import _core_sam3
        self.core = None
        _core_sam3.release()


def same_body(got: List[Seen]) -> List[Seen]:
    """One body found by two words stays once; "animal" gives way to the more exact word."""
    out: List[Seen] = []
    for s in sorted(got, key=lambda s: ("animal" in s.votes, -s.score)):
        for o in out:
            both = int((o.mask & s.mask).sum())
            if not set(o.votes) & set(s.votes) and both > 0.6 * (int(o.mask.sum()) + int(s.mask.sum()) - both):
                o.votes.update(s.votes)
                break
        else:
            out.append(s)
    return out


def _core_has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _finder_file(finder: str, words: Sequence[str] = ()) -> Tuple[str, str]:
    """(id, path) of the finder to take, or an AutoError that says what to get."""
    if finder not in ("auto", "sam3.1", "rtdetr"):
        raise AutoError("bad_request", f"There is no finder called {finder!r}.")
    sam_fits = _core_has("comfy.ldm.sam3.detector")
    sam = models.path_of("sam3.1") if finder != "rtdetr" and sam_fits else None
    if sam:
        return "sam3.1", sam
    light = models.path_of("rtdetr") if finder != "sam3.1" and _core_has("comfy.ldm.rt_detr.rtdetr_v4") else None
    if light:
        unknown = [w for w in words if not _light_word(w)]
        if unknown:
            raise AutoError("words", f"The light finder does not know {_list(unknown)}. SAM 3.1 finds any word "
                                     f"({_size('sam3.1')}). Get it, or click the subject in the editor.", ["sam3.1"])
        return "rtdetr", light
    old = "" if sam_fits else " This ComfyUI is too old for SAM 3.1: update it first."
    if words:
        raise AutoError("words", f"Finding by word needs SAM 3.1 ({_size('sam3.1')}). Get it, or click the subject in "
                                 f"the editor.{old}", ["sam3.1"])
    raise AutoError("no_finder", f"No auto finder is installed. Get SAM 3.1 ({_size('sam3.1')}, finds anything by word) "
                                 f"or the light finder RT-DETR ({_size('rtdetr')}, people and 10 common animals), connect "
                                 f"a mask, or click the subject in the editor.{old}",
                    ["sam3.1", "rtdetr"] if finder == "auto" else [finder])


def _size(model_id: str) -> str:
    return models.size_text(models.CATALOG[model_id])


def _list(words: Sequence[str]) -> str:
    return ", ".join(f'"{w}"' for w in words)


def _light_word(word: str) -> Optional[str]:
    """The RT-DETR name that covers a typed word, or None."""
    from comfy.ldm.rt_detr.rtdetr_v4 import COCO_CLASSES as names
    stems = [word]
    if word.endswith("ies"):
        stems.append(word[:-3] + "y")                          # puppies -> puppy
    if word.endswith("es"):
        stems.append(word[:-2])                                # foxes -> fox
    if word.endswith("s"):
        stems.append(word[:-1])
    for w in stems:
        hit = w if w in names else SAME.get(w)
        if hit in names:
            return hit
    return None


def split_words(words) -> List[str]:
    out = list(dict.fromkeys(filter(None, (" ".join(p.lower().split()) for p in re.split(r"[,;\n]", str(words or ""))))))
    if len(out) > MAX_WORDS:
        raise AutoError("bad_request", f"Please use at most {MAX_WORDS} words at a time; these are {len(out)}.")
    return out


# ── from frames to subjects ───────────────────────────────────────────────────────────────────────────────────
@dataclass(eq=False)
class Subject:
    at: Dict[int, Seen] = field(default_factory=dict)         # looked-at frame -> what was there
    rank: float = 0.0
    word: str = ""
    kind: str = "any"
    sure: bool = True

    @property
    def cut_off(self) -> bool:
        """Two or more picture edges go through it on most looked-at frames."""
        return bool(np.median([_sides(x.box) for x in self.at.values()]) >= 2)

    def votes(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for s in self.at.values():
            for w, v in s.votes.items():
                out[w] = out.get(w, 0) + v
        return out


def _others(a: Seen, b: Seen) -> bool:
    """Both surely named, and not the same kind: a dog that walks past a woman, not one thing with two names."""
    ka, kb = (KIND.get(max(s.votes, key=s.votes.get)) for s in (a, b))
    return bool(ka and kb and ka != kb and min(a.score, b.score) >= SURE)


def link(frames: Dict[int, List[Seen]]) -> List[Subject]:
    """The same thing on the looked-at frames, by overlap or a short way. Only for ranking and names: who is who in
    the clip is the tracker's job."""
    subs: List[Subject] = []
    for f in sorted(frames):
        pairs = []
        for i, sub in enumerate(subs):
            last = sub.at[max(sub.at)]
            a = last.box
            for j, s in enumerate(frames[f]):
                b = s.box
                size = (math.sqrt(_area(a)) + math.sqrt(_area(b))) / 2
                way = math.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2
                ratio = max(_area(a), _area(b)) / max(1e-9, min(_area(a), _area(b)))
                if _others(last, s) and _iou(a, b) < 0.6:
                    continue
                if _iou(a, b) > 0.2 or (way < 0.5 * size and ratio < 2.5):
                    pairs.append((_iou(a, b) - way, i, j))
        got_i, got_j = set(), set()
        for _v, i, j in sorted(pairs, reverse=True):
            if i not in got_i and j not in got_j:
                subs[i].at[f] = frames[f][j]
                got_i.add(i)
                got_j.add(j)
        subs += [Subject({f: s}) for j, s in enumerate(frames[f]) if j not in got_j]
    return subs


def _name_light(sub: Subject) -> bool:
    """Word, kind and sure from RT-DETR's votes. False = not a person or an animal."""
    votes = sub.votes()
    total, sub.word = sum(votes.values()), max(votes, key=votes.get)
    kinds: Dict[str, float] = {}
    for w, v in votes.items():
        kinds[KIND.get(w, "")] = kinds.get(KIND.get(w, ""), 0) + v
    kind = max(kinds, key=kinds.get)
    if kind and kinds[kind] >= AGREE * total and max(s.score for s in sub.at.values()) >= SURE:
        sub.kind = kind
        return True
    if not kind and votes[sub.word] >= AGREE * total:
        return False                                                   # a car is a car, not an unknown animal
    sub.kind, sub.sure = "any", False                                  # a snake looks like this to it: many weak names
    return max(s.together for s in sub.at.values()) >= SURE


def _name_words(sub: Subject, words: Sequence[str]) -> bool:
    votes = {w: v for w, v in sub.votes().items() if not words or w in words}
    exact = {w: v for w, v in votes.items() if w != "animal"} or votes
    w = sub.word = max(exact, key=exact.get)
    one = w[:-1] if w.endswith("s") else w
    sub.kind = next((KIND[x] for x in (w, SAME.get(w), one, SAME.get(one)) if x in KIND), "any")
    return True


def rank(subs: List[Subject], looked: int) -> None:
    """Large, seen on many of the looked-at frames, near the middle. A person cut by two or more picture edges (an arm
    that holds the snake) goes behind a whole subject."""
    for s in subs:
        s.rank = sum(x.together * math.sqrt(_area(x.box))
                     * (1 - 0.5 * math.hypot((x.box[0] + x.box[2]) / 2 - 0.5, (x.box[1] + x.box[3]) / 2 - 0.5))
                     for x in s.at.values()) / max(1, looked)
        if s.kind == "person" and s.cut_off:
            s.rank *= 0.3
    subs.sort(key=lambda s: -s.rank)


def key_frame(sub: Subject, subs: Sequence[Subject]) -> int:
    """Where it is seen best: a strong, whole body with nobody else in its box. A neighbour that the finder missed on a
    frame counts where it was seen last or next: two birds in one box would be cut out as one."""
    big = max(_area(s.box) for s in sub.at.values())

    def good(f):
        me = sub.at[f]
        near = [o.at[min(o.at, key=lambda g: (abs(g - f), g))].box for o in subs if o is not sub]
        others = max((_cross(me.box, b) / _area(me.box) for b in near), default=0)
        return me.score * (1 - 0.7 * min(1, others)) * (1 - 0.1 * _sides(me.box)) * (_area(me.box) / big) ** 0.25
    return max(sub.at, key=lambda f: (good(f), -f))


def _deep(mask: np.ndarray) -> Tuple[float, float]:
    """The point of a mask that is farthest from its edge, 0..1."""
    d = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(d.argmax()), d.shape)
    return (x + 0.5) / mask.shape[1], (y + 0.5) / mask.shape[0]


def _not_twice(subs: List[Subject], frames: Dict[int, List[Seen]], group_of: Callable[[Subject], str]) -> List[Subject]:
    """More chains of a kind than were ever visible at once are one body that moved too far between two looks."""
    owner = {id(x): group_of(s) for s in subs for x in s.at.values()}
    room: Dict[str, int] = {}
    for rows in frames.values():
        names = [owner[id(x)] for x in rows if id(x) in owner]
        for k in set(names):
            room[k] = max(room.get(k, 0), names.count(k))
    kept = []
    for s in subs:
        if room[group_of(s)] > 0:
            room[group_of(s)] -= 1
            kept.append(s)
    return kept


def subjects(frames: Dict[int, List[Seen]], words: Sequence[str] = (), light: bool = True) -> Tuple[List[dict], int]:
    """(chips, how many more there were) from what the finder saw."""
    subs = [s for s in link(frames) if (_name_light(s) if light and not words else _name_words(s, words))]
    if any(s.sure for s in subs):
        subs = [s for s in subs if s.sure]
    rank(subs, len(frames))
    kept = _not_twice(subs, frames, lambda s: s.word if words else s.kind)
    more, kept = max(0, len(kept) - MAX_CHIPS), kept[:MAX_CHIPS]
    names = [s.word.capitalize() if words else NAME[s.kind] for s in kept]
    out = []
    for i, s in enumerate(kept):
        f = key_frame(s, kept)
        seen, same = s.at[f], [j for j, n in enumerate(names) if n == names[i]]
        box = [round(float(v), 5) for v in seen.box]
        points = []
        if seen.mask is not None:
            x, y = _deep(seen.mask)
            points = [{"x": round(x, 5), "y": round(y, 5), "label": 1}]
        out.append({"id": i + 1, "label": names[i] + (f" {chr(65 + same.index(i))}" if len(same) > 1 else ""), "is": s.kind,
                    "keys": {str(f): {"boxes": [{"box": box, "label": 1}], "points": points}},
                    "chip": {"score": round(max(v.score for v in s.at.values()), 3), "word": s.word if s.sure else "", "sure": s.sure,
                             "frame": f, "box": box, "cut_off": s.cut_off}})
    return out, more


def look_frames(n: int, k: int) -> List[int]:
    """k frames spread over the clip, not the very ends (fades, half-entered subjects)."""
    return list(range(n)) if n <= k else sorted({int((i + 0.5) * n / k) for i in range(k)})


_found: "OrderedDict[tuple, str]" = OrderedDict()         # a Run with another scale must not load the finder again
_lock = threading.RLock()
_work = threading.Lock()   # one tracker job at a time: two windows must not drive one model together


def _ticker(total: int) -> Callable[[], None]:
    from ._body_resize_run import progress
    return progress(total)


def _open(which: str, path: str):
    if which == "rtdetr":
        return LightFinder(path)
    from .c2c_viewer.detect import sam_checkpoints
    return WordFinder(path, next((t for t, p in sam_checkpoints() if p == path), "sam3.1/" + os.path.basename(path)))


def find(key: str, words: str = "", finder: str = "auto", tick: Optional[Callable[[], None]] = None) -> dict:
    """What is in the stored clip, best subject first.

    {"objects": [OBJ + "chip"], "more": left-out ones, "finder": id, "title", "frames": [looked at],
     "words": [{"word", "as": searched word, "found": times}], "note": sentence or "", "fix": [buttons]}
    Nothing found is an answer with no objects, not an error."""
    clip, asked = clips.Clip(key), split_words(words)
    which, path = _finder_file(finder, asked)
    light = which == "rtdetr"
    memo = (key, tuple(asked), path)
    with _lock:
        if memo in _found:
            return json.loads(_found[memo])
    terms = [_light_word(w) for w in asked] if light else asked
    release()                                                          # the tracker, if a click loaded it
    with clips.using(key):
        try:
            eye = _open(which, path)
        except Exception as exc:
            if _no_memory(exc):
                raise
            log.exception("[C2C] The finder could not be loaded")
            other = "sam3.1" if light else "rtdetr"
            raise AutoError("finder_failed", f"{os.path.basename(path)} could not be loaded; the reason is in ComfyUI's log. "
                            "Delete the file and get it again, take the other finder, or click the subject in the editor.",
                            [] if models.path_of(other) else [other]) from exc
        try:
            at, title = look_frames(clip.n, eye.samples), eye.title
            tick = tick or _ticker(len(at) * (1 if light else len(terms or AUTO_WORDS)))
            frames = {f: eye.look(clip.frame(f), terms, tick) for f in at}
        finally:
            eye.close()                                                # finder and tracker never sit in memory together
    objects, more = subjects(frames, terms, light)
    searched = list(zip(asked, terms)) if asked else [(w, w) for w in (() if light else AUTO_WORDS)]
    least = ASKED if light else 0.0
    counts = [{"word": w, "as": t, "found": sum(s.votes.get(t, -1) >= least for rows in frames.values() for s in rows)}
              for w, t in searched]
    if asked and light:                                                # the label is the word the user typed
        typed = dict(reversed([(t, w) for w, t in searched]))
        for o in objects:
            o["label"] = typed[o["chip"]["word"]].capitalize() + o["label"][len(o["chip"]["word"]):]
    missing = [c["word"] for c in counts if asked and not c["found"]]
    best = objects[0] if objects else None
    note, weak = "", light and not (best and best["chip"]["sure"])
    if not objects:
        note = f"{title} found nothing" + (f" for {_list(asked)}" if asked else "") + ". Click the subject, or " + (
            "get SAM 3.1, which finds by word." if light else "try another word.")
    elif weak:
        note = "The light finder is not sure what this is. Check the mask, or get SAM 3.1."
    elif missing:
        note = f"Not found: {_list(missing)}."
    elif light and not asked and best["is"] == "person" and best["chip"]["cut_off"]:
        note, weak = ("Only a part of a person is in the picture. To get what a hand holds, click it, or get SAM 3.1: the "
                      "light finder cannot see snakes."), True
    elif light and not asked:
        note = "The light finder cannot see snakes."
    out = {"objects": objects, "more": more, "finder": which, "title": title, "frames": at, "words": counts, "note": note,
           "fix": [models.fix("sam3.1")] if weak else []}
    with _lock:
        _found[memo] = json.dumps(out)
        while len(_found) > 16:
            _found.popitem(last=False)
    return out


# ── tracking ──────────────────────────────────────────────────────────────────────────────────────────────────
def _tracker_file(model: str = "auto") -> Tuple[str, str]:
    """(title, path). model = auto, an id of the list, or the file name a saved edit carries."""
    cat, model = models.CATALOG, str(model or "auto")
    ids = [e.id for e in cat.values() if e.job == "cut"]               # largest first
    if model in ids:
        path = models.path_of(model)
        if path is None:
            raise AutoError("no_tracker", f"{cat[model].title} ({_size(model)}) is not installed. Get it, or choose "
                                          "another model.", [model])
        return cat[model].title, path
    if model != "auto":                                                # a name, never a path
        for i in ids:
            for path in models.files_of(i):
                if os.path.basename(path).lower() == model.lower():
                    return cat[i].title, path
        near = next((i for i in ids if model.lower() in cat[i].files), None)
        raise AutoError("no_tracker", f"This edit was tracked with {model[:80]}, which is not on this PC. "
                                      + ("Get it, or choose" if near else "Choose") + " another model.",
                        [near] if near else [])
    have = {i: p for i in ids if (p := models.path_of(i))}
    if not have:
        raise AutoError("no_tracker", f"Cutting and tracking needs SAM 2.1. Get Large ({_size('sam2.1_large')}, best "
                                      f"edges) or Small ({_size('sam2.1_small')}), or connect a mask.",
                        ["sam2.1_large", "sam2.1_small"])
    if _vram() < LARGE_VRAM:
        ids = ["sam2.1_small", "sam2.1_tiny", "sam2.1_base_plus", "sam2.1_large"]
    best = next(i for i in ids if i in have)
    return cat[best].title, have[best]


def _vram() -> int:
    """Total memory of the graphics card; 0 on the CPU."""
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
        return 0 if dev.type == "cpu" else int(mm.get_total_memory(dev))
    except Exception:  # noqa: BLE001
        return 0


def keys_of(obj: dict) -> list:
    """The object's marks as _sam2_engine Keys."""
    from ._sam2_engine import Key
    out = []
    try:
        for f, k in sorted((int(f), k) for f, k in obj["keys"].items()):
            boxes = k.get("boxes") or []
            if len(boxes) > 1 or any(int(b.get("label", 1)) != 1 for b in boxes):
                raise ValueError(f"Frame {f} has more than one box, or a box that cuts. Use one box and points.")
            pts = tuple((float(p["x"]), float(p["y"]), int(p.get("label", 1))) for p in k.get("points") or [])
            if boxes or pts:
                out.append(Key(f, points=pts, box=tuple(boxes[0]["box"]) if boxes else None))
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise AutoError("bad_request", f"The marks of this subject cannot be read ({type(exc).__name__}: {exc}).") from None
    except ValueError as exc:
        raise AutoError("bad_request", str(exc)) from None
    if not out:
        raise AutoError("bad_request", f"{obj.get('label') or 'This subject'} has no click and no box yet. Mark it first.")
    return out


def _number(obj) -> int:
    n = obj.get("id") if isinstance(obj, dict) else None
    if type(n) is not int or not 1 <= n <= 9999:
        raise AutoError("bad_request", "Every subject needs its own number from 1 to 9999.")
    return n


def _chain(obj: dict, n: int = 0) -> Tuple[list, list]:
    """(keys that mark the subject, keys that only cut from its tracked mask, in their order). With n, the number of
    frames, the marks must also be complete enough to work with."""
    keys = keys_of(obj)
    cuts = [k for k in keys if k.box is None and not any(v for _x, _y, v in k.points)]
    turn = {int(f): k.get("turn", 0) for f, k in obj["keys"].items()}
    for k in cuts:
        if type(turn[k.frame]) is not int or turn[k.frame] < 0:
            raise AutoError("bad_request", f"The turn of the cut on frame {k.frame} must be a whole number from 0.")
    starts = [k for k in keys if k not in cuts]
    if n and not starts:
        raise AutoError("bad_request", f"{obj.get('label') or 'This subject'} has only - clicks. Click it with + or draw "
                                       "a box around it on one frame first, then cut.")
    if n and len({k.frame for k in keys}) != len(keys):
        raise AutoError("bad_request", "Two sets of marks have the same frame number. Put them together.")
    far = next((k.frame for k in keys if n and not 0 <= k.frame < n), None)
    if far is not None:
        raise AutoError("bad_request", f"Frame {far} is outside the clip ({n} frames).")
    return starts, sorted(cuts, key=lambda k: (turn[k.frame], k.frame))


def recipe_name(key: str, path: str, obj: dict) -> str:
    """MID: the name of the object's masks, in the clip store and as the folder of a finished track. Only what changes
    the pixels counts: not the number, label, grow or feather. The edit's find.masks can stay empty, because this name
    follows from the recipe."""
    return _name(key, path, *_chain(obj))


def _name(key: str, path: str, starts: Sequence, cuts: Sequence) -> str:
    marks = [[k.frame, [list(p) for p in k.points], list(k.box or ())] for k in (*starts, *cuts)]
    return clips.recipe_hash(key, f"{os.path.basename(path)}:{os.path.getsize(path)}", {"track": 1, "keys": marks})


class _Pics:
    """The stored small pictures, one at a time: window and Run see the same pixels."""

    def __init__(self, clip):
        self.clip = clip

    def __len__(self) -> int:
        return self.clip.n

    def __getitem__(self, i: int) -> np.ndarray:
        return self.clip.frame(i).copy()


_last: Optional[tuple] = None                  # (clip key, model path, session): a second click reuses its picture features


def _session(clip, path: str):
    global _last
    from . import _sam2_engine as sam2
    engine = sam2.get(path)
    with _lock:
        old = _last[2] if _last and _last[:2] == (clip.key, path) else None
        s = engine.session(old.frames if old is not None else _Pics(clip))
        _last = (clip.key, path, s)
    return s


def release() -> None:
    """Drop the tracker's weights and the open clip. The finder is already gone after find()."""
    global _last
    from . import _sam2_engine as sam2
    with _lock:
        _last = None
    sam2.release_idle()


def _say(work):
    """The engine's plain ValueErrors (a mark outside the clip, nothing to cut from) become window answers."""
    try:
        return work()
    except (AutoError, clips.ClipGone):
        raise
    except ValueError as exc:
        raise AutoError("bad_request", str(exc)) from exc


def _kept(clip, name: str):
    """A finished track of these marks from an earlier Run, or None."""
    m = (clips.load_masks(name) or {}).get(1)
    return m if m is not None and (m.n, m.h, m.w) == (clip.n, clip.ph, clip.pw) and m.known().all() else None


def _tracked(clip, name: str):
    """The same, or a finished track in the clip store."""
    m = _stored(clip, name)
    return m if m is not None and m.known().all() else _kept(clip, name)


def _passes(clip, path: str, obj: dict) -> int:
    """How many walks over the clip track(obj) still needs."""
    starts, cuts = _chain(obj, clip.n)
    names = [_name(clip.key, path, starts, cuts[:i]) for i in range(len(cuts) + 1)]
    if _kept(clip, names[-1]):
        return 0
    return next((i for i, name in enumerate(reversed(names[:-1]), 1) if _tracked(clip, name)), len(names))


def _walk(clip, path: str, starts: list, cuts: list, tick, cancel) -> bool:
    """Track these marks into the clip store, reusing every finished pass before them. True = cancelled."""
    name, before = _name(clip.key, path, starts, cuts), None
    if cuts:
        ready = _tracked(clip, _name(clip.key, path, starts, cuts[:-1]))
        if ready is None:
            if _walk(clip, path, starts, cuts[:-1], tick, cancel):
                return True
            ready = _tracked(clip, _name(clip.key, path, starts, cuts[:-1]))
        before = [np.packbits(ready.read(t)) for t in range(clip.n)]   # in RAM: the store may drop an old pass
    out = clip.masks(name, create=True)

    def old(t):
        return np.unpackbits(before[t], count=clip.ph * clip.pw).reshape(clip.ph, clip.pw).astype(bool)

    def run():
        from ._sam2_engine import Key
        s = _session(clip, path)
        if not cuts:
            frames = s.track(starts, cancel)
        else:
            _something(cuts[-1], old(cuts[-1].frame))
            marks = starts + [Key(k.frame, mask=old(k.frame)) for k in cuts[:-1]]
            s.resume(marks, old)
            for k in marks:                                            # marked frames keep their own mask
                out.write(k.frame, old(k.frame))
            frames = s.fix(cuts[-1], cancel=cancel)
        for f, mask in frames:
            out.write(f, mask)
            tick()
        return s.cancelled

    with _work:
        stopped = _say(run)
    if stopped:
        return True
    try:
        clips.save_masks(name, {1: out})
    except OSError as exc:                                             # costs time on the next Run, not the result
        log.warning("[C2C] The track could not be kept for the next Run: %s", exc)
    return False


def _something(key, mask: np.ndarray) -> None:
    if not mask.any():
        raise AutoError("bad_request", f"The subject has no mask on frame {key.frame}, so there is nothing to cut. Use - on "
                                       "a frame where it has one, or click the subject with +.")


def cut(key: str, obj: dict, frame: int, model: str = "auto") -> dict:
    """The mask the object's marks give on one frame; track() gives the same one there. Nothing is tracked, except for a
    cut (only - points) whose other marks are not tracked yet.
    {"id", "masks": MID, "frame", "area": share of the picture, "model", "title"}"""
    clip, num = clips.Clip(key), _number(obj)
    k = next((k for k in keys_of(obj) if k.frame == int(frame)), None)
    if k is None:
        raise AutoError("bad_request", f"There is no mark of this subject on frame {frame}.")
    starts, cuts = _chain(obj, clip.n)
    title, path = _tracker_file(model)
    with clips.using(key):
        i = next((i for i, c in enumerate(cuts) if c.frame == k.frame), None)
        under = None
        if i is not None:                                              # the mask this cut is made on
            base = _name(key, path, starts, cuts[:i])
            ready = _stored(clip, base)
            if ready is None or not ready.known()[k.frame]:
                ready = _tracked(clip, base)
            if ready is None:
                _walk(clip, path, starts, cuts[:i], _ticker(clip.n * _passes(clip, path, {
                    **obj, "keys": {f: v for f, v in obj["keys"].items() if int(f) not in {c.frame for c in cuts[i:]}}})),
                    lambda: False)
                ready = _tracked(clip, base)
            under = ready.read(k.frame)
            _something(k, under)
        with _work:
            mask = _say(lambda: _session(clip, path).preview(k, under))
        name = recipe_name(key, path, obj)
        clip.masks(name, create=True).write(k.frame, mask)
    return {"id": num, "masks": name, "frame": k.frame, "area": round(float(mask.mean()), 5), "model": os.path.basename(path),
            "title": title}


def track(key: str, obj: dict, model: str = "auto", tick: Optional[Callable[[], None]] = None,
          cancel: Callable[[], bool] = lambda: False) -> dict:
    """Track one object through the clip into the clip store (Clip(key).masks(MID)), frame after frame. Nothing is
    removed first: frames that are there already came from the same marks, so a track that fails or is cancelled loses none.

    {"id", "masks": MID, "n", "done": frames in the store, "cancelled", "cached": no model was needed, "empty": [[a, b], ...],
     "model": file name, "title"}. tick() runs after each frame and may raise (ComfyUI's Cancel): finished frames stay."""
    clip, num = clips.Clip(key), _number(obj)
    starts, cuts = _chain(obj, clip.n)
    title, path = _tracker_file(model)
    name = recipe_name(key, path, obj)
    with clips.using(key):
        ready, stopped = _kept(clip, name), False
        cached = ready is not None
        if cached:
            out = clip.masks(name, create=True)
            for t in range(clip.n):
                out.write(t, ready.read(t))
        else:
            stopped = _walk(clip, path, starts, cuts, tick or _ticker(clip.n * _passes(clip, path, obj)), cancel)
        known, empty = clip.masks(name, create=True).state()
    return {"id": num, "masks": name, "n": clip.n, "done": int(known.sum()), "cancelled": stopped, "cached": cached,
            "empty": ranges(empty), "model": os.path.basename(path), "title": title}


def ranges(flags) -> List[List[int]]:
    """[F, T, T, F, T] -> [[1, 2], [4, 4]]"""
    v = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, np.int8), [0]])))
    return [[int(a), int(b) - 1] for a, b in zip(v[::2], v[1::2])]


# ── masks at the plate's size ─────────────────────────────────────────────────────────────────────────────────
def full_size(mask: np.ndarray, rgb: Optional[np.ndarray], size: Tuple[int, int]) -> np.ndarray:
    """A stored mask [h,w] bool at size = (W, H), float32 0..1. With the plate's frame (float 0..1) the edge is pulled
    to the picture's own edge (guided filter) in a thin band; far from the edge nothing changes."""
    W, H = size
    k = W / mask.shape[1]
    m = cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    if k > 1:                                                          # the small mask's steps
        m = np.clip((cv2.GaussianBlur(m, (0, 0), 0.6 * k) - 0.5) * 2 + 0.5, 0, 1)
    if rgb is None or not mask.any() or mask.all():
        return m
    from .utils import guided_filter
    r = max(2, int(round(W / 320)))
    ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    box = np.s_[max(0, ys[0] - 4 * r):ys[-1] + 4 * r + 1, max(0, xs[0] - 4 * r):xs[-1] + 4 * r + 1]
    part = m[box]
    pic = np.nan_to_num(rgb[box][..., :3].astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)     # else NaN in the mask
    grey = cv2.cvtColor(np.ascontiguousarray(pic), cv2.COLOR_RGB2GRAY)
    soft = np.clip(guided_filter(grey, part, r, 1e-3), 0, 1)
    disc = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    m[box] = np.where(cv2.dilate(part, disc) > cv2.erode(part, disc), soft, part)
    return m


def full_masks(key: str, name: str, images=None, size: Optional[Tuple[int, int]] = None, edge: bool = True,
               out: Optional[np.ndarray] = None, tick: Optional[Callable[[], None]] = None) -> np.ndarray:
    """All masks stored under ``name`` (the MID of a track() answer) as [n,H,W] float32 at the size of ``images`` (the IMAGE tensor), ``size`` (W, H)
    or the clip. ``out``: an array to fill, for example from _big_output. tick() runs after each frame and may raise
    (ComfyUI's Cancel)."""
    clip = clips.Clip(key)
    if images is not None:
        size = (int(images.shape[2]), int(images.shape[1]))
    W, H = size or (clip.w, clip.h)
    masks = _stored(clip, name)
    if masks is None:
        raise AutoError("bad_request", "This subject is not tracked yet.")
    out = np.zeros((clip.n, H, W), np.float32) if out is None else out
    tick = tick or _ticker(clip.n)
    for t in range(clip.n):
        rgb = images[t, ..., :3].detach().float().cpu().numpy() if edge and images is not None else None
        out[t] = full_size(masks.read(t), rgb, (W, H))
        tick()
    return out


# ── the whole job, for Run ────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Auto:
    masks: np.ndarray
    subject: dict
    objects: List[dict]
    key: str
    pin: str
    status: str
    report: dict


def auto_run(image, find_mode: str = "Auto", words: str = "", model: str = "auto", finder: str = "auto",
             edge: bool = True, out: Optional[np.ndarray] = None, obj: Optional[dict] = None) -> Auto:
    """Find, cut and track the best subject of an IMAGE tensor. find_mode = the node's Find: Auto or Words.
    obj = a subject saved before (a chip the user clicked, or the edit's find.objects): no search, only its track."""
    if obj is None and find_mode not in ("Auto", "Words"):
        raise AutoError("bad_request", f"Find is {find_mode!r}: nothing to do.")
    asked = split_words(words) if find_mode == "Words" and obj is None else []
    if obj is None and find_mode == "Words" and not asked:
        raise AutoError("bad_request", "Find is set to Words, but no word is typed. Type one, for example: snake.")
    if obj is None:
        _finder_file(finder, asked)                                    # say what is missing before any work
    _tracker_file(model)
    key = clips.put(image, _ticker(2 * int(image.shape[0])))
    with clips.using(key):
        try:
            if obj is None:
                got = find(key, ",".join(asked), finder)
                if not got["objects"]:
                    raise AutoError("nothing_found", got["note"], [f["id"] for f in got["fix"]])
                best = got["objects"][0]
            else:
                best = {k: v for k, v in obj.items() if k != "chip"}
                best.setdefault("label", "Subject")
                best["is"] = best.get("is") if best.get("is") in PIN else "any"
                got = {"objects": [best], "title": "your saved choice", "note": "", "words": {}}
            run = track(key, best, model)
        finally:
            release()
        if run["empty"] == [[0, run["n"] - 1]]:
            raise AutoError("nothing_found", f"{run['title']} could not cut {best['label']} out. Open the editor and "
                                             "click it.")
        masks = full_masks(key, run["masks"], image, edge=edge, out=out)
    others, pin = [o["label"] for o in got["objects"][1:]], PIN[best["is"]]
    chip = best.get("chip") or {}
    status = " ".join(filter(None, (
        f"Used: {best['label']}.", f"Also seen: {', '.join(others)}." if others else "",
        f"Found by {got['title']}, tracked by {run['title']}. Pinned at: {pin}.", got["note"])))
    report = {"used": best["label"], "is": best["is"], "sure": chip.get("sure", True), "score": chip.get("score"),
              "also": others, "found_by": got["title"], "tracked_by": run["title"], "model": run["model"], "pin": pin,
              "key_frame": chip.get("frame"), "empty": run["empty"], "from_store": run["cached"], "words": got["words"],
              "note": got["note"]}
    return Auto(masks, {k: best[k] for k in ("id", "label", "is") if k in best}, got["objects"], key, pin, status,
                report)


# ── jobs of the window ────────────────────────────────────────────────────────────────────────────────────────
def store(image) -> dict:
    """do = "plate": write the clip store (once per clip) and describe it."""
    return _answer(lambda: clip_info(clips.put(image, _ticker(2 * int(image.shape[0])))))


def job(body: dict) -> dict:
    """One job of the open window inside the node's prompt. See the top of this file."""
    return _answer(lambda: _job(body if isinstance(body, dict) else {}))


def _no_memory(exc: BaseException) -> bool:
    import comfy.model_management as mm
    return isinstance(exc, (MemoryError, mm.OOM_EXCEPTION)) or (
        isinstance(exc, RuntimeError) and re.search(r"not enough memory|out of memory", str(exc), re.I) is not None)


def _answer(work: Callable[[], dict]) -> dict:
    """The answer of a job. Every error becomes one, so the window has one way to show it; only Cancel goes through."""
    def no(code, text, fix=()):
        return {"ok": False, "code": code, "error": text, "fix": list(fix)}
    try:
        return {"ok": True, **work()}
    except AutoError as exc:
        return no(exc.code, str(exc), exc.fix)
    except clips.ClipGone as exc:
        return no("clip_gone", str(exc))
    except Exception as exc:  # noqa: BLE001
        import comfy.model_management as mm
        if isinstance(exc, mm.InterruptProcessingException):           # an Exception in older ComfyUI versions
            raise
        if _no_memory(exc):
            log.warning("[C2C] Out of memory: %s", exc)
            return no("low_memory", str(exc) if type(exc) is MemoryError and str(exc) else
                      "There is not enough memory for this step. Close other programs, or choose a smaller model. "
                      "The finished frames are kept.")
        log.exception("[C2C] The job of the body window failed")
        text = (getattr(exc, "strerror", None) or str(exc) or type(exc).__name__).splitlines()[0][:300]
        return no("failed", f"This step failed: {text} The whole error is in ComfyUI's log.")


def _job(body: dict) -> dict:
    do, key, model = body.get("do"), body.get("key"), body.get("model") or "auto"
    if do == "find":
        return find(key, body.get("words") or "", body.get("finder") or "auto")
    if do == "click":
        if type(body.get("frame")) is not int:
            raise AutoError("bad_request", "The click has no frame number.")
        return cut(key, body.get("object"), body["frame"], model)
    if do == "track":
        objs = body.get("objects")
        if not isinstance(objs, list) or not objs:
            raise AutoError("bad_request", "Mark a subject first, then track.")
        if len({_number(o) for o in objs}) != len(objs):
            raise AutoError("bad_request", "Two subjects have the same number.")
        for o in objs:                                                 # a bad mark on the last one stops before the first
            keys_of(o)
        clip, path = clips.Clip(key), _tracker_file(model)[1]
        tick = _ticker(clip.n * sum(_passes(clip, path, o) for o in objs))
        return {"tracks": [track(key, o, model, tick) for o in objs]}
    raise AutoError("bad_request", f"The body node has no job {do!r}. Reload the page: it may be older than the pack.")


# ── routes: read the clip store, never a model ────────────────────────────────────────────────────────────────
def clip_info(key: str) -> dict:
    clip = clips.Clip(key)
    return {"key": key, "n": clip.n, "w": clip.w, "h": clip.h, "pw": clip.pw, "ph": clip.ph, "full": clip.full}


def _stored(clip, name: str):
    """The masks under a MID, or None when there are none (a damaged file is none: the next track replaces it)."""
    try:
        return clip.masks(name)
    except ValueError:
        return None


def masks_info(body: dict) -> dict:
    """{"masks": {"1": {"id": MID, "known", "empty"}}} for the objects and model of a POST body."""
    body = body if isinstance(body, dict) else {}
    clip, objs = clips.Clip(body.get("key")), body.get("objects")
    if not isinstance(objs, list) or not 1 <= len(objs) <= 64 or len({_number(o) for o in objs}) != len(objs):
        raise AutoError("bad_request", "Send 1 to 64 subjects, each with its own number.")
    path, out = _tracker_file(body.get("model") or "auto")[1], {}
    for o in objs:
        name, known, empty = recipe_name(clip.key, path, o), (), ()
        masks = _stored(clip, name)
        if masks is not None:
            try:
                known, empty = masks.state()
            except ValueError:                                         # removed in between
                pass
        out[str(o["id"])] = {"id": name, "known": ranges(known), "empty": ranges(empty)}
    return {"masks": out}


def mask_png(key: str, name: str, frame: int) -> Optional[bytes]:
    clip = clips.Clip(key)
    masks = _stored(clip, name) if 0 <= frame < clip.n else None
    try:
        if masks is None or not masks.known()[frame]:
            return None
        # the same edge as Run gives (full_size with the plate), so the window shows what the node outputs
        rgb = clip.frame(frame, full=True).astype(np.float32) / 255.0
        m = full_size(masks.read(frame), rgb, (rgb.shape[1], rgb.shape[0]))
        return cv2.imencode(".png", ((m > 0.5) * 255).astype(np.uint8))[1].tobytes()
    except ValueError:                                                 # removed in between
        return None


def register_routes(server) -> None:
    from . import _body_mask_routes                                    # the Studio Window's prompt-free routes
    _body_mask_routes.register_routes(server)
    import asyncio

    from aiohttp import web

    async def off_loop(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    def gone(exc):
        text = str(exc) if isinstance(exc, ValueError) else "The stored frames of this clip cannot be read."
        return web.json_response({"ok": False, "code": "clip_gone", "error": text}, status=404)      # no path in it

    from ._local_ui_guard import refuse_remote

    def deny(request):
        """403 for any client but the ComfyUI page on this machine, in the form of these routes' other errors."""
        d = refuse_remote(request, "The body mask window")
        if d is None:
            return None
        return web.json_response({"ok": False, "code": "local_only", "error": json.loads(d.text)["message"]}, status=403)

    @server.routes.get("/c2c/body_resize/clip")
    async def _clip(request):
        d = deny(request)
        if d is not None:
            return d
        try:
            return web.json_response({"ok": True, **await off_loop(clip_info, request.query.get("key"))})
        except (ValueError, OSError) as exc:
            return gone(exc)

    @server.routes.post("/c2c/body_resize/masks")
    async def _masks(request):
        d = deny(request)
        if d is not None:
            return d
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            body = None
        got = await off_loop(_answer, lambda: masks_info(body))
        return web.json_response(got, status=200 if got["ok"] else 404 if got["code"] == "clip_gone" else 400)

    @server.routes.get("/c2c/body_resize/mask")
    async def _mask(request):
        d = deny(request)
        if d is not None:
            return d
        name, frame = request.query.get("masks", ""), request.query.get("frame", "")
        if not re.fullmatch(r"[0-9a-f]{32}", name) or not re.fullmatch(r"[0-9]{1,6}", frame):
            return web.json_response({"ok": False, "code": "bad_request", "error": "masks must be the name of a track, "
                                      "frame a number."}, status=400)
        try:
            png = await off_loop(mask_png, request.query.get("key"), name, int(frame))
        except (ValueError, OSError) as exc:
            return gone(exc)
        if png is None:
            return web.json_response({"ok": False, "code": "unknown", "error": "This frame has no mask yet."}, status=404)
        return web.Response(body=png, content_type="image/png", headers={"Cache-Control": "no-store"})
