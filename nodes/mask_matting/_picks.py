"""The viewer's selection (`picks`) and what it does to a Mask + Matting run (L7.114, owner A14).

The viewer on the node (js/c2c_viewer/) writes one JSON string into MaskOps' appended `picks` input. Empty = the node
runs exactly as before (tests/test_matte_picks.py). Set = it replaces the prompt inputs of the chosen backend:

    subject point + add points        -> positive points
    excluded objects + cut points     -> negative points
    the subject's box (+ the adds)    -> the box prompt
    frame                             -> the frame the prompts sit on (frame_annotation)

Schema version 1, coordinates normalised to the plate (0..1, origin top left):

    {"v": 1, "frame": 12, "text": "person", "model": "sam3.1/sam3.1_multiplex_fp16.safetensors",
     "subject": {"x": 0.41, "y": 0.52, "box": [0.30, 0.20, 0.55, 0.90], "label": "person"},
     "excluded": [{"x": 0.72, "y": 0.50, "label": "person"}],
     "add": [{"x": 0.47, "y": 0.61}], "cut": [{"x": 0.40, "y": 0.30}],
     "plate": {"frames": 120, "w": 1920, "h": 1080},
     "range": {"start": 12, "count": 17}}

Schema version 2 (wave 1, 2026-12-03, owner L9.428) - written ONLY when a v2 feature is used, so a v1 selection
stays byte-identical. Same coordinates; adds objects with polarity, pos/neg points and boxes, strokes, keyframes:

    {"v": 2, "frame": 12, "text": "", "model": "", "plate": {...},
     "objects": [{"id": 1, "label": "Hanuman", "polarity": "pos",
                  "points": [{"x": 0.41, "y": 0.52, "label": 1}, {"x": 0.40, "y": 0.30, "label": 0}],
                  "boxes": [{"box": [0.30, 0.20, 0.55, 0.90], "label": 1}],
                  "strokes": [{"mode": "paint", "r": 0.02, "soft": 0.3, "pts": [[0.4, 0.5], [0.42, 0.51]]},
                              {"mode": "paint", "closed": true, "r": 0.0, "soft": 0, "pts": [...lasso...]}],
                  "keyframes": {"48": {"points": [...], "boxes": [...], "strokes": [...]}}}]}

strokes: mode paint | erase | find (a Pick drag: turned into SAM points along the stroke); r = radius as a share of
the plate's SHORT side; soft 0..1 (0 = hard edge, 1 = the whole radius fades); closed = a lasso (filled polygon).
A "neg" object is something to take away: its positive marks become negative ones.

Keyframes (wave 3, 2026-12-04, ledger L9.429): a keyframe on another frame re-prompts the video tracker there (its
points, boxes and find strokes are the prompts of THAT frame - ``prompts(p, W, H, at_frame=k)``), and its paint /
erase strokes and negative boxes edit that frame's matte (``Prompts.frame_strokes`` / ``frame_neg_boxes``). Which
keyframes re-prompt is ``reprompt_frames``; the run's info names the ones used (viewer.keyframes).

`range` is only written into the viewer's own helper prompts (the preview chunk); the saved widget never has it.
`text` is what the viewer's Find used; the run prompts with the points and the box, not the text (text plus points
would ask SAM for every match again). Every error is a plain sentence that says what to do.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

VERSION = 1
#: The newest schema this node reads (v1 is still what the viewer writes when no v2 feature is used).
VERSION_MAX = 2
#: Margin added around the subject's box (share of the box size) so the box never crops the edge SAM has to find.
BOX_MARGIN = 0.04
#: The plate's aspect may change this much (resize, crop by a pixel) before the selection is called stale.
ASPECT_TOLERANCE = 0.02

_REPICK = "Open the viewer on the Mask + Matting node and pick again, or clear the selection."


def viewer_enabled() -> bool:
    """Kill switch C2C_VIEWER=0: the node shows its plain widgets (picks as a text box). Execution is the same
    either way - a saved selection still applies, so switching the viewer off never changes a result silently."""
    try:  # L3.01: C2C setting 'Matte viewer'; C2C_VIEWER=0 still wins
        from .. import _c2c_settings as _S
        return bool(_S.get("c2c.matte.viewer"))
    except Exception:  # noqa: BLE001
        return os.environ.get("C2C_VIEWER", "").strip() != "0"


@dataclass
class Marker:
    x: float
    y: float
    box: Optional[Tuple[float, float, float, float]] = None
    label: str = ""


@dataclass
class Picks:
    frame: int
    subject: Marker
    excluded: List[Marker] = field(default_factory=list)
    add: List[Marker] = field(default_factory=list)
    cut: List[Marker] = field(default_factory=list)
    text: str = ""
    model: str = ""
    plate: Optional[Dict[str, int]] = None
    range_start: Optional[int] = None
    range_count: Optional[int] = None
    raw: str = ""
    version: int = 1
    objects: List["Obj"] = field(default_factory=list)
    #: L9.547 P0CUT: the viewer's exact pick-frame mask ({w, h, runs}, core.js encodeMaskRle) and its cut regions
    #: ([{x, y, box?, rle?}]). None / [] when the picks predate d86af27.
    hero_rle: Optional[Dict[str, Any]] = None
    cut_regions: List[Dict[str, Any]] = field(default_factory=list)
    #: L9.547 (Neon 2026-12-15 20:48): the viewer asks explicitly that its hero mask seed object 1 even without cuts
    #: (Color-K subject, brush / lasso roto, pick + seed-frame edits). Only the JSON literal true counts.
    seed_from_hero: bool = False

    @property
    def has_range(self) -> bool:
        return self.range_start is not None


@dataclass
class Prompts:
    """The selection in plate pixels, for one plate size."""
    positive: List[Tuple[float, float]]
    negative: List[Tuple[float, float]]
    box: Optional[List[int]]
    frame: int
    #: v2 only (empty for v1): negative boxes in pixels (subtracted after segmentation), strokes in pixels
    #: ({"mode": "paint"|"erase", "r", "soft", "pts", "closed"}), notes for the info output.
    neg_boxes: List[List[int]] = field(default_factory=list)
    strokes: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    #: wave 3: the paint / erase strokes and negative boxes of the OTHER keyframes, by run-local frame (applied to
    #: that frame only). Empty for v1 and for a selection without keyframes.
    frame_strokes: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    frame_neg_boxes: Dict[int, List[List[int]]] = field(default_factory=dict)

    @property
    def has_edits(self) -> bool:
        return bool(self.neg_boxes or self.strokes or self.frame_strokes or self.frame_neg_boxes)

    @property
    def has_prompt(self) -> bool:
        """Something a segmenter can start from: a positive point or a box."""
        return bool(self.positive or self.box)

    def positive_json(self) -> str:
        return json.dumps([[round(x, 2), round(y, 2)] for x, y in self.positive])

    def negative_json(self) -> str:
        return json.dumps([[round(x, 2), round(y, 2)] for x, y in self.negative]) if self.negative else ""

    def points_json(self) -> str:
        """The [{x, y, label}] list SAM + ViTMatte and SeC + MatAnyone2 read."""
        pts = [{"x": round(x, 2), "y": round(y, 2), "label": 1} for x, y in self.positive]
        pts += [{"x": round(x, 2), "y": round(y, 2), "label": 0} for x, y in self.negative]
        return json.dumps(pts)

    def bbox_json(self) -> str:
        return json.dumps(self.box) if self.box else ""


def _num(v: Any, what: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"The viewer selection has a {what} that is not a number ({v!r}). {_REPICK}") from None
    if f != f:  # NaN
        raise ValueError(f"The viewer selection has a {what} that is not a number. {_REPICK}")
    return f


def _unit(v: Any, what: str) -> float:
    f = _num(v, what)
    if f < -1e-6 or f > 1 + 1e-6:
        raise ValueError(f"The viewer selection has a {what} outside the picture ({f:.3f}; 0..1 expected). {_REPICK}")
    return min(1.0, max(0.0, f))


def _marker(raw: Any, what: str) -> Marker:
    if not isinstance(raw, dict):
        raise ValueError(f"The viewer selection has a {what} that is not an object. {_REPICK}")
    m = Marker(x=_unit(raw.get("x"), f"{what} x"), y=_unit(raw.get("y"), f"{what} y"),
               label=str(raw.get("label") or ""))
    box = raw.get("box")
    if box is not None:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"The viewer selection has a {what} box that is not [x0, y0, x1, y1]. {_REPICK}")
        x0, y0, x1, y1 = (_unit(b, f"{what} box") for b in box)
        if x1 > x0 and y1 > y0:
            m.box = (x0, y0, x1, y1)
    return m


def _markers(raw: Any, what: str) -> List[Marker]:
    if raw in (None, ""):
        return []
    if not isinstance(raw, list):
        raise ValueError(f"The viewer selection's {what} list is not a list. {_REPICK}")
    return [_marker(r, what) for r in raw]


def parse(text: Any) -> Optional[Picks]:
    """The selection, or None when the widget is empty (the node then runs as it always did)."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        raise ValueError(f"The viewer selection (picks) is not valid JSON. {_REPICK}") from None
    if not isinstance(data, dict):
        raise ValueError(f"The viewer selection (picks) is not a JSON object. {_REPICK}")
    v = int(_num(data.get("v", VERSION), "version"))
    if v == 2:
        return _parse_v2(data, s)
    # nothing clicked yet (the viewer keeps the Find text before the first click): no selection, not an error
    if not any(data.get(k) for k in ("subject", "add", "excluded", "cut")):
        return None
    if v != VERSION:
        raise ValueError(f"The viewer selection was written by a newer version of this node (format {v}, this "
                         f"node reads up to {VERSION_MAX}). Update ComfyUI-CustomNodePacks, or pick again.")
    if data.get("subject") in (None, {}):
        raise ValueError(f"The viewer selection has no subject. Click the subject in the viewer first. {_REPICK}")
    frame = int(_num(data.get("frame", 0), "frame"))
    if frame < 0:
        raise ValueError(f"The viewer selection points at frame {frame}. {_REPICK}")
    plate = data.get("plate") if isinstance(data.get("plate"), dict) else None
    p = Picks(frame=frame, subject=_marker(data["subject"], "subject"),
              excluded=_markers(data.get("excluded"), "excluded object"),
              add=_markers(data.get("add"), "added part"), cut=_markers(data.get("cut"), "cut part"),
              text=str(data.get("text") or ""), model=str(data.get("model") or ""),
              plate={k: int(_num(plate[k], f"plate {k}")) for k in ("frames", "w", "h") if k in plate}
              if plate else None, raw=s)
    _read_hero(p, data)
    rng = data.get("range")
    if isinstance(rng, dict):
        p.range_start = max(0, int(_num(rng.get("start", frame), "range start")))
        p.range_count = max(1, int(_num(rng.get("count", 1), "range count")))
    return p


def check_plate(p: Picks, frames: int, width: int, height: int) -> List[str]:
    """Refuse a selection that cannot belong to this plate; return notes for the info output."""
    notes: List[str] = []
    if p.frame >= frames:
        raise ValueError(f"The selection was picked on frame {p.frame}, but the plate has {frames} frame"
                         f"{'s' if frames != 1 else ''}. {_REPICK}")
    if p.plate and p.plate.get("w") and p.plate.get("h"):
        a0 = p.plate["w"] / p.plate["h"]
        a1 = width / max(height, 1)
        if abs(a1 - a0) / a0 > ASPECT_TOLERANCE:
            raise ValueError(f"The plate changed shape since the selection was made ({p.plate['w']}x{p.plate['h']} "
                             f"then, {width}x{height} now). {_REPICK}")
        if (p.plate["w"], p.plate["h"]) != (width, height):
            notes.append(f"picked on a {p.plate['w']}x{p.plate['h']} plate, run on {width}x{height} "
                         "(points are relative, so they still land on the same spot)")
    if p.plate and p.plate.get("frames") and p.plate["frames"] != frames and not p.has_range:
        notes.append(f"picked on a {p.plate['frames']}-frame plate, run on {frames} frames")
    return notes


def frame_range(p: Picks, frames: int) -> Tuple[int, int]:
    """[start, stop) of the frames this run renders (the whole plate unless the helper asked for a chunk)."""
    if not p.has_range:
        return 0, frames
    start = min(p.range_start, frames - 1)
    stop = min(frames, start + int(p.range_count or 1))
    if not (start <= p.frame < stop):
        raise ValueError(f"The preview starts at frame {start} but the subject was picked on frame {p.frame}. "
                         "Preview from the pick frame, or pick on a frame inside the preview.")
    return start, stop


def rebase_to_range(p: Picks, frames: int) -> Tuple[Picks, Optional[str]]:
    """L9.547 (owner 2026-12-15, live test: "+ Anchor @ Frame 60" then Preview rendered frames 0-16, so the anchor
    could not be seen): a preview window that does NOT contain the pick frame but does contain a keyframe runs from
    its earliest keyframe - that keyframe's marks become the window's pick, the later keyframes stay keyframes. The
    pick frame's hero mask and cut regions belong to the pick frame, so they are not used in such a window.
    Unchanged (and no note) for v1, a run without a range, a window holding the pick frame, or a window with no
    keyframe (frame_range then reports it as before)."""
    if p.version != 2 or not p.has_range or frames < 1:
        return p, None
    start = min(int(p.range_start), frames - 1)
    stop = min(frames, start + int(p.range_count or 1))
    if start <= p.frame < stop:
        return p, None
    ks = sorted({f for o in p.objects if o.polarity == "pos" for f, m in o.keyframes.items()
                 if start <= f < stop and _keep_marks(m)})
    if not ks:
        return p, None
    import copy
    k = ks[0]
    q = copy.copy(p)
    objs = []
    for o in p.objects:
        m = o.keyframes.get(k) or Marks()
        objs.append(Obj(id=o.id, label=o.label, polarity=o.polarity, points=list(m.points), boxes=list(m.boxes),
                        strokes=list(m.strokes), keyframes={f: v for f, v in o.keyframes.items() if f != k}))
    q.objects = objs
    q.frame = int(k)
    q.hero_rle, q.cut_regions, q.seed_from_hero = None, [], False
    return q, (f"the preview window {start}-{stop - 1} does not hold the pick frame {p.frame}: it runs from keyframe "
               f"{k} (the pick frame's hero mask and cuts apply when the window holds frame {p.frame})")


def slice_frames(t: Any, start: int, stop: int, frames: int):
    """A per-frame input cut to the rendered range; a one-frame (or other-length) input is left as it is."""
    try:
        import torch
    except Exception:  # pragma: no cover
        return t
    if not isinstance(t, torch.Tensor) or (start, stop) == (0, frames):
        return t
    if t.ndim >= 3 and int(t.shape[0]) == frames:
        return t[start:stop]
    return t


def prompts(p: Picks, width: int, height: int, frame_offset: int = 0, at_frame: Optional[int] = None,
            object_ids: Optional[List[int]] = None) -> Prompts:
    """The selection in pixels of a ``width`` x ``height`` plate. v2 only: ``at_frame`` = the prompts of that
    keyframe (None = the pick frame), ``object_ids`` = only these positive objects (the "neg" ones always count)."""
    if p.version == 2:
        return _prompts_v2(p, width, height, frame_offset, at_frame=at_frame, object_ids=object_ids)
    if at_frame is not None and at_frame != p.frame:
        return Prompts(positive=[], negative=[], box=None, frame=max(0, int(at_frame) - frame_offset))
    W, H = float(width), float(height)

    def px(m: Marker) -> Tuple[float, float]:
        # pixel centres: 0..W-1, never on the far edge
        return (min(W - 1.0, m.x * W), min(H - 1.0, m.y * H))

    pos = [px(p.subject)] + [px(m) for m in p.add]
    neg = [px(m) for m in p.excluded] + [px(m) for m in p.cut]
    box = None
    if p.subject.box is not None:
        x0, y0, x1, y1 = p.subject.box
        for m in p.add:                           # an added part outside the subject's box widens it
            x0, y0, x1, y1 = min(x0, m.x), min(y0, m.y), max(x1, m.x), max(y1, m.y)
        mx, my = (x1 - x0) * BOX_MARGIN, (y1 - y0) * BOX_MARGIN
        x0, y0, x1, y1 = max(0.0, x0 - mx), max(0.0, y0 - my), min(1.0, x1 + mx), min(1.0, y1 + my)
        box = [int(round(x0 * W)), int(round(y0 * H)), int(round(x1 * W)), int(round(y1 * H))]
        if box[2] <= box[0] + 1 or box[3] <= box[1] + 1:
            box = None
    return Prompts(positive=pos, negative=neg, box=box, frame=max(0, p.frame - frame_offset))


def summary(p: Picks) -> Dict[str, Any]:
    """What the info output records about the selection (counts, never the coordinates' meaning)."""
    if p.version == 2:
        return {"v": 2, "frame": p.frame, "objects": [
            {"id": o.id, "label": o.label, "polarity": o.polarity, "points": len(o.points), "boxes": len(o.boxes),
             "strokes": len(o.strokes), "keyframes": sorted(o.keyframes)} for o in p.objects],
            "text": p.text, "model": p.model or ""}
    return {"frame": p.frame, "subject": p.subject.label or "point", "excluded": len(p.excluded),
            "add": len(p.add), "cut": len(p.cut), "text": p.text, "model": p.model or "",
            "box": p.subject.box is not None}


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Schema v2 (wave 1, 2026-12-03, ledger L9.428)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════

#: Interior negative points for a negative box: its centre and four points this far in from its corners (share of
#: the box size), so SAM is told "not this" without a point on the box's own edge.
NEG_BOX_INSET = 0.25
STROKE_MODES = ("paint", "erase", "find")


@dataclass
class Stroke:
    mode: str
    pts: List[Tuple[float, float]]
    r: float = 0.0
    soft: float = 0.0
    closed: bool = False


@dataclass
class Marks:
    points: List[Tuple[float, float, int]] = field(default_factory=list)
    boxes: List[Tuple[Tuple[float, float, float, float], int]] = field(default_factory=list)
    strokes: List[Stroke] = field(default_factory=list)


@dataclass
class Obj:
    id: int
    label: str = ""
    polarity: str = "pos"
    points: List[Tuple[float, float, int]] = field(default_factory=list)
    boxes: List[Tuple[Tuple[float, float, float, float], int]] = field(default_factory=list)
    strokes: List[Stroke] = field(default_factory=list)
    keyframes: Dict[int, Marks] = field(default_factory=dict)


def _label01(v: Any, what: str) -> int:
    if v in (None, ""):
        return 1
    if v in (0, 1, True, False) and not isinstance(v, float):
        return int(v)
    raise ValueError(f"The viewer selection has a {what} label {v!r} (1 = keep, 0 = take away expected). {_REPICK}")


def _marks(raw: Any, what: str) -> Marks:
    if raw in (None, ""):
        return Marks()
    if not isinstance(raw, dict):
        raise ValueError(f"The viewer selection's {what} is not an object. {_REPICK}")
    m = Marks()
    for i, pt in enumerate(raw.get("points") or []):
        if not isinstance(pt, dict):
            raise ValueError(f"The viewer selection has a {what} point that is not an object. {_REPICK}")
        m.points.append((_unit(pt.get("x"), f"{what} point x"), _unit(pt.get("y"), f"{what} point y"),
                         _label01(pt.get("label"), f"{what} point")))
    for bx in raw.get("boxes") or []:
        box = bx.get("box") if isinstance(bx, dict) else None
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"The viewer selection has a {what} box that is not [x0, y0, x1, y1]. {_REPICK}")
        x0, y0, x1, y1 = (_unit(b, f"{what} box") for b in box)
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        if x1 > x0 and y1 > y0:
            m.boxes.append(((x0, y0, x1, y1), _label01(bx.get("label"), f"{what} box")))
    for st in raw.get("strokes") or []:
        if not isinstance(st, dict):
            raise ValueError(f"The viewer selection has a {what} stroke that is not an object. {_REPICK}")
        mode = str(st.get("mode") or "paint")
        if mode not in STROKE_MODES:
            raise ValueError(f"The viewer selection has a {what} stroke of kind {mode!r} (paint, erase or find "
                             f"expected). {_REPICK}")
        pts = st.get("pts")
        if not isinstance(pts, list) or not pts:
            raise ValueError(f"The viewer selection has a {what} stroke with no points. {_REPICK}")
        path = []
        for q in pts:
            if not isinstance(q, (list, tuple)) or len(q) != 2:
                raise ValueError(f"The viewer selection has a {what} stroke point that is not [x, y]. {_REPICK}")
            path.append((_unit(q[0], f"{what} stroke x"), _unit(q[1], f"{what} stroke y")))
        r = _num(st.get("r", 0.0), f"{what} stroke radius")
        soft = _num(st.get("soft", 0.0), f"{what} stroke softness")
        if r < 0 or r > 1 or soft < 0 or soft > 1:
            raise ValueError(f"The viewer selection has a {what} stroke with radius {r:.3f} / softness {soft:.3f} "
                             f"(0..1 expected). {_REPICK}")
        m.strokes.append(Stroke(mode=mode, pts=path, r=r, soft=soft, closed=bool(st.get("closed"))))
    return m


def _parse_v2(data: Dict[str, Any], raw: str) -> Optional[Picks]:
    objs_raw = data.get("objects")
    if objs_raw in (None, ""):
        objs_raw = []
    if not isinstance(objs_raw, list):
        raise ValueError(f"The viewer selection's objects list is not a list. {_REPICK}")
    frame = int(_num(data.get("frame", 0), "frame"))
    if frame < 0:
        raise ValueError(f"The viewer selection points at frame {frame}. {_REPICK}")
    objects: List[Obj] = []
    seen = set()
    for i, o in enumerate(objs_raw):
        if not isinstance(o, dict):
            raise ValueError(f"The viewer selection has an object that is not an object. {_REPICK}")
        oid = int(_num(o.get("id", i + 1), "object id"))
        if oid in seen:
            raise ValueError(f"The viewer selection has two objects with id {oid}. {_REPICK}")
        seen.add(oid)
        pol = str(o.get("polarity") or "pos")
        if pol not in ("pos", "neg"):
            raise ValueError(f"The viewer selection has an object with polarity {pol!r} (pos or neg expected). "
                             f"{_REPICK}")
        what = f"object {oid}"
        base = _marks(o, what)
        kf: Dict[int, Marks] = {}
        kraw = o.get("keyframes") or {}
        if not isinstance(kraw, dict):
            raise ValueError(f"The viewer selection's {what} keyframes are not a {{frame: marks}} map. {_REPICK}")
        for k, v in kraw.items():
            f = int(_num(k, f"{what} keyframe"))
            if f < 0:
                raise ValueError(f"The viewer selection has a {what} keyframe on frame {f}. {_REPICK}")
            kf[f] = _marks(v, f"{what} keyframe {f}")
        objects.append(Obj(id=oid, label=str(o.get("label") or ""), polarity=pol, points=base.points,
                           boxes=base.boxes, strokes=base.strokes, keyframes=kf))

    def _has(o: Obj) -> bool:
        return bool(o.points or o.boxes or o.strokes or any(m.points or m.boxes or m.strokes
                                                             for m in o.keyframes.values()))
    if not any(_has(o) for o in objects):
        return None                                   # nothing marked yet: no selection, not an error
    if not any(o.polarity == "pos" and _has(o) for o in objects):
        raise ValueError("The viewer selection only says what to take away. Mark the subject too (a positive "
                         f"point, box or brush stroke). {_REPICK}")
    plate = data.get("plate") if isinstance(data.get("plate"), dict) else None
    first = next(o for o in objects if o.polarity == "pos" and _has(o))
    anchor = next(((x, y) for x, y, l in first.points if l == 1), None)
    if anchor is None and first.boxes:
        b = first.boxes[0][0]
        anchor = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    p = Picks(frame=frame, subject=Marker(x=anchor[0] if anchor else 0.5, y=anchor[1] if anchor else 0.5,
                                          label=first.label),
              text=str(data.get("text") or ""), model=str(data.get("model") or ""),
              plate={k: int(_num(plate[k], f"plate {k}")) for k in ("frames", "w", "h") if k in plate}
              if plate else None, raw=raw, version=2, objects=objects)
    _read_hero(p, data)
    rng = data.get("range")
    if isinstance(rng, dict):
        p.range_start = max(0, int(_num(rng.get("start", frame), "range start")))
        p.range_count = max(1, int(_num(rng.get("count", 1), "range count")))
    return p


# ── strokes -> SAM points (PORTED FROM: ComfyUI-AusBoss nodes/_mask_by_touch_helpers.py _path, stroke_length,
#    along_stroke, _inside, find_points; MIT, Copyright (c) 2026 ausboss - see NOTICE) ─────────────────────────────
FIND_MANY = 4
FIND_MANY_LENGTH = 0.05


def _path(pts) -> list:
    """The stroke's points without the ones that repeat the point before."""
    path = []
    for point in pts:
        point = (float(point[0]), float(point[1]))
        if not path or point != path[-1]:
            path.append(point)
    return path


def stroke_length(pts) -> float:
    import math
    path = _path(pts)
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def along_stroke(pts, count: int, ends: bool = True) -> list:
    """`count` whole-pixel points spread evenly along a stroke by length (ends: first/last are the stroke's ends;
    otherwise the middles of `count` equal parts). One point is the middle."""
    import math
    path = _path(pts)
    if not path:
        return []
    lengths = [math.dist(a, b) for a, b in zip(path, path[1:])]
    total = sum(lengths)
    if total <= 0 or count <= 1:
        places = [0.5]
    elif ends:
        places = [index / (count - 1) for index in range(count)]
    else:
        places = [(index + 0.5) / count for index in range(count)]
    points = []
    for place in places:
        left = place * total
        spot = path[-1]
        for a, b, length in zip(path, path[1:], lengths):
            if left <= length:
                t = left / length if length else 0.0
                spot = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                break
            left -= length
        point = (int(round(spot[0])), int(round(spot[1])))
        if point not in points:
            points.append(point)
    return points


def _inside(points, height: int, width: int) -> list:
    return [(x, y) for x, y in points if 0 <= x < int(width) and 0 <= y < int(height)]


def find_points(pts, height: int, width: int) -> tuple:
    """(four points, two points) spread along a find stroke, its overshooting ends left out; four only for a stroke
    at least 5 % of the long side long. The run has no SAM answers to choose between (AusBoss choose_found needs
    them), so it sends the four when there are four, else the two."""
    path = _path(pts)
    if len(_inside(path, height, width)) < len(path):
        path = _inside(along_stroke(pts, 129, ends=True), height, width)
    long_enough = stroke_length(path) >= FIND_MANY_LENGTH * max(int(height), int(width))
    many = _inside(along_stroke(path, FIND_MANY, ends=False), height, width) if long_enough else []
    pair = _inside(along_stroke(path, 2, ends=False), height, width)
    return (many if len(many) > len(pair) else []), pair


# ── v2 -> backend prompts ─────────────────────────────────────────────────────────────────────────────────────────

def neg_box_points(box_px: List[int]) -> List[Tuple[float, float]]:
    """A negative box as negative points SAM understands: the centre and four corners pulled NEG_BOX_INSET in."""
    x0, y0, x1, y1 = (float(v) for v in box_px)
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    i = NEG_BOX_INSET
    return [(cx, cy), (x0 + i * w, y0 + i * h), (x1 - i * w, y0 + i * h), (x0 + i * w, y1 - i * h),
            (x1 - i * w, y1 - i * h)]


def marks_at(o: Obj, frame: int) -> Marks:
    """The object's marks on ``frame``: its own (they belong to the pick frame) plus that frame's keyframe."""
    m = Marks(points=list(o.points), boxes=list(o.boxes), strokes=list(o.strokes))
    k = o.keyframes.get(frame)
    if k is not None:
        m.points += k.points
        m.boxes += k.boxes
        m.strokes += k.strokes
    return m


def _marks_on(o: Obj, frame: int, pick_frame: int) -> Marks:
    """The object's marks on ``frame``: on the pick frame its own + that frame's keyframe, elsewhere the keyframe's."""
    if frame == pick_frame:
        return marks_at(o, frame)
    k = o.keyframes.get(frame)
    return Marks(points=list(k.points), boxes=list(k.boxes), strokes=list(k.strokes)) if k else Marks()


def _prompt_marks(m: Marks) -> bool:
    """Marks a tracker can be re-prompted with (points, boxes, find strokes); paint / erase only edit the matte."""
    return bool(m.points or m.boxes or any(s.mode == "find" for s in m.strokes))


def _keep_marks(m: Marks) -> bool:
    """A positive object's marks that say where it IS (keep point, positive box, find stroke, or paint/lasso stroke)."""
    return bool(any(l == 1 for _x, _y, l in m.points) or any(l == 1 for _b, l in m.boxes)
                or any(s.mode in ("find", "paint") for s in m.strokes))


def _keyframe_test(p: Picks):
    """L9.659: the test a KEYFRAME must pass to re-prompt the tracker: a keep point, a positive box or a find stroke.
    Paint there is a touch-up of that frame only; on the pick frame it still starts an object (_keep_marks). When the
    whole selection has nothing else to start from (brushed on keyframes only), paint counts on keyframes too."""
    def strong(m: Marks) -> bool:
        return _keep_marks(Marks(points=m.points, boxes=m.boxes, strokes=[s for s in m.strokes if s.mode == "find"]))

    started = any(o.polarity == "pos" and (_keep_marks(_marks_on(o, p.frame, p.frame))
                                           or any(strong(m) for m in o.keyframes.values())) for o in p.objects)
    return strong if started else _keep_marks


def keyframes_in(p: Picks, start: int = 0, stop: Optional[int] = None) -> List[int]:
    """The keyframes other than the pick frame inside [start, stop), sorted (any mark at all)."""
    if p.version != 2:
        return []
    fs = {f for o in p.objects for f, m in o.keyframes.items()
          if f != p.frame and (m.points or m.boxes or m.strokes)}
    return sorted(f for f in fs if f >= start and (stop is None or f < stop))


def reprompt_frames(p: Picks, start: int = 0, stop: Optional[int] = None) -> List[int]:
    """The keyframes inside [start, stop) where some positive object has a keep mark - the frames a tracker is
    re-prompted on. A keyframe with only paint / erase strokes or only take-away marks just edits its frame."""
    if p.version != 2:
        return []
    out = []
    says_where = _keyframe_test(p)
    for f in keyframes_in(p, start, stop):
        if any(o.polarity == "pos" and says_where(o.keyframes.get(f) or Marks()) for o in p.objects):
            out.append(f)
    return out


def object_frames(p: Picks, start: int = 0, stop: Optional[int] = None) -> Dict[int, List[int]]:
    """Per positive object: the frames it is (re-)prompted on - the pick frame when it has a keep mark there, and
    every keyframe inside [start, stop) where it has one. Objects with none are left out (paint-only objects)."""
    out: Dict[int, List[int]] = {}
    if p.version != 2:
        return out
    says_where = _keyframe_test(p)
    for o in p.objects:
        if o.polarity != "pos":
            continue
        fs = [f for f in sorted({p.frame, *o.keyframes}) if (f == p.frame or (f >= start and (stop is None or
              f < stop))) and (_keep_marks if f == p.frame else says_where)(_marks_on(o, f, p.frame))]
        if fs:
            out[o.id] = fs
    return out


def segment_selection(p: Picks, frame: int, start: int, count: int) -> Picks:
    """A copy of the selection whose pick frame is ``frame`` (its marks there become the objects' own marks), no
    other keyframes, and the range [start, start + count). The cascade / SeC re-prompt runs one per keyframe."""
    import copy
    q = copy.copy(p)
    objs = []
    for o in p.objects:
        m = _marks_on(o, frame, p.frame)
        objs.append(Obj(id=o.id, label=o.label, polarity=o.polarity, points=m.points, boxes=m.boxes,
                        strokes=[s for s in m.strokes if s.mode == "find"], keyframes={}))
    q.objects = objs
    q.frame = int(frame)
    q.range_start, q.range_count = int(start), max(1, int(count))
    return q


def _prompts_v2(p: Picks, width: int, height: int, frame_offset: int = 0, at_frame: Optional[int] = None,
                object_ids: Optional[List[int]] = None) -> Prompts:
    W, H = float(width), float(height)
    short = min(W, H)

    def px(x: float, y: float) -> Tuple[float, float]:
        return (min(W - 1.0, x * W), min(H - 1.0, y * H))

    def box_px(b) -> List[int]:
        return [int(round(b[0] * W)), int(round(b[1] * H)), int(round(b[2] * W)), int(round(b[3] * H))]

    pos: List[Tuple[float, float]] = []
    neg: List[Tuple[float, float]] = []
    pos_boxes: List[Tuple[Tuple[float, float, float, float], List[Tuple[float, float]]]] = []
    neg_boxes: List[List[int]] = []
    strokes: List[Dict[str, Any]] = []
    notes: List[str] = []
    at = p.frame if at_frame is None else int(at_frame)
    for o in p.objects:
        if object_ids is not None and o.polarity == "pos" and o.id not in object_ids:
            continue
        m = _marks_on(o, at, p.frame)
        keep = o.polarity == "pos"
        own_pos = [(x, y) for x, y, l in m.points if l == 1]
        for x, y, l in m.points:
            if keep:
                (pos if l == 1 else neg).append(px(x, y))
            elif l == 1:                                 # a positive mark on a "take away" object = negative
                neg.append(px(x, y))
        for b, l in m.boxes:
            if keep and l == 1:
                pos_boxes.append((b, own_pos))
            elif keep or l == 1:
                neg_boxes.append(box_px(b))
        for s in m.strokes:
            path_px = [px(x, y) for x, y in s.pts]
            if s.mode == "find":
                many, pair = find_points(path_px, int(H), int(W))
                pts = [(float(a), float(b)) for a, b in (many or pair)]
                (pos if keep else neg).extend(pts)
                continue
            add = (s.mode == "paint") == keep
            if not keep and s.mode == "erase":
                notes.append(f"an erase stroke on the 'take away' object {o.label or o.id} does nothing (paint on it "
                             "takes away; erase belongs on a subject)")
                continue
            strokes.append({"mode": "paint" if add else "erase", "r": max(0.5, s.r * short), "soft": s.soft,
                            "pts": path_px, "closed": s.closed})
    box = None
    if pos_boxes:
        x0 = min(b[0] for b, _ in pos_boxes); y0 = min(b[1] for b, _ in pos_boxes)
        x1 = max(b[2] for b, _ in pos_boxes); y1 = max(b[3] for b, _ in pos_boxes)
        for _, own in pos_boxes:                      # a positive point outside its box widens it (as v1's adds)
            for x, y in own:
                x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
        mx, my = (x1 - x0) * BOX_MARGIN, (y1 - y0) * BOX_MARGIN
        x0, y0, x1, y1 = max(0.0, x0 - mx), max(0.0, y0 - my), min(1.0, x1 + mx), min(1.0, y1 + my)
        box = [int(round(x0 * W)), int(round(y0 * H)), int(round(x1 * W)), int(round(y1 * H))]
        if box[2] <= box[0] + 1 or box[3] <= box[1] + 1:
            box = None
        if len(pos_boxes) > 1:
            notes.append(f"{len(pos_boxes)} positive boxes: the backends take one box, so their union is sent "
                         "(the points still tell the objects apart)")
    for nb in neg_boxes:
        neg.extend(neg_box_points(nb))
    if not pos and box is not None:                 # SAM's points prompt needs one positive: the box centre
        pos.append(((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0))
    if at != p.frame:                                 # a keyframe's prompts: its own edits are that frame's
        return Prompts(positive=pos, negative=neg, box=box, frame=max(0, at - frame_offset), notes=notes,
                       frame_strokes={at - frame_offset: strokes} if strokes else {},
                       frame_neg_boxes={at - frame_offset: neg_boxes} if neg_boxes else {})
    if neg_boxes:
        notes.append(f"{len(neg_boxes)} negative box(es): sent as negative points and cut out of the matte after "
                     "segmentation, on every frame")
    if strokes:
        notes.append(f"{len(strokes)} brush / lasso stroke(s) composited onto the matte of the pick frame "
                     f"{p.frame} after segmentation")
    # wave 3: the other keyframes' paint / erase strokes and negative boxes edit their own frame
    frame_strokes: Dict[int, List[Dict[str, Any]]] = {}
    frame_neg_boxes: Dict[int, List[List[int]]] = {}
    if object_ids is None:
        for f in keyframes_in(p):
            kp = _prompts_v2(p, width, height, frame_offset, at_frame=f)
            frame_strokes.update(kp.frame_strokes)
            frame_neg_boxes.update(kp.frame_neg_boxes)
            notes.extend(n for n in kp.notes if n not in notes)
        n_st = sum(len(v) for v in frame_strokes.values())
        if n_st:
            notes.append(f"{n_st} brush / lasso stroke(s) on keyframe(s) "
                         f"{', '.join(str(k + frame_offset) for k in sorted(frame_strokes))} composited onto those "
                         "frames' matte")
        if frame_neg_boxes:
            notes.append(f"negative box(es) on keyframe(s) "
                         f"{', '.join(str(k + frame_offset) for k in sorted(frame_neg_boxes))} cut out of those "
                         "frames' matte")
    return Prompts(positive=pos, negative=neg, box=box, frame=max(0, p.frame - frame_offset),
                   neg_boxes=neg_boxes, strokes=strokes, notes=notes, frame_strokes=frame_strokes,
                   frame_neg_boxes=frame_neg_boxes)


# ── wave 3: keyframes -> an ONYX scene (one tracker session, re-seeded per object at each of its keyframes) ────────
#: ONYX tracks at most this many objects in one session (_onyx_pipeline.MAX_OBJECTS).
SCENE_MAX_OBJECTS = 16


def scene_json(p: Picks, width: int, height: int, frame_offset: int, frames: int, *, direction: str = "forward",
               start_frame: int = 0, max_frames: int = 0) -> Tuple[Dict[str, Any], Dict[int, List[int]]]:
    """(the scene_prompts dict ONYX reads, {object id: plate frames it is prompted on}).

    Each positive object becomes an ONYX object with one keyframe per frame it has a keep mark on (the pick frame
    and its own keyframes); the take-away objects' marks on that frame go in as its negative points. The tracker
    (core SAM 3 / SAM 3.1, segmenters/_core_sam3.CoreVideoTracker) tracks each object from each of its keyframes to
    the next one, so a keyframe corrects the object from that frame on. Pixel coordinates, run-local frames."""
    plan = object_frames(p, frame_offset, frame_offset + int(frames))
    if len(plan) > SCENE_MAX_OBJECTS:
        raise ValueError(f"The selection has {len(plan)} objects to track; the video tracker takes at most "
                         f"{SCENE_MAX_OBJECTS}. Merge some objects in the viewer, or remove some.")
    objs = []
    by_id = {o.id: o for o in p.objects}
    for n, (oid, fs) in enumerate(plan.items(), start=1):
        kfs = []
        for f in fs:
            pr = prompts(p, width, height, frame_offset, at_frame=f, object_ids=[oid])
            pos_pts = [[round(x, 2), round(y, 2)] for x, y in pr.positive]
            # Brush-only / Lasso-only seed: provide a valid interior point from the paint stroke so scene_prompts
            # parses cleanly (ONYX still seeds from the exact painted mask via seed_edits -> hero_mask -> add_mask!)
            if not pos_pts and not pr.box:
                rf_local = int(f - frame_offset)
                st_list = pr.strokes if f == p.frame else pr.frame_strokes.get(rf_local, [])
                for s in st_list:
                    if s.get("mode") == "paint" and s.get("pts"):
                        pts_s = s["pts"]
                        cx = sum(pt[0] for pt in pts_s) / len(pts_s)
                        cy = sum(pt[1] for pt in pts_s) / len(pts_s)
                        pos_pts.append([round(float(cx), 2), round(float(cy), 2)])
                        break
            kf: Dict[str, Any] = {"frame": int(f - frame_offset), "points": {
                "positive": pos_pts,
                "negative": [[round(x, 2), round(y, 2)] for x, y in pr.negative]}}
            if pr.box:
                kf["box"] = list(pr.box)
            kfs.append(kf)
        objs.append({"id": n, "label": by_id[oid].label or f"object {oid}", "keyframes": kfs})
    scene = {"version": 1, "objects": objs, "tracking": {"direction": str(direction or "forward"),
                                                          "start_frame": max(0, int(start_frame)),
                                                          "max_frames": max(0, int(max_frames))}}
    return scene, plan


# ── L9.547 P0CUT: the viewer's hero mask + cut regions (picks.hero_mask / cut_regions, js/c2c_viewer core.js) ─────
#: the largest RLE grid accepted (core.js sends at most 256 px on the long side)
RLE_MAX_PIXELS = 4096 * 4096


def _rle(raw: Any) -> Optional[Dict[str, Any]]:
    """A {w, h, runs} RLE as core.js encodeMaskRle writes it, or None when it is missing or malformed (the picks are
    then read as the older viewer wrote them)."""
    if not isinstance(raw, dict):
        return None
    try:
        w, h = int(raw.get("w")), int(raw.get("h"))
        runs = [int(r) for r in raw.get("runs")]
    except (TypeError, ValueError):
        return None
    if w < 1 or h < 1 or w * h > RLE_MAX_PIXELS or not runs or any(r < 0 for r in runs) or sum(runs) > w * h:
        return None
    return {"w": w, "h": h, "runs": runs}


def _read_hero(p: Picks, data: Dict[str, Any]) -> None:
    p.hero_rle = _rle(data.get("hero_mask"))
    p.seed_from_hero = data.get("seed_from_hero") is True
    regions = []
    raw_regions = data.get("cut_regions")
    for r in raw_regions if isinstance(raw_regions, list) else []:
        if not isinstance(r, dict):
            continue
        try:
            x, y = _unit(r.get("x"), "cut region x"), _unit(r.get("y"), "cut region y")
        except ValueError:
            continue
        box = r.get("box")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            try:
                box = [min(1.0, max(0.0, float(b))) for b in box]
            except (TypeError, ValueError):
                box = None
            if box is not None and not (box[2] > box[0] and box[3] > box[1]):
                box = None
        else:
            box = None
        regions.append({"x": x, "y": y, "box": box, "rle": _rle(r.get("rle"))})
    p.cut_regions = regions


def decode_rle(rle: Dict[str, Any], height: Optional[int] = None, width: Optional[int] = None):
    """core.js decodeMaskRle: row-major runs that start with a run of zeros (0 when the first pixel is set) and
    alternate. Resized nearest-neighbour to ``height`` x ``width`` (pixel centres, as core.js downsampleMask).
    bool (H, W)."""
    import numpy as np
    w, h = int(rle["w"]), int(rle["h"])
    flat = np.zeros(w * h, bool)
    idx, val = 0, False
    for run in rle["runs"]:
        end = min(flat.size, idx + int(run))
        if val:
            flat[idx:end] = True
        idx, val = end, not val
    m = flat.reshape(h, w)
    H, W = int(height or h), int(width or w)
    if (H, W) == (h, w):
        return m
    ys = np.minimum(h - 1, np.floor((np.arange(H) + 0.5) * h / H).astype(np.int64))
    xs = np.minimum(w - 1, np.floor((np.arange(W) + 0.5) * w / W).astype(np.int64))
    return m[ys][:, xs]


def has_cut_seed(p: Picks) -> bool:
    """The selection has cut parts: ONYX then seeds object 1 with a mask (the viewer's hero mask, else subject minus
    each cut). Without cuts the run is as before, hero mask or not: the hero is at most 256 px on its long side, and
    since 21cd2c4 a v2 hero without a detection holds only the strokes. v2 needs the hero and the cut regions (the
    viewer sends both only when it had a detection). ``seed_from_hero: true`` (sent by the viewer only for a Color-K
    subject, brush / lasso roto or seed-frame edits) seeds object 1 from a valid hero mask even without cuts."""
    if p.hero_rle is not None and p.seed_from_hero:
        return True
    if p.version == 1:
        return bool(p.cut or p.cut_regions)
    return bool(p.hero_rle is not None and p.cut_regions)


def cut_seed(p: Picks, width: int, height: int, frame_offset: int = 0) -> Optional[Dict[str, Any]]:
    """Object 1's seed on the pick frame when the selection has a hero mask or cut parts, else None (the run is as
    before). Plain data (fingerprintable): ``hero`` = the viewer's exact mask (RLE) or None; without it the seed is
    built like the viewer did (pos + subject box only, each cut detected on its own and subtracted). ``cuts`` = every
    cut region (point, box in pixels, RLE or None) - also the objects tracked and subtracted on the other frames."""
    if not has_cut_seed(p):
        return None
    W, H = float(width), float(height)

    def px(x: float, y: float) -> List[float]:
        return [float(min(W - 1.0, x * W)), float(min(H - 1.0, y * H))]

    def bpx(b) -> List[int]:
        return [int(round(b[0] * W)), int(round(b[1] * H)), int(round(b[2] * W)), int(round(b[3] * H))]

    if p.cut_regions:
        cuts = [{"pt": px(r["x"], r["y"]), "box": bpx(r["box"]) if r.get("box") else None, "rle": r.get("rle")}
                for r in p.cut_regions]
    else:
        cuts = [{"pt": px(m.x, m.y), "box": bpx(m.box) if m.box else None, "rle": None} for m in p.cut]
    if p.version == 1:
        pos = [px(p.subject.x, p.subject.y)] + [px(m.x, m.y) for m in p.add]
        neg = [px(m.x, m.y) for m in p.excluded]
        boxes = [bpx(p.subject.box)] if p.subject.box else []
    else:
        pos, neg, boxes = [], [], []
    return {"hero": p.hero_rle, "pos": pos, "neg": neg, "boxes": boxes, "cuts": cuts,
            "frame": max(0, int(p.frame) - int(frame_offset))}


# ── L9.547 owner triage #6: take-away points kept out on EVERY frame, not only the pick frame ─────────────────────

def neg_point_cuts_all(p: Picks, width: int, height: int, frame_offset: int = 0,
                       frames: Optional[int] = None) -> List[Dict[str, Any]]:
    """Like ``neg_point_cuts``, but for EVERY prompted frame (the pick frame AND every keyframe in range) that
    carries take-away (label == 0) points on the single positive object. Each returned dict has the same schema as
    ``neg_point_cuts`` (run-local ``frame``, ``pos``, ``neg``, ``boxes``, ``cuts``)."""
    if p.version != 2:
        return []
    stop = (int(frame_offset) + int(frames)) if frames is not None else None
    plan = object_frames(p, int(frame_offset), stop)
    if len(plan) != 1:
        return []
    oid, fs = next(iter(plan.items()))
    obj = next((o for o in p.objects if o.id == oid), None)
    if obj is None:
        return []
    W, H = float(width), float(height)

    def px(x: float, y: float) -> List[float]:
        return [float(min(W - 1.0, x * W)), float(min(H - 1.0, y * H))]

    out: List[Dict[str, Any]] = []
    for f in fs:
        m = _marks_on(obj, f, p.frame)
        negs = [(x, y) for x, y, l in m.points if l == 0]
        if not negs:
            continue
        rf = int(f) - int(frame_offset)
        if rf < 0 or (frames is not None and rf >= int(frames)):
            continue
        out.append({
            "pos": [px(x, y) for x, y, l in m.points if l == 1],
            "neg": [px(x, y) for x, y in negs],
            "boxes": [[int(round(b[0] * W)), int(round(b[1] * H)), int(round(b[2] * W)), int(round(b[3] * H))]
                      for b, l in m.boxes if l == 1],
            "cuts": [{"pt": px(x, y), "box": None, "rle": None} for x, y in negs],
            "frame": rf,
            "plate_frame": int(f),
        })
    return out


def neg_point_cuts(p: Picks, width: int, height: int, frame_offset: int = 0) -> Optional[Dict[str, Any]]:
    """The subject's pick-frame seed with each take-away point as a cut, or None.

    Before: a take-away point on the subject only steered SAM's seed on the pick frame; the tracker never saw it again,
    so a region that entered later (the owner's face, cropped on frame 0, in from about frame 48) was masked. Each
    such point now becomes a point cut - detected on its own, guarded against swallowing the subject
    (_onyx_pipeline.cut_masks), tracked as its own object and subtracted on every frame (P0CUT), the way an
    Alt-click cut already was. Only for a v2 selection with exactly ONE positive object marked on the pick frame
    (the scene numbers it 1); several subjects keep the old behaviour. Plain data (fingerprintable)."""
    if p.version != 2:
        return None
    pos_objs = [o for o in p.objects if o.polarity == "pos" and _keep_marks(_marks_on(o, p.frame, p.frame))]
    if len(pos_objs) != 1:
        return None
    m = _marks_on(pos_objs[0], p.frame, p.frame)
    negs = [(x, y) for x, y, l in m.points if l == 0]
    if not negs:
        return None
    W, H = float(width), float(height)

    def px(x: float, y: float) -> List[float]:
        return [float(min(W - 1.0, x * W)), float(min(H - 1.0, y * H))]
    return {"pos": [px(x, y) for x, y, l in m.points if l == 1], "neg": [px(x, y) for x, y in negs],
            "boxes": [[int(round(b[0] * W)), int(round(b[1] * H)), int(round(b[2] * W)), int(round(b[3] * H))]
                      for b, l in m.boxes if l == 1],
            "cuts": [{"pt": px(x, y), "box": None, "rle": None} for x, y in negs],
            "frame": max(0, int(p.frame) - int(frame_offset))}


# ── L9.547 carry: a seed frame's paint / erase / negative boxes reach the TRACKER (not only the finished matte) ────

def seed_edits(p: Picks, width: int, height: int, frame_offset: int, frames: int,
               plan: Optional[Dict[int, List[int]]] = None) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """{(scene object id, run-local frame): prompts + edits} for every seed frame of a positive object that carries
    paint / erase strokes or negative boxes. Scene object ids are 1..N in ``plan`` order, as scene_json numbers them.
    Seed frames without edits get no entry (their seeding is unchanged). Each positive box is kept on its own and
    without BOX_MARGIN, as the viewer detects it (nodes/c2c_viewer/detect.py). Plain data only (fingerprintable)."""
    out: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if p.version != 2:
        return out
    if plan is None:
        plan = object_frames(p, frame_offset, frame_offset + int(frames))
    W, H = float(width), float(height)
    by_id = {o.id: o for o in p.objects}
    for n, (oid, fs) in enumerate(plan.items(), start=1):
        for f in fs:
            rf = int(f) - int(frame_offset)
            pr = prompts(p, width, height, frame_offset, at_frame=f, object_ids=[oid])
            if f == p.frame:
                strokes, nboxes = list(pr.strokes), [list(b) for b in pr.neg_boxes]
            else:
                strokes = list(pr.frame_strokes.get(rf, []))
                nboxes = [list(b) for b in pr.frame_neg_boxes.get(rf, [])]
            if not (strokes or nboxes):
                continue
            m = _marks_on(by_id[oid], f, p.frame)
            boxes = [[int(round(b[0] * W)), int(round(b[1] * H)), int(round(b[2] * W)), int(round(b[3] * H))]
                     for b, l in m.boxes if l == 1]
            # the viewer's own clicks (no box-centre point added for a box-only object); find strokes -> pr.positive
            own = [(min(W - 1.0, x * W), min(H - 1.0, y * H)) for x, y, l in m.points if l == 1]
            pos = own if (own or boxes) else list(pr.positive)
            out[(n, rf)] = {"pos": [[float(x), float(y)] for x, y in pos],
                            "neg": [[float(x), float(y)] for x, y in pr.negative],
                            "boxes": boxes,
                            "strokes": [{"mode": s["mode"], "r": float(s["r"]), "soft": float(s["soft"]),
                                         "pts": [[float(x), float(y)] for x, y in s["pts"]],
                                         "closed": bool(s.get("closed"))} for s in strokes],
                            "neg_boxes": nboxes}
    return out


def hero_mask(masks, entry: Dict[str, Any], height: int, width: int):
    """The seed mask the tracker starts from: the union of ``masks`` (the detections the viewer showed), negative
    boxes cut out, then the strokes in order (paint = max, erase = multiply by 1 - coverage). float32 (H, W)."""
    import numpy as np
    H, W = int(height), int(width)
    a = np.zeros((H, W), np.float32)
    for m in masks or []:
        m = np.asarray(m, np.float32)
        if m.shape == (H, W):
            a = np.maximum(a, m)
    for x0, y0, x1, y1 in entry.get("neg_boxes") or []:
        x0, x1 = max(0, min(W, int(x0))), max(0, min(W, int(x1)))
        y0, y1 = max(0, min(H, int(y0))), max(0, min(H, int(y1)))
        if x1 > x0 and y1 > y0:
            a[y0:y1, x0:x1] = 0
    for s in entry.get("strokes") or []:
        cov = stroke_coverage(s, H, W)
        a = np.maximum(a, cov) if s["mode"] == "paint" else a * (1 - cov)
    return np.clip(a, 0, 1).astype(np.float32)


# ── strokes and negative boxes onto a matte (after segmentation) ──────────────────────────────────────────────────

def stroke_coverage(stroke: Dict[str, Any], height: int, width: int):
    """One stroke in pixels -> float32 (H, W) coverage 0..1. A round brush along the path (solid out to
    r * (1 - soft), fading linearly to 0 at r), or, closed, the filled lasso polygon (hard edge)."""
    import numpy as np
    H, W = int(height), int(width)
    out = np.zeros((H, W), np.float32)
    pts = _path(stroke.get("pts") or [])
    if not pts or H < 1 or W < 1:
        return out
    if stroke.get("closed") and len(pts) >= 3:
        xs = np.array([q[0] for q in pts], np.float64)
        ys = np.array([q[1] for q in pts], np.float64)
        x0, x1 = max(0, int(np.floor(xs.min()))), min(W - 1, int(np.ceil(xs.max())))
        y0, y1 = max(0, int(np.floor(ys.min()))), min(H - 1, int(np.ceil(ys.max())))
        if x1 < x0 or y1 < y0:
            return out
        gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1].astype(np.float64)
        inside = np.zeros(gx.shape, bool)
        j = len(pts) - 1
        for i in range(len(pts)):                     # even-odd ray casting at pixel centres
            xi, yi, xj, yj = xs[i], ys[i], xs[j], ys[j]
            cond = (yi > gy) != (yj > gy)
            with np.errstate(divide="ignore", invalid="ignore"):
                xc = (xj - xi) * (gy - yi) / (yj - yi) + xi
            inside ^= cond & (gx < xc)
            j = i
        out[y0:y1 + 1, x0:x1 + 1] = inside.astype(np.float32)
        return out
    r = max(0.5, float(stroke.get("r") or 0.5))
    soft = min(1.0, max(0.0, float(stroke.get("soft") or 0.0)))
    xs = [q[0] for q in pts]
    ys = [q[1] for q in pts]
    x0, x1 = max(0, int(np.floor(min(xs) - r))), min(W - 1, int(np.ceil(max(xs) + r)))
    y0, y1 = max(0, int(np.floor(min(ys) - r))), min(H - 1, int(np.ceil(max(ys) + r)))
    if x1 < x0 or y1 < y0:
        return out
    gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1].astype(np.float64)
    d = np.full(gx.shape, np.inf)
    segs = list(zip(pts, pts[1:])) or [(pts[0], pts[0])]
    for (ax, ay), (bx, by) in segs:
        vx, vy = bx - ax, by - ay
        ll = vx * vx + vy * vy
        t = np.clip(((gx - ax) * vx + (gy - ay) * vy) / ll, 0, 1) if ll > 0 else 0.0
        d = np.minimum(d, np.hypot(gx - (ax + t * vx), gy - (ay + t * vy)))
    if soft <= 0:
        cov = (d <= r).astype(np.float32)
    else:
        cov = np.clip((r - d) / (r * soft), 0, 1).astype(np.float32)
    out[y0:y1 + 1, x0:x1 + 1] = cov
    return out


def apply_edits(alpha, pr: Prompts, stroke_frame: Optional[int] = None, skip_stroke_frames=()):
    """The matte (B, H, W float tensor) with the v2 edits: negative boxes cut out on every frame, then strokes in
    order on ``stroke_frame`` (paint = max, erase = multiply by 1 - coverage). Unchanged when there are no edits.
    ``skip_stroke_frames``: frames whose strokes already seeded the tracker (L9.547 XC#7: not applied twice)."""
    import torch
    if not pr.has_edits or not isinstance(alpha, torch.Tensor) or alpha.ndim != 3:
        return alpha
    a = alpha.clone()
    B, H, W = (int(v) for v in a.shape)
    for x0, y0, x1, y1 in pr.neg_boxes:
        x0, x1 = max(0, min(W, x0)), max(0, min(W, x1))
        y0, y1 = max(0, min(H, y0)), max(0, min(H, y1))
        if x1 > x0 and y1 > y0:
            a[:, y0:y1, x0:x1] = 0
    skip = {int(f) for f in skip_stroke_frames or ()}

    def _paint(f: int, strokes) -> None:
        if not strokes or not (0 <= f < B) or f in skip:
            return
        plane = a[f]
        for s in strokes:
            cov = torch.from_numpy(stroke_coverage(s, H, W)).to(device=plane.device, dtype=plane.dtype)
            plane = torch.maximum(plane, cov) if s["mode"] == "paint" else plane * (1 - cov)
        a[f] = plane

    shift = 0 if stroke_frame is None else int(stroke_frame) - pr.frame
    _paint(pr.frame + shift, pr.strokes)
    for f, boxes in sorted(pr.frame_neg_boxes.items()):     # wave 3: a keyframe's negative boxes, on its frame only
        f = int(f) + shift
        if not (0 <= f < B):
            continue
        for x0, y0, x1, y1 in boxes:
            x0, x1 = max(0, min(W, x0)), max(0, min(W, x1))
            y0, y1 = max(0, min(H, y0)), max(0, min(H, y1))
            if x1 > x0 and y1 > y0:
                a[f, y0:y1, x0:x1] = 0
    for f, strokes in sorted(pr.frame_strokes.items()):     # wave 3: a keyframe's strokes paint that frame
        _paint(int(f) + shift, strokes)
    return a.clamp(0, 1)


# ── v1 <-> v2 ─────────────────────────────────────────────────────────────────────────────────────────────────────

def v1_to_v2(data: Dict[str, Any]) -> Dict[str, Any]:
    """A v1 selection as the equivalent v2 dict: the subject is object 1 (its point, the adds as positive points,
    the cuts as negative ones, its box), every excluded object a 'neg' object with its one point."""
    sub = data.get("subject") or {}
    pts = [{"x": sub["x"], "y": sub["y"], "label": 1}] if sub else []
    pts += [{"x": m["x"], "y": m["y"], "label": 1} for m in data.get("add") or []]
    pts += [{"x": m["x"], "y": m["y"], "label": 0} for m in data.get("cut") or []]
    o1: Dict[str, Any] = {"id": 1, "label": sub.get("label", ""), "polarity": "pos", "points": pts}
    if sub.get("box"):
        o1["boxes"] = [{"box": list(sub["box"]), "label": 1}]
    objs = [o1] + [{"id": i + 2, "label": m.get("label", ""), "polarity": "neg",
                    "points": [{"x": m["x"], "y": m["y"], "label": 1}]}
                   for i, m in enumerate(data.get("excluded") or [])]
    out = {k: data[k] for k in ("frame", "text", "model", "plate", "range") if k in data}
    out.update(v=2, objects=objs)
    return out


def v2_to_v1(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The v1 dict for a v2 selection that uses no v2 feature (the exact shape v1_to_v2 makes), else None."""
    objs = data.get("objects") or []
    if not objs or any(o.get("strokes") or o.get("keyframes") for o in objs):
        return None
    o1, rest = objs[0], objs[1:]
    pts = o1.get("points") or []
    if o1.get("polarity", "pos") != "pos" or not pts or pts[0].get("label", 1) != 1:
        return None
    boxes = o1.get("boxes") or []
    if len(boxes) > 1 or any(b.get("label", 1) != 1 for b in boxes):
        return None
    tail = pts[1:]
    adds = [q for q in tail if q.get("label", 1) == 1]
    cuts = [q for q in tail if q.get("label", 1) == 0]
    if tail != adds + cuts:                           # v1 keeps adds before cuts
        return None
    excluded = []
    for o in rest:
        op = o.get("points") or []
        if o.get("polarity") != "neg" or o.get("boxes") or len(op) != 1 or op[0].get("label", 1) != 1:
            return None
        m = {"x": op[0]["x"], "y": op[0]["y"]}
        if o.get("label"):
            m["label"] = o["label"]
        excluded.append(m)
    sub: Dict[str, Any] = {"x": pts[0]["x"], "y": pts[0]["y"]}
    if boxes:
        sub["box"] = list(boxes[0]["box"])
    if o1.get("label"):
        sub["label"] = o1["label"]
    out: Dict[str, Any] = {"v": 1, "frame": data.get("frame", 0), "text": data.get("text", ""),
                           "model": data.get("model", ""), "subject": sub, "excluded": excluded,
                           "add": [{"x": q["x"], "y": q["y"]} for q in adds],
                           "cut": [{"x": q["x"], "y": q["y"]} for q in cuts]}
    for k in ("plate", "range"):
        if k in data:
            out[k] = data[k]
    return out


def dumps(data: Dict[str, Any]) -> str:
    """Canonical writer: v1 whenever the selection needs no v2 feature (old nodes keep reading it), else v2."""
    if int(data.get("v", 1)) == 2:
        v1 = v2_to_v1(data)
        if v1 is not None:
            data = v1
    return json.dumps(data, separators=(",", ":"))
