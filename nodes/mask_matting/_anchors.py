# SPDX-License-Identifier: Apache-2.0
"""L9.530 step d: multi-keyframe re-anchor + track health for MaskOpsMEC.

``anchors`` (appended STRING input, default "" = the node runs exactly as before) is a JSON list of anchor frames.
Each anchor re-seeds the tracker on its frame; the run propagates forward / backward between anchors through the
existing keyframe machinery (``_picks`` v2 keyframes: ONYX re-seeds in one session, the cascade / SAM + ViTMatte /
SeC + MatAnyone2 run one segment per anchor). Coordinates are PIXELS of the input plate unless ``"normalized": true``:

    [{"frame": 0,  "points": [[320, 240]], "neg_points": [[40, 40]], "box": [200, 100, 460, 470]},
     {"frame": 48, "points": [[350, 250]]},
     {"frame": 90, "mask_frame": 90}]              # a box + centroid taken from external_mask[mask_frame]

The first anchor (lowest frame) is the pick frame; the others are keyframes.

``track_health(alpha)`` returns per-frame ``area_per_frame`` (share of the plate covered, 0..1) and ``iou_to_prev``
(IoU with the previous frame at 0.5, 0..1; frame 0 = 1.0) for the Track Health strip. The last result per node is
served at ``GET /c2c/maskops/track_health?id=<node id>`` (pure read; never changes an output).
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Any, Dict, List, Optional

import torch

log = logging.getLogger("MEC.MaskMatting.Anchors")

_FIX = ("anchors must be a JSON list like [{\"frame\": 0, \"points\": [[x, y]]}, {\"frame\": 48, \"box\": "
        "[x0, y0, x1, y1]}] in plate pixels (or add \"normalized\": true for 0..1).")


def _xy(v: Any, w: int, h: int, norm: bool, what: str):
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise ValueError(f"anchors: {what} is not [x, y]. {_FIX}")
    x, y = float(v[0]), float(v[1])
    if not norm:
        x, y = x / max(w - 1, 1), y / max(h - 1, 1)
    return min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)


def _mask_marks(mask: Any, idx: int, w: int, h: int):
    if not isinstance(mask, torch.Tensor):
        raise ValueError("anchors: an anchor names mask_frame but external_mask is not connected. Connect the mask "
                         "or give points / a box instead.")
    m = mask if mask.ndim == 3 else mask.reshape(-1, *mask.shape[-2:])
    if not 0 <= idx < int(m.shape[0]):
        raise ValueError(f"anchors: mask_frame {idx} is outside external_mask (0..{int(m.shape[0]) - 1}).")
    fr = m[idx] > 0.5
    if not bool(fr.any()):
        raise ValueError(f"anchors: external_mask frame {idx} is empty. Pick another mask_frame.")
    ys, xs = torch.nonzero(fr, as_tuple=True)
    mh, mw = int(fr.shape[0]), int(fr.shape[1])
    box = [float(xs.min()) / max(mw - 1, 1), float(ys.min()) / max(mh - 1, 1),
           float(xs.max()) / max(mw - 1, 1), float(ys.max()) / max(mh - 1, 1)]
    cx, cy = float(xs.float().mean()) / max(mw - 1, 1), float(ys.float().mean()) / max(mh - 1, 1)
    return [{"x": cx, "y": cy, "label": 1}], ([{"box": box, "label": 1}] if box[2] > box[0] and box[3] > box[1]
                                               else [])


def parse(text: Any, frames: int, width: int, height: int, external_mask: Any = None) -> Optional[List[Dict]]:
    """The anchors as a sorted list of {frame, points, boxes} in normalised viewer marks; None when empty."""
    s = str(text or "").strip()
    if not s:
        return None
    try:
        data = json.loads(s)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"anchors is not valid JSON ({exc}). {_FIX}") from None
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError(f"anchors is not a list. {_FIX}")
    out: Dict[int, Dict] = {}
    for i, a in enumerate(data):
        if not isinstance(a, dict) or "frame" not in a:
            raise ValueError(f"anchors: item {i} has no frame. {_FIX}")
        f = int(a["frame"])
        if not 0 <= f < frames:
            raise ValueError(f"anchors: frame {f} is outside the clip (0..{frames - 1}).")
        norm = bool(a.get("normalized", False))
        pts = [{"x": x, "y": y, "label": 1} for x, y in
               (_xy(p, width, height, norm, f"frame {f} point") for p in (a.get("points") or []))]
        pts += [{"x": x, "y": y, "label": 0} for x, y in
                (_xy(p, width, height, norm, f"frame {f} neg point") for p in (a.get("neg_points") or []))]
        boxes = []
        if a.get("box") not in (None, "", []):
            b = a["box"]
            if not isinstance(b, (list, tuple)) or len(b) != 4:
                raise ValueError(f"anchors: frame {f} box is not [x0, y0, x1, y1]. {_FIX}")
            x0, y0 = _xy(b[:2], width, height, norm, f"frame {f} box")
            x1, y1 = _xy(b[2:], width, height, norm, f"frame {f} box")
            if x1 > x0 and y1 > y0:
                boxes.append({"box": [x0, y0, x1, y1], "label": 1})
        if a.get("mask_frame") is not None:
            mp, mb = _mask_marks(external_mask, int(a["mask_frame"]), width, height)
            pts += mp
            boxes += mb
        if not any(p["label"] == 1 for p in pts) and not boxes:
            raise ValueError(f"anchors: frame {f} has nothing to start from (no point, box or mask_frame).")
        slot = out.setdefault(f, {"frame": f, "points": [], "boxes": []})
        slot["points"] += pts
        slot["boxes"] += boxes
    return [out[k] for k in sorted(out)] or None


def drop_unusable(text: Any, external_mask: Any = None):
    """L9.547 owner triage #2: the viewer's "+ Anchor" button writes [{"frame": f, "mask_frame": f}] with no
    external_mask connected, and parse() then stopped the whole run. Without external_mask an anchor's mask_frame is
    dropped with a note (its points / box, if any, stay); an anchor left with nothing to start from is dropped.
    Returns (anchors text, notes); the text is unchanged when external_mask is connected or nothing names
    mask_frame (parse() reports every other problem as before)."""
    s = str(text or "").strip()
    if not s or isinstance(external_mask, torch.Tensor):
        return text, []
    try:
        data = json.loads(s)
    except Exception:  # noqa: BLE001 - parse() reports bad JSON
        return text, []
    single = isinstance(data, dict)
    items = [data] if single else data
    if not isinstance(items, list) or not any(isinstance(a, dict) and a.get("mask_frame") is not None
                                              for a in items):
        return text, []
    notes: List[str] = []
    kept = []
    for a in items:
        if not isinstance(a, dict) or a.get("mask_frame") is None:
            kept.append(a)
            continue
        a = {k: v for k, v in a.items() if k != "mask_frame"}
        if a.get("points") or a.get("box") not in (None, "", []):
            notes.append(f"anchor on frame {a.get('frame')}: mask_frame ignored (external_mask is not connected); "
                         "its points / box are used.")
            kept.append(a)
        else:
            notes.append(f"anchor on frame {a.get('frame')} skipped: it names mask_frame but external_mask is not "
                         "connected. Connect the mask, or give the anchor points / a box (or add a keyframe in "
                         "the viewer).")
    return (json.dumps(kept) if kept else ""), notes


def to_picks(anchors: List[Dict], frames: int, width: int, height: int) -> str:
    """A picks v2 selection (one positive object; first anchor = pick frame, the rest = keyframes)."""
    first, rest = anchors[0], anchors[1:]
    obj = {"id": 1, "label": "anchors", "polarity": "pos", "points": first["points"], "boxes": first["boxes"],
           "keyframes": {str(a["frame"]): {"points": a["points"], "boxes": a["boxes"]} for a in rest}}
    return json.dumps({"v": 2, "frame": int(first["frame"]), "text": "", "model": "",
                       "plate": {"frames": int(frames), "w": int(width), "h": int(height)}, "objects": [obj]})


def merge_into_picks(picks: Any, text: Any, frames: int, width: int, height: int,
                     external_mask: Any = None):
    """L9.547 owner 2026-12-15: anchors used to be ignored whenever the viewer selection (picks) was set, so
    "+ Anchor @ Frame N" did nothing. Now each anchor that carries marks becomes a keyframe of the selection's first
    positive object on ITS OWN frame; the pick frame and its marks never move. Skipped, with a note: an anchor on the
    pick frame, a frame that already has a keyframe (the viewer's own keyframe wins), an anchor with nothing to start
    from (e.g. mask_frame with no external_mask) and a selection that is not picks v2.
    Returns (picks, used anchors or None, notes)."""
    notes: List[str] = []
    try:
        data = json.loads(str(picks))
    except Exception:  # noqa: BLE001
        return picks, None, ["anchors ignored: the viewer selection is not readable JSON."]
    objs = data.get("objects") if isinstance(data, dict) else None
    if not isinstance(data, dict) or int(data.get("v", 1) or 1) != 2 or not isinstance(objs, list):
        return picks, None, ["anchors ignored: they need a picks v2 selection (pick with Point / Box in the "
                             "viewer), or add the marks as a keyframe in the viewer."]
    obj = next((o for o in objs if isinstance(o, dict) and str(o.get("polarity", "pos")) == "pos"), None)
    if obj is None:
        return picks, None, ["anchors ignored: the selection has no object to keep."]
    try:
        raw = json.loads(str(text).strip())
    except Exception as exc:  # noqa: BLE001
        return picks, None, [f"anchors ignored: not valid JSON ({exc})."]
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return picks, None, ["anchors ignored: not a list."]
    pick_frame = int(data.get("frame", 0) or 0)
    kfs = obj.get("keyframes")
    if not isinstance(kfs, dict):
        kfs = {}
    used: List[Dict] = []
    for item in raw:
        if not isinstance(item, dict) or "frame" not in item:
            notes.append("anchor skipped: an item has no frame.")
            continue
        f = int(item["frame"])
        if f == pick_frame:
            # L9.547 owner triage #3: the saved owner node has anchors [{"frame": 0, "mask_frame": 0}] on the pick
            # frame; it was skipped with no word, so the anchor looked applied. Same result, now said.
            notes.append(f"anchor on frame {f} skipped: it is the pick frame, which the viewer's own marks seed "
                         "(add the anchor on another frame to re-seed the tracker there).")
            continue
        if str(f) in kfs:
            notes.append(f"anchor on frame {f} skipped: the selection already has a keyframe there.")
            continue
        try:
            parsed = parse(json.dumps([item]), frames, width, height, external_mask=external_mask)
        except ValueError as exc:
            notes.append(f"anchor on frame {f} skipped: {exc}")
            continue
        if not parsed:
            continue
        a = parsed[0]
        kfs[str(f)] = {"points": a["points"], "boxes": a["boxes"]}
        used.append(a)
    if not used:
        return picks, None, notes
    obj["keyframes"] = kfs
    return json.dumps(data), sorted(used, key=lambda a: a["frame"]), notes


def track_health(alpha: Any, thresh: float = 0.5) -> Dict[str, List[float]]:
    """Per-frame area share and IoU with the previous frame (both 0..1)."""
    if not isinstance(alpha, torch.Tensor) or alpha.ndim < 2:
        return {"area_per_frame": [], "iou_to_prev": []}
    a = alpha if alpha.ndim == 3 else alpha.reshape(-1, *alpha.shape[-2:])
    b = (a.detach().float() > thresh).flatten(1)
    n = int(b.shape[1]) or 1
    area = (b.sum(1).float() / n).clamp(0, 1).tolist()
    iou = [1.0]
    for i in range(1, int(b.shape[0])):
        inter = float((b[i] & b[i - 1]).sum())
        union = float((b[i] | b[i - 1]).sum())
        iou.append(1.0 if union == 0 else min(max(inter / union, 0.0), 1.0))
    return {"area_per_frame": [round(float(x), 6) for x in area], "iou_to_prev": [round(x, 6) for x in iou]}


_LOCK = threading.Lock()
_LAST: Dict[str, Dict[str, Any]] = {}
_MAX = 64


def remember(node_id: Any, health: Dict[str, Any]) -> None:
    if node_id is None:
        return
    with _LOCK:
        _LAST.pop(str(node_id), None)
        _LAST[str(node_id)] = health
        while len(_LAST) > _MAX:
            _LAST.pop(next(iter(_LAST)))


def last(node_id: Any) -> Optional[Dict[str, Any]]:
    with _LOCK:
        return _LAST.get(str(node_id))


def register_routes() -> bool:
    try:
        from server import PromptServer
        from aiohttp import web
    except Exception:  # noqa: BLE001
        return False
    inst = getattr(PromptServer, "instance", None)
    routes = getattr(inst, "routes", None) if inst else None
    if routes is None or not hasattr(routes, "get"):
        return False

    @routes.get("/c2c/maskops/track_health")
    async def _track_health(request):  # noqa: ANN001
        nid = request.rel_url.query.get("id", "")
        h = last(nid)
        if h is None:
            return web.json_response({"id": nid, "error": "no MaskOps run recorded for this node yet",
                                      "fix": "Queue the workflow once; the strip fills after the run."}, status=404)
        return web.json_response({"id": nid, **h})

    return True
