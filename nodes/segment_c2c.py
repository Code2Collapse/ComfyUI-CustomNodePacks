"""Segment (C2C) - the one segmentation node of owner card P04 (L7.123). Design: docs/research/
L7.123_segment_node_design.md in the C2C workspace.

Slice 1 (2026-11-19): target "objects" on ComfyUI's own SAM 3 / 3.1 (the same cached detector as the Mask + Matting
viewer's Find, nodes/c2c_viewer/detect.py, so one model is in memory for both): words through SAM 3's detector
("person", "person:3, dog" - "word:N" keeps at most N matches of that word, a plain word keeps every match up to max_objects),
else clicks and boxes through the SAM decoder.

Slice 2 (2026-11-19): a clip is tracked - the objects found on `seed_frame` are followed forward to the end and
backward to frame 0 with ONE tracking state each way (core SAM 3 forward_video), so they keep their identity and
order; `info` carries the union matte's edge stability (L7.127). `video = per frame` keeps the slice-1 behaviour.
Later slices append targets (face parts, clothes, semantic classes, everything) and the SAMRefiner refine stage;
every addition is appended so saved values never move.

Apache-2.0, C2C.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

log = logging.getLogger("C2C.Segment")

TARGETS = ["objects", "face parts", "clothes"]   # appended to in later slices (semantic classes, everything)
# slice 4: the parsing targets run the Semantic Segment parsers (SegFormer face / clothes, nodes/semantic_segment.py)
# D0.48 slice 5: how the parsing targets combine their classes (index 1 = Semantic Segment's own code, bit-exact)
PARSE_MODES = ["each class", "classes together"]
_PARSERS = {"face parts": ("segformer_face", "skin,hair"), "clothes": ("segformer_clothes", "upper_clothes")}


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

def _parse_picks(raw: str, W: int, H: int) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], List[Tuple]]:
    """picks JSON -> (positive points, negative points, boxes) in frame pixels.
    {"positive": [[x, y], ...], "negative": [[x, y], ...], "boxes": [[x0, y0, x1, y1], ...]}; an empty string = none."""
    if not raw or not str(raw).strip():
        return [], [], []
    try:
        d = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Segment (C2C): 'picks' is not valid JSON ({exc}). Expected "
                         '{"positive": [[x, y]], "negative": [[x, y]], "boxes": [[x0, y0, x1, y1]]} in pixels.') from exc
    if not isinstance(d, dict):
        raise ValueError("Segment (C2C): 'picks' must be a JSON object with positive / negative / boxes lists.")

    def pts(key):
        out = []
        for p in d.get(key) or []:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                out.append((float(min(max(p[0], 0), W - 1)), float(min(max(p[1], 0), H - 1))))
        return out

    boxes = []
    for b in d.get("boxes") or []:
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            x0, y0, x1, y1 = (float(v) for v in b[:4])
            x0, x1 = sorted((min(max(x0, 0), W), min(max(x1, 0), W)))
            y0, y1 = sorted((min(max(y0, 0), H), min(max(y1, 0), H)))
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                boxes.append((x0, y0, x1, y1))
    return pts("positive"), pts("negative"), boxes


_FRAMES_FORMAT = ('"frames" in picks must be an object of frame index -> picks, e.g. {"frames": {"12": {"positive": '
                  '[[x, y]], "negative": [[x, y]], "boxes": [[x0, y0, x1, y1]]}}}')


def _parse_frame_picks(raw: str, W: int, H: int, B: int) -> Dict[int, Tuple[List, List, List]]:
    """L9.172: the optional "frames" object of picks -> {frame: (positive, negative, boxes)}, each parsed with the
    top-level rules. No "frames" key (every older picks string) = {}. A non-integer key, a frame outside the clip or
    an entry with no positive click and no box -> ValueError."""
    if not raw or not str(raw).strip():
        return {}
    d = json.loads(raw)                                    # _parse_picks already refused bad JSON / a non-object
    fr = d.get("frames") if isinstance(d, dict) else None
    if fr is None:
        return {}
    if not isinstance(fr, dict):
        raise ValueError(f"Segment (C2C): {_FRAMES_FORMAT}.")
    out: Dict[int, Tuple[List, List, List]] = {}
    for key, v in fr.items():
        k = str(key).strip()
        if not k.isdigit():
            raise ValueError(f"Segment (C2C): picks 'frames' key {key!r} is not a frame number. {_FRAMES_FORMAT}.")
        f = int(k)
        if f >= B:
            raise ValueError(f"Segment (C2C): picks 'frames' has frame {f}, but the clip has {B} frame(s) "
                             f"(0..{B - 1}).")
        if not isinstance(v, dict):
            raise ValueError(f"Segment (C2C): picks 'frames' entry {key!r} must be an object. {_FRAMES_FORMAT}.")
        p, n, bx = _parse_picks(json.dumps(v), W, H)
        if not p and not bx:
            raise ValueError(f"Segment (C2C): picks 'frames' entry {key!r} needs at least one positive click or one "
                             "box.")
        out[f] = (p, n, bx)
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0.5, b > 0.5
    u = float(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum()) / u if u else 0.0


def _match_greedy(tracked: np.ndarray, dets: List[np.ndarray]) -> List[Tuple[int, int]]:
    """Greedy IoU matching, highest first, IoU > 0 required -> [(tracked object n, detection j)]."""
    pairs = sorted(((_iou(tracked[n], d), n, j) for n in range(tracked.shape[0]) for j, d in enumerate(dets)),
                   key=lambda p: -p[0])
    used_n, used_j, out = set(), set(), []
    for v, n, j in pairs:
        if v <= 0:
            break
        if n in used_n or j in used_j:
            continue
        used_n.add(n)
        used_j.add(j)
        out.append((n, j))
    return out


def _centroid(m: np.ndarray):
    ys, xs = np.nonzero(m > 0.5)
    return (float(xs.mean()), float(ys.mean())) if len(xs) else None


def _best_redetection(ref: np.ndarray, cands: List[np.ndarray]):
    """recover_lost: the candidate with the highest IoU against `ref`, else the nearest centroid within twice ref's
    box diagonal; None when neither."""
    best, best_v = None, 0.0
    for c in cands:
        v = _iou(ref, c)
        if v > best_v:
            best, best_v = c, v
    if best is not None:
        return best
    rc = _centroid(ref)
    if rc is None:
        return None
    x0, y0, x1, y1 = _bbox_of(ref)
    reach = 2.0 * float(np.hypot(x1 - x0, y1 - y0))
    near, near_d = None, None
    for c in cands:
        cc = _centroid(c)
        if cc is None:
            continue
        dist = float(np.hypot(cc[0] - rc[0], cc[1] - rc[1]))
        if dist <= reach and (near_d is None or dist < near_d):
            near, near_d = c, dist
    return near


def _to_hw(m, H: int, W: int) -> np.ndarray:
    m = np.asarray(m, np.float32)
    if m.shape != (H, W):
        m = np.asarray(torch.nn.functional.interpolate(torch.from_numpy(m)[None, None], size=(H, W), mode="bilinear",
                                                       align_corners=False)[0, 0])
    return (m > 0.5).astype(np.float32)


def _to_hw_stack(t, H: int, W: int) -> np.ndarray:
    t = torch.as_tensor(t).float()
    if not t.shape[0]:
        return np.zeros((0, H, W), np.float32)
    return np.stack([_to_hw(t[n].numpy(), H, W) for n in range(t.shape[0])])


def _refine(core, frame_hwc: np.ndarray, mask: np.ndarray):
    from .segment_refine import refine as _samrefine
    out, log = _samrefine(core, frame_hwc, mask)
    return (out > 0.5).astype(np.float32), log


_WORD_N = re.compile(r"^(.+?)\s*:\s*([\d.]+)\s*$")
_EDGE_QC_SIDE = 640


def _word_count(term: str) -> Tuple[str, Optional[int]]:
    """'person:3' -> ('person', 3); a plain word -> (word, None) = every match (up to max_objects), as before. The
    same syntax ComfyUI core's SAM 3 tokenizer reads (comfy/text_encoders/sam3_clip.py _parse_prompts)."""
    m = _WORD_N.match(term)
    if not m:
        return term, None
    return m.group(1).strip(), max(1, round(float(m.group(2))))


def _qc_scaled(union: np.ndarray, frames: np.ndarray):
    """(masks, frames, side) scaled so the long side is at most _EDGE_QC_SIDE; side None = full size."""
    B, H, W = union.shape
    if max(H, W) <= _EDGE_QC_SIDE:
        return union, frames, None
    import cv2
    k = _EDGE_QC_SIDE / float(max(H, W))
    size = (max(1, int(round(W * k))), max(1, int(round(H * k))))
    u = np.stack([cv2.resize(union[b].astype(np.float32), size, interpolation=cv2.INTER_AREA) for b in range(B)])
    f = np.stack([cv2.resize(np.ascontiguousarray(frames[b], dtype=np.float32), size, interpolation=cv2.INTER_AREA)
                  for b in range(B)])
    return u, f, f"{size[0]}x{size[1]}"


def _bbox_of(m: np.ndarray) -> List[int]:
    ys, xs = np.nonzero(m > 0.5)
    if not len(xs):
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class SegmentC2C:
    DESCRIPTION = ("Segment (C2C): find objects by words, clicks or boxes with ComfyUI's own SAM 3 / 3.1 and get one "
                   "mask per object plus their union and boxes. Words: 'person', 'person:3, dog' (word:N = at most N "
                   "of one kind). Slice 1 of the unified segmentation node (more targets follow). "
                   "picks may carry per-frame clicks / boxes ({\"frames\": {\"12\": {...}}}): per frame they replace "
                   "the top-level picks on that frame; when tracking, frames after seed_frame are corrections the "
                   "tracker restarts from. recover_lost re-finds tracked objects (named by words) where they "
                   "vanish. face parts / clothes accept groups such as '@lips' or '@head, -hair'.")
    CATEGORY = "C2C/Segmentation"
    FUNCTION = "execute"
    # D0.48 slice 4 (L7.66): outputs 4-8 appended; slots 0-3 never move (tests pin them)
    RETURN_TYPES = ("MASK", "MASK", "BBOX", "STRING", "IMAGE", "STRING", "FLOAT", "INT", "BBOX_LIST")
    RETURN_NAMES = ("mask", "masks", "bboxes", "info", "preview", "scores", "score", "selected_index", "bboxes_list")
    OUTPUT_TOOLTIPS = (
        "Union of every object found, one mask per frame (B,H,W).",
        "One mask per object found on the first frame (N,H,W), strongest first.",
        "One [x0, y0, x1, y1] box per object of the first frame, in pixels.",
        "JSON: model, what was asked, objects with scores and boxes per frame, time, and notes.",
        "The image with the final mask tinted red, for a quick look (Locate Anything's annotated image).",
        "JSON list of the first frame's object scores, strongest first (same order as masks).",
        "The strongest first-frame score (0.0 when nothing was found).",
        "Index into masks of the strongest object (0), or -1 when nothing was found.",
        "The first frame's boxes as a Locate Anything BBOX_LIST ({x1, y1, x2, y2, label, frame}).",
    )

    @classmethod
    def INPUT_TYPES(cls):
        try:
            from .c2c_viewer.detect import model_choices
            models = model_choices()
        except Exception as exc:  # noqa: BLE001 - the node must still load to say what is missing
            log.warning("[Segment] SAM checkpoint list unavailable: %s", exc)
            models = ["(no SAM 3 checkpoint)"]
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A still or a clip (B,H,W,C)."}),
                "model": (models, {"tooltip": "SAM 3 / 3.1 checkpoint (ComfyUI's own SAM 3, the same file the Mask + "
                                              "Matting viewer uses; it is loaded once and shared). None installed: "
                                              "clicks and boxes still give an approximate mask."}),
                "target": (TARGETS, {"default": "objects",
                                     "tooltip": "What to segment. objects: things named by words, or picked by clicks "
                                                "and boxes (SAM 3). face parts / clothes: the classes named in the "
                                                "prompt, one mask each (face / clothes parser; model is not used)."}),
                "prompt": ("STRING", {"default": "", "multiline": False,
                                      "tooltip": "objects: words, e.g. 'person', 'person:3, dog' (with words, clicks "
                                                 "and boxes are ignored; empty: use clicks / boxes). face parts: "
                                                 "classes such as 'skin, hair, l_eye, mouth' (empty = skin, hair). "
                                                 "clothes: 'upper_clothes, pants, dress' (empty = upper_clothes). "
                                                 "face parts / clothes also take groups: '@lips', '@eyes', '@head, "
                                                 "-hair' ('-' removes), plus your own from groups_json."}),
                "picks": ("STRING", {"default": "", "multiline": True,
                                     "tooltip": "Clicks and boxes in pixels: {\"positive\": [[x, y]], \"negative\": "
                                                "[[x, y]], \"boxes\": [[x0, y0, x1, y1]]}. One object per box (the "
                                                "clicks go with every box), else one object from the clicks. "
                                                "Optional per-frame picks: \"frames\": {\"12\": {\"positive\": "
                                                "[[x, y]], \"boxes\": [...]}}. per frame (or a still): that frame "
                                                "uses its own picks (not with words). track whole clip: the seed "
                                                "frame's entry finds the objects; a later frame's entry is a "
                                                "correction - the detection there replaces the tracked mask it "
                                                "overlaps most and tracking restarts from it."}),
                "max_objects": ("INT", {"default": 20, "min": 1, "max": 200,
                                        "tooltip": "Keep at most this many objects per frame (strongest first)."}),
            },
            # slice 2 (appended): one tracking state over a clip
            "optional": {
                "video": (["track whole clip", "per frame"], {
                    "default": "track whole clip",
                    "tooltip": "A clip: find the objects on seed_frame and follow them through every frame (forward "
                               "and backward, one tracking state, objects keep their order), or segment each frame on "
                               "its own."}),
                "seed_frame": ("INT", {"default": 0, "min": 0, "max": 100000,
                                       "tooltip": "The frame the objects are found on before tracking (pick a frame "
                                                  "where they are clearly visible)."}),
                # slice 3 (appended): SAMRefiner-style refinement, opt-in until measured better
                "refine": ("BOOLEAN", {"default": False,
                                       "tooltip": "EXPERIMENTAL: refine each object's mask once more with SAM, from "
                                                  "prompts mined out of the mask itself (SAMRefiner, ICLR 2025). "
                                                  "Off by default until it is measured better on your kind of shot; "
                                                  "info reports what each pass changed."}),
                # slice 4 (appended): the parsing targets' model download consent
                "allow_download": ("BOOLEAN", {"default": False,
                                               "tooltip": "face parts / clothes: allow downloading the parsing model "
                                                          "when it is missing. Off: with the C2C setting 'Model-free "
                                                          "fallbacks' on (default) an approximate model-free stand-in "
                                                          "runs and info says so; with it off the node stops and names "
                                                          "the model to install."}),
                # L9.172 (A25): appended after A28; the defaults run exactly the old code
                "recover_lost": ("BOOLEAN", {"default": False,
                                             "tooltip": "track whole clip: where a tracked object shrinks below 5 % "
                                                        "of its size on seed_frame, look for it again on that frame "
                                                        "with its words and put back the detection that overlaps "
                                                        "(or sits nearest to) its last good mask. Objects picked by "
                                                        "clicks cannot be looked for again (info says so). Ignored "
                                                        "with video = per frame."}),
                "groups_json": ("STRING", {"default": "", "multiline": True,
                                           "tooltip": "face parts / clothes: your own class groups, used as '@name' "
                                                      "in prompt: {\"my_face\": [\"@eyes\", \"nose\", \"@lips\"]}. "
                                                      "They win over the built-in groups of the same name. Empty = "
                                                      "built-ins only. Not used for objects."}),
                # D0.48 slice 4 (L7.66): appended for the SAM Generator / Picker / Locate Anything merge; the
                # defaults (and an unlinked bboxes_list / existing_mask) run exactly the old code
                "bboxes_list": ("BBOX_LIST", {"tooltip": "objects: boxes from Locate Anything (or Segment's own "
                                                         "bboxes_list), added to the boxes in picks; one object per "
                                                         "box. Ignored with words in prompt."}),
                "expand_ratio": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                           "tooltip": "Grow each bboxes_list box by this share of its width / "
                                                      "height on every side before SAM 3 sees it (0 = as given)."}),
                "score_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                              "tooltip": "objects: drop detections scoring below this (0 = keep "
                                                         "all)."}),
                "existing_mask": ("MASK", {"tooltip": "Added (max) to the output mask, e.g. a mask made earlier."}),
                "invert": ("BOOLEAN", {"default": False, "tooltip": "Invert the output mask (after existing_mask)."}),
                # D0.48 slice 5 (L7.66): appended for the Semantic Segment merge; the defaults run exactly the old code
                "parse_mode": (PARSE_MODES, {"default": PARSE_MODES[0],
                                             "tooltip": "face parts / clothes: 'each class' finds every class on its "
                                                        "own (one mask each, union = output mask). 'classes "
                                                        "together' is Semantic Segment's way: the probabilities of "
                                                        "the named classes are added and cut at threshold, so the "
                                                        "seam between two named classes does not crack; masks is "
                                                        "then that one combined mask."}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                        "tooltip": "face parts / clothes with parse_mode = classes together: the "
                                                   "probability cut (each class uses 0.5)."}),
                "keep_model_loaded": ("BOOLEAN", {"default": True,
                                                  "tooltip": "face parts / clothes: keep the parsing model loaded "
                                                             "between runs."}),
                "temporal_smooth": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.05,
                                              "tooltip": "face parts / clothes with classes together, a clip: "
                                                         "smooth the class probability over time before the cut "
                                                         "(0 = off)."}),
                "class_report": ("BOOLEAN", {"default": False,
                                             "tooltip": "face parts / clothes with classes together: add each "
                                                        "class's share of every frame (and where it appears or "
                                                        "jumps) to info."}),
            },
        }

    def execute(self, image, model, target, prompt, picks, max_objects, video="track whole clip", seed_frame=0,
                refine=False, allow_download=False, recover_lost=False, groups_json="", bboxes_list=None,
                expand_ratio=0.0, score_threshold=0.0, existing_mask=None, invert=False, parse_mode=None,
                threshold=0.5, keep_model_loaded=True, temporal_smooth=0.0, class_report=False):
        if target in _PARSERS and (parse_mode or PARSE_MODES[0]) == PARSE_MODES[1]:
            union, masks, boxes, info = _parse_together(image, target, prompt, bool(allow_download), groups_json or "",
                                                        threshold, keep_model_loaded, temporal_smooth, class_report,
                                                        bool(invert))
            return _finish(image, union, masks, boxes, info, existing_mask, bool(invert))
        union, masks, boxes, info = self._core(image, model, target, prompt, picks, max_objects, video, seed_frame,
                                               refine, allow_download, recover_lost, groups_json,
                                               _extra_boxes(bboxes_list, expand_ratio), float(score_threshold))
        return _finish(image, union, masks, boxes, info, existing_mask, bool(invert))

    def _core(self, image, model, target, prompt, picks, max_objects, video="track whole clip", seed_frame=0,
              refine=False, allow_download=False, recover_lost=False, groups_json="", extra_boxes=(),
              score_threshold=0.0):
        from .c2c_viewer.detect import MISSING_PREFIX, get_detector, resolve_model, sam_checkpoints
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("Segment (C2C) expects an IMAGE tensor [B,H,W,C].")
        if target not in TARGETS:
            raise ValueError(f"Segment (C2C): target {target!r} is not built yet (this version has {TARGETS}).")
        if target in _PARSERS:
            return self._parse(image, target, prompt, bool(allow_download), groups_json or "")
        B, H, W = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        text = str(prompt or "").strip()
        pos, neg, boxes = _parse_picks(picks, W, H)
        if extra_boxes:                                         # D0.48 s4: bboxes_list joins the picks' boxes
            boxes = list(boxes) + [tuple(b) for b in extra_boxes]
        fpicks = _parse_frame_picks(picks, W, H, B)            # L9.172: {} for every older picks string
        if not text and not pos and not boxes and not fpicks:
            raise ValueError("Segment (C2C): say what to segment - type words in 'prompt' (e.g. 'person') or give "
                             "clicks / boxes in 'picks'.")
        stand_in = ""
        if not text and (not model or str(model).startswith(MISSING_PREFIX)) and not sam_checkpoints():
            from .mask_matting import _classic                  # L7.89: clicks / boxes work without SAM weights
            if _classic.fallback_allowed():
                stand_in = _classic.LABEL_SEGMENT
        if stand_in:
            tag, det = stand_in, _classic.ClassicDetector()
        else:
            tag, path = resolve_model(model)
            det = get_detector(tag, path)
        t0 = time.time()
        # float frames in 0..1, as the viewer's Find passes them (a uint8 frame broke the decoder's box / click path)
        frames = image[..., :3].detach().float().clamp(0, 1).cpu().numpy()
        terms = [t.strip() for t in text.split(",") if t.strip()]      # "person:3, dog" -> one detection per term
        notes: List[str] = []
        if stand_in:
            notes.append(f"No SAM 3 is installed, so this is {stand_in}. Words need SAM 3.")
        if text and (pos or boxes):
            notes.append("Words were given, so clicks and boxes were not used.")

        def detect(b: int, fp=None) -> List[Dict[str, Any]]:
            if fp is not None:                                  # L9.172: this frame's own clicks / boxes
                objs = [{**o, "label": "picked"} for o in det.detect(frames[b], "", fp[0], fp[1], fp[2])]
            elif terms:
                # Audit 2026-11-27: "word:N" keeps at most N detections of that word (the count was read by nobody)
                objs = []
                for t in terms:
                    _ic_check()  # L9.525: Stop button
                    word, n = _word_count(t)
                    found = sorted(det.detect(frames[b], word, [], [], []), key=lambda o: -float(o.get("score", 0.0)))
                    objs += [{**o, "label": t} for o in (found[:n] if n else found)]
            elif not pos and not boxes:                         # only per-frame picks, none for this frame
                return []
            else:
                objs = [{**o, "label": "picked"} for o in det.detect(frames[b], "", pos, neg, boxes)]
            if score_threshold > 0:                             # D0.48 s4: 0 = keep all (old behaviour)
                objs = [o for o in objs if float(o.get("score", 0.0)) >= score_threshold]
            objs = sorted(objs, key=lambda o: -float(o.get("score", 0.0)))[: int(max_objects)]
            for o in objs:
                _ic_check()  # L9.525: Stop button
                o["mask"] = _to_hw(o["mask"], H, W)
                if refine and can_refine:
                    o["mask"], o["refine"] = _refine(det, frames[b], o["mask"])
                    refine_log.append({"frame": b, "label": o.get("label", ""), **o["refine"]})
            return objs

        can_refine = callable(getattr(det, "_prepare", None)) and hasattr(det, "SIDE")
        refine_log: List[Dict[str, Any]] = []
        if refine and not can_refine:
            notes.append("refine needs ComfyUI's own SAM 3 (core 0.39+); this model path cannot refine, so it was "
                         "skipped.")

        want_track = B > 1 and str(video) == "track whole clip"
        tracked = False
        corrections: List[Dict[str, Any]] = []
        recovery = {"objects": []} if recover_lost else None
        with torch.no_grad():               # never inference_mode: outputs must stay mutable downstream
            if want_track and callable(getattr(det, "track", None)):
                k = min(max(int(seed_frame), 0), B - 1)
                seed = detect(k, fpicks.get(k))
                later = sorted(f for f in fpicks if f > k)
                earlier = sorted(f for f in fpicks if f < k)
                if earlier:
                    notes.append(f"picks for frame(s) {earlier} were not used: corrections run forward from "
                                 f"seed_frame ({k}); move seed_frame earlier.")
                obj = np.zeros((B, len(seed), H, W), np.float32)
                if seed:
                    init = torch.from_numpy(np.stack([o["mask"] for o in seed]))
                    obj[k] = init.numpy()
                    seed_init = init
                    cursor = k
                    for f in later:                             # L9.172: corrections - track up to f, fix f, go on
                        _ic_check()  # L9.525: Stop button
                        seg = det.track(image[cursor:f + 1], init)
                        for t in range(1, f - cursor + 1):
                            obj[cursor + t] = _to_hw_stack(seg.frame(t), H, W)
                        found = detect(f, fpicks[f])
                        pairs = _match_greedy(obj[f], [o["mask"] for o in found])
                        for n, j in pairs:
                            obj[f, n] = found[j]["mask"]
                        corrections.append({"frame": f, "detections": len(found), "matched": len(pairs)})
                        if len(found) > len(pairs):
                            notes.append(f"Correction on frame {f}: {len(found) - len(pairs)} detection(s) overlapped "
                                         "no tracked object and were dropped (corrections fix existing objects; "
                                         "new ones need the seed frame).")
                        init = torch.from_numpy(obj[f].copy())
                        cursor = f
                    if cursor < B - 1:                          # one tracking state forward to the end ...
                        fwd = det.track(image[cursor:], init)
                        for t in range(1, B - cursor):
                            _ic_check()  # L9.525: Stop button
                            obj[cursor + t] = _to_hw_stack(fwd.frame(t), H, W)
                    if k > 0:                                   # ... and one backward to frame 0
                        bwd = det.track(image[: k + 1].flip(0), seed_init)
                        for t in range(1, k + 1):
                            _ic_check()  # L9.525: Stop button
                            obj[k - t] = _to_hw_stack(bwd.frame(t), H, W)
                elif later:
                    notes.append(f"Nothing was found on seed_frame {k}, so the corrections on frame(s) {later} had "
                                 "no tracked object to fix.")
                if recover_lost:                                # L9.172: re-find objects where tracking lost them
                    recovery = self._recover(det, frames, obj, seed, k, terms, notes, H, W)
                tracked = True
                meta = [(o.get("label", ""), round(float(o.get("score", 0.0)), 4)) for o in seed]
                per_frame = [[{"label": meta[n][0], "score": meta[n][1], "box": _bbox_of(obj[b, n]),
                               "area": int(obj[b, n].sum())} for n in range(len(seed))] for b in range(B)]
                union = obj.max(axis=1) if seed else np.zeros((B, H, W), np.float32)
                first = [{"mask": obj[0, n], "box": _bbox_of(obj[0, n])} for n in range(len(seed))]
                notes.append(f"Tracked {len(seed)} object(s) through the whole clip from frame {k} (forward and "
                             "backward, one tracking state).")
            else:
                if want_track:
                    notes.append("This model cannot track, so each frame was segmented on its own (objects can swap "
                                 "order between frames).")
                elif B > 1:
                    notes.append("video = per frame: each frame was segmented on its own.")
                if fpicks and terms:
                    notes.append("Words were given, so the per-frame picks in 'frames' were not used.")
                if recover_lost:
                    notes.append("recover_lost works only when a clip is tracked (video = track whole clip on a "
                                 "model that can track); here every frame was segmented on its own, so it was "
                                 "skipped.")
                if fpicks and not terms and not pos and not boxes:
                    bare = [b for b in range(B) if b not in fpicks]
                    if bare:
                        notes.append(f"Frame(s) {bare} have no picks (no top-level clicks / boxes and no 'frames' "
                                     "entry), so nothing was segmented there.")
                union = np.zeros((B, H, W), np.float32)
                first, per_frame = [], []
                for b in range(B):
                    _ic_check()  # L9.525: Stop button
                    rows = []
                    for o in detect(b, None if terms else fpicks.get(b)):
                        m = o["mask"]
                        union[b] = np.maximum(union[b], m)
                        box = [int(v) for v in (o.get("box") or _bbox_of(m))]
                        rows.append({"label": o.get("label", ""), "score": round(float(o.get("score", 0.0)), 4),
                                     "box": box, "area": int(m.sum())})
                        if b == 0:
                            first.append({"mask": m, "box": box})
                    per_frame.append(rows)
        if not first:
            notes.append("Nothing was found" + (f" for '{text}'" if text else "") + ".")
        edge = None
        if B > 1 and union.any():
            try:                                                # L7.127: how steady the matte edge is
                from .temporal_consistency_checker import _edge_stability
                # Audit 2026-11-27: full-resolution Farneback per frame pair cost ~1.8 s per 2K pair (minutes per
                # clip) for an info number. It is measured on copies at most _EDGE_QC_SIDE px on the long side.
                u_s, f_s, side = _qc_scaled(union, frames)
                vals = [_edge_stability(u_s[b], u_s[b + 1], f_s[b], f_s[b + 1], 0.5)[0]
                        for b in range(B - 1)]
                edge = {"mean": round(float(np.mean(vals)), 4), "max": round(float(np.max(vals)), 4)}
                if side is not None:
                    edge["measured_at"] = side
            except Exception as exc:  # noqa: BLE001 - a missing OpenCV only drops the number
                log.debug("[Segment] edge stability skipped: %s", exc)
        masks = (torch.from_numpy(np.stack([o["mask"] for o in first])) if first
                 else torch.zeros((1, H, W), dtype=torch.float32))
        info = {"model": tag, "target": target, "prompt": text, "clicks": len(pos), "negative_clicks": len(neg),
                "boxes": len(boxes), "frames": B, "tracked": tracked, "objects_first_frame": len(first),
                "per_frame": per_frame, "edge_stability": edge, "refine": refine_log if refine else None,
                "seconds": round(time.time() - t0, 3), "notes": notes}
        if fpicks:                                              # L9.172: keys only when the feature is used
            if tracked:
                info["corrections"] = corrections
            else:
                info["frame_picks"] = sorted(fpicks) if not terms else []
        if recover_lost:
            info["recovery"] = recovery
        return (torch.from_numpy(union), masks, [o["box"] for o in first], json.dumps(info))

    @staticmethod
    def _recover(det, frames, obj, seed, k, terms, notes, H, W):
        """L9.172 recover_lost: object n is lost on frame t when its area < 5 % of its area on the seed frame k. An
        object named by words is looked for again on each lost frame (det.detect with its word) and replaced by the
        detection that overlaps its nearest good mask most (earlier first, else later) - or, with no overlap, the
        nearest centroid within 2x that mask's box diagonal. Changes `obj` in place; returns the report."""
        B = obj.shape[0]
        report = {"objects": []}
        term_set = set(terms)
        for n, o in enumerate(seed):
            _ic_check()  # L9.525: Stop button
            label = str(o.get("label", ""))
            seed_area = float(obj[k, n].sum())
            lost = [t for t in range(B) if t != k and seed_area > 0 and float(obj[t, n].sum()) < 0.05 * seed_area]
            recovered: List[int] = []
            if lost and label in term_set:
                bad = set(lost)
                for t in lost:
                    _ic_check()  # L9.525: Stop button
                    ref_t = next((s for s in range(t - 1, -1, -1) if s not in bad), None)
                    if ref_t is None:
                        ref_t = next((s for s in range(t + 1, B) if s not in bad), None)
                    if ref_t is None:
                        continue
                    cands = [_to_hw(d["mask"], H, W) for d in det.detect(frames[t], _word_count(label)[0], [], [], [])]
                    pick = _best_redetection(obj[ref_t, n], cands)
                    if pick is not None:
                        obj[t, n] = pick
                        recovered.append(t)
                        bad.discard(t)
            elif lost:
                notes.append(f"recover_lost: object {n} ({label or 'picked'}) is lost on frame(s) {lost}, but objects "
                             "picked by clicks / boxes cannot be looked for again without words; add a correction "
                             "for that frame in picks 'frames'.")
            report["objects"].append({"label": label, "lost_frames": lost, "recovered_frames": recovered})
        return report


def _extra_boxes(bboxes_list, expand_ratio=0.0) -> List[Tuple[float, float, float, float]]:
    """D0.48 s4: a Locate Anything BBOX_LIST ([{x1, y1, x2, y2, ...}]) -> pixel boxes, grown by expand_ratio as
    LocateAnythingToSAMMEC does. None / empty -> []."""
    out = []
    r = max(float(expand_ratio or 0.0), 0.0)
    for b in bboxes_list or []:
        try:
            x1, y1, x2, y2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            continue
        if r > 0:
            bw, bh = x2 - x1, y2 - y1
            x1, y1, x2, y2 = x1 - bw * r, y1 - bh * r, x2 + bw * r, y2 + bh * r
        out.append((x1, y1, x2, y2))
    return out


def _finish(image, union, masks, boxes, info, existing_mask=None, invert=False):
    """D0.48 s4: the appended outputs, computed from the four old ones (which pass through unchanged by default)."""
    union = union if isinstance(union, torch.Tensor) else torch.from_numpy(np.asarray(union))
    if existing_mask is not None:
        em = existing_mask.float().to(union.device)
        if em.dim() == 2:
            em = em.unsqueeze(0)
        if tuple(em.shape[-2:]) != tuple(union.shape[-2:]):
            em = torch.nn.functional.interpolate(em.unsqueeze(1), size=tuple(union.shape[-2:]),
                                                 mode="bilinear", align_corners=False).squeeze(1)
        if em.shape[0] != union.shape[0]:
            em = em[:1].expand(union.shape[0], -1, -1) if em.shape[0] == 1 else em[: union.shape[0]]
        union = torch.maximum(union, em.clamp(0, 1))
    if invert:
        union = 1.0 - union
    try:
        rows = (json.loads(info).get("per_frame") or [[]])[0] or []
    except (TypeError, ValueError, IndexError, AttributeError):
        rows = []
    scores = [float(r.get("score", 0.0)) for r in rows]
    rgb = image[..., :3].detach().float().cpu()
    m = union.detach().float().cpu()[..., None]
    if m.shape[0] != rgb.shape[0]:
        m = m[:1].expand(rgb.shape[0], -1, -1, -1)
    red = torch.tensor([1.0, 0.0, 0.0])
    preview = (rgb * (1 - 0.5 * m) + red * 0.5 * m).clamp(0, 1)
    labels = [str(r.get("label", "")) for r in rows]
    blist = [{"x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]),
              "label": labels[i] if i < len(labels) else "", "frame": 0} for i, b in enumerate(boxes)]
    return (union, masks, boxes, info, preview, json.dumps(scores), max(scores) if scores else 0.0,
            0 if boxes else -1, blist)


def _parse_target(self, image, target, prompt, allow_download, groups_json=""):
    """face parts / clothes: one mask per named class (the prompt, comma separated; empty = a default set) from the
    Semantic Segment parser, their union, boxes from the first frame. Unknown class names are refused in words.
    L9.172: '@group' / '-x' in the prompt are expanded (nodes/_semantic_groups.py, plus groups_json) first."""
    from ._semantic_groups import expand_classes, parse_user_groups, uses_groups
    from .semantic_segment import CLOTHES_CLASSES, FACE_CLASSES, SemanticSegmentMEC
    model_name, default = _PARSERS[target]
    valid = [c for c in (FACE_CLASSES if target == "face parts" else CLOTHES_CLASSES) if c != "background"]
    raw = str(prompt or "").strip() or default
    groups_info = None
    if uses_groups(raw):
        classes, excluded, used = expand_classes(raw, valid, "face" if target == "face parts" else "clothes",
                                                 groups_json)
        groups_info = {"used": used, "excluded": excluded}
        if not classes:
            raise ValueError(f"Segment (C2C) {target}: nothing is left of {raw!r} after the exclusions; name at "
                             "least one class or group that is not removed.")
    else:
        parse_user_groups(groups_json)                     # a broken groups_json is reported even when unused
        classes = [c.strip() for c in raw.split(",") if c.strip()]
    bad = [c for c in classes if c not in valid]
    if bad:
        raise ValueError(f"Segment (C2C) {target}: unknown class name(s) {bad}. Use any of: {', '.join(valid)}.")
    t0 = time.time()
    parser = SemanticSegmentMEC()
    B, H, W = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
    per_class, parser_info, model_free_skipped = [], None, []
    with torch.no_grad():
        for c in classes:
            try:
                m, info_c = parser.parse(image, model_name, c, 0.5, False, True, allow_download)
            except ValueError as exc:
                # D0.48 s5: with the model missing and model-free fallbacks on, the parser can stand in for 'skin'
                # only and refuses any other class. Semantic Segment then still returns skin and lists the rest as
                # needing the model; per class the default 'skin, hair' failed outright on 'hair'. Do the same here.
                if _MODEL_FREE_REFUSAL not in str(exc):
                    raise
                model_free_skipped.append((c, exc))
                continue
            m = m.float()
            if m.dim() == 2:
                m = m.unsqueeze(0)
            per_class.append((c, (m > 0.5).float()))
            parser_info = parser_info or info_c
    if not per_class:
        raise model_free_skipped[0][1]
    union = torch.stack([m for _c, m in per_class]).amax(0)
    first = [(c, m[0].numpy()) for c, m in per_class]
    per_frame = [[{"label": c, "score": 1.0, "box": _bbox_of(m[b].numpy()), "area": int(m[b].sum())}
                  for c, m in per_class] for b in range(B)]
    notes = []
    try:
        pi = json.loads(parser_info) if isinstance(parser_info, str) else (parser_info or {})
    except (TypeError, ValueError):
        pi = {"raw": str(parser_info)[:300]}
    if isinstance(pi, dict) and any("model-free" in str(v) or "needs_the_model" in str(k) for k, v in pi.items()):
        notes.append("The parsing model is not installed, so a model-free stand-in ran (approximate); turn on "
                     "allow_download or install it.")
    if model_free_skipped:
        notes.append(f"Without the parsing model only 'skin' can be found (by colour); left out: "
                     f"{', '.join(c for c, _e in model_free_skipped)}. Turn on allow_download or install "
                     f"{model_name}.")
    info = {"target": target, "parser": model_name, "classes": classes, "frames": B, "tracked": False,
            "objects_first_frame": len(first), "per_frame": per_frame, "parser_info": pi,
            "seconds": round(time.time() - t0, 3), "notes": notes}
    if groups_info is not None:                            # L9.172: only when a group / exclusion was used
        info["groups"] = groups_info
    masks = torch.stack([torch.from_numpy(m) for _c, m in first]) if first else torch.zeros((1, H, W))
    return (union, masks, [_bbox_of(m) for _c, m in first], json.dumps(info))


SegmentC2C._parse = _parse_target

# the parser's own words when the model is missing and only skin can be made model-free (semantic_segment._model_free)
_MODEL_FREE_REFUSAL = "Without the model only 'skin' can be found"


def _parse_together(image, target, prompt, allow_download, groups_json, threshold, keep_model_loaded,
                    temporal_smooth, class_report, invert=False):
    """D0.48 slice 5: parse_mode = classes together runs Semantic Segment's own parse once on the whole prompt, so a
    migrated SemanticSegmentMEC gives the same mask bit for bit (invert is applied after, by _finish, as 1 - mask
    exactly as the old node did). masks = that one mask, cut at 0.5; boxes from it; info carries the parser's info."""
    from .semantic_segment import SemanticSegmentMEC
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError("Segment (C2C) expects an IMAGE tensor [B,H,W,C].")
    model_name, default = _PARSERS[target]
    classes_csv = str(prompt or "").strip() or default
    t0 = time.time()
    mask, parser_info = SemanticSegmentMEC().parse(image, model_name, classes_csv, threshold, False,
                                                   keep_model_loaded, allow_download, groups_json,
                                                   temporal_smooth, class_report)
    try:
        pi = json.loads(parser_info)
    except (TypeError, ValueError):
        pi = {"raw": str(parser_info)[:300]}
    if isinstance(pi, dict) and "invert" in pi:
        pi["invert"] = invert                              # _finish inverts the mask, as the old node did after parse
    first = (mask[0] > 0.5).float().numpy()
    B = int(image.shape[0])
    label = classes_csv
    per_frame = [[{"label": label, "score": 1.0, "box": _bbox_of((mask[b] > 0.5).float().numpy()),
                   "area": int((mask[b] > 0.5).sum())}] for b in range(B)]
    notes = []
    if isinstance(pi, dict) and pi.get("approximate"):
        notes.append("The parsing model is not installed, so a model-free stand-in ran (approximate); turn on "
                     "allow_download or install it.")
    info = {"target": target, "parser": model_name, "parse_mode": PARSE_MODES[1], "classes": classes_csv,
            "frames": B, "tracked": False, "objects_first_frame": 1, "per_frame": per_frame, "parser_info": pi,
            "seconds": round(time.time() - t0, 3), "notes": notes}
    return (mask, torch.from_numpy(first)[None], [_bbox_of(first)], json.dumps(info))

# L9.172 (A25 spec items 49/52): inputs appended after the A28 audit, in order
APPENDED_AFTER_A28 = ("recover_lost", "groups_json")
# D0.48 slice 4 (L7.66): appended after those, in order
APPENDED_D048_S4 = ("bboxes_list", "expand_ratio", "score_threshold", "existing_mask", "invert")
# D0.48 slice 5 (L7.66): appended after those, in order (Semantic Segment's inputs)
APPENDED_D048_S5 = ("parse_mode", "threshold", "keep_model_loaded", "temporal_smooth", "class_report")

# A28 (owner rule: only the controls the current target uses), read by js/_c2c_node_layout.js in classic, Nodes 2.0
# and subgraphs. Display only: every input keeps its name, order, type and default, is saved and reaches execute().
# Decided from execute(): the parsing targets never read model / picks / max_objects / video / seed_frame / refine /
# recover_lost / bboxes_list / expand_ratio / score_threshold; objects never reads allow_download / groups_json /
# parse_mode / threshold / keep_model_loaded / temporal_smooth / class_report; keep_model_loaded, threshold,
# temporal_smooth and class_report are read only by parse_mode = classes together (_parse_together).
try:
    from ._layout_decl import declare_layout
except ImportError:  # pragma: no cover - loaded outside the pack
    declare_layout = None
if declare_layout is not None:
    _OBJ = {"target": ["objects"]}
    _PARSE = {"target": list(_PARSERS)}
    _TOGETHER = {**_PARSE, "parse_mode": [PARSE_MODES[1]]}
    _TRACK = {**_OBJ, "video": ["track whole clip"]}
    declare_layout(SegmentC2C, {
        **{n: {"c2c_show_if": _OBJ} for n in ("model", "picks", "max_objects", "video", "refine", "score_threshold")},
        **{n: {"c2c_show_if": _TRACK} for n in ("seed_frame", "recover_lost")},
        "expand_ratio": {"c2c_show_if": _OBJ, "c2c_show_if_linked": ["bboxes_list"]},
        **{n: {"c2c_show_if": _PARSE} for n in ("allow_download", "groups_json", "parse_mode")},
        **{n: {"c2c_show_if": _TOGETHER} for n in ("threshold", "keep_model_loaded", "temporal_smooth",
                                                     "class_report")},
    })


NODE_CLASS_MAPPINGS = {"SegmentC2C": SegmentC2C}
NODE_DISPLAY_NAME_MAPPINGS = {"SegmentC2C": "Segment (C2C)"}
