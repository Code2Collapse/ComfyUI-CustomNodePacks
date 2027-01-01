"""ONYX-style SAM3.1 video session + tiled ViTMatte pipeline for MaskOpsMEC."""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch

from .utils import (
    _morph_device,
    free_vram,
    is_gpu_oom,
    max_pool2d_exact,
    morph_dilate,
    morph_erode,
    parse_bbox,
    parse_points,
    to_mask,
)

logger = logging.getLogger("MEC.MaskOps.Onyx")


class _Progress:
    """L9.562: ComfyUI's progress bar for the ONYX stages after tracking (cut subtraction, trimaps, the matte per
    object-frame, post refine, stabilise), so the node's bar keeps moving. A no-op outside ComfyUI."""

    def __init__(self, total: int):
        self.total = max(0, int(total))                   # no phantom unit: the bar ends exactly at total
        self.done = 0
        try:
            from comfy.utils import ProgressBar
            self.pb = ProgressBar(self.total)
        except Exception:  # noqa: BLE001 - outside ComfyUI
            self.pb = None

    def add(self, n: int) -> None:
        """More units of work (a stage that learns its size when it starts)."""
        self.total += max(0, int(n))

    def step(self, n: int = 1, send: bool = True) -> None:
        """``send=False``: count the unit but show it with the next stage's first update (a stage that ends before
        the later stages have add()ed their units would otherwise show 1/1 = 100 % and then fall back)."""
        self.done = min(self.total, self.done + int(n))
        if send:
            self._send()

    def finish(self) -> None:
        """The bar at 100 %: done = total, always sent (ProgressBar sends a value >= its total unthrottled)."""
        self.done = self.total
        self._send()

    def _send(self) -> None:
        if self.pb is not None:
            try:
                # never move backwards in percent when a later stage add()s units (cut step 1/1, then edge 3/10):
                # hold the shown fraction until the real one catches up
                frac = self.done / self.total if self.total else 1.0
                self._shown = max(getattr(self, "_shown", 0.0), frac)
                shown = min(self.total, max(self.done, int(math.ceil(self._shown * self.total - 1e-9))))
                self.pb.update_absolute(shown, self.total)
            except Exception:  # noqa: BLE001 - progress never fails the render
                self.pb = None


def _stage_done(name: str, t0: float, detail: str = "") -> float:
    """One timed info line per stage ("[MaskOps] cut subtraction: 10 cuts x 17 frames in 1.2 s"); returns now."""
    now = time.perf_counter()
    logger.info("[MaskOps] %s: %sin %.2f s", name, (detail + " ") if detail else "", now - t0)
    return now

MAX_OBJECTS = 16
_TILE_OVERLAP = 128
_TILE_MARGIN = 32


@dataclass
class KeyframeSpec:
    frame: int
    points_pos: List[Tuple[float, float]] = field(default_factory=list)
    points_neg: List[Tuple[float, float]] = field(default_factory=list)
    box: Optional[Tuple[int, int, int, int]] = None
    text: Optional[str] = None
    mask_source: Optional[Literal["input"]] = None
    # L9.156: a region to keep OUT of the object (the legacy neg_bbox; scene JSON "neg_box"); applied to the seed mask
    neg_box: Optional[Tuple[int, int, int, int]] = None


@dataclass
class ObjectSpec:
    id: int
    label: str = ""
    color: str = ""
    enabled: bool = True
    opacity: float = 1.0
    keyframes: List[KeyframeSpec] = field(default_factory=list)


@dataclass
class TrackingSpec:
    direction: Literal["forward", "backward", "both", "auto"] = "forward"
    start_frame: int = 0
    max_frames: int = 0
    # L9.462 slice 1: how direction "both" reconciles the two passes ("nearest" = pre-L9.462 behaviour)
    merge: str = "nearest"


@dataclass
class SceneSpec:
    version: int
    objects: List[ObjectSpec]
    tracking: TrackingSpec


@dataclass
class LegacyPrompts:
    frame_annotation: int
    tracking_direction: str
    start_frame: int
    max_frames_to_track: int
    positive_coords: str
    negative_coords: str
    pos_bbox: Any
    neg_bbox: Any
    normal_bbox: Any
    text_prompt: str


@dataclass
class OnyxResult:
    mask_coarse: torch.Tensor
    alpha_combined: torch.Tensor
    object_alphas: torch.Tensor
    object_coarse: torch.Tensor
    trimap_combined: torch.Tensor
    trimaps_per_object: torch.Tensor
    segmenter_score: float
    objects_meta: List[Dict[str, Any]]
    pipeline_info: Dict[str, Any]
    cut_mask: Optional[torch.Tensor] = None


def _clamp_frame(f: int, B: int) -> int:
    return max(0, min(B - 1, int(f)))


def _norm_direction(raw: str) -> Literal["forward", "backward", "both"]:
    s = (raw or "forward").strip().lower()
    if s in ("both", "bidirectional"):
        return "both"
    if s == "backward":
        return "backward"
    if s == "auto":                      # L9.462: = both when a keyframe is after frame 0, else forward
        return "auto"
    return "forward"


#: L9.462 slice 1: MaskOpsMEC ``bidirectional_merge`` choices (first = default = pre-L9.462 behaviour)
BIDIR_MERGE_CHOICES = ("nearest keyframe", "crossfade")


def _norm_merge(raw) -> str:
    return "crossfade" if str(raw or "").strip().lower().startswith("crossfade") else "nearest"


def _parse_keyframe(raw: dict, *, B: int, H: int, W: int, obj_id: int) -> KeyframeSpec:
    if "frame" not in raw:
        raise ValueError(f"Object {obj_id}: each keyframe needs a frame index.")
    frame = int(raw["frame"])
    if frame < 0 or frame >= B:
        raise ValueError(
            f"Object {obj_id}: keyframe frame {frame} is out of range "
            f"(clip has {B} frame{'s' if B != 1 else ''}, valid 0..{B - 1})."
        )
    kf = KeyframeSpec(frame=frame)
    pts = raw.get("points") or {}
    if isinstance(pts, dict):
        for p in pts.get("positive") or []:
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                raise ValueError(f"Object {obj_id}: positive points must be [[x,y],...].")
            kf.points_pos.append((float(p[0]), float(p[1])))
        for p in pts.get("negative") or []:
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                raise ValueError(f"Object {obj_id}: negative points must be [[x,y],...].")
            kf.points_neg.append((float(p[0]), float(p[1])))
    nb = raw.get("neg_box")
    if nb is not None:
        if not isinstance(nb, (list, tuple)) or len(nb) != 4:
            raise ValueError(f"Object {obj_id}: neg_box must be [x0,y0,x1,y1] in pixels.")
        kf.neg_box = tuple(int(round(float(v))) for v in nb)
    box = raw.get("box")
    if box is not None:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"Object {obj_id}: box must be [x0,y0,x1,y1] in pixels.")
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Object {obj_id}: box on frame {frame} is empty or inverted.")
        kf.box = (
            max(0, min(W - 1, x0)),
            max(0, min(H - 1, y0)),
            max(0, min(W, x1)),
            max(0, min(H, y1)),
        )
    text = raw.get("text")
    if text is not None and str(text).strip():
        kf.text = str(text).strip()
    mask_src = raw.get("mask")
    if mask_src is not None:
        if str(mask_src).lower() != "input":
            raise ValueError(
                f"Object {obj_id}: mask keyframe value must be \"input\" "
                f"(got {mask_src!r})."
            )
        kf.mask_source = "input"
    if not (kf.points_pos or kf.points_neg or kf.box or kf.text or kf.mask_source):
        raise ValueError(
            f"Object {obj_id}: keyframe on frame {frame} has no prompt "
            f"(add points, box, text, or mask:\"input\")."
        )
    return kf


def parse_scene_prompts(raw: str, *, B: int, H: int, W: int) -> SceneSpec:
    if not raw or not str(raw).strip():
        raise ValueError("scene_prompts is empty — provide JSON or use legacy prompt sockets.")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"scene_prompts is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("scene_prompts must be a JSON object.")
    version = int(data.get("version", 0))
    if version != 1:
        raise ValueError(f"scene_prompts version must be 1 (got {version}).")
    objs_raw = data.get("objects")
    if not isinstance(objs_raw, list) or not objs_raw:
        raise ValueError("scene_prompts needs at least one object in objects[].")
    if len(objs_raw) > MAX_OBJECTS:
        raise ValueError(
            f"Too many objects ({len(objs_raw)}). ONYX supports up to {MAX_OBJECTS}."
        )
    seen_ids: set[int] = set()
    objects: List[ObjectSpec] = []
    for o in objs_raw:
        if not isinstance(o, dict):
            raise ValueError("Each entry in objects[] must be an object.")
        oid = int(o.get("id", 0))
        if oid < 1 or oid > MAX_OBJECTS:
            raise ValueError(f"Object id must be 1..{MAX_OBJECTS} (got {oid}).")
        if oid in seen_ids:
            raise ValueError(f"Duplicate object id {oid}.")
        seen_ids.add(oid)
        opacity = float(o.get("opacity", 1.0))
        if opacity < 0.0 or opacity > 1.0:
            raise ValueError(f"Object {oid}: opacity must be 0..1 (got {opacity}).")
        kfs_raw = o.get("keyframes") or []
        if not isinstance(kfs_raw, list) or not kfs_raw:
            raise ValueError(f"Object {oid} has no keyframes — add at least one prompt.")
        keyframes = [_parse_keyframe(k, B=B, H=H, W=W, obj_id=oid) for k in kfs_raw]
        objects.append(ObjectSpec(
            id=oid,
            label=str(o.get("label") or ""),
            color=str(o.get("color") or ""),
            enabled=bool(o.get("enabled", True)),
            opacity=opacity,
            keyframes=keyframes,
        ))
    tr = data.get("tracking") or {}
    if not isinstance(tr, dict):
        tr = {}
    tracking = TrackingSpec(
        direction=_norm_direction(str(tr.get("direction", "forward"))),
        start_frame=max(0, int(tr.get("start_frame", 0))),
        max_frames=max(0, int(tr.get("max_frames", 0))),
        merge=_norm_merge(tr.get("merge", "nearest")),
    )
    return SceneSpec(version=1, objects=objects, tracking=tracking)


def legacy_to_scene(
    *,
    B: int,
    H: int,
    W: int,
    legacy: LegacyPrompts,
    external_mask: Optional[torch.Tensor],
) -> SceneSpec:
    pos_pts, _ = parse_points(legacy.positive_coords or "")
    neg_a, neg_b = parse_points(legacy.negative_coords or "")
    neg_pts = neg_a + neg_b
    bbox = parse_bbox(legacy.pos_bbox) or parse_bbox(legacy.normal_bbox)
    neg_box = parse_bbox(legacy.neg_bbox)                  # L9.156: it used to be dropped here
    text = (legacy.text_prompt or "").strip() or None
    frame = _clamp_frame(legacy.frame_annotation, B)
    kf = KeyframeSpec(frame=frame)
    kf.points_pos = [(float(x), float(y)) for x, y in pos_pts]
    kf.points_neg = [(float(x), float(y)) for x, y in neg_pts]
    if bbox is not None:
        kf.box = bbox
    if neg_box is not None:
        kf.neg_box = tuple(int(round(float(v))) for v in neg_box)
    if text:
        kf.text = text
    if external_mask is not None:
        kf.mask_source = "input"
    if not (kf.points_pos or kf.points_neg or kf.box or kf.text or kf.mask_source):
        raise ValueError(
            "No prompts found — wire points, bbox, text, or external_mask, "
            "or provide scene_prompts JSON."
        )
    return SceneSpec(
        version=1,
        objects=[ObjectSpec(id=1, label="object 1", enabled=True, opacity=1.0, keyframes=[kf])],
        tracking=TrackingSpec(
            direction=_norm_direction(legacy.tracking_direction),
            start_frame=max(0, int(legacy.start_frame)),
            max_frames=max(0, int(legacy.max_frames_to_track)),
        ),
    )


def resolve_scene(
    scene_raw: str,
    *,
    B: int,
    H: int,
    W: int,
    legacy: LegacyPrompts,
    external_mask: Optional[torch.Tensor],
) -> SceneSpec:
    if scene_raw and str(scene_raw).strip():
        return parse_scene_prompts(scene_raw, B=B, H=H, W=W)
    return legacy_to_scene(B=B, H=H, W=W, legacy=legacy, external_mask=external_mask)


def band_px(H: int, W: int, band_scale: float) -> int:
    return max(3, int(round(float(band_scale) * max(H, W) * 0.004)))


def _interior_points(mask_hw: np.ndarray, n: int = 3) -> List[Tuple[float, float]]:
    m = (mask_hw > 0.5).astype(np.uint8)
    if m.sum() < 1:
        return []
    try:
        from scipy import ndimage
        dist = ndimage.distance_transform_edt(m)
        pts: List[Tuple[float, float]] = []
        work = dist.copy()
        for _ in range(n):
            flat = int(work.argmax())
            if work.flat[flat] <= 0:
                break
            y, x = divmod(flat, work.shape[1])
            pts.append((float(x), float(y)))
            work[max(0, y - 5):y + 6, max(0, x - 5):x + 6] = 0
        if pts:
            return pts
    except Exception:
        pass
    ys, xs = np.where(m > 0)
    if len(xs) == 0:
        return []
    cx, cy = float(xs.mean()), float(ys.mean())
    return [(cx, cy)]


def mask_to_tracker_prompt(
    mask_hw: np.ndarray,
    W: int,
    H: int,
    *,
    add_negatives: bool = True,
) -> Tuple[List[List[float]], List[int]]:
    m = (mask_hw > 0.5).astype(np.float32)
    if m.sum() < 1:
        raise ValueError("Mask seed is empty — draw a larger region.")
    ys, xs = np.where(m > 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    points: List[List[float]] = [
        [x0 / max(W, 1), y0 / max(H, 1)],
        [x1 / max(W, 1), y1 / max(H, 1)],
    ]
    labels: List[int] = [2, 3]
    for px, py in _interior_points(m, 3):
        points.append([px / max(W, 1), py / max(H, 1)])
        labels.append(1)
    if add_negatives:
        dil = morph_dilate(torch.from_numpy(m).unsqueeze(0), 3)[0].numpy()
        ring = np.clip(dil - m, 0, 1)
        ry, rx = np.where(ring > 0.5)
        if len(rx) > 0:
            step = max(1, len(rx) // 3)
            for i in range(0, min(len(rx), 3 * step), step):
                points.append([float(rx[i]) / max(W, 1), float(ry[i]) / max(H, 1)])
                labels.append(0)
    return points, labels


def keyframe_to_tracker_prompt(
    kf: KeyframeSpec,
    W: int,
    H: int,
) -> Tuple[List[List[float]], List[int]]:
    points: List[List[float]] = []
    labels: List[int] = []
    if kf.box is not None:
        x0, y0, x1, y1 = kf.box
        points.extend([
            [x0 / max(W, 1), y0 / max(H, 1)],
            [x1 / max(W, 1), y1 / max(H, 1)],
        ])
        labels.extend([2, 3])
    for px, py in kf.points_pos:
        points.append([px / max(W, 1), py / max(H, 1)])
        labels.append(1)
    for px, py in kf.points_neg:
        points.append([px / max(W, 1), py / max(H, 1)])
        labels.append(0)
    if not points:
        raise ValueError(f"Keyframe on frame {kf.frame} has no point or box prompts.")
    return points, labels


def _frames_to_pil(img_bhwc: torch.Tensor) -> List[Any]:
    from PIL import Image
    out = []
    for i in range(img_bhwc.shape[0]):
        u8 = (img_bhwc[i].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        out.append(Image.fromarray(u8))
    return out


def _tracker_frames(img_bhwc: torch.Tensor) -> torch.Tensor:
    """(B, H, W, 3) float32 CPU: exactly the values of _frames_to_pil read back as RGB / 255, without the pictures in
    between (L7.155). One frame at a time on a few threads, so no second copy of the clip is made."""
    from concurrent.futures import ThreadPoolExecutor
    B, H, W = (int(v) for v in img_bhwc.shape[:3])
    out = np.empty((B, H, W, 3), dtype=np.float32)      # numpy: threads are outside ComfyUI's inference mode

    def one(i: int) -> None:
        x = img_bhwc[i, ..., :3].detach().to("cpu")
        out[i] = (x * 255.0).clamp_(0, 255).to(torch.uint8).to(torch.float32).div_(255.0).numpy()

    with ThreadPoolExecutor(max_workers=max(1, min(4, B)), thread_name_prefix="c2c-frames") as ex:
        for _ in ex.map(one, range(B)):
            _ic_check()
    return torch.from_numpy(out)


def _mask_frame(external_mask: Optional[torch.Tensor], frame: int, B: int, H: int, W: int) -> np.ndarray:
    if external_mask is None:
        raise ValueError(
            f"Keyframe on frame {frame} uses mask:\"input\" but no external_mask is connected."
        )
    em = to_mask(external_mask)
    if em.ndim == 2:
        m = em
    elif em.shape[0] == 1:
        m = em[0]
    else:
        fi = _clamp_frame(frame, em.shape[0])
        m = em[fi]
    if m.shape[-2:] != (H, W):
        # A rough prompt mask (ONYX's "mask prompt") is often drawn on a proxy
        # or comes from another resolution; it only seeds the tracker, so it is
        # scaled onto the plate rather than refused.
        import torch.nn.functional as F
        m = F.interpolate(m.float()[None, None], size=(H, W), mode="bilinear",
                          align_corners=False)[0, 0]
    return m.cpu().numpy().astype(np.float32)


def _output_id_list(val) -> List[int]:
    if val is None:
        return []
    if isinstance(val, torch.Tensor):
        return [int(x) for x in val.detach().cpu().reshape(-1).tolist()]
    return [int(x) for x in val]


def _output_prob_at(probs, j: int) -> Optional[float]:
    if probs is None:
        return None
    if isinstance(probs, torch.Tensor):
        return float(probs[j].detach().cpu().item())
    p = probs[j]
    return float(p.item()) if hasattr(p, "item") else float(p)


def _output_mask_at(masks, j: int) -> np.ndarray:
    if isinstance(masks, torch.Tensor):
        return masks[j].detach().cpu().numpy()
    m = masks[j]
    if hasattr(m, "detach"):
        m = m.detach().cpu().numpy()
    return np.asarray(m)


#: dtypes _put_mask hands to torch.from_numpy directly (copy_ to float32 gives the same values as astype(float32))
_PUT_MASK_FAST = frozenset(np.dtype(t) for t in (np.bool_, np.uint8, np.float16, np.float32, np.float64))


def _put_mask(dst: torch.Tensor, arr: np.ndarray, H: int, W: int) -> None:
    """dst (H, W) float32 <- one tracker mask, in place. L9.562 perf: one copy (``copy_`` casts bool / float64 the way
    ``astype(np.float32)`` did) instead of an astype copy plus an assignment copy; a mask of another size is
    resampled onto the plate (bilinear, > 0.5) as before. Review #3: an array torch.from_numpy can not take as is
    (non-native byte order, a dtype outside bool / uint8 / float16/32/64, read-only) is converted the old way,
    ``np.array(arr, np.float32)``, so it is accepted with the same values and no warning."""
    a = np.asarray(arr)
    if a.dtype.isnative and a.dtype in _PUT_MASK_FAST and a.flags.writeable:
        m = torch.from_numpy(np.ascontiguousarray(a))
    else:
        m = torch.from_numpy(np.array(a, dtype=np.float32))    # a fresh, native, writable float32 copy
    if tuple(m.shape) != (H, W):
        import torch.nn.functional as F
        m = (F.interpolate(m.float()[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0.5)
    dst.copy_(m)


def seed_all_objects(
    model,
    state,
    scene: SceneSpec,
    *,
    img_bhwc: torch.Tensor,
    seg_one_fn: Callable,
    external_mask: Optional[torch.Tensor],
    seed_masks: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    """L9.547 carry: ``seed_masks`` {(obj id, frame): HxW} = the viewer's seed with its paint / erase / negative boxes
    (_picks.seed_edits + hero_mask); a tracker that takes masks is seeded with it there. None = as before."""
    B, H, W, _ = img_bhwc.shape
    calls: List[Dict[str, Any]] = []
    items: List[Tuple[int, KeyframeSpec]] = []
    for obj in scene.objects:
        if not obj.enabled:
            continue
        for kf in obj.keyframes:
            items.append((obj.id, kf))
    items.sort(key=lambda t: (t[1].frame, t[0]))
    for obj_id, kf in items:
        _ic_check()  # L9.547: Stop within one frame
        hero = seed_masks.get((int(obj_id), int(kf.frame))) if seed_masks else None
        if hero is not None and hasattr(model, "add_mask"):
            if int(np.sum(np.asarray(hero) > 0.5)) < 1:
                raise ValueError(f"Object {obj_id}: the brush / erase edits or cut parts leave nothing of the subject "
                                 f"on frame {kf.frame}. Paint over the subject, or remove an erase stroke or a cut, "
                                 "in the viewer.")
            model.add_mask(state, frame_idx=int(kf.frame), mask=hero, obj_id=int(obj_id))
            calls.append({"obj_id": obj_id, "frame": int(kf.frame), "kind": "picks+edits→mask", "n_points": 0,
                          "labels": []})
            continue
        if kf.neg_box is not None and hasattr(model, "add_mask") and kf.mask_source != "input":
            # L9.156: the seed mask with the negative box subtracted (segment_union's neg_bbox), given to a tracker
            # that takes masks (core SAM 3); a points-only tracker has no counterpart for a negative box
            mask_hw, _score = seg_one_fn(
                img_bhwc[kf.frame].cpu().numpy(),
                [(float(x), float(y)) for x, y in kf.points_pos], [(float(x), float(y)) for x, y in kf.points_neg],
                kf.box, kf.neg_box, kf.text or "",
            )
            if int(np.sum(np.asarray(mask_hw) > 0.5)) < 1:
                raise ValueError(f"Object {obj_id}: nothing is left on frame {kf.frame} outside the negative box.")
            model.add_mask(state, frame_idx=int(kf.frame), mask=mask_hw, obj_id=int(obj_id))
            calls.append({"obj_id": obj_id, "frame": int(kf.frame), "kind": "prompts-neg_box→mask", "n_points": 0,
                          "labels": []})
            continue
        if kf.text:
            pos = [(float(x), float(y)) for x, y in kf.points_pos]
            neg = [(float(x), float(y)) for x, y in kf.points_neg]
            bbox = kf.box
            frame_np = img_bhwc[kf.frame].cpu().numpy()
            mask_hw, _score = seg_one_fn(
                frame_np, pos, neg, bbox, None, kf.text,
            )
            fg_count = int(np.sum(np.asarray(mask_hw) > 0.5))
            if fg_count < 1:
                raise ValueError(
                    f"Object {obj_id}: '{kf.text}' found nothing on frame {kf.frame} - "
                    f"try other words or add a point/box."
                )
            if hasattr(model, "add_mask"):
                # a tracker that takes a seed mask (core SAM 3, L7.125) gets the mask itself, not points from it
                model.add_mask(state, frame_idx=int(kf.frame), mask=mask_hw, obj_id=int(obj_id))
                calls.append({"obj_id": obj_id, "frame": int(kf.frame), "kind": "text→mask", "n_points": 0,
                              "labels": []})
                continue
            if kf.points_pos or kf.points_neg or kf.box:
                pts, lbls = keyframe_to_tracker_prompt(kf, W, H)
                kind = "text+points/box→tracker"
            else:
                pts, lbls = mask_to_tracker_prompt(mask_hw, W, H)
                kind = "text→mask→tracker"
        elif kf.mask_source == "input":
            mask_hw = _mask_frame(external_mask, kf.frame, B, H, W)
            if hasattr(model, "add_mask"):
                model.add_mask(state, frame_idx=int(kf.frame), mask=mask_hw, obj_id=int(obj_id))
                calls.append({"obj_id": obj_id, "frame": int(kf.frame), "kind": "mask", "n_points": 0,
                              "labels": []})
                continue
            pts, lbls = mask_to_tracker_prompt(mask_hw, W, H)
            kind = "mask→tracker"
        else:
            pts, lbls = keyframe_to_tracker_prompt(kf, W, H)
            kind = "points/box"
        model.add_prompt(
            state,
            frame_idx=int(kf.frame),
            points=pts,
            point_labels=lbls,
            obj_id=int(obj_id),
            rel_coordinates=True,
        )
        calls.append({
            "obj_id": obj_id,
            "frame": int(kf.frame),
            "kind": kind,
            "n_points": len(pts),
            "labels": list(lbls),
        })
    return calls


def _enabled_objects(scene) -> List[ObjectSpec]:
    """Enabled objects of a SceneSpec, or of a plain list of ObjectSpec
    (combine_alphas / pack_object_alphas are handed `scene.objects`)."""
    objs = scene.objects if isinstance(scene, SceneSpec) else list(scene or [])
    return [o for o in objs if o.enabled]


def _keyframe_bounds(scene: SceneSpec) -> Tuple[int, int]:
    frames = [kf.frame for o in _enabled_objects(scene) for kf in o.keyframes]
    if not frames:
        return 0, 0
    return min(frames), max(frames)


def _max_track_forward(start: int, B: int, max_frames: int) -> int:
    if max_frames > 0:
        return max_frames
    return max(1, B - start)


def _max_track_backward(start: int, max_frames: int) -> int:
    if max_frames > 0:
        return max_frames
    return max(1, start + 1)


def propagate_objects(
    model,
    state,
    scene: SceneSpec,
    *,
    B: int,
    H: int,
    W: int,
    merge_info: Optional[Dict[str, Any]] = None,
    seed_masks: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
    extra: Optional[Dict[int, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Dict[int, float]]:
    """``extra`` {tracker obj id: (B, H, W) zeros}: objects seeded outside the scene (L9.547 P0CUT cut objects); their
    masks are written there (the first pass that reaches a frame wins), never into the scene's planes."""
    enabled = _enabled_objects(scene)
    extra_seen: Dict[int, set] = {int(k): set() for k in (extra or {})}
    if not enabled:
        raise ValueError("No enabled objects to propagate.")
    O = len(enabled)
    id_to_idx = {o.id: i for i, o in enumerate(enabled)}
    coarse = torch.zeros((O, B, H, W), dtype=torch.float32)
    scores: Dict[int, float] = {o.id: 0.0 for o in enabled}
    earliest, latest = _keyframe_bounds(scene)
    # L9.547 carry (R7): the forward pass starts on the earliest seed. A start_frame past it used to skip the seed
    # frame, so the tracker had no prompt and tracked nothing (identical whenever start_frame <= earliest).
    start_fwd = _clamp_frame(earliest, B)
    if int(scene.tracking.start_frame) > earliest and isinstance(merge_info, dict):
        merge_info["start_frame_clamped"] = [int(scene.tracking.start_frame), int(earliest)]
    start_bwd = _clamp_frame(latest, B)
    direction = scene.tracking.direction
    if direction == "auto":                                # L9.462: a mid-clip seed reaches frame 0 and the end
        direction = "both" if earliest > 0 else "forward"
    max_f = scene.tracking.max_frames
    # L9.547 XC#3: a start_frame past the seed still seeds on the seed frame (R7), but the forward window counts from
    # start_frame and the forward pass's frames before it are emptied (as before R7). Unchanged when start_frame <=
    # the earliest seed.
    win = _clamp_frame(int(scene.tracking.start_frame), B)
    lead = max(0, win - start_fwd) if direction in ("forward", "both") else 0

    # L9.156: with direction "both" the two passes are kept apart and merged per frame by the nearer keyframe (the
    # backward pass used to overwrite every frame the forward pass had tracked, wherever the keyframes were)
    target = coarse
    seen = torch.zeros((O, B), dtype=torch.bool)

    def _ingest(frame_idx: int, outputs: dict) -> None:
        obj_ids = _output_id_list(outputs.get("out_obj_ids"))
        masks = outputs.get("out_binary_masks")
        probs = outputs.get("out_probs")
        if masks is None:
            return
        for j, oid in enumerate(obj_ids):
            oid = int(oid)
            if extra and oid in extra and oid not in id_to_idx:
                if frame_idx in extra_seen[oid] or not (0 <= frame_idx < B):
                    continue
                _put_mask(extra[oid][frame_idx], _output_mask_at(masks, j), H, W)
                extra_seen[oid].add(frame_idx)
                continue
            if oid not in id_to_idx:
                continue
            oi = id_to_idx[oid]
            # SAM3 hands masks back at video resolution; anything else (a low-res tracker output) is resampled onto
            # the plate rather than crashing the whole run (_put_mask)
            _put_mask(target[oi, frame_idx], _output_mask_at(masks, j), H, W)
            seen[oi, frame_idx] = True
            sc = _output_prob_at(probs, j)
            if sc is not None:
                scores[oid] = max(scores.get(oid, 0.0), sc)

    if direction in ("forward", "both"):
        mf = _max_track_forward(start_fwd, B, max_f) if not lead else _max_track_forward(win, B, max_f) + lead
        for fi, outputs in model.propagate_in_video(
            state,
            start_frame_idx=start_fwd,
            max_frame_num_to_track=mf,
            reverse=False,
        ):
            _ic_check()  # L9.547: Stop within one frame
            _ingest(int(fi), outputs if isinstance(outputs, dict) else {})

    if lead and direction == "both":                       # L9.547 XC#3: the backward pass may still reach them
        target[:, :win] = 0.0
        seen[:, :win] = False
    seen_fwd = seen.clone()
    if direction == "both":
        target = torch.zeros_like(coarse)
        seen.zero_()
    if direction in ("backward", "both"):
        mb = _max_track_backward(start_bwd, max_f)
        for fi, outputs in model.propagate_in_video(
            state,
            start_frame_idx=start_bwd,
            max_frame_num_to_track=mb,
            reverse=True,
        ):
            _ic_check()  # L9.547: Stop within one frame
            _ingest(int(fi), outputs if isinstance(outputs, dict) else {})
    if direction == "both":
        coarse = merge_bidirectional(coarse, seen_fwd, target, seen, enabled,
                                     mode=getattr(scene.tracking, "merge", "nearest"), stats=merge_info)
    if seed_masks:                                         # L9.547 carry (R5): the seed frame keeps the seed
        for (oid, f), hero in seed_masks.items():
            if int(oid) not in id_to_idx or not (0 <= int(f) < B):
                continue
            h = torch.from_numpy((np.asarray(hero, np.float32) >= 0.5).astype(np.float32))
            if tuple(h.shape) != (H, W):
                import torch.nn.functional as F
                h = (F.interpolate(h[None, None], size=(H, W), mode="nearest")[0, 0] >= 0.5).float()
            oi = id_to_idx[int(oid)]
            coarse[oi, int(f)] = torch.maximum(coarse[oi, int(f)], h)
    if lead:
        zeroed = None
        if direction == "forward":                         # L9.547 XC#3: nothing before start_frame
            coarse[:, :win] = 0.0
            zeroed = [0, int(win) - 1]
        if isinstance(merge_info, dict):
            merge_info["start_frame_window"] = {
                "start_frame": int(scene.tracking.start_frame), "seed_frame": int(earliest), "zeroed": zeroed,
                "note": f"seeded on frame {int(earliest)}, tracked from start_frame {int(win)}"
                        + (f"; frames 0-{int(win) - 1} are empty" if zeroed else
                           "; the forward pass is not used before start_frame")}

    return coarse, scores


def _keyframe_distances(objects: Sequence[ObjectSpec], O: int, B: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """[O, B] distances to the nearest keyframe at or before (d_f) / at or after (d_b) each frame; B + 1 = none."""
    d_f = torch.full((O, B), B + 1, dtype=torch.long)
    d_b = torch.full((O, B), B + 1, dtype=torch.long)
    b = torch.arange(B)
    for o in range(O):                                     # per object only (O is small); frames are vectorised
        kfs = torch.tensor(sorted({int(kf.frame) for kf in objects[o].keyframes}) or [0], dtype=torch.long)
        prev = torch.searchsorted(kfs, b, right=True) - 1
        nxt = torch.searchsorted(kfs, b, right=False)
        has_p, has_n = prev >= 0, nxt < len(kfs)
        d_f[o] = torch.where(has_p, b - kfs[prev.clamp(min=0)], d_f[o])
        d_b[o] = torch.where(has_n, kfs[nxt.clamp(max=len(kfs) - 1)] - b, d_b[o])
    return d_f, d_b


def _signed_distance(m: np.ndarray) -> np.ndarray:
    """[N, h, w] bool -> signed distance per frame (negative inside). One scipy call for all frames: the frame axis
    gets a huge sampling step so no distance crosses frames (every frame passed in has inside AND outside pixels)."""
    from scipy import ndimage
    samp = (1e6, 1.0, 1.0)
    return (ndimage.distance_transform_edt(~m, sampling=samp) - ndimage.distance_transform_edt(m, sampling=samp)
            ).astype(np.float32)


def merge_bidirectional(fwd: torch.Tensor, seen_f: torch.Tensor, bwd: torch.Tensor, seen_b: torch.Tensor,
                        objects: Sequence[ObjectSpec], *, mode: str = "nearest", agree_iou: float = 0.5,
                        stats: Optional[Dict[str, Any]] = None) -> torch.Tensor:
    """Per object and frame: the pass whose nearest conditioning keyframe is closer (forward: the latest keyframe at or
    before the frame; backward: the earliest at or after it); a frame only one pass reached keeps that pass.

    L9.462 slice 1: vectorised (same result as the old per-frame loop). mode "crossfade": a frame both passes reached,
    where they agree (IoU >= agree_iou) but differ, takes a distance-weighted blend of the two shapes' signed distance
    fields (w_f = d_b / (d_f + d_b)) instead of a hard switch at the midpoint, so the mask morphs from one pass to the
    other. Frames where they disagree (two different shapes, IoU < agree_iou) or one pass is empty keep the nearest
    pass: two different objects are never averaged."""
    O, B = seen_f.shape
    d_f, d_b = _keyframe_distances(objects, O, B)
    use_b = seen_b & (~seen_f | (d_b < d_f))
    out = torch.where(use_b[..., None, None], bwd, fwd)
    if _norm_merge(mode) != "crossfade":
        return out
    try:
        import scipy.ndimage  # noqa: F401
    except ImportError:
        logger.warning("[ONYX] bidirectional_merge crossfade needs scipy; kept the nearest-keyframe merge.")
        if stats is not None:
            stats.update(mode="nearest", why="scipy missing")
        return out
    both = seen_f & seen_b
    f, g = fwd > 0.5, bwd > 0.5
    inter = (f & g).flatten(2).sum(-1).float()
    union = (f | g).flatten(2).sum(-1).float()
    iou = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
    HW = f.shape[-2] * f.shape[-1]
    nonempty = (f.flatten(2).sum(-1) > 0) & (g.flatten(2).sum(-1) > 0)
    notfull = (f.flatten(2).sum(-1) < HW) & (g.flatten(2).sum(-1) < HW)
    cand = both & nonempty & notfull & (iou >= agree_iou) & (iou < 1.0)
    denom = (d_f + d_b).float()
    w_f = torch.where(denom > 0, d_b.float() / denom.clamp(min=1), torch.full_like(denom, 0.5))
    oi, bi = torch.nonzero(cand, as_tuple=True)
    H, W = f.shape[-2], f.shape[-1]
    chunk = max(1, int(2e8 // max(1, H * W * 24)))         # ~200 MB of distance maps at a time
    for s0 in range(0, len(oi), chunk):                    # chunks of frames (not one Python step per frame)
        _ic_check()  # L9.547: Stop within one frame
        o_c, b_c = oi[s0:s0 + chunk], bi[s0:s0 + chunk]
        fc, gc = f[o_c, b_c], g[o_c, b_c]
        any_px = (fc | gc).any(0)
        ys, xs = torch.nonzero(any_px.any(1)).flatten(), torch.nonzero(any_px.any(0)).flatten()
        y0, y1 = max(0, int(ys[0]) - 2), min(H, int(ys[-1]) + 3)   # outside the union bbox both passes say
        x0, x1 = max(0, int(xs[0]) - 2), min(W, int(xs[-1]) + 3)   # "outside": the blend is too, exactly
        sf = _signed_distance(fc[:, y0:y1, x0:x1].numpy())
        sg = _signed_distance(gc[:, y0:y1, x0:x1].numpy())
        wf = w_f[o_c, b_c].numpy()[:, None, None]
        blend = torch.from_numpy(wf * sf + (1.0 - wf) * sg) < 0
        res = torch.zeros((len(o_c), H, W), dtype=out.dtype)
        res[:, y0:y1, x0:x1] = blend.to(out.dtype)
        out[o_c, b_c] = res
    if stats is not None:
        stats.update(mode="crossfade", both_frames=int(both.sum()), crossfaded=int(cand.sum()),
                     disagree=int((both & nonempty & (iou < agree_iou)).sum()))
    return out


#: L9.547 carry: the unknown band (px each side) on hard, static edges when hard_edge_band is on
HARD_EDGE_BAND_PX = 2
#: L9.547 NEONA: hard_edge_band treats an edge that moved by at most 2 px between neighbouring frames (the tracker's
#: per-frame boundary jitter) as static - the frame-difference strip is eroded by this radius (a 3x3 min) before it
#: is grown back, so a strip narrower than 3 px vanishes and real motion of 3 px per frame or more keeps the wide band
HARD_EDGE_JITTER_PX = 1
#: L9.550: the colour-band matte's largest window (px each side); each band pixel uses the smallest one that works
COLOUR_BAND_MAX_RADIUS = 128


#: L9.553: trimap_resaware works through the clip this many frames at a time (the morphology is per frame, so the
#: result is bit-identical); the whole-clip version held ~5 full float copies of the clip at once
TRIMAP_CHUNK = 16


def trimap_resaware(coarse_obhw: torch.Tensor, band_scale: float, hard_edge_band: bool = False) -> torch.Tensor:
    """Per-object trimaps: a band of band_px around the coarse edge is unknown. hard_edge_band (L9.547 carry, the
    "Crisp Skin / Binary" toggle): where the coarse edge does not move between neighbouring frames (static; a single
    frame counts as static) the band is HARD_EDGE_BAND_PX instead - the tracker's binary edges are hard by
    construction, so a static one needs no wide matting band. Moving edges keep the full band. Off = as before.
    L9.553: computed TRIMAP_CHUNK frames at a time into one output (the frame-difference test reads one frame either
    side of the chunk), so the peak is one output plus a chunk's temporaries."""
    O, B, H, W = coarse_obhw.shape
    band = band_px(H, W, band_scale)
    out = torch.empty((O, B, H, W), dtype=torch.float32, device=coarse_obhw.device)
    # L9.547 perf: a big CPU stack is computed on the GPU, a VRAM-bounded chunk at a time (compare / max / where /
    # x0.5 / add on {0, 0.5, 1} are exact, so the trimap is bit-identical; the chunk size never changes the values,
    # the motion test reads one frame either side of any chunk).
    dev = _morph_device(coarse_obhw)
    src = coarse_obhw
    chunk = TRIMAP_CHUNK
    if dev is not None:
        chunk = max(1, min(TRIMAP_CHUNK, _TRIMAP_GPU_BYTES // max(1, O * H * W * 4 * 6)))
    for s in range(0, B, chunk):
        _ic_check()  # Stop within one chunk
        e = min(B, s + chunk)
        n = e - s
        if dev is not None:
            lo_, hi_ = max(0, s - 1), min(B, e + 1)
            try:
                res = _trimap_chunk(src[:, lo_:hi_].to(dev), s - lo_, n, band, hard_edge_band, O, H, W)
                out[:, s:e] = res.cpu()
                del res
                continue
            except RuntimeError as exc:
                if not is_gpu_oom(exc):
                    raise
                free_vram()                                # fall through: this chunk on the CPU, same values
        out[:, s:e] = _trimap_chunk(src, s, n, band, hard_edge_band, O, H, W)
    return out


def keep_thin_core(flat: torch.Tensor, fg: torch.Tensor, band: int) -> torch.Tensor:
    """Sure foreground for mask parts the band swallows whole (L9.157: a small or thin object had no sure pixel left,
    and the matter then returned almost nothing for it).

    A part with no core within 2 x band gets one from a smaller erosion (band / 2, / 4 ... 1), and a part only one or
    two pixels wide is taken as it is. Everything else keeps its core, so a mask without such parts is unchanged. Masks are (N, H, W)."""
    def bare(core):
        return flat * (1.0 - morph_dilate(core, 2 * band))

    left = bare(fg)
    radius = band // 2
    while bool(left.any()):
        fg = torch.maximum(fg, (morph_erode(flat, radius) if radius else flat) * left)
        if not radius:
            break
        left = bare(fg)
        radius //= 2
    return fg


#: L9.547 perf: VRAM budget for one GPU trimap chunk (about six (O, n, H, W) float temporaries live at once)
_TRIMAP_GPU_BYTES = 1 << 30


def _trimap_chunk(coarse_obhw: torch.Tensor, s: int, n: int, band: int, hard_edge_band: bool, O: int, H: int,
                  W: int) -> torch.Tensor:
    """trimap_resaware for frames s..s+n of ``coarse_obhw`` (which may hold one extra frame either side)."""
    B = coarse_obhw.shape[1]
    e = s + n
    flat = (coarse_obhw[:, s:e] > 0.5).float().reshape(O * n, 1, H, W)
    fg = morph_erode(flat, band).reshape(O, n, H, W)
    unknown = (morph_dilate(flat, band).reshape(O, n, H, W) - fg).clamp(0, 1)
    if hard_edge_band:
        nb = min(band, HARD_EDGE_BAND_PX)
        fg2 = morph_erode(flat, nb).reshape(O, n, H, W)
        unk2 = (morph_dilate(flat, nb).reshape(O, n, H, W) - fg2).clamp(0, 1)
        lo, hi = max(0, s - 1), min(B, e + 1)
        f4 = (coarse_obhw[:, lo:hi] > 0.5).float()
        moved = torch.zeros_like(f4)
        if hi - lo > 1:
            d = (f4[:, 1:] != f4[:, :-1]).float()
            moved[:, 1:] = torch.maximum(moved[:, 1:], d)
            moved[:, :-1] = torch.maximum(moved[:, :-1], d)
        moved = moved[:, s - lo:s - lo + n].reshape(O * n, 1, H, W)
        moving = morph_dilate(morph_erode(moved, HARD_EDGE_JITTER_PX),
                              band + HARD_EDGE_JITTER_PX).reshape(O, n, H, W) > 0.5
        del f4, moved
        fg = torch.where(moving, fg, fg2)
        unknown = torch.where(moving, unknown, unk2)
        del fg2, unk2, moving
    res = (fg + unknown * 0.5).clamp(0, 1)
    res = torch.maximum(res, keep_thin_core(flat[:, 0], fg.reshape(O * n, H, W), band).reshape(O, n, H, W))
    del flat, fg, unknown
    return res


def frame_motion_px(img_bhwc: torch.Tensor) -> List[np.ndarray]:
    """L9.381: per frame, the optical-flow magnitude in pixels (DIS on CPU, the larger of the flows to the previous
    and next frame) - how far the content moves, which is how wide its motion blur is."""
    import cv2
    T = int(img_bhwc.shape[0])
    gray = (img_bhwc[..., :3].float().mean(-1).clamp(0, 1) * 255).byte().cpu().numpy()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    mags = []
    for t in range(T):
        _ic_check()  # L9.547: Stop within one frame
        m = np.zeros(gray.shape[1:], np.float32)
        for s in (t - 1, t + 1):
            if 0 <= s < T:
                f = dis.calc(gray[t], gray[s], None)
                m = np.maximum(m, np.hypot(f[..., 0], f[..., 1]))
        mags.append(m)
    return mags


def widen_band_for_motion(trimaps: torch.Tensor, coarse_obhw: torch.Tensor, img_bhwc: torch.Tensor,
                          band_scale: float, max_extra_factor: float = 3.0):
    """L9.381 (experimental, opt-in): a fast-moving edge is smeared over about its per-frame motion, so a fixed
    band calls blurred pixels solid foreground or background and the matter cannot give them partial alpha. Where
    the edge moves, the unknown band is widened by half the local motion (capped at max_extra_factor x the base
    band); still edges keep the base band. Returns (trimaps, info)."""
    O, B, H, W = coarse_obhw.shape
    base = band_px(H, W, band_scale)
    cap = int(round(base * max_extra_factor))
    mags = frame_motion_px(img_bhwc)
    flat = (coarse_obhw > 0.5).float()
    out = trimaps.clone()
    widened = []
    for b in range(B):
        _ic_check()  # L9.547: Stop within one frame
        mag = torch.from_numpy(mags[b])
        extra = int(min(cap, round(float(torch.quantile(mag.flatten(), 0.95)) * 0.5)))
        if extra < 1:
            widened.append(0)
            continue
        moving = morph_dilate((mag > 1.0).float()[None], extra)[0]       # utils morph: (B,H,W) in and out
        for o in range(O):
            m = flat[o, b][None]
            fg_w = keep_thin_core(m, morph_erode(m, base + extra), base + extra)[0]
            out_w = morph_dilate(m, base + extra)[0]
            wide = (fg_w + (out_w - fg_w).clamp(0, 1) * 0.5).clamp(0, 1)
            out[o, b] = torch.where(moving > 0.5, wide, out[o, b])   # only where the edge actually moves
        widened.append(extra)
    return out, {"widened_px_per_frame": widened, "base_band_px": int(base), "cap_px": cap}


def combined_coarse_mask(coarse_obhw: torch.Tensor, objects: Sequence[ObjectSpec]) -> torch.Tensor:
    O, B, H, W = coarse_obhw.shape
    out = torch.zeros((B, H, W), dtype=torch.float32)
    enabled = _enabled_objects(list(objects))
    for i, _obj in enumerate(enabled):
        out = torch.maximum(out, coarse_obhw[i])
    return (out > 0.5).float()


def _unknown_bbox(trimap_hw: torch.Tensor, margin: int) -> Tuple[int, int, int, int]:
    unk = (trimap_hw > 0.25) & (trimap_hw < 0.75)
    if not bool(unk.any()):
        ys, xs = torch.where(trimap_hw > 0.5)
        if len(xs) == 0:
            return 0, 0, trimap_hw.shape[1], trimap_hw.shape[0]
    else:
        ys, xs = torch.where(unk)
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(trimap_hw.shape[0], int(ys.max()) + 1 + margin)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(trimap_hw.shape[1], int(xs.max()) + 1 + margin)
    return x0, y0, x1, y1


def _feather_weights(h: int, w: int, overlap: int) -> torch.Tensor:
    yy = torch.linspace(0, 1, h).view(-1, 1).expand(h, w)
    xx = torch.linspace(0, 1, w).view(1, -1).expand(h, w)
    wy = torch.ones(h, 1)
    wx = torch.ones(1, w)
    if overlap > 0 and h > overlap * 2:
        ramp = torch.linspace(0, 1, overlap)
        wy[:overlap, 0] = ramp
        wy[-overlap:, 0] = ramp.flip(0)
    if overlap > 0 and w > overlap * 2:
        ramp = torch.linspace(0, 1, overlap)
        wx[0, :overlap] = ramp
        wx[0, -overlap:] = ramp.flip(0)
    return (wy * wx).clamp(min=1e-6)


def _matte_crop(matter, frame_u8, tri_u8, crop_h: int, crop_w: int, coarse_crop=None) -> torch.Tensor:
    """Run matter on a crop; returns alpha (crop_h, crop_w).

    L9.156: the coarse mask of the crop goes with the trimap. It used to be all zeros: trimap matters (ViTMatte, the
    guided filter) never read it when a trimap is given, but RVM / salient clip their alpha to it, MatAnyone seeds from
    it and BGMattingV2 builds its plate from it - so under ONYX they produced an empty edge band."""
    img_t = torch.from_numpy(frame_u8).float().div(255.0).unsqueeze(0)
    tri_t = torch.from_numpy(tri_u8).float().div(255.0).unsqueeze(0)
    coarse_t = (coarse_crop.float().unsqueeze(0) if coarse_crop is not None else torch.zeros_like(tri_t))
    kw = {}
    if "matte_tile" in (getattr(matter, "PARAMS", None) or ()):
        # ONYX already tiled the frame at matte_tile: the matter runs this crop as ONE tile. Its own default (512 px
        # for ViTMatte) used to re-tile every 1024 px ONYX tile into 4+ smaller ones, so matte_tile never set the
        # model's context size (audit 2026-11-27).
        kw = {"tile_size": max(int(crop_h), int(crop_w))}
    out = matter.matte(img_t, coarse_t, trimap=tri_t, **kw)
    alpha = out["alpha"][0]
    if alpha.shape[-2:] != (crop_h, crop_w):
        import torch.nn.functional as F
        alpha = F.interpolate(
            alpha.unsqueeze(0).unsqueeze(0),
            size=(crop_h, crop_w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    return alpha.clamp(0, 1)


def refine_frame_tiled(
    matter,
    frame_hwc: torch.Tensor,
    trimap_hw: torch.Tensor,
    coarse_hw: torch.Tensor,
    *,
    matte_tile: int,
    tile_overlap: int = _TILE_OVERLAP,
    margin: int = _TILE_MARGIN,
) -> torch.Tensor:
    H, W = trimap_hw.shape
    x0, y0, x1, y1 = _unknown_bbox(trimap_hw, margin)
    if x1 <= x0 or y1 <= y0:
        return coarse_hw.clamp(0, 1)
    crop_h, crop_w = y1 - y0, x1 - x0
    frame_u8 = (frame_hwc.cpu().numpy() * 255).astype(np.uint8)
    tri_crop = (trimap_hw[y0:y1, x0:x1].numpy() * 255).astype(np.uint8)
    frame_crop = frame_u8[y0:y1, x0:x1]
    coarse_crop = coarse_hw[y0:y1, x0:x1].detach().float().cpu()
    alpha_crop = torch.zeros((crop_h, crop_w), dtype=torch.float32)
    weight_crop = torch.zeros((crop_h, crop_w), dtype=torch.float32)
    tile = max(64, int(matte_tile))
    step = max(1, tile - tile_overlap)
    for y in range(0, crop_h, step):
        for x in range(0, crop_w, step):
            _ic_check()  # L9.547: Stop within one frame
            ty0, tx0 = y, x
            ty1 = min(crop_h, ty0 + tile)
            tx1 = min(crop_w, tx0 + tile)
            if ty1 <= ty0 or tx1 <= tx0:
                continue
            sub_tri = tri_crop[ty0:ty1, tx0:tx1]
            sub_tri_f = sub_tri.astype(np.float32)
            has_unknown = ((sub_tri_f > 10.0) & (sub_tri_f < 245.0)).any()
            if not has_unknown:
                continue
            sub_frame = frame_crop[ty0:ty1, tx0:tx1]
            sub_alpha = _matte_crop(matter, sub_frame, sub_tri, ty1 - ty0, tx1 - tx0,
                                    coarse_crop=coarse_crop[ty0:ty1, tx0:tx1])
            w = _feather_weights(ty1 - ty0, tx1 - tx0, tile_overlap)
            alpha_crop[ty0:ty1, tx0:tx1] += sub_alpha * w
            weight_crop[ty0:ty1, tx0:tx1] += w
    weight_crop = weight_crop.clamp(min=1e-6)
    alpha_crop = (alpha_crop / weight_crop).clamp(0, 1)
    full = coarse_hw.clone().float()
    full[y0:y1, x0:x1] = alpha_crop
    full = torch.where(trimap_hw >= 0.99, torch.ones_like(full), full)
    full = torch.where(trimap_hw <= 0.01, torch.zeros_like(full), full)
    return full.clamp(0, 1)


def refine_object_tiled(
    matter,
    img_bhwc: torch.Tensor,
    trimap_obhw: torch.Tensor,
    coarse_obhw: torch.Tensor,
    *,
    matte_tile: int,
    progress: Optional[_Progress] = None,
) -> torch.Tensor:
    O, B, H, W = trimap_obhw.shape
    out = torch.zeros_like(coarse_obhw)
    for o in range(O):
        for b in range(B):
            _ic_check()  # L9.547: Stop within one frame
            out[o, b] = refine_frame_tiled(
                matter,
                img_bhwc[b],
                trimap_obhw[o, b],
                coarse_obhw[o, b],
                matte_tile=matte_tile,
            )
            if progress is not None:                       # L9.562: one step per object-frame
                progress.step()
    return out.clamp(0, 1)


def stabilise_alpha_unknown(
    alpha_obhw: torch.Tensor,
    trimap_obhw: torch.Tensor,
    *,
    enabled: bool,
    image_bhwc: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not enabled or alpha_obhw.ndim != 4 or alpha_obhw.shape[1] < 3:
        return alpha_obhw
    from ._auto_quality import temporal_alpha_median
    from ._temporal_smooth import smooth_alpha_bidir_median

    out = alpha_obhw.clone()
    O = alpha_obhw.shape[0]
    use_flow = image_bhwc is not None and int(image_bhwc.shape[0]) == int(alpha_obhw.shape[1])
    for o in range(O):
        _ic_check()  # L9.562: Stop between objects
        if use_flow:
            try:
                out[o], _ = smooth_alpha_bidir_median(image_bhwc, alpha_obhw[o], trimap_obhw[o], strength=0.85)
                continue
            except Exception:
                pass
        med = temporal_alpha_median(alpha_obhw[o])
        unk = (trimap_obhw[o] > 0.25) & (trimap_obhw[o] < 0.75)
        out[o] = torch.where(unk, med, alpha_obhw[o])
    return out.clamp(0, 1)


def combine_alphas(
    alpha_obhw: torch.Tensor,
    objects: Sequence[ObjectSpec],
) -> torch.Tensor:
    enabled = _enabled_objects(list(objects))
    if not enabled:
        return torch.zeros(alpha_obhw.shape[1:])
    B, H, W = alpha_obhw.shape[1], alpha_obhw.shape[2], alpha_obhw.shape[3]
    combined = torch.zeros((B, H, W), dtype=torch.float32)
    for i, obj in enumerate(enabled):
        weighted = alpha_obhw[i] * float(obj.opacity)
        combined = torch.maximum(combined, weighted)
    return combined.clamp(0, 1)


#: L9.463 P4: object_alphas plane order. "as before" = the enabled objects in scene order (disabling or reordering
#: an object renumbers the ones after it); "by object id" = object id N on planes (N-1)*B..N*B-1, ids 1..max id of the
#: scene, a disabled or missing id = empty planes (MaskPlacementMEC z_keys object N-1 is always object id N).
OBJECT_ORDERS = ("as before (scene order)", "by object id")


def pack_object_alphas(alpha_obhw: torch.Tensor, objects: Sequence[ObjectSpec],
                       order: str = OBJECT_ORDERS[0]) -> torch.Tensor:
    if order not in OBJECT_ORDERS:
        raise ValueError(f"ONYX: object_order {order!r} is not one of {list(OBJECT_ORDERS)}.")
    planes: List[torch.Tensor] = []
    enabled = _enabled_objects(list(objects))
    if order == OBJECT_ORDERS[1]:
        objs = list(objects)
        n_ids = max((int(o.id) for o in objs), default=0)
        B, h, w = alpha_obhw.shape[1], alpha_obhw.shape[2], alpha_obhw.shape[3]
        out = torch.zeros((n_ids * B, h, w), dtype=alpha_obhw.dtype)
        for i, obj in enumerate(enabled):
            k = int(obj.id) - 1
            out[k * B:(k + 1) * B] = alpha_obhw[i]
        return out
    for i, _obj in enumerate(enabled):
        for b in range(alpha_obhw.shape[1]):
            planes.append(alpha_obhw[i, b])
    if not planes:
        return torch.zeros((0, alpha_obhw.shape[2], alpha_obhw.shape[3]))
    return torch.stack(planes, 0)


def ensure_sam31_video_model(
    *,
    model_name: str,
    device: str,
    precision: str,
    attention: str,
    offload: str,
    auto_download: bool,
):
    from .segmenters.sam31_backend import SAM31Segmenter, _have_vendor
    from .segmenters import get_segmenter_cls, _core_sam3
    from .node import _resolve_model_choice

    use_core = not _have_vendor()
    if use_core and not _core_sam3.available():
        # Not a broken install: the SAM 3.1 library is not part of this repo (third_party/ is not shipped), and this
        # ComfyUI has no SAM 3 of its own (core 0.39+, L7.125) - or C2C_SAM_CORE=0 turned that path off.
        from .segmenters.sam31_backend import _vendor_root
        from .utils import backend_first_root
        raise RuntimeError(
            "SAM 3.1 is not installed: its library is not part of ComfyUI-CustomNodePacks (looked for it in "
            f"{_vendor_root()}) and this ComfyUI has no SAM 3 of its own (ComfyUI 0.39 or newer has it); its weights "
            f"go in {os.path.abspath(backend_first_root('sam3.1'))}. SAM 3 is under Meta's SAM License. Without it "
            "the model-free mode (GrabCut, approximate) works with points, a box or a mask."
        )
    cls = get_segmenter_cls("sam3.1")
    if cls is None:
        raise RuntimeError("SAM 3.1 segmenter is not registered in this install.")
    resolved = _resolve_model_choice(
        model_name or "(auto)", cls.MODELS_KEY, auto_download=bool(auto_download),
    )
    seg = cls(
        model_name=resolved,
        device=device,
        precision=precision,
        attention=attention,
        offload=offload,
    )
    seg.load()
    if use_core:
        # L7.125 (owner 2026-10-29): ComfyUI's own SAM 3 tracks (segmenters/_core_sam3.CoreVideoTracker)
        return seg, _core_sam3.CoreVideoTracker(seg._core)
    if seg._video_predictor is None or seg._video_predictor.model is None:
        raise RuntimeError("SAM 3.1 video model failed to load.")
    return seg, seg._video_predictor.model


def _seed_edits_fp(seed_edits: Dict[Tuple[int, int], Dict[str, Any]]) -> str:
    """A stage-cache key part for the seed edits (a moved stroke or Sapiens2 tensor seed = a new key)."""
    import hashlib
    import json
    from . import _stage_cache as _sc
    rows = []
    for k, v in sorted(seed_edits.items(), key=lambda kv: (int(kv[0][0]), int(kv[0][1]))):
        clean = {}
        for fk, fv in (v or {}).items():
            if torch.is_tensor(fv):
                clean[fk] = _sc.fingerprint(fv)
            elif isinstance(fv, np.ndarray):
                clean[fk] = hashlib.sha1(fv.tobytes()).hexdigest()
            else:
                clean[fk] = fv
        rows.append([int(k[0]), int(k[1]), clean])
    return hashlib.sha1(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()


def _seed_detector(seg_inst, seg_one_fn) -> Callable:
    """detect(frame_hwc, pos, neg, boxes) -> [HxW masks] the way the viewer detects (nodes/c2c_viewer/detect.py:
    every object core SAM 3 returns for the clicks + each box on its own; the viewer shows their union). Without
    core SAM 3: the segmenter's one-mask call per box, unioned."""
    core = getattr(seg_inst, "_core", None) if seg_inst is not None else None
    if core is not None and hasattr(core, "detect"):
        def _det(frame, pos, neg, boxes):
            objs = core.detect(frame, "", [tuple(p) for p in pos], [tuple(p) for p in neg],
                               [tuple(b) for b in boxes])
            return [np.asarray(o["mask"], np.float32) for o in objs if np.asarray(o["mask"]).max() > 0.5]
        return _det

    def _one(frame, pos, neg, boxes):
        pos = [(float(x), float(y)) for x, y in pos]
        neg = [(float(x), float(y)) for x, y in neg]
        return [np.asarray(seg_one_fn(frame, pos, neg, tuple(b) if b is not None else None, None, "")[0], np.float32)
                for b in (boxes or [None])]
    return _one


def build_seed_masks(img_bhwc: torch.Tensor, seed_edits: Dict[Tuple[int, int], Dict[str, Any]],
                     detect: Callable,
                     cut_info: Optional[Dict[Tuple[int, int], Dict[str, Any]]] = None
                     ) -> Dict[Tuple[int, int], np.ndarray]:
    """{(obj id, frame): hero mask} - the union of the viewer's detections with the paint / erase / negative boxes.
    ``cut_info`` (L9.547 NEONA): filled with {(obj id, frame): {"masks": the guarded cut masks, "rejected": [...]}}
    for every legacy (point-only) cut seed, so seed_cut_objects tracks exactly the cuts subtracted here."""
    from . import _picks
    B, H, W, _ = img_bhwc.shape
    out: Dict[Tuple[int, int], np.ndarray] = {}
    for (oid, f), e in sorted(seed_edits.items()):
        if not (0 <= int(f) < B):
            continue
        _ic_check()
        frame = img_bhwc[int(f)].cpu().numpy()
        if e.get("hero_tensor") is not None:               # Sapiens2 seed-to-SAM 32-bit float mask
            hm = e["hero_tensor"]
            hm_np = hm.detach().cpu().float().numpy() if torch.is_tensor(hm) else np.asarray(hm, np.float32)
            if hm_np.shape != (H, W):
                hm_np = torch.nn.functional.interpolate(
                    torch.from_numpy(hm_np)[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
            masks = [hm_np.astype(np.float32)]
        elif e.get("hero") is not None:                    # L9.547 P0CUT: the viewer's exact pick mask
            masks = [_picks.decode_rle(e["hero"], H, W).astype(np.float32)]
        else:
            masks = detect(frame, e.get("pos") or [], e.get("neg") or [], e.get("boxes") or []) \
                if (e.get("pos") or e.get("boxes")) else []
            if e.get("cuts"):                              # legacy picks: subject minus each cut, as the viewer did
                subject = np.zeros((H, W), np.float32)
                for m in masks:
                    m = np.asarray(m, np.float32)
                    if m.shape == (H, W):
                        subject = np.maximum(subject, m)
                cut = np.zeros((H, W), np.float32)
                rejected: List[Dict[str, Any]] = []
                cms = cut_masks(frame, e["cuts"], detect, H, W, subject=subject, rejected=rejected)
                if cut_info is not None:
                    cut_info[(int(oid), int(f))] = {"masks": cms, "rejected": rejected}
                for c in cms:
                    cut = np.maximum(cut, c)
                masks = [subject * (1.0 - (cut >= 0.5))]
        out[(int(oid), int(f))] = _picks.hero_mask(masks, e, H, W)
    return out


def cut_masks(frame, cuts: Sequence[Dict[str, Any]], detect: Callable, H: int, W: int,
              subject: Optional[np.ndarray] = None,
              rejected: Optional[List[Dict[str, Any]]] = None) -> List[np.ndarray]:
    """L9.547 P0CUT: one HxW float mask per cut region - its RLE when the viewer sent one, else the cut point (and its
    box) detected on its own, the way the viewer's Alt-click does (nodes/c2c_viewer/detect.py).

    ``subject`` (L9.547 NEONA, the raw subject before any cut): a point-only cut is one positive point with no
    negatives, which SAM may decode as the whole subject (Neon's cut #11 = 42 % of the frame) and the seed collapses
    to nothing. Such a cut is dropped (an empty mask, so the indices stay aligned) when it covers
    CUT_SUBJECT_OVERLAP_MAX of the subject on its own, and then the largest remaining point-only cuts are dropped
    until all the cuts together cover less than that. Each drop is appended to ``rejected``. RLE cuts (what the
    viewer showed) are never dropped. No ``subject`` = unchanged."""
    from . import _picks
    s = None if subject is None else np.asarray(subject, np.float32) >= 0.5
    s_area = 0.0 if s is None else float(s.sum())
    guard = s is not None and s_area >= CUT_SUBJECT_MIN_AREA
    out: List[np.ndarray] = []
    legacy: List[int] = []
    for i, c in enumerate(cuts or []):
        _ic_check()
        if c.get("rle") is not None:
            out.append(_picks.decode_rle(c["rle"], H, W).astype(np.float32))
            continue
        m = np.zeros((H, W), np.float32)
        for d in detect(frame, [c["pt"]], [], [c["box"]] if c.get("box") else []) or []:
            d = np.asarray(d, np.float32)
            if d.shape == (H, W):
                m = np.maximum(m, d)
        if guard:
            ov = float(((m >= 0.5) & s).sum()) / s_area
            if ov >= CUT_SUBJECT_OVERLAP_MAX:
                if rejected is not None:
                    rejected.append({"cut": i, "overlap": round(ov, 3), "rule": "cut"})
                m = np.zeros((H, W), np.float32)
            elif m.max() >= 0.5:
                legacy.append(i)
        out.append(m)
    if guard and legacy:                                   # the union rule: several medium cuts can collapse it too
        def _cover() -> float:
            u = np.zeros((H, W), bool)
            for m in out:
                u |= m >= 0.5
            return float((u & s).sum()) / s_area
        legacy.sort(key=lambda j: (-int((out[j] >= 0.5).sum()), j))
        for j in legacy:
            cov = _cover()
            if cov < CUT_SUBJECT_OVERLAP_MAX:
                break
            if rejected is not None:
                rejected.append({"cut": j, "overlap": round(float(((out[j] >= 0.5) & s).sum()) / s_area, 3),
                                 "rule": "union", "union_overlap": round(cov, 3)})
            out[j] = np.zeros((H, W), np.float32)
    return out


# ── L9.547 P0CUT: each cut region tracked as its own object and subtracted from its subject on every frame ─────────
# PORTED FROM: https://github.com/dhhs05/ComfyUI-FrameMaskEditor (MIT, Copyright (c) 2026 Durjai Kandepi - see NOTICE)
#   nodes.py "Negative Distractor Tracking with Runaway-Area & Positive-Subject Collision Guards": per-frame runaway
#   area and subject-collision rejection, and the collapse to local-only when >= 30 % of the tracked frames are
#   rejected. Thresholds here are the ones the owner set for P0CUT (3.5 x seed area, half the frame, 0.6 overlap).
#: at most this many cut objects per subject in one tracker session; more cuts are grouped by position
CUT_MAX_OBJECTS = 12
CUT_GROW_MAX = 3.5
CUT_FRAME_MAX = 0.5
CUT_SUBJECT_OVERLAP_MAX = 0.6
CUT_REJECT_LOCAL = 0.30
#: a subject smaller than this (px) is not used for the collision guard (FME: 80)
CUT_SUBJECT_MIN_AREA = 80


def group_cut_masks(masks: Sequence[np.ndarray], limit: int = CUT_MAX_OBJECTS) -> List[Tuple[List[int], np.ndarray]]:
    """[(cut indices, union mask)]: one group per non-empty cut, or, past ``limit``, ``limit`` groups of cuts next to
    each other (sorted by centroid row, then column, cut into equal runs)."""
    items = []
    for i, m in enumerate(masks):
        b = np.asarray(m, np.float32) >= 0.5
        if b.any():
            ys, xs = np.nonzero(b)
            items.append((float(ys.mean()), float(xs.mean()), i, b))
    if len(items) > limit:
        items.sort(key=lambda t: (t[0], t[1]))
    n = len(items)
    groups = []
    k = min(n, limit)
    for g in range(k):
        part = items[g * n // k:(g + 1) * n // k]
        u = np.zeros_like(part[0][3])
        for it in part:
            u |= it[3]
        groups.append(([it[2] for it in part], u.astype(np.float32)))
    return groups


def seed_cut_objects(model, state, scene: SceneSpec, img_bhwc: torch.Tensor,
                     seed_edits: Dict[Tuple[int, int], Dict[str, Any]], detect: Callable,
                     cut_info: Optional[Dict[Tuple[int, int], Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Seed every cut region of a cut seed (seed_edits entries with ``cuts``) as its own tracker object, ids after the
    scene's. [{"id", "target" (scene obj id), "frame", "seed" HxW, "cuts" [indices]}]; [] when the tracker takes no
    masks. ``cut_info`` (from build_seed_masks): its guarded cut masks are used as they are - no second decode, and
    a cut dropped from the seed is not tracked either."""
    if not hasattr(model, "add_mask"):
        return []
    B, H, W, _ = img_bhwc.shape
    ids = {o.id for o in scene.objects}
    next_id = max(ids, default=0) + 1
    out: List[Dict[str, Any]] = []
    for (oid, f), e in sorted(seed_edits.items()):
        if not e.get("cuts") or int(oid) not in ids or not (0 <= int(f) < B):
            continue
        frame = img_bhwc[int(f)].cpu().numpy()
        known = (cut_info or {}).get((int(oid), int(f)))
        cms = known["masks"] if known is not None else cut_masks(frame, e["cuts"], detect, H, W)
        for idxs, m in group_cut_masks(cms):
            model.add_mask(state, frame_idx=int(f), mask=m, obj_id=int(next_id))
            out.append({"id": int(next_id), "target": int(oid), "frame": int(f), "seed": m, "cuts": idxs,
                        **({"skip_seed_frame": True} if e.get("keep_point_seed") else {})})
            next_id += 1
    return out


#: L9.547 perf: VRAM budget for one chunk of guard_cut_track's GPU pixel counts (a cut and its subject, float)
_GUARD_GPU_BYTES = 512 << 20


def _guard_counts_gpu(seq: torch.Tensor, subject: torch.Tensor) -> Optional[Tuple[List[int], List[int], List[int]]]:
    """Per frame: cut area, subject area and their overlap in pixels (seq >= 0.5, subject >= 0.5), counted on the GPU
    for a big CPU clip - the same integers the CPU loop counts. None = no GPU / small clip / OOM: use the loop (on the
    CPU a whole-clip count measured slower than the loop, 0.74 s vs 0.29 s per cut at 48 x 1920^2)."""
    dev = _morph_device(seq)
    if dev is None or tuple(subject.shape) != tuple(seq.shape):
        return None
    B, H, W = seq.shape
    step = max(1, int(_GUARD_GPU_BYTES // max(1, H * W * 4 * 2)))
    areas: List[int] = []
    s_areas: List[int] = []
    inters: List[int] = []
    try:
        for c0 in range(0, B, step):
            eb = seq[c0:c0 + step].to(dev) >= 0.5
            sb = subject[c0:c0 + step].to(dev) >= 0.5
            areas += eb.flatten(1).sum(1).tolist()
            s_areas += sb.flatten(1).sum(1).tolist()
            inters += (eb & sb).flatten(1).sum(1).tolist()
            del eb, sb
    except RuntimeError as exc:
        if not is_gpu_oom(exc):
            raise
        free_vram()
        return None
    return areas, s_areas, inters


def guard_cut_track(seq: torch.Tensor, seed: np.ndarray, frame: int, subject: torch.Tensor) -> Tuple[torch.Tensor,
                                                                                                    Dict[str, Any]]:
    """One tracked cut object (B, H, W) with its runaway / collision frames emptied, or local-only (its seed frame)
    when CUT_REJECT_LOCAL of its tracked frames were rejected. ``subject`` (B, H, W) = the object it cuts from."""
    B, H, W = seq.shape
    sd = torch.from_numpy((np.asarray(seed, np.float32) >= 0.5).astype(np.float32))
    seed_area = float(sd.sum())
    frame_area = float(H * W)
    out = (seq >= 0.5).float()
    counts = _guard_counts_gpu(seq, subject)            # L9.547 perf: exact integer pixel counts, or None (CPU loop)
    rejected, tracked = [], 0
    for t in range(B):
        if t == frame:
            out[t] = sd
            continue
        if counts is None:
            eb = out[t] >= 0.5
            area = float(eb.sum())
        else:
            area = float(counts[0][t])
        if area < 1.0:
            continue
        tracked += 1
        why = None
        if area > CUT_GROW_MAX * seed_area or area >= CUT_FRAME_MAX * frame_area:
            why = "area"
        elif counts is None:
            sb = subject[t] >= 0.5
            s_area = float(sb.sum())
            if s_area >= CUT_SUBJECT_MIN_AREA and float((eb & sb).sum()) / s_area >= CUT_SUBJECT_OVERLAP_MAX:
                why = "subject"
        else:
            s_area = float(counts[1][t])
            if s_area >= CUT_SUBJECT_MIN_AREA and float(counts[2][t]) / s_area >= CUT_SUBJECT_OVERLAP_MAX:
                why = "subject"
        if why:
            out[t] = 0.0
            rejected.append([t, why])
    local = tracked > 0 and len(rejected) / tracked >= CUT_REJECT_LOCAL
    if local:
        out.zero_()
        out[frame] = sd
    return out, {"seed_area": int(seed_area), "tracked_frames": tracked, "rejected": rejected, "local_only": local}


def subtract_cut_objects(coarse: torch.Tensor, scene: SceneSpec, cut_objs: Sequence[Dict[str, Any]],
                         tracks: Dict[int, torch.Tensor]) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """target[t] = subject[t] * (1 - max over its guarded cut objects[t]), on every frame.

    L9.547 P0CUT review (1), the per-frame union guard: guard_cut_track checks each cut object against the subject on
    its own, so several cuts could still remove the subject together. On every frame where the UNION of a subject's
    cuts covers CUT_SUBJECT_OVERLAP_MAX of the subject (subject >= CUT_SUBJECT_MIN_AREA px), the cut objects with the
    largest overlap are dropped on that frame until the union covers less; each drop is listed in its cut object's
    report row as ``union_dropped`` [[frame, union overlap before the drop], ...]."""
    if not cut_objs:
        return coarse, []
    dev = _cut_device(coarse)
    if dev is not None:                                    # L9.562 perf: the whole subtraction on the GPU, chunked
        oom = False
        try:
            res = _subtract_cut_objects_dev(coarse, scene, cut_objs, tracks, dev)
        except RuntimeError as exc:
            if not is_gpu_oom(exc):
                raise
            oom, res = True, None
        if oom:
            # outside the except block: the exception (and its traceback, which holds the device function's frame
            # with the cut-plane cache and chunk tensors) is gone, so empty_cache can hand that memory back
            free_vram()
            logger.info("[MaskOps] cut subtraction: GPU out of memory, using the CPU path")
        if res is not None:
            return res
    idx = {o.id: i for i, o in enumerate(_enabled_objects(scene))}
    report = []
    by_target: Dict[int, List[Tuple[torch.Tensor, Dict[str, Any]]]] = {}
    for c in cut_objs:
        if c["target"] not in idx:
            continue
        oi = idx[c["target"]]
        g, info = guard_cut_track(tracks[c["id"]], c["seed"], c["frame"], coarse[oi])
        if c.get("skip_seed_frame") and 0 <= int(c["frame"]) < int(g.shape[0]):
            g = g.clone()
            g[int(c["frame"])] = 0.0                       # triage #6: the take-away points already shape that frame
            info = {**info, "seed_frame_kept": True}
        row = {"obj_id": c["id"], "target": c["target"], "cuts": list(c["cuts"]), **info}
        by_target.setdefault(oi, []).append((g, row))
        report.append(row)
    out = coarse.clone()
    for oi, items in by_target.items():
        planes = [g for g, _ in items]
        if len(planes) > 1:
            _union_guard(planes, [r for _, r in items], coarse[oi])
        cut = planes[0]
        for g in planes[1:]:
            cut = torch.maximum(cut, g)
        out[oi] = out[oi] * (1.0 - cut)
    return out, report


def _union_guard(planes: List[torch.Tensor], rows: List[Dict[str, Any]], subject: torch.Tensor) -> None:
    """In place: per frame, empty the cut planes with the largest subject overlap until the union of ``planes``
    (each (B, H, W), binary) covers less than CUT_SUBJECT_OVERLAP_MAX of ``subject`` (B, H, W)."""
    for t in range(int(subject.shape[0])):
        sb = subject[t] >= 0.5
        s_area = float(sb.sum())
        if s_area < CUT_SUBJECT_MIN_AREA:
            continue
        live = [j for j, p in enumerate(planes) if bool((p[t] >= 0.5).any())]
        if len(live) < 2:
            continue                                       # one cut alone was already checked by guard_cut_track

        def _cover() -> float:
            u = torch.zeros_like(sb)
            for j in live:
                u |= planes[j][t] >= 0.5
            return float((u & sb).sum()) / s_area

        cov = _cover()
        if cov < CUT_SUBJECT_OVERLAP_MAX:
            continue
        live.sort(key=lambda j: (-float(((planes[j][t] >= 0.5) & sb).sum()), j))
        while live and cov >= CUT_SUBJECT_OVERLAP_MAX:
            j = live.pop(0)
            planes[j][t] = 0.0
            rows[j].setdefault("union_dropped", []).append([t, round(cov, 3)])
            cov = _cover()


#: L9.562 perf: VRAM budget for one frame chunk of the GPU cut subtraction (subject, cut planes, result)
_CUT_GPU_BYTES = 768 << 20
#: L9.562 perf: the binarised cut planes of one subject are kept on the GPU between the count pass and the apply pass
#: (one host->device copy per cut instead of two) while they fit in this many bytes (the cap; see _cut_cache_budget)
_CUT_GPU_CACHE_BYTES = 2 << 30
#: L9.562 review #2: the cache never takes the GPU below this much free memory (on top of the chunk budget)
_CUT_GPU_KEEP_FREE = 4 << 30


def _cut_cache_budget(dev: torch.device) -> int:
    """Bytes the cut-plane cache may use on ``dev``: on CUDA min(_CUT_GPU_CACHE_BYTES, free - _CUT_GPU_KEEP_FREE -
    _CUT_GPU_BYTES) from torch.cuda.mem_get_info (0 = no cache: each plane is copied twice, same result); on another
    device the fixed cap. The cache only changes how often a plane is copied, never a value."""
    if dev.type != "cuda":
        return int(_CUT_GPU_CACHE_BYTES)
    try:
        free, _total = torch.cuda.mem_get_info(dev)
    except Exception:  # noqa: BLE001 - no reading, no cache
        return 0
    return int(max(0, min(int(_CUT_GPU_CACHE_BYTES), int(free) - int(_CUT_GPU_KEEP_FREE) - int(_CUT_GPU_BYTES))))


def _cut_device(coarse: torch.Tensor) -> Optional[torch.device]:
    """The GPU for subtract_cut_objects, or None (CPU path): a big CPU float clip with CUDA, ComfyUI not in --cpu
    mode, C2C_MORPH_GPU not 0 (the same switch as the morphology / guard-count offload)."""
    return _morph_device(coarse)


def _guard_decide(areas: Sequence[int], s_areas: Sequence[int], inters: Sequence[int], seed_area: float, frame: int,
                  B: int, H: int, W: int) -> Tuple[List[List[Any]], int, bool]:
    """guard_cut_track's decisions from exact per-frame pixel counts: (rejected [[t, why]], tracked frames, local)."""
    frame_area = float(H * W)
    rejected: List[List[Any]] = []
    tracked = 0
    for t in range(B):
        if t == frame:
            continue
        area = float(areas[t])
        if area < 1.0:
            continue
        tracked += 1
        why = None
        if area > CUT_GROW_MAX * seed_area or area >= CUT_FRAME_MAX * frame_area:
            why = "area"
        else:
            s_area = float(s_areas[t])
            if s_area >= CUT_SUBJECT_MIN_AREA and float(inters[t]) / s_area >= CUT_SUBJECT_OVERLAP_MAX:
                why = "subject"
        if why:
            rejected.append([t, why])
    local = tracked > 0 and len(rejected) / tracked >= CUT_REJECT_LOCAL
    return rejected, tracked, local


def _subtract_cut_objects_dev(coarse: torch.Tensor, scene: SceneSpec, cut_objs: Sequence[Dict[str, Any]],
                              tracks: Dict[int, torch.Tensor], dev: torch.device
                              ) -> Optional[Tuple[torch.Tensor, List[Dict[str, Any]]]]:
    """subtract_cut_objects on ``dev`` in frame chunks: the same report and the same result bit for bit (every
    decision uses the same integer pixel counts; the planes are 0/1, so subject * (1 - cut) is exact either way).
    Pass 1 counts cut area, subject area and overlap per frame (no host sync inside the loop, one per subject);
    guard_cut_track's decisions follow from them; pass 2 builds the guarded planes, runs the per-frame union guard
    and writes subject * (1 - union) back on coarse's device. None = an input the CPU path handles (odd shapes)."""
    O, B, H, W = (int(v) for v in coarse.shape)
    idx = {o.id: i for i, o in enumerate(_enabled_objects(scene))}
    HW = H * W
    jobs: List[Dict[str, Any]] = []
    for c in cut_objs:
        if c["target"] not in idx:
            continue
        tr = tracks[c["id"]]
        sd_np = (np.asarray(c["seed"], np.float32) >= 0.5)
        if tuple(tr.shape) != (B, H, W) or tuple(sd_np.shape) != (H, W) or not (0 <= int(c["frame"]) < B):
            return None                                    # the CPU path keeps its own behaviour for these
        jobs.append({"c": c, "oi": idx[c["target"]], "sd": sd_np})
    by_target: Dict[int, List[Dict[str, Any]]] = {}
    for jb in jobs:
        by_target.setdefault(jb["oi"], []).append(jb)
    out = coarse.clone()
    rows: Dict[int, Dict[str, Any]] = {}
    for oi, items in by_target.items():
        J = len(items)
        step = max(1, int(_CUT_GPU_BYTES // max(1, HW * (24 + 3 * J))))
        cache: Optional[Dict[Tuple[int, int], torch.Tensor]] = {} if J * B * HW <= _cut_cache_budget(dev) else None
        # pass 1: exact counts on the device
        a_parts: List[List[torch.Tensor]] = [[] for _ in range(J)]
        i_parts: List[List[torch.Tensor]] = [[] for _ in range(J)]
        s_parts: List[torch.Tensor] = []
        for c0 in range(0, B, step):
            _ic_check()                                    # Stop within one chunk
            sb = coarse[oi, c0:c0 + step].to(dev, non_blocking=True) >= 0.5
            s_parts.append(sb.flatten(1).sum(1))
            for j, jb in enumerate(items):
                eb = tracks[jb["c"]["id"]][c0:c0 + step].to(dev, non_blocking=True) >= 0.5
                a_parts[j].append(eb.flatten(1).sum(1))
                i_parts[j].append((eb & sb).flatten(1).sum(1))
                if cache is not None:
                    cache[(j, c0)] = eb
                del eb
            del sb
        counts = torch.stack([torch.cat(s_parts)] + [torch.cat(p) for p in a_parts] + [torch.cat(p) for p in i_parts])
        counts = counts.cpu().tolist()                     # the one host sync of pass 1
        s_areas = counts[0]
        for j, jb in enumerate(items):
            c = jb["c"]
            f = int(c["frame"])
            sd = torch.from_numpy(jb["sd"].astype(np.float32))
            seed_area = float(sd.sum())
            rejected, tracked, local = _guard_decide(counts[1 + j], s_areas, counts[1 + J + j], seed_area, f, B, H, W)
            info: Dict[str, Any] = {"seed_area": int(seed_area), "tracked_frames": tracked, "rejected": rejected,
                                    "local_only": local}
            skip = bool(c.get("skip_seed_frame"))
            if skip:
                info = {**info, "seed_frame_kept": True}
            jb["zero"] = {int(t) for t, _ in rejected}
            jb["local"], jb["skip"], jb["f"] = local, skip, f
            jb["sd_dev"] = torch.from_numpy(jb["sd"]).to(dev)
            jb["row"] = {"obj_id": c["id"], "target": c["target"], "cuts": list(c["cuts"]), **info}
            rows[id(c)] = jb["row"]
        # pass 2: the guarded planes, the union guard, subject * (1 - union)
        for c0 in range(0, B, step):
            _ic_check()                                    # Stop within one chunk
            c1 = min(B, c0 + step)
            n = c1 - c0
            subj = coarse[oi, c0:c1].to(dev, non_blocking=True)
            sb = subj >= 0.5
            planes = []
            for j, jb in enumerate(items):
                eb = cache.pop((j, c0)) if cache is not None else \
                    tracks[jb["c"]["id"]][c0:c1].to(dev, non_blocking=True) >= 0.5
                if jb["local"]:
                    eb = torch.zeros_like(eb)
                else:
                    for t in jb["zero"]:
                        if c0 <= t < c1:
                            eb[t - c0] = False
                f = jb["f"]
                if c0 <= f < c1:
                    eb[f - c0] = False if jb["skip"] else jb["sd_dev"]
                planes.append(eb)
            if J > 1:
                _union_guard_dev(planes, [jb["row"] for jb in items], sb, c0, n)
            cut = planes[0]
            for p in planes[1:]:
                cut = cut | p
            out[oi, c0:c1] = (subj * (1.0 - cut.float())).to(out.device)
            del subj, sb, planes, cut
    report = [rows[id(jb["c"])] for jb in jobs]
    return out, report


def _union_guard_dev(planes: List[torch.Tensor], rows: List[Dict[str, Any]], sb: torch.Tensor, c0: int,
                     n: int) -> None:
    """_union_guard on one frame chunk of bool planes (each (n, H, W) on the device), in place. The per-frame counts
    come back in one host sync; only a frame whose union covers too much of the subject is looked at again."""
    P = torch.stack(planes)                                # [J, n, H, W] bool
    s_area = sb.flatten(1).sum(1)
    anyj = P.flatten(2).any(2)
    inter = (P & sb).flatten(2).sum(2)
    cov = (P.any(0) & sb).flatten(1).sum(1)
    J = len(planes)
    stats = torch.cat([s_area[None], cov[None], anyj.long(), inter]).cpu().tolist()
    del P
    s_list, c_list = stats[0], stats[1]
    any_l, int_l = stats[2:2 + J], stats[2 + J:2 + 2 * J]
    for k in range(n):
        s_a = float(s_list[k])
        if s_a < CUT_SUBJECT_MIN_AREA:
            continue
        live = [j for j in range(J) if any_l[j][k]]
        if len(live) < 2:
            continue
        cv = float(c_list[k]) / s_a
        if cv < CUT_SUBJECT_OVERLAP_MAX:
            continue
        live.sort(key=lambda j: (-float(int_l[j][k]), j))
        while live and cv >= CUT_SUBJECT_OVERLAP_MAX:
            j = live.pop(0)
            planes[j][k] = False
            rows[j].setdefault("union_dropped", []).append([c0 + k, round(cv, 3)])
            u = torch.zeros_like(sb[k])
            for jj in live:
                u |= planes[jj][k]
            cv = float(int((u & sb[k]).sum())) / s_a


#: L9.547 P0CUT: the seed frame's alpha must overlap the viewer's seed at least this much (IoU), or the seed is enforced
SEED_IOU_MIN = 0.70


def seed_fidelity_gate(alpha_o: torch.Tensor, scene: SceneSpec, gate: Optional[Dict[Tuple[int, int], np.ndarray]],
                       band: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """IoU of each gated object's matte on its seed frame with the seed. Below SEED_IOU_MIN the frame collapsed (the
    owner's 'tiny chest triangle'): the seed is enforced there - the seed itself, except that inside a ``band``-px ring
    around its edge the matte's soft alpha is kept wherever the matte has any (the matting boundary). Returns (alpha, qc). No gate = unchanged, empty qc."""
    if not gate:
        return alpha_o, {}
    import torch.nn.functional as F
    enabled = _enabled_objects(scene)
    idx = {o.id: i for i, o in enumerate(enabled)}
    B, H, W = int(alpha_o.shape[1]), int(alpha_o.shape[2]), int(alpha_o.shape[3])
    seeds: List[Dict[str, Any]] = []
    collapse = False
    out = alpha_o
    for (oid, f), hero in sorted(gate.items()):
        if int(oid) not in idx or not (0 <= int(f) < B):
            continue
        h = torch.from_numpy((np.asarray(hero, np.float32) >= 0.5).astype(np.float32))
        if tuple(h.shape) != (H, W):
            h = (F.interpolate(h[None, None], size=(H, W), mode="nearest")[0, 0] >= 0.5).float()
        oi = idx[int(oid)]
        a = out[oi, int(f)].float()
        ab = a >= 0.5
        hb = h >= 0.5
        uni = int((ab | hb).sum())
        iou = float((ab & hb).sum()) / uni if uni else 1.0
        row = {"obj_id": int(oid), "frame": int(f), "seed_iou": round(iou, 4)}
        if iou < SEED_IOU_MIN:
            collapse = True
            r = max(1, int(band))
            grow = max_pool2d_exact(h[None, None], 2 * r + 1, r)[0, 0]
            core = 1.0 - max_pool2d_exact((1.0 - h)[None, None], 2 * r + 1, r)[0, 0]
            if out is alpha_o:
                out = alpha_o.clone()
            ring = (grow - core) > 0.5
            out[oi, int(f)] = torch.where(ring & (a > 0.02), a, h).to(out.dtype)
            row["enforced"] = True
        seeds.append(row)
    if not seeds:
        return alpha_o, {}
    qc: Dict[str, Any] = {"seed_iou": min(r["seed_iou"] for r in seeds), "seed_collapse": collapse,
                          "seed_iou_min": SEED_IOU_MIN, "seeds": seeds}
    return out, qc


def run_onyx_pipeline(
    img_bhwc: torch.Tensor,
    *,
    scene_raw: str,
    legacy: LegacyPrompts,
    matter_key: str,
    matter_model: str,
    matter_cls,
    sam31_model_name: str,
    device: str,
    precision: str,
    attention: str,
    offload: str,
    auto_download: bool,
    band_scale: float,
    matte_tile: int,
    temporal_stabilise: bool,
    post_refine: str,
    external_mask: Optional[torch.Tensor],
    external_trimap: Optional[torch.Tensor],
    video_model=None,
    seg_one_fn=None,
    matter_instance=None,
    stage_cache=None,
    plate_fp: Optional[str] = None,
    refine_radius: int = 8,
    refine_iterations: int = 5,
    motion_blur_band: bool = False,
    bidirectional_merge: str = "nearest",
    object_order: str = OBJECT_ORDERS[0],
    seed_edits: Optional[Dict[Tuple[int, int], Dict[str, Any]]] = None,
    seed_detect_fn: Optional[Callable] = None,
    sapiens_pre_matte: Optional[Dict[str, Any]] = None,
    hard_edge_band: bool = False,
    colour_band_matte: bool = False,
    colour_band_opts: Optional[Dict[str, Any]] = None,
    stage_cache_track_only: bool = False,
) -> OnyxResult:
    """The ONYX run: TRACK (seed, propagate, merge) then EDGE (trimap + matter) then finish.

    L9.587 S6: ``stage_cache_track_only`` (a plain run's pass-1 cache): only the TRACK stage is looked up and kept;
    the edge stage always runs. A TRACK hit sets the live HUD's cache_hit."""
    B, H, W, _ = img_bhwc.shape
    legacy_prompts = legacy
    scene = resolve_scene(
        scene_raw, B=B, H=H, W=W, legacy=legacy_prompts, external_mask=external_mask,
    )
    if _norm_merge(bidirectional_merge) == "crossfade":   # L9.462: the node input opts in; a scene JSON may too
        scene.tracking.merge = "crossfade"
    enabled = _enabled_objects(scene.objects)
    if not enabled:
        raise ValueError("No enabled objects in scene.")

    pipeline_info: Dict[str, Any] = {"pipeline": "onyx", "version": 1}

    # L7.114: with a stage cache (viewer-driven runs only) the tracking result is kept per plate + scene + SAM
    # settings, and the edge stage per that + matter settings (_stage_cache.py). Without one: unchanged.
    track_key = edge_key = None
    if stage_cache is not None:
        from . import _stage_cache as _sc
        track_key = _sc.make_key(
            "onyx.track", plate_fp or _sc.fingerprint(img_bhwc), _scene_key(scene),
            _sc.fingerprint(external_mask) if any(kf.mask_source for o in enabled for kf in o.keyframes) else "",
            str(sam31_model_name or ""), _sc.installed("sam3.1"), str(device), str(precision), str(attention),
            str(offload), f"injected:{id(video_model)}" if video_model is not None else "",
            f"seg_one:{id(seg_one_fn)}" if seg_one_fn is not None else "",
            *([f"edits:{_seed_edits_fp(seed_edits)}"] if seed_edits else []),
            # L9.587 S6: the Sapiens2 fusion rewrites the coarse target (a key part only when set: keys unchanged)
            *([f"sapiens:{_sapiens_key(sapiens_pre_matte)}"] if sapiens_pre_matte and sapiens_pre_matte.get("model")
              else []))
        mat_tag = (matter_key or "none").split("  [")[0].strip()
        edge_key = _sc.make_key(
            "onyx.edge", track_key, mat_tag, str(matter_model or ""),
            _sc.installed(getattr(matter_cls, "MODELS_KEY", "") or ""), float(band_scale), int(matte_tile),
            bool(temporal_stabilise), str(post_refine), int(refine_radius), int(refine_iterations),
            _sc.fingerprint(external_trimap), "mb" if motion_blur_band else "",
            f"injected:{id(matter_instance)}" if matter_instance is not None else "",
            *(["hard_edge_band"] if hard_edge_band else []),
            *(["colour_band_matte"] if colour_band_matte else []),
            *([f"colour_band_opts:{_colour_opts_key(colour_band_opts)}"]          # L9.602: only when not default
              if colour_band_matte and _colour_opts_key(colour_band_opts) else []))
        cached_edge = None if stage_cache_track_only else stage_cache.get(edge_key)
        if cached_edge is not None:
            pipeline_info.update(cached_edge["info"])
            pipeline_info["stage_cache"] = {"track": "reused", "edge": "reused"}
            return _onyx_finish(img_bhwc, scene, cached_edge["coarse"], cached_edge["obj_scores"],
                                cached_edge["trimaps"], cached_edge["alpha_o"], band_scale, external_trimap,
                                pipeline_info, object_order=object_order, cut_mask=cached_edge.get("cut_mask"))
        cached_track = stage_cache.get(track_key)
        if cached_track is not None:
            pipeline_info.update(cached_track["info"])
            if not stage_cache_track_only:                 # a plain run's info stays as it was (S6: HUD only)
                pipeline_info["stage_cache"] = {"track": "reused", "edge": "ran"}
            try:                                           # L9.587 S6: the HUD's cache_hit
                from . import _live_preview
                _live_preview.set_cache_hit(True)
            except Exception:  # noqa: BLE001
                pass
            alpha_o, trimaps, edge_info = _onyx_edge(
                img_bhwc, cached_track["coarse"], B=B, matter_key=matter_key, matter_model=matter_model,
                matter_cls=matter_cls, device=device, precision=precision, attention=attention, offload=offload,
                auto_download=auto_download, band_scale=band_scale, matte_tile=matte_tile,
                temporal_stabilise=temporal_stabilise, post_refine=post_refine, matter_instance=matter_instance,
                external_trimap=external_trimap, refine_radius=refine_radius, refine_iterations=refine_iterations,
                motion_blur_band=motion_blur_band, hard_edge_band=hard_edge_band,
                colour_band_matte=colour_band_matte, colour_band_opts=colour_band_opts)
            alpha_o, qc = seed_fidelity_gate(alpha_o, scene, cached_track.get("gate"), band_px(H, W, band_scale))
            if qc:
                edge_info["qc"] = qc
            pipeline_info.update(edge_info)
            if not stage_cache_track_only:
                stage_cache.put(edge_key, {"coarse": cached_track["coarse"], "obj_scores": cached_track["obj_scores"],
                                           "trimaps": trimaps, "alpha_o": alpha_o,
                                           "cut_mask": cached_track.get("cut_mask"),
                                           "info": {**cached_track["info"], **edge_info}})
            return _onyx_finish(img_bhwc, scene, cached_track["coarse"], cached_track["obj_scores"], trimaps,
                                alpha_o, band_scale, external_trimap, pipeline_info, object_order=object_order,
                                cut_mask=cached_track.get("cut_mask"))

    seg_inst = None
    model = video_model
    if model is None:
        try:
            seg_inst, model = ensure_sam31_video_model(
                model_name=sam31_model_name,
                device=device,
                precision=precision,
                attention=attention,
                offload=offload,
                auto_download=auto_download,
            )
        except Exception as exc:
            # L7.91: no SAM 3.1 here (fresh install: no third_party/, no weights). The model-free tracker speaks
            # the same protocol, so the rest of ONYX runs unchanged - and the result says it is an approximation.
            from . import _classic
            if not (_classic.fallback_allowed() and _classic.is_missing_model_error(exc)):
                raise
            model = _classic.ClassicVideoTracker()
            if seg_one_fn is None:
                seg_one_fn = _classic.text_needs_model
            pipeline_info["approximate"] = True
            pipeline_info["tracker"] = _classic.LABEL_SEGMENT
            pipeline_info["fallback_from"] = _classic.describe_fallback("sam3.1", exc)
            logger.warning("[ONYX] SAM 3.1 unavailable (%s) - using the model-free tracker; the mask is approximate.",
                           pipeline_info["fallback_from"]["why"][:160])
    if seg_one_fn is None:
        if seg_inst is None:
            seg_inst, _ = ensure_sam31_video_model(
                model_name=sam31_model_name,
                device=device,
                precision=precision,
                attention=attention,
                offload=offload,
                auto_download=auto_download,
            )
        seg_one_fn = seg_inst._seg_one

    t_track = time.perf_counter()
    prog = _Progress(0)
    if getattr(model, "takes_frames", False) is True and img_bhwc.ndim == 4 and int(img_bhwc.shape[-1]) >= 3:
        state = model.init_state(frames=_tracker_frames(img_bhwc), offload_video_to_cpu=(B >= 8))
    else:
        state = model.init_state(resource_path=_frames_to_pil(img_bhwc), offload_video_to_cpu=(B >= 8))
    gate_masks: Dict[Tuple[int, int], np.ndarray] = {}
    cut_union: Optional[torch.Tensor] = None
    try:
        seed_masks = None
        cut_objs: List[Dict[str, Any]] = []
        # L9.547 XC#1: the model-free tracker takes no seed masks (no add_mask) and detects nothing without a model, so
        # the seed edits are skipped there (the strokes still reach the matte through _apply_pick_edits)
        seed_ok = bool(seed_edits) and hasattr(model, "add_mask") and not pipeline_info.get("approximate")
        if seed_edits and not seed_ok:
            pipeline_info["seed_edits_skipped"] = "the model-free tracker takes no seed mask; the viewer's edits are " \
                                                  "composited onto the finished matte only"
            _n_cuts = sum(len(e.get("cuts") or []) for e in seed_edits.values())
            if _n_cuts:                                    # L9.547 P0CUT review (2): never silently
                pipeline_info["seed_cuts_skipped"] = {
                    "cuts": int(_n_cuts),
                    "why": "the model-free tracker cannot detect or track cut regions: the %d cut part(s) are NOT "
                           "removed - the mask is the subject without them" % int(_n_cuts)}
        if seed_ok:                                        # L9.547 carry: the viewer's seed + its edits (R1 / R2)
            _det = seed_detect_fn or _seed_detector(seg_inst, seg_one_fn)
            cut_info: Dict[Tuple[int, int], Dict[str, Any]] = {}
            seed_masks = build_seed_masks(img_bhwc, seed_edits, _det, cut_info=cut_info)
            _rej = [{"obj_id": int(o), "frame": int(f), **r} for (o, f), v in sorted(cut_info.items())
                    for r in v["rejected"]]
            if _rej:                                       # L9.547 NEONA: legacy point-only cuts that ate the subject
                pipeline_info["cut_tracking_rejected_at_seed"] = _rej
            # L9.547 triage #6: an entry made only from take-away points keeps the subject's POINT seed (a mask seed
            # came out blocky on the pick frame, measured on the owner shot) - its cuts are tracked, nothing else
            _pt_keys = {k for k, e in seed_edits.items() if e.get("keep_point_seed")}
            if _pt_keys:
                pipeline_info["take_away_cuts"] = sorted([int(o), int(f)] for o, f in _pt_keys)
                seed_masks = {k: v for k, v in seed_masks.items() if k not in _pt_keys} or None
            if seed_masks:
                pipeline_info["seed_edits"] = sorted([int(o), int(f)] for o, f in seed_masks)
            gate_masks = {k: seed_masks[k] for k, e in seed_edits.items()
                          if (e.get("hero") is not None or e.get("cuts")) and seed_masks and k in seed_masks}
        seed_calls = seed_all_objects(
            model, state, scene,
            img_bhwc=img_bhwc,
            seg_one_fn=seg_one_fn,
            external_mask=external_mask,
            seed_masks=seed_masks,
        )
        pipeline_info["seed_calls"] = seed_calls
        if seed_ok and any(e.get("cuts") for e in seed_edits.values()):
            cut_objs = seed_cut_objects(model, state, scene, img_bhwc, seed_edits, _det,   # L9.547 P0CUT
                                        cut_info=cut_info)
        cut_tracks = {c["id"]: torch.zeros((B, H, W), dtype=torch.float32) for c in cut_objs}
        merge_info: Dict[str, Any] = {}
        coarse, obj_scores = propagate_objects(
            model, state, scene, B=B, H=H, W=W, merge_info=merge_info, seed_masks=seed_masks,
            **({"extra": cut_tracks} if cut_tracks else {}),
        )
        t_cut = _stage_done("tracking", t_track, f"{len(enabled)} objects + {len(cut_objs)} cuts x {int(B)} frames")
        if cut_objs:
            prog.add(1)
            coarse, cut_report = subtract_cut_objects(coarse, scene, cut_objs, cut_tracks)
            pipeline_info["cut_tracking"] = cut_report
            # Union all tracked cut objects into a single [B, H, W] 32-bit float cut_mask for latent protection
            if cut_tracks:
                cu = torch.zeros((B, H, W), dtype=torch.float32)
                for _cid, _ct in cut_tracks.items():
                    cu = torch.maximum(cu, _ct.detach().cpu().float())
                cut_union = cu.clamp(0.0, 1.0)
            _stage_done("cut subtraction", t_cut, f"{len(cut_objs)} cuts x {int(B)} frames")
            prog.step(send=False)                          # shown with the edge stage's first update
        if sapiens_pre_matte and sapiens_pre_matte.get("model"):
            from . import _parts_sapiens2 as _ps2
            t_sap = time.time()
            _sap_op = str(sapiens_pre_matte.get("op") or "keep_only").strip().lower()
            _coarse_u = coarse.max(dim=0).values.clamp(0.0, 1.0)
            _sap_base = None if _sap_op == "add" else _coarse_u
            _sap_m, _sap_info = _ps2.sapiens_mask_for_frames(
                img_bhwc, _sap_base, str(sapiens_pre_matte["model"]),
                str(sapiens_pre_matte.get("select") or ""),
                device=device,
                keep_model_loaded=bool(sapiens_pre_matte.get("keep_model_loaded", True)),
            )
            _sm = _sap_m.to(device=coarse.device, dtype=coarse.dtype)[None]
            if _sap_op == "subtract":
                coarse = (coarse * (1.0 - _sm)).clamp(0.0, 1.0)
                _sm_cpu = _sap_m.detach().cpu().float()
                cut_union = _sm_cpu if cut_union is None else torch.maximum(cut_union, _sm_cpu)
            elif _sap_op == "add":
                coarse = torch.maximum(coarse, _sm).clamp(0.0, 1.0)
            else:
                coarse = (coarse * _sm).clamp(0.0, 1.0)
            _sap_info["op"] = _sap_op
            pipeline_info["sapiens_pre_matte"] = _sap_info
            _stage_done("sapiens2 pre-matte fusion", t_sap, f"{int(B)} frames ({_sap_op}: {_sap_info.get('resolved_select', '')})")
        _sfw = merge_info.pop("start_frame_window", None)
        if _sfw:                                           # L9.547 XC#3
            pipeline_info["start_frame_window"] = _sfw
            if _sfw.get("zeroed"):
                z0, z1 = _sfw["zeroed"]
                gate_masks = {k: v for k, v in gate_masks.items() if not (z0 <= int(k[1]) <= z1)}
        if merge_info:
            pipeline_info["bidirectional_merge"] = merge_info
        from .segmenters._core_sam3 import CoreVideoTracker
        if isinstance(model, CoreVideoTracker):           # L7.125: say which tracker ran, and its runs
            pipeline_info["tracker"] = "ComfyUI SAM 3 (core)"
            pipeline_info["core_tracking"] = list(state.get("calls") or [])
            if state.get("widened_keyframes"):           # L9.547 triage #7: a one-part keyframe seed was re-made
                pipeline_info["keyframes_widened"] = list(state["widened_keyframes"])
    finally:
        try:
            model.reset_state(state)
        except Exception as exc:
            logger.warning("[ONYX] reset_state failed: %s", exc)
        # Honor offload != "none": release tracker weights BEFORE tiled ViTMatte loads so long video clips don't OOM.
        if str(offload or "none").lower() != "none":
            try:
                from .segmenters import _core_sam3
                _core_sam3.release()
            except Exception:
                pass
            if seg_inst is not None and hasattr(seg_inst, "unload"):
                try:
                    seg_inst.unload()
                except Exception:
                    pass
        free_vram()
    track_info = {k: pipeline_info[k] for k in ("approximate", "tracker", "fallback_from", "seed_calls",
                                                "core_tracking", "bidirectional_merge", "seed_edits", "cut_tracking",
                                                "seed_edits_skipped", "seed_cuts_skipped", "start_frame_window",
                                                "cut_tracking_rejected_at_seed",
                                                # L9.587 S6: also written by the TRACK stage (a hit keeps them)
                                                "sapiens_pre_matte", "keyframes_widened", "take_away_cuts")
                  if k in pipeline_info}

    alpha_o, trimaps, edge_info = _onyx_edge(
        img_bhwc, coarse, B=B, matter_key=matter_key, matter_model=matter_model, matter_cls=matter_cls,
        device=device, precision=precision, attention=attention, offload=offload, auto_download=auto_download,
        band_scale=band_scale, matte_tile=matte_tile, temporal_stabilise=temporal_stabilise,
        post_refine=post_refine, matter_instance=matter_instance,
        external_trimap=external_trimap, refine_radius=refine_radius, refine_iterations=refine_iterations,
                motion_blur_band=motion_blur_band, hard_edge_band=hard_edge_band,
                colour_band_matte=colour_band_matte, colour_band_opts=colour_band_opts, progress=prog)
    alpha_o, qc = seed_fidelity_gate(alpha_o, scene, gate_masks, band_px(H, W, band_scale))
    if qc:
        edge_info["qc"] = qc
    if cut_union is not None:
        # Prevent ViTMatte trimap dilation from bleeding alpha back into explicitly guarded cut ornaments/exclusions,
        # while leaving rejected-guard frames and non-cut outer hair/skin matte edges 100% untouched.
        _cu = cut_union.to(device=alpha_o.device, dtype=alpha_o.dtype).clamp(0.0, 1.0)
        _c_off = (1.0 - coarse.to(device=alpha_o.device, dtype=alpha_o.dtype).clamp(0.0, 1.0))
        alpha_o = (alpha_o * (1.0 - (_cu[None] * _c_off))).clamp(0.0, 1.0)
    pipeline_info.update(edge_info)
    if stage_cache is not None:
        if not stage_cache_track_only:
            pipeline_info["stage_cache"] = {"track": "ran", "edge": "ran"}
        stage_cache.put(track_key, {"coarse": coarse, "obj_scores": dict(obj_scores), "info": track_info,
                                    **({"cut_mask": cut_union} if cut_union is not None else {}),
                                    **({"gate": gate_masks} if gate_masks else {})})
        if not stage_cache_track_only:
            stage_cache.put(edge_key, {"coarse": coarse, "obj_scores": dict(obj_scores), "trimaps": trimaps,
                                       "alpha_o": alpha_o,
                                       **({"cut_mask": cut_union} if cut_union is not None else {}),
                                       "info": {**track_info, **edge_info}})
    return _onyx_finish(img_bhwc, scene, coarse, obj_scores, trimaps, alpha_o, band_scale, external_trimap,
                        pipeline_info, object_order=object_order, cut_mask=cut_union)


def _colour_opts_key(opts: Optional[Dict[str, Any]]) -> str:
    """L9.602: the colour-band options as a stage-cache key part; "" at the defaults (keys unchanged)."""
    if not opts:
        return ""
    parts = {int(k): float(v) for k, v in (opts.get("parts") or {}).items() if float(v) != 1.0}
    st = float(opts.get("strength", 1.0))
    if not parts and st == 1.0:
        return ""
    return f"s={st!r};" + ",".join(f"{k}:{v!r}" for k, v in sorted(parts.items()))


def _sapiens_key(opts: Optional[Dict[str, Any]]) -> str:
    """L9.587 S6: the Sapiens2 pre-matte fusion as a TRACK key part (it rewrites the coarse target)."""
    o = opts or {}
    return json.dumps([str(o.get("model") or ""), str(o.get("select") or ""), str(o.get("op") or "keep_only")])


def _scene_key(scene: SceneSpec) -> List[Any]:
    """Everything of a scene the tracker reads, as plain data (a stage-cache key part)."""
    return [
        [o.id, o.enabled, o.opacity, [[kf.frame, kf.points_pos, kf.points_neg, kf.box, kf.text, kf.mask_source,
                                       kf.neg_box]
                                      for kf in o.keyframes]]
        for o in scene.objects
    ] + [[scene.tracking.direction, scene.tracking.start_frame, scene.tracking.max_frames]] + (
        [["merge", scene.tracking.merge]] if getattr(scene.tracking, "merge", "nearest") != "nearest" else [])


def _onyx_edge(img_bhwc, coarse, *, B, matter_key, matter_model, matter_cls, device, precision, attention, offload,
               auto_download, band_scale, matte_tile, temporal_stabilise, post_refine, matter_instance,
               external_trimap=None, refine_radius=8, refine_iterations=5, motion_blur_band=False,
               hard_edge_band=False, colour_band_matte=False, progress: Optional[_Progress] = None,
               colour_band_opts: Optional[Dict[str, Any]] = None):
    """The edge stage: per-object trimaps, the matter (tiled), temporal stabilising. Returns (alpha_o, trimaps,
    info); info carries the model-free matter note when the chosen matter is not installed. ``progress`` (L9.562):
    the node's progress bar, one step per stage and per matted object-frame; each stage logs its time."""
    info: Dict[str, Any] = {}
    O = int(coarse.shape[0])
    mat_key = (matter_key or "none").split("  [")[0].strip()
    if progress is None:
        progress = _Progress(0)
    progress.add(3 + (1 if motion_blur_band and B > 1 else 0) + (1 if colour_band_matte else 0)
                 + (O * int(B) if (matter_instance is not None or mat_key not in ("none", "")) else 0))
    t0 = time.perf_counter()
    trimaps = trimap_resaware(coarse, band_scale, hard_edge_band=hard_edge_band) if hard_edge_band else \
        trimap_resaware(coarse, band_scale)
    if hard_edge_band:
        info["hard_edge_band"] = {"px": HARD_EDGE_BAND_PX}
    t0 = _stage_done("trimaps", t0, f"{O} objects x {int(B)} frames")
    progress.step()
    if motion_blur_band and B > 1:
        trimaps, info["motion_blur_band"] = widen_band_for_motion(trimaps, coarse, img_bhwc, band_scale)
        t0 = _stage_done("motion-blur band", t0, f"{int(B)} frames")
        progress.step()
    if external_trimap is not None:
        trimaps = _apply_external_trimap(trimaps, external_trimap, B)
        info["trimap_source"] = "external_trimap"

    if matter_instance is not None:
        matter = matter_instance
    elif mat_key not in ("none", ""):
        if matter_cls is None:
            raise RuntimeError(f"Unknown matter backend '{matter_key}'.")
        from .node import _resolve_model_choice as _rmc
        try:
            matter = matter_cls(
                model_name=_rmc(matter_model or "(auto)", matter_cls.MODELS_KEY,
                                auto_download=bool(auto_download)),
                device=device,
                precision=precision,
                attention=attention,
                offload=offload,
            )
            matter.load()
        except Exception as exc:
            from . import _classic
            if not (_classic.fallback_allowed() and _classic.is_missing_model_error(exc)):
                raise
            from .matters.guided_filter_backend import GuidedFilterMatter
            matter = GuidedFilterMatter()
            info["approximate"] = True
            info["matter_fallback"] = {**_classic.describe_fallback(mat_key, exc),
                                       "used": _classic.LABEL_MATTE}
            logger.warning("[ONYX] matter '%s' unavailable (%s) - using the model-free guided filter.", mat_key,
                           info["matter_fallback"]["why"][:160])
    else:
        matter = None

    t0 = time.perf_counter()                          # the model load is not the matte stage
    if matter is not None:
        alpha_o = refine_object_tiled(
            matter, img_bhwc, trimaps, coarse, matte_tile=int(matte_tile), progress=progress,
        )
        t0 = _stage_done("matte", t0, f"{_label_of(matter)}, {O} objects x {int(B)} frames")
        if matter_instance is None and str(offload or "none").lower() != "none":      # L9.655: ours to free
            from .utils import unload_matter
            unload_matter(matter)
    else:
        alpha_o = coarse.clone()
    alpha_o = _post_refine(img_bhwc, alpha_o, post_refine, refine_radius, refine_iterations)
    if post_refine in ("guided", "crf", "crf+guided"):
        info["post_refine"] = {"mode": post_refine, "radius": int(refine_radius), "iterations": int(refine_iterations)}
        t0 = _stage_done("post refine", t0, f"{post_refine}, {O} objects")
    progress.step()
    if colour_band_matte:                             # L9.550 (experimental, opt-in): band alpha from local colours
        from ._colour_band import colour_band_matte as _cbm
        _cbo = colour_band_opts or {}                 # L9.602: per-part gains + band strength (None = as before)
        alpha_o, info["colour_band_matte"] = _cbm(img_bhwc, alpha_o, trimaps, COLOUR_BAND_MAX_RADIUS,
                                                    motion=frame_motion_px(img_bhwc) if B > 1 else None,
                                                    parts=_cbo.get("parts"),
                                                    strength=float(_cbo.get("strength", 1.0)))
        t0 = _stage_done("colour band", t0, f"{O} objects x {int(B)} frames")
        progress.step()

    alpha_o = stabilise_alpha_unknown(alpha_o, trimaps, enabled=bool(temporal_stabilise), image_bhwc=img_bhwc)
    if temporal_stabilise:
        _stage_done("temporal stabilise", t0, f"{O} objects x {int(B)} frames")
    progress.step()
    if progress.done != progress.total:                # the last stage: the bar always ends at exactly 100 %
        progress.finish()
    return alpha_o, trimaps, info


def _label_of(matter) -> str:
    return str(getattr(matter, "KEY", "") or type(matter).__name__)


def _post_refine(img_bhwc, alpha_o, mode, radius, iterations):
    """L9.297: the node's post_refine on ONYX, per object over all frames, in the cascade's order (guided, then CRF).
    'none' returns alpha_o untouched. It used to run only without a matter, guided only, radius fixed at 8."""
    if mode not in ("guided", "crf", "crf+guided"):
        return alpha_o
    from . import _vfx
    img = img_bhwc.to(alpha_o.device)
    out = alpha_o.clone()
    for o in range(out.shape[0]):
        _ic_check()  # L9.525: Stop button
        a = out[o]
        if mode in ("guided", "crf+guided"):
            a = _vfx.guided_refine(img, a, radius=int(radius), epsilon=1e-4)
        if mode in ("crf", "crf+guided"):
            a = _vfx.crf_refine(img, a, iterations=int(iterations))
        out[o] = a
    return out


def _apply_external_trimap(trimaps_obhw: torch.Tensor, external, B: int) -> torch.Tensor:
    """L9.156: the user's trimap drives the matter (it used to replace only the trimap OUTPUT, so it changed nothing in
    the alpha). One object: that trimap. Several: each object gets it inside its own support (its own foreground or
    unknown band), so one object's matte never spreads over another's."""
    ext = to_mask(external).float().clamp(0, 1)
    if ext.shape[0] == 1 and B > 1:
        ext = ext.expand(B, -1, -1)
    O, Bt, H, W = trimaps_obhw.shape
    if ext.shape[0] != Bt or tuple(ext.shape[-2:]) != (H, W):
        raise ValueError(f"external_trimap is {tuple(ext.shape)}; it must be {Bt} (or 1) frames of {H} x {W} - the "
                         "image's size.")
    ext = ext.to(trimaps_obhw.device, trimaps_obhw.dtype)
    if O == 1:
        return ext.unsqueeze(0).clone()
    support = trimaps_obhw > 0.01
    return torch.where(support, ext.unsqueeze(0).expand(O, -1, -1, -1), torch.zeros_like(trimaps_obhw))


def _onyx_finish(img_bhwc, scene, coarse, obj_scores, trimaps, alpha_o, band_scale, external_trimap,
                 pipeline_info, object_order: str = OBJECT_ORDERS[0],
                 cut_mask: Optional[torch.Tensor] = None) -> OnyxResult:
    """The objects combined into the node's outputs (cheap; runs on every call, cached or not)."""
    B, H, W, _ = img_bhwc.shape
    mask_combined = combined_coarse_mask(coarse, scene.objects)
    if external_trimap is not None:
        trimap_combined = to_mask(external_trimap).float().clamp(0, 1)
        if trimap_combined.shape[0] == 1 and B > 1:
            trimap_combined = trimap_combined.expand(B, -1, -1)
    else:
        trimap_combined = trimap_resaware(
            mask_combined.unsqueeze(0), band_scale,
        )[0]

    alpha_combined = combine_alphas(alpha_o, scene.objects)
    object_alphas = pack_object_alphas(alpha_o, scene.objects, order=object_order)
    mean_score = float(sum(obj_scores.values()) / max(len(obj_scores), 1))

    objects_meta = [
        {
            "id": o.id,
            "label": o.label,
            "color": o.color,
            "enabled": o.enabled,
            "opacity": o.opacity,
            "score": float(obj_scores.get(o.id, 0.0)),
        }
        for o in scene.objects
    ]
    if object_order != OBJECT_ORDERS[0]:                   # L9.463 P4: say which planes hold which id
        for m in objects_meta:
            m["object_alphas_planes"] = (int(m["id"]) - 1) * B, int(m["id"]) * B - 1
        pipeline_info["object_order"] = object_order
    pipeline_info["objects"] = objects_meta
    pipeline_info["tracking"] = {
        "direction": scene.tracking.direction,
        "start_frame": scene.tracking.start_frame,
        "max_frames": scene.tracking.max_frames,
        "earliest_keyframe": _keyframe_bounds(scene)[0],
        "latest_keyframe": _keyframe_bounds(scene)[1],
    }
    enabled_objs = _enabled_objects(scene.objects)
    pipeline_info["trimap_band_px"] = band_px(H, W, band_scale)
    pipeline_info["trimaps_per_object"] = [
        {"id": o.id, "shape": list(trimaps[i].shape)}
        for i, o in enumerate(enabled_objs)
    ]
    # L9.398 M: two tracked objects that trade identities (actors crossing) - report only, the masks are unchanged
    if coarse is not None and coarse.dim() == 4 and coarse.shape[0] >= 2:
        try:
            from ._id_swap import identity_swaps
            swaps = identity_swaps(coarse)
            ids = [o.id for o in enabled_objs]
            pipeline_info["identity_swaps"] = [
                {**sw, "object_ids": [ids[k] if k < len(ids) else k for k in sw["objects"]]} for sw in swaps]
        except Exception as exc:  # noqa: BLE001 - a report must never fail the render
            pipeline_info["identity_swaps_error"] = f"{type(exc).__name__}: {exc}"

    return OnyxResult(
        mask_coarse=mask_combined,
        alpha_combined=alpha_combined,
        object_alphas=object_alphas,
        object_coarse=coarse,
        trimap_combined=trimap_combined,
        trimaps_per_object=trimaps,
        segmenter_score=mean_score,
        objects_meta=objects_meta,
        pipeline_info=pipeline_info,
        cut_mask=cut_mask,
    )
