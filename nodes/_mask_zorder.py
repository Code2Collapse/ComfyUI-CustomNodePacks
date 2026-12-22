"""L9.463 P2: per-object z-order for MaskPlacementMEC (helper module, not a node).

The placement (the cut-out the node pastes) is layer "placement"; every object of `object_masks` is a layer named by
its index ("0", "1", ...; "obj0" is accepted too). Per frame and per object the node decides whether the object is in
FRONT of the placement (then its mask hides the placement) or BEHIND it. The decision is only re-taken where the two
touch (the contact band: pixels within `band_px` of both), because far-away parts say nothing about who is in front
at the grip. Plan: docs/research/mask_scale_occlusion_plan_2026-12-06.md section 2.3 / P2.

Pure numpy + cv2; CPU only.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - the node checks cv2 before calling in here
    cv2 = None

Z_ORDER_MODES = ("scalar (as before)", "per-frame depth", "manual keys")
PLACEMENT = "placement"
_THR = 0.5


def split_object_masks(arr: np.ndarray, B: int, H: int, W: int) -> np.ndarray:
    """MASK batch (N,h,w) stacked by object -> (K,B,H,W) float32.

    N == K*B: object-major (object k = frames k*B .. k*B+B-1). With B > 1, N == K is NOT accepted (ambiguous with a
    short clip) unless N is a multiple of B; one frame per object is given as N == K only when B == 1."""
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3 or arr.shape[0] < 1:
        raise ValueError(f"MaskPlacementMEC: object_masks must be a MASK batch (N,H,W); got {tuple(arr.shape)}.")
    N = arr.shape[0]
    if N % B != 0:
        raise ValueError(
            f"MaskPlacementMEC: object_masks has {N} masks for {B} frames - it must hold K x {B} masks stacked by "
            f"object (object 0 frames 0..{B - 1}, then object 1, ...). Fix: batch each object's {B}-frame mask and "
            "join the objects with a mask batch node in object order.")
    K = N // B
    out = np.empty((K, B, H, W), np.float32)
    for k in range(K):
        for i in range(B):
            m = arr[k * B + i].astype(np.float32)
            if m.shape != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
            out[k, i] = np.clip(m, 0.0, 1.0)
    return out


def _obj_index(name: Any, K: int) -> int:
    s = str(name).strip().lower()
    if s.startswith("obj"):
        s = s[3:].strip(" _#")
    if s.isdigit() and int(s) < K:
        return int(s)
    raise ValueError(f"MaskPlacementMEC: z_keys_json names unknown layer '{name}'. Layers: 'placement' and the "
                     f"object_masks objects 0..{K - 1} (or obj0..obj{K - 1}).")


def parse_z_keys(blob: str, K: int, B: int) -> Dict[int, Dict[int, Optional[bool]]]:
    """'{"41": [["placement","0"]], "60": [["auto","0"]]}' -> {frame: {obj: placement_in_front | None (= auto)}}.

    A pair [front, back] says front is over back from that frame on (held until the next key for that object);
    ["auto", obj] hands the object back to the automatic order. Malformed / unknown names raise ValueError."""
    if not blob or not str(blob).strip():
        return {}
    try:
        data = json.loads(blob)
    except Exception as exc:
        raise ValueError(f"MaskPlacementMEC: z_keys_json is not valid JSON ({exc}). Example: "
                         "{\"41\": [[\"placement\", \"0\"]]} = the placement is over object 0 from frame 41.") from exc
    if not isinstance(data, dict):
        raise ValueError("MaskPlacementMEC: z_keys_json must be an object {frame: [[front, back], ...]}.")
    keys: Dict[int, Dict[int, Optional[bool]]] = {}
    for fk, pairs in data.items():
        try:
            f = int(fk)
        except Exception as exc:
            raise ValueError(f"MaskPlacementMEC: z_keys_json frame '{fk}' is not an integer.") from exc
        if not 0 <= f < B:
            raise ValueError(f"MaskPlacementMEC: z_keys_json frame {f} is outside the clip (0..{B - 1}).")
        if not isinstance(pairs, list) or (pairs and not isinstance(pairs[0], list)):
            pairs = [pairs]
        for p in pairs:
            if not isinstance(p, list) or len(p) != 2:
                raise ValueError(f"MaskPlacementMEC: z_keys_json frame {f}: each entry must be [front, back] or "
                                 f"[\"auto\", object]; got {p!r}.")
            a, b = (str(x).strip().lower() for x in p)
            if a == "auto":
                val: Optional[bool] = None
                k = _obj_index(b, K)
            elif a == PLACEMENT and b != PLACEMENT:
                val, k = True, _obj_index(b, K)
            elif b == PLACEMENT and a != PLACEMENT:
                val, k = False, _obj_index(a, K)
            else:
                raise ValueError(f"MaskPlacementMEC: z_keys_json frame {f}: {p!r} - every pair must be the "
                                 "placement against one object (object-vs-object order does not change this "
                                 "node's outputs).")
            keys.setdefault(f, {})[k] = val
    return keys


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    b = (m > _THR).astype(np.uint8)
    if r <= 0:
        return b
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(b, k)


def contact_band(p: np.ndarray, o: np.ndarray, r: int) -> np.ndarray:
    """uint8 band where placement p and object o are within r px of each other (dilated intersection)."""
    return _dilate(p, r) & _dilate(o, r)


def decide(placement: np.ndarray, objs: np.ndarray, mode: str, near: Optional[np.ndarray],
           keys: Dict[int, Dict[int, Optional[bool]]], band_px: int, hyst: int, margin: float
           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """placement (B,H,W), objs (K,B,H,W), near (B,H,W) nearness or None.

    Returns (occluder (B,H,W) from objects in front, contact (B,H,W), front (K,B) bool = object in front,
    per-object stats)."""
    K, B, H, W = objs.shape
    occ = np.zeros((B, H, W), np.float32)
    contact = np.zeros((B, H, W), np.float32)
    front = np.zeros((K, B), bool)
    stats: List[Dict[str, Any]] = []
    r = max(0, int(band_px))
    hyst = max(1, int(hyst))
    for k in range(K):
        _ic_check()  # L9.525: Stop button
        state = False            # object behind the placement until shown otherwise (= placement on top, as before)
        manual: Optional[bool] = None
        run, touched, switches, keyed = 0, 0, 0, 0
        for i in range(B):
            _ic_check()  # L9.525: Stop button
            if i in keys and k in keys[i]:
                manual = keys[i][k] if keys[i][k] is None else (not keys[i][k])   # stored: placement in front
                if manual is None:
                    run = 0
            band = contact_band(placement[i], objs[k, i], r)
            has = bool(band.any())
            if has:
                touched += 1
                contact[i] = np.maximum(contact[i], band.astype(np.float32))
            if manual is not None:
                keyed += 1
                if manual != state:
                    switches += 1
                state = manual
                run = 0
            elif mode == "per-frame depth" and has and near is not None:
                pin = (placement[i] > _THR) & (objs[k, i] <= _THR) & (band > 0)
                oin = (objs[k, i] > _THR) & (placement[i] <= _THR) & (band > 0)
                if pin.any() and oin.any():
                    diff = float(np.median(near[i][oin]) - np.median(near[i][pin]))   # >0: object nearer
                    want = None if abs(diff) <= margin else diff > 0
                    if want is None or want == state:
                        run = 0
                    else:
                        run += 1
                        # the first contact decides at once; later flips need `hyst` frames in a row (no flicker)
                        if run >= hyst or touched == 1:
                            state = want
                            switches += 1
                            run = 0
            front[k, i] = state
            if state:
                occ[i] = np.maximum(occ[i], objs[k, i])
        stats.append({"object": k, "contact_frames": touched, "front_frames": int(front[k].sum()),
                      "switches": switches, "keyed_frames": keyed})
    return occ, contact, front, stats
