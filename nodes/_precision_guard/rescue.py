"""L9.605 S4 - L2 repair (EXPERIMENTAL, opt-in; design docs/design/L9.605/README.md section 2.2, owner decision D2).

Repair runs inside H3 (hooks.py): pass 0 is always the plain call ``f(x)``; further passes re-call the ORIGINAL
``get_output_data`` with transformed IMAGE inputs and the IMAGE outputs are recombined. Node classes are never
modified, the global RNG is never used, every repair is checked against pass 0 (verification envelope 2.2.4, r3:
three tiers, ``envelope_check``) and a failed check returns pass 0 unchanged; a CLEAR failure vetoes that STRATEGY of
the class for the session at once, a MARGINAL one only when it repeats (r2 M-1: the other strategies of the class
stay available).

Strategies (2.2.3): R1 bit-plane split, R2 analytic bias, R3 subtractive dither (n = 4 / 16), R4 HDR slices, R7
affine range-normalise, R5 (S7) pointwise per-channel LUT from a two-hold probe (SDR only). Allow-list (2.2.5): only
entries with measured evidence (``docs/evidence/L9.605/S4_levels_<class>.json``, S7: ``S7/r5_measure.json``) ship.
"""
from __future__ import annotations

import inspect
import json
import logging
import math
import threading
import time
from collections import OrderedDict
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import torch

from . import detect

log = logging.getLogger("C2C.PrecisionGuard")

LSB = 1.0 / 255.0
ENV_TOL_LSB = 1.5                 # 2.2.4: strict tolerance; a sample beyond it is an "outlier"
# r3 (verifier r2 finding 2), MEASURED (docs/evidence/L9.605/S4_r3_ceilings.json "envelope"): a CORRECT dithered
# repair after a Lanczos upscale sits up to ~2.2 LSB from pass 0 + bias on a few pixels (the kernel's overshoot on the
# input's truncation error, plus pass 0's own rounding), at most 0.03 % of the pixels. So the check has three tiers:
ENV_HARD_LSB = 3.0                # any sample beyond this (or a moved 0/1 boundary value) = a clear failure
ENV_OUTLIERS_OK = 16              # <= 16 of 4096 samples in (1.5, 3.0] LSB: accepted (0.4 %; measured max 3)
ENV_OUTLIERS_CLEAR = 64           # > 64 of 4096 outliers = a clear failure; 17..64 = marginal
ENV_MARGINAL_VETO = 2             # marginal failures of one (class, strategy) before that strategy is vetoed
ENV_MARGINAL_RESET_GOOD = 8       # L9.618 NIT-4: this many CONSECUTIVE good repairs of a strategy clear its count
TOUCH_EPS = 1e-6                  # R7 headroom guard
MAX_SLICES = 32                   # R4: at most 32 HDR slices (cost gate usually refuses far earlier)
MEM_HEADROOM = 0.75               # use at most 75 % of the free RAM / VRAM for the repair passes
REPAIRABLE = ("quantised", "clamped", "quantised+clamped")
R3_N = {"balanced": 4, "max": 16}
EVIDENCE = "docs/evidence/L9.605/S4_levels_{}.json"


# ── allow-list (2.2.5) ───────────────────────────────────────────────────────────────────────────────────────────
class Strat:
    """One strategy row. ``sid`` = R1 | R3 (level-mapped: fast -> R2, balanced -> R3 n=4, max -> R3 n=16) | R4 | R7.
    ``when`` = [(widget, op, value)] on the node's widget values. ``check`` = an extra run-time condition on the real
    inputs (e.g. "no resize inside the node"); it is not part of the front-end contract (refusal -> ``condition``)."""
    __slots__ = ("sid", "when", "check")

    def __init__(self, sid: str, when=(), check: Optional[Callable[[Dict[str, Any]], bool]] = None):
        self.sid, self.when, self.check = sid, tuple(when), check


class Entry:
    __slots__ = ("sdr", "hdr", "n_q", "input_cast", "bias_lsb", "ceiling", "ceiling_8bit", "overhead_x", "evidence",
                 "overhead_x_dev")

    def __init__(self, sdr=(), hdr=(), n_q=1, input_cast="truncate", bias_lsb=None, ceiling=None, overhead_x=1.15,
                 evidence=None, ceiling_8bit=None, overhead_x_dev=None):
        self.sdr, self.hdr = tuple(sdr), tuple(hdr)
        self.n_q, self.input_cast = n_q, input_cast
        self.bias_lsb = (0.5 * n_q) if bias_lsb is None else float(bias_lsb)
        # Effective bits MEASURED on a deep (16-bit / HDR) source: {"R1": bits, "R2": .., "R3n4": .., "R3n16": ..}
        self.ceiling = dict(ceiling or {})
        # r1 (M1): effective bits MEASURED on an 8-bit-provenance source whose decoded data is off the 8-bit grid
        # (core 0.46.3 LoadImage decodes WebP through PyAV YUV->RGB). A key that is absent was not measured, so the
        # record says ceiling_bits null for such sources instead of borrowing the 16-bit number.
        self.ceiling_8bit = dict(ceiling_8bit or {})
        # DECLARED cost of ONE extra pass (incl. its transform) relative to pass 0, measured once on CPU and stored in
        # the S4_levels evidence JSON. The cost gate uses only this static number (r1 M3: deterministic verdicts).
        self.overhead_x = float(overhead_x)
        self.evidence = evidence
        # L9.634: per-device-type prior for ONE extra pass ({"cuda": x}), MEASURED on gpu96 (L9.605 S8). A device type
        # that is absent (cpu, mps, ...) uses ``overhead_x``, so CPU decisions are unchanged.
        self.overhead_x_dev = {str(k): float(v) for k, v in dict(overhead_x_dev or {}).items()}


def _first(v):
    return v[0] if isinstance(v, (list, tuple)) and v else v


def _uncrop_no_resize(vals: Dict[str, Any]) -> bool:
    """KJ BatchUncrop resizes the crop with PIL bicubic unless it already has the paste-region size; R1/R4 are valid
    only without that resize (2.2.5). Mirrors ``bbox_to_region`` + ``crop_rescale`` (READ batchcrop_nodes.py:205-216)."""
    try:
        orig, crop, boxes = vals.get("original_images"), vals.get("cropped_images"), vals.get("bboxes")
        s = float(vals.get("crop_rescale", 1.0))
        if not (isinstance(orig, torch.Tensor) and isinstance(crop, torch.Tensor)) or not boxes:
            return False
        H, W = int(orig.shape[1]), int(orig.shape[2])
        ch, cw = int(crop.shape[1]), int(crop.shape[2])
        for b in list(boxes)[:int(orig.shape[0])]:
            x, y, w, h = (int(v) for v in b)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            if (round(x1 * s) - round(x0 * s), round(y1 * s) - round(y0 * s)) != (cw, ch):
                return False
        return True
    except Exception:  # noqa: BLE001 - unknown shape: refuse
        return False


# Numbers are MEASURED on the real installed nodes (CPU). r3 (verifier r2 finding 1): ``ceiling`` = a CORPUS STATISTIC,
# not a guarantee: the corpus MINIMUM of the effective bits (ENOB from the RMSE against a float reference of the same
# op; interior mask, 8 px border for resizes; ENOB unrounded) MINUS a 0.1-bit safety margin, floored to 0.1 bit. The r3
# corpus (tests/_l9605_s4_r3_corpus.py, table docs/evidence/L9.605/S4_r3_ceilings.json): natural-like content (1/f
# pink noise, soft-edged objects, sensor grain; normal / dark / bright / low-contrast / strong-grain), odd sizes,
# >= 20 cases per class - Constrain Image for Video upscales (1.15-3.2x), mild (0.6-0.97x) and strong (0.2-0.6x)
# downscales, plus the r2 synthetic images; Batch Uncrop >= 20 without and >= 20 with border blending (some resized
# crops), >= 20 HDR cases for R4. Upscales are the worst class. ``ceiling_8bit`` = the same rule over WebP sources
# decoded by core LoadImage (8-bit provenance, data off the 8-bit grid). Content outside the corpus CAN measure lower.
# ``bias_lsb`` = 0.5 LSB per truncating cast (content independent: the mean error of floor()). ``overhead_x`` = the
# largest measured cost of one extra pass relative to pass 0 (declared, static). Sources whose image data sits ON the
# 8-bit grid are never repaired (r1 M1, ``input_8bit``). Experimental until the gpu96 A/B (D2).
ALLOW: Dict[str, Entry] = {
    # core, float-internal, the only loss is the final clamp -> R7 (REVIEW e3, REV1 e6)
    "ImageSharpen": Entry(hdr=(Strat("R7"),), n_q=0, input_cast="float", bias_lsb=0.0,
                          ceiling={"R7": 17.4}, overhead_x=1.6, overhead_x_dev={"cuda": 2.4},
                          evidence=EVIDENCE.format("ImageSharpen")),
    "ImageBlend": Entry(hdr=(Strat("R7", [("blend_mode", "==", "normal")]),), n_q=0, input_cast="float",
                        bias_lsb=0.0, ceiling={"R7": 20.9}, overhead_x=3.1, overhead_x_dev={"cuda": 5.0},
                        evidence=EVIDENCE.format("ImageBlend")),
    # custom-scripts (MIT): uint8 truncating cast -> PIL LANCZOS (8-bit) -> /255. No HDR recipe (negative lobes).
    # ConstrainImage|pysssss is OUTPUT_IS_LIST: no repair for lists in v1 (4.6), so only the video variant ships.
    "ConstrainImageforVideo|pysssss": Entry(sdr=(Strat("R3"),), n_q=1, input_cast="truncate", bias_lsb=0.5,
                                            ceiling={"R2": 7.1, "R3n4": 7.7, "R3n16": 7.8},
                                            overhead_x=1.15,
                                            ceiling_8bit={"R2": 7.1, "R3n4": 7.7, "R3n16": 7.8},
                                            evidence=EVIDENCE.format("ConstrainImageforVideo")),
    # KJNodes (GPL-3.0, only called): uint8 truncating tensor2pil -> paste / alpha_composite -> /255.
    # R4 only without border blending (r2 M-1): in the blend band the plain result blends CLIPPED values, the slices
    # blend the true ones, so a correct R4 result differs from pass 0 by up to ~230 LSB there and the envelope cannot
    # tell it from a wrong one (measured, S4_r2_ceilings.json "r4").
    "BatchUncrop": Entry(
        sdr=(Strat("R1", [("border_blending", "==", 0.0), ("crop_rescale", "==", 1.0)], _uncrop_no_resize),
             Strat("R3")),
        hdr=(Strat("R4", [("border_blending", "==", 0.0), ("crop_rescale", "==", 1.0)], _uncrop_no_resize),),
        n_q=1, input_cast="truncate", bias_lsb=0.5,
        ceiling={"R1": 14.8, "R2": 7.5, "R3n4": 8.3, "R3n16": 8.4, "R4": 6.8},
        overhead_x=1.6,
        evidence=EVIDENCE.format("BatchUncrop")),
}

# S7 (R5): ComfyUI_LayerStyle (chflame163, MIT; only CALLED, never copied) LayerColor nodes. READ: each one maps every
# channel through its own 1-D curve (uint8 cast via tensor2pil = truncate, then a per-channel PIL / cv2 / numpy op).
# MEASURED (CPU, docs/evidence/L9.605/S7/r5_measure.json + r5_sweep.json): two-hold probe 0.0 LSB apart and 0.0 LSB
# pixel spread on every row below; envelope tier ok with 0 outliers on every repaired case; steeper curves (gamma
# < 0.8 or > 2.0, brightness 2.5, exposure >= 40, Levels gray_point >= 1.4 or white_point 100) are refused by the
# R5_MAX_STEP_LSB guard before any change (skip, no veto). ``ceiling`` = corpus minimum ENOB (16-bit ramp 64x1024,
# 16-bit natural-like 256x384 and 1080p) minus 0.1 bit. ENOB plain -> R5 in the comments (natural 256x384).
# ``overhead_x`` = the largest (first run incl. the 2 probe calls / plain - 1) / 2 of two 1080p runs (a cached LUT
# costs 1.2-2.1x the plain run there); below ~0.3 MP the node takes ~1-5 ms, so the probe's fixed cost is a larger
# ratio (S7 json). HDR: no HDR rows - the probe covers [0, 1] only (measured: max kept 1.0 plain and R5).
EVIDENCE_S7 = "docs/evidence/L9.605/S7/r5_measure.json"
ALLOW.update({
    # gamma 0.8-2.0: 6.7-6.9 -> 8.1-8.3 bits; gamma 1.0: 7.0 -> 11.8. Input truncate, output cv2.LUT round table.
    "LayerColor: Gamma": Entry(sdr=(Strat("R5"),), n_q=1, input_cast="truncate", bias_lsb=0.5,
                               ceiling={"R5": 7.9}, overhead_x=2.2, evidence=EVIDENCE_S7),
    # 16-235: 6.0 -> 8.3; 10-240 gray 1.2: 6.1 -> 8.2; red only: 6.5 -> 7.4. Truncate in, astype(uint8) out.
    "LayerColor: Levels": Entry(sdr=(Strat("R5"),), n_q=2, input_cast="truncate", bias_lsb=1.0,
                                ceiling={"R5": 7.3}, overhead_x=1.6, evidence=EVIDENCE_S7),
    # float multiply, truncating output cast only. +20: 7.3 -> 8.7; +32: 7.5 -> 12.3; -20: 7.1 -> 8.4.
    "LayerColor: Exposure": Entry(sdr=(Strat("R5"),), n_q=1, input_cast="float", bias_lsb=0.5,
                                  ceiling={"R5": 8.3}, overhead_x=1.8, evidence=EVIDENCE_S7),
    # integer offset per channel (exact): 7.0 -> 12.5 (R 10, G -5, B 20); 11.0-12.1 for R -100..255.
    "LayerColor: RGB": Entry(sdr=(Strat("R5"),), n_q=1, input_cast="truncate", bias_lsb=0.5,
                             ceiling={"R5": 10.9}, overhead_x=1.8, evidence=EVIDENCE_S7),
    # brightness only (PIL ImageEnhance.Brightness, truncating blend). Contrast uses the image mean and saturation
    # mixes channels: probe-hold 26 / 57 LSB apart (measured) -> those settings never take R5. 1.2: 6.1 -> 8.3.
    "LayerColor: Brightness & Contrast": Entry(
        sdr=(Strat("R5", [("contrast", "==", 1.0), ("saturation", "==", 1.0)]),), n_q=2, input_cast="truncate",
        bias_lsb=1.0, ceiling={"R5": 7.5}, overhead_x=2.3, evidence=EVIDENCE_S7),
    "LayerColor: BrightnessContrastV2": Entry(
        sdr=(Strat("R5", [("contrast", "==", 1.0), ("saturation", "==", 1.0)]),), n_q=2, input_cast="truncate",
        bias_lsb=1.0, ceiling={"R5": 7.5}, overhead_x=2.3, evidence=EVIDENCE_S7),
    # per-channel gains (R, G or B), truncate in and out: -100..100 -> 6.3-6.6 -> 7.6-7.8.
    "LayerColor: ColorTemperature": Entry(sdr=(Strat("R5"),), n_q=2, input_cast="truncate", bias_lsb=1.0,
                                          ceiling={"R5": 7.4}, overhead_x=2.3, evidence=EVIDENCE_S7),
})

_VETO: set = set()                # {(class_type, strategy id)} - r2 M-1: per strategy, not per class
_MARGINAL: Dict[Tuple[str, str], int] = {}    # r3: marginal envelope failures per (class_type, strategy id)
_GOOD: Dict[Tuple[str, str], int] = {}        # L9.618: consecutive good repairs since the last marginal failure
_LOCK = threading.Lock()


def reset_session() -> None:
    with _LOCK:
        _VETO.clear()
        _MARGINAL.clear()
        _GOOD.clear()
        _R5_CACHE.clear()
        _LEARNED.clear()
    try:                                  # L9.643: the universal qualification state (memory; the file is re-read)
        from . import universal
        universal.reset()
    except Exception:  # noqa: BLE001
        pass


def note_marginal(class_type: str, sid: str) -> bool:
    """r3: count a MARGINAL envelope failure; True (and vetoed) once it happened ``ENV_MARGINAL_VETO`` times without
    ``ENV_MARGINAL_RESET_GOOD`` consecutive good repairs of the same strategy in between (L9.618). Breaks the streak."""
    with _LOCK:
        k = (class_type, sid)
        _GOOD.pop(k, None)
        _MARGINAL[k] = _MARGINAL.get(k, 0) + 1
        if _MARGINAL[k] >= ENV_MARGINAL_VETO:
            _VETO.add(k)
            return True
        return False


def note_good(class_type: str, sid: str) -> None:
    """L9.618 NIT-4: a repair of this strategy passed its check (tier ``ok``). After ``ENV_MARGINAL_RESET_GOOD``
    consecutive ones its marginal-failure count is cleared, so two rare marginal results far apart do not veto it."""
    with _LOCK:
        k = (class_type, sid)
        if k not in _MARGINAL:
            return
        _GOOD[k] = _GOOD.get(k, 0) + 1
        if _GOOD[k] >= ENV_MARGINAL_RESET_GOOD:
            _MARGINAL.pop(k, None)
            _GOOD.pop(k, None)


def class_strategy_ids(class_type: str) -> Tuple[str, ...]:
    """Resolved strategy ids a class can run (an R3 row runs as R2 at ``fast``)."""
    e = ALLOW.get(class_type)
    if e is None:
        return ()
    ids = []
    for s in e.sdr + e.hdr:
        for sid in (("R2", "R3") if s.sid == "R3" else (s.sid,)):
            if sid not in ids:
                ids.append(sid)
    return tuple(ids)


def is_vetoed(class_type: str, sid: Optional[str] = None) -> bool:
    """With ``sid``: that strategy failed its check earlier this session. Without: EVERY strategy of the class did."""
    with _LOCK:
        if sid is not None:
            return (class_type, sid) in _VETO
        ids = class_strategy_ids(class_type)
        return bool(ids) and all((class_type, i) in _VETO for i in ids)


def veto(class_type: str, sid: str) -> None:
    with _LOCK:
        _VETO.add((class_type, sid))


def entry_for(class_type: str) -> Optional[Entry]:
    return ALLOW.get(class_type)


# ── predicates ───────────────────────────────────────────────────────────────────────────────────────────────────
def _cmp(a, op: str, b) -> bool:
    try:
        if isinstance(b, (int, float)) and not isinstance(b, bool):
            a = float(a)
        if op == "==":
            return a == b
        if op == "!=":
            return a != b
        if op == "<=":
            return a <= b
        if op == ">=":
            return a >= b
    except (TypeError, ValueError):
        return False
    return False


def when_matches(when, values: Dict[str, Any], static: bool = False) -> bool:
    """``static`` (cache salt, before execution): a linked widget (``[node, slot]``) counts as a match."""
    for widget, op, value in when:
        if widget not in values:
            return False
        v = values[widget]
        if static and isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[1], int):
            continue
        if not _cmp(v, op, value):
            return False
    return True


def salt_strategies(class_type: str, prompt_inputs: Dict[str, Any]) -> Tuple[str, ...]:
    """Strategy ids whose ``when`` can match this node (H5 salt; over-approximation is accepted, design 4.1)."""
    e = ALLOW.get(class_type)
    if e is None:
        return ()
    return tuple(s.sid for s in e.sdr + e.hdr if when_matches(s.when, prompt_inputs or {}, static=True))


def hint_strategy(class_type: str, values: Dict[str, Any], in_hdr: bool, level: str) -> Optional[str]:
    """L9.618 NIT-3: the resolved strategy id that ``select`` would run for these widget values (static match: a linked
    widget counts as a match; a ``check`` that cannot be evaluated counts as a match), or None."""
    e = ALLOW.get(class_type)
    if e is None:
        return None
    vals = values or {}
    for s in (e.hdr if in_hdr else e.sdr):
        if not when_matches(s.when, vals, static=True):
            continue
        ok = True
        if s.check is not None:
            try:
                ok = bool(s.check(vals))
            except Exception:  # noqa: BLE001
                ok = True
        if ok:
            return resolve(s.sid, level)[0]
    return None


def resolve(sid: str, level: str) -> Tuple[str, int, str]:
    """(strategy id, n, ceiling key). R3 rows follow ``repairLevel``; R1/R4/R7 are level independent."""
    if sid == "R3":
        if level == "fast":
            return "R2", 1, "R2"
        n = R3_N.get(level, 4)
        return "R3", n, f"R3n{n}"
    return sid, 1, sid


def calls_for(sid: str, n: int, entry: Entry, n_slices: int = 0) -> int:
    """Node calls INCLUDING pass 0 (first try; R7 may add one headroom retry, see ``max_calls_for``)."""
    if sid == "R1":
        return 2 if entry.input_cast == "truncate" else 3
    if sid == "R2":
        return 1
    if sid == "R3":
        return n
    if sid == "R4":
        return max(1, n_slices)
    if sid == "R7":
        return 2
    if sid == "R5":
        return 1 + len(R5_HOLDS)          # worst case: pass 0 + the two probe calls (none once the LUT is cached)
    return 1


def max_calls_for(sid: str, n: int, entry: Entry, n_slices: int = 0) -> int:
    """Worst-case node calls INCLUDING pass 0: R7 retries once with half the scale when the output touches 0/1."""
    return calls_for(sid, n, entry, n_slices) + (1 if sid == "R7" else 0)


# ── pre-gate (before pass 0; cheapest first, design 2.2.2) ───────────────────────────────────────────────────────
def _is_async(obj, cls) -> bool:
    fns = []
    fn_name = getattr(cls, "FUNCTION", None)
    if isinstance(fn_name, str):
        fns.append(getattr(obj, fn_name, None))
    if hasattr(cls, "define_schema"):
        fns.append(getattr(cls, "execute", None))
    for f in fns:
        try:
            if f is not None and inspect.iscoroutinefunction(inspect.unwrap(f)):
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _impure(cls) -> bool:
    if getattr(cls, "OUTPUT_NODE", False) or getattr(cls, "NOT_IDEMPOTENT", False):
        return True
    try:
        it = cls.INPUT_TYPES() if hasattr(cls, "INPUT_TYPES") else {}
        for section in ("required", "optional"):
            for name in (it.get(section) or {}):
                low = str(name).lower()
                if "seed" in low or "noise" in low:
                    return True
    except Exception:  # noqa: BLE001
        return True
    return False


def _is_list(cls, input_data_all) -> bool:
    if getattr(cls, "INPUT_IS_LIST", False):
        return True
    oil = getattr(cls, "OUTPUT_IS_LIST", None)
    if oil and any(bool(x) for x in oil):
        return True
    return any(isinstance(v, (list, tuple)) and len(v) > 1 for v in (input_data_all or {}).values())


def pre_gate(class_type: str, cls, obj, input_data_all, img_in) -> Tuple[Optional[Entry], Optional[str]]:
    """(entry, refusal reason or None). Entry None -> ``not_allowlisted``."""
    e = ALLOW.get(class_type)
    if e is None:
        return None, "not_allowlisted"
    if is_vetoed(class_type):
        return e, "vetoed"
    if _impure(cls):
        return e, "impure"
    if _is_list(cls, input_data_all):
        return e, "list"
    if _is_async(obj, cls):
        return e, "async"
    xs = image_inputs(input_data_all, img_in)
    if not xs:
        return e, "condition"
    return e, None


def image_inputs(input_data_all, img_in) -> Dict[str, torch.Tensor]:
    out = {}
    for name in img_in:
        v = _first((input_data_all or {}).get(name))
        if isinstance(v, torch.Tensor) and v.is_floating_point() and v.ndim == 4 and v.numel() > 0:
            out[name] = v
    return out


def widget_values(input_data_all) -> Dict[str, Any]:
    return {k: _first(v) for k, v in (input_data_all or {}).items()}


def select(entry: Entry, values: Dict[str, Any], in_hdr: bool, hdr_rescue: bool) -> Tuple[Optional[Strat], str]:
    """(strategy row, reason if none). HDR input -> the HDR rows (needs ``hdrRescue``); else the SDR rows."""
    if in_hdr:
        if not entry.hdr:
            return None, "hdr_not_supported"
        if not hdr_rescue:
            return None, "hdr_rescue_off"
        rows = entry.hdr
    else:
        if not entry.sdr:
            return None, "not_allowlisted"
        rows = entry.sdr
    for s in rows:
        if when_matches(s.when, values) and (s.check is None or bool(s.check(values))):
            return s, ""
    return None, "condition"


def fingerprint(xs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """4096 sampled values per IMAGE input, to see if pass 0 mutated its inputs in place (then no re-run)."""
    return {k: detect.sample(t, f"rescue|fp|{k}").float().cpu().clone() for k, t in xs.items()}


def unchanged(xs: Dict[str, torch.Tensor], fp: Dict[str, torch.Tensor]) -> bool:
    try:
        return all(torch.equal(detect.sample(t, f"rescue|fp|{k}").float().cpu(), fp[k]) for k, t in xs.items())
    except Exception:  # noqa: BLE001
        return False


# ── source / carrier checks (r1 M1, L1) ─────────────────────────────────────────────────────────────────────────
def on_8bit_grid(xs: Dict[str, torch.Tensor]) -> bool:
    """True when EVERY image input's sampled interior values sit on the 8-bit grid (k/255). Such a source carries
    nothing below 1 LSB, so R1/R2/R3 cannot recover anything (measured, see ALLOW) - ``input_8bit`` even when forced."""
    if not xs:
        return False
    try:
        return all(detect.grid_of(detect.sample(t, f"rescue|grid|{k}")) == "8bit" for k, t in xs.items())
    except Exception:  # noqa: BLE001
        return False


_MANTISSA = {torch.float16: 10, torch.bfloat16: 7, torch.float32: 23, torch.float64: 52}


def carrier_bits(dtype: torch.dtype, vmax: float = 1.0) -> float:
    """Bits the OUTPUT dtype can hold at full scale 1.0 for values up to ``vmax`` (spacing in the top octave): fp16 11,
    bf16 8 for 0..1; one bit less per octave above 1 (HDR). float32 = 24 (never the limit here)."""
    m = _MANTISSA.get(dtype, 23)
    over = max(0, int(math.ceil(math.log2(vmax)))) if (math.isfinite(vmax) and vmax > 1.0) else 0
    return float(m + 1 - over)


# ── cost + memory gates (design 2.2.2 gates 4-5, 5.2) ────────────────────────────────────────────────────────────
def estimate_cost(class_type: str, key: str, calls: int, entry: Entry) -> float:
    """Predicted run time / plain run time, from STATIC numbers only (r1 M3): pass 0 = 1 and each extra pass = the
    entry's declared ``overhead_x``. ``calls`` comes from the recipe (R4: slices from the input range), never from a
    clock, so the same settings and inputs always give the same verdict. Measured ms are reported, never used."""
    return round(1.0 + max(0, calls - 1) * entry.overhead_x, 2)


# L9.634: measure-and-learn. S8 (gpu96 CUDA) measured R7 Sharpen 5.3-7.1x and Blend 5.9-9.3x (1080p noisy, 4K stable)
# against the static 4.1-4.2x, so the static number alone let repairs through that were slower than maxCostX. Each
# finished repair now records its REAL multiplier per (class, strategy, device type) as the overhead of one extra
# pass; the next gate decision uses max(prior, learned). In-process only (never written to disk), bounded LRU, O(1).
# CUDA priors (``Entry.overhead_x_dev``) = the largest 4K per-pass overhead of the two S8 runs, rounded up to 0.1:
# Sharpen (5.72 - 1) / 2 = 2.36 -> 2.4, Blend (5.93 - 1) / 1 = 4.93 -> 5.0 (docs/evidence/L9.605/S8/s8_gpu_cuda.json,
# verify_independent/s8_gpu_cuda_verify.json). The FIRST run of a (class, strategy, device) can still exceed the
# limit: its record says so (``rescue.cost_note``) and the next run is refused.
# L9.638 (owner 2026-12-22): the measured multiplier counts the guard's detection too (input check, pass-0 output
# check, gates, repair passes, envelope, final output check) against the plain pass 0, so ``maxCostX`` compares with
# the real on/off node-time ratio. Before, fast 1080p GPU nodes learned 2.6-7x while their on/off ratio was 8-15x (S8).
LEARN_MAX_ENTRIES = 256           # bounded table (LRU)
LEARN_MAX_X = 64.0                # a measured multiplier above this is a clock glitch (suspend, debugger): not learned
LEARN_DECAY = 0.25                # a lower sample moves the learned value 25 % of the way down; a higher one replaces
                                  # it
# MEASURED on gpu96 (docs/evidence/L9.634/): the FIRST repair of a class at a new size on CUDA pays one-off warm-up
# (caching allocator, first kernel launches): ImageBlend 4K measured 17.7x on its first repair, ~6x after. So on a
# device other than the CPU the first sample of a key is a warm-up and only counted; learning starts with the second.
LEARN_WARMUP = {"cpu": 0}         # samples ignored per key before learning; any other device type: 1
_LEARNED: "OrderedDict[Tuple[str, str, str], List[Any]]" = OrderedDict()     # key -> [overhead or None, samples]


def device_type(xs: Dict[str, torch.Tensor]) -> str:
    """Device type of the repaired IMAGE inputs ("cuda" when any is on CUDA, else the first one's type)."""
    types = [t.device.type for t in xs.values() if isinstance(t, torch.Tensor)]
    if "cuda" in types:
        return "cuda"
    return types[0] if types else "cpu"


def learned_overhead(class_type: str, sid: str, dev: str) -> Optional[float]:
    with _LOCK:
        v = _LEARNED.get((class_type, sid, dev))
        if v is None:
            return None
        _LEARNED.move_to_end((class_type, sid, dev))
        return v[0]


def gate_overhead(class_type: str, sid: str, entry: Entry, dev: str) -> Tuple[float, str]:
    """(overhead of one extra pass, basis) for the cost gate: max(prior, learned). basis = "static" (the declared CPU
    number), "device_prior" (the measured per-device prior) or "learned" (a previous run of this class + strategy on
    this device type was slower than the prior)."""
    if dev in entry.overhead_x_dev:
        prior, basis = entry.overhead_x_dev[dev], "device_prior"
    else:
        prior, basis = entry.overhead_x, "static"
    lv = learned_overhead(class_type, sid, dev)
    if lv is not None and lv > prior + 1e-9:
        return lv, "learned"
    return prior, basis


def estimate_with(overhead: float, calls: int) -> float:
    """Same formula as ``estimate_cost`` with an explicit per-pass overhead."""
    return round(1.0 + max(0, calls - 1) * float(overhead), 2)


def measured_cost(t_plain_s: float, t_extra_s: float) -> Optional[float]:
    """(plain + extra) / plain, or None when the plain time is unusable. ``t_extra_s`` = every second the guard adds
    to the node in repair mode (detection + repair, L9.638)."""
    try:
        t0, t1 = float(t_plain_s), float(t_extra_s)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(t0) and math.isfinite(t1)) or t0 <= 0.0 or t1 < 0.0:
        return None
    return (t0 + t1) / t0


def learn(class_type: str, sid: str, dev: str, calls: int, cost_x: Optional[float]) -> Optional[float]:
    """Record one measured multiplier as a per-extra-pass overhead. Returns the stored value (None = not learned:
    fewer than 2 calls, no measurement, above ``LEARN_MAX_X``, or a warm-up sample on a non-CPU device)."""
    if cost_x is None or calls < 2 or not math.isfinite(cost_x) or cost_x > LEARN_MAX_X:
        return None
    o = max(0.0, (cost_x - 1.0) / (calls - 1))
    key = (class_type, sid, dev)
    with _LOCK:
        ent = _LEARNED.get(key) or [None, 0]
        ent[1] += 1
        if ent[1] > LEARN_WARMUP.get(dev, 1):
            old = ent[0]
            ent[0] = o if (old is None or o >= old) else old + LEARN_DECAY * (o - old)
        _LEARNED[key] = ent
        _LEARNED.move_to_end(key)
        while len(_LEARNED) > LEARN_MAX_ENTRIES:
            _LEARNED.popitem(last=False)
        return ent[0]


def reset_learned() -> None:
    """Forget every learned cost (also part of ``reset_session``)."""
    with _LOCK:
        _LEARNED.clear()


def learned_size() -> int:
    with _LOCK:
        return len(_LEARNED)


def _work_factor(class_type: str) -> float:
    try:
        from .. import _autobatch as AB  # type: ignore
        wf = (AB.CURATED.get(class_type) or {}).get("work_factor")
        return float(wf) if wf else 1.0
    except Exception:  # noqa: BLE001
        return 1.0


def _nbytes(t: torch.Tensor) -> int:
    return int(t.numel()) * 4          # transforms materialise float32 copies (expanded inputs included)


def memory_gate(class_type: str, sid: str, xs: Dict[str, torch.Tensor], outs: List[torch.Tensor]) -> Optional[str]:
    """None, 'ram' or 'vram'. Peak extra per 5.2: R1/R7 S + O + wS; R3/R4 S + 2O + wS; R2 O."""
    S = sum(_nbytes(t) for t in xs.values())
    O = sum(_nbytes(t) for t in outs)
    w = _work_factor(class_type)
    need = {"R1": S + O + w * S, "R7": S + O + w * S, "R3": S + 2 * O + w * S, "R4": S + 2 * O + w * S,
            "R2": O}.get(sid, S + 2 * O + w * S)
    dev = next(iter(xs.values())).device
    try:
        import comfy.model_management as mm  # type: ignore
        free = mm.get_free_memory(dev)
    except Exception:  # noqa: BLE001
        try:
            import psutil  # type: ignore
            free = psutil.virtual_memory().available if dev.type == "cpu" else None
        except Exception:  # noqa: BLE001
            free = None
    if free is None:
        return None
    if sid == "R5" and next(iter(xs.values())).shape[-1] > 1:
        # L9.654: R5 calls the node on ONE probe image and interpolates in batch chunks (``_r5_apply``): it holds the
        # float32 result plus one float32 copy, and ~10x a chunk of temporaries (the probe: ~10x one image) - never more than before
        x0 = next(iter(xs.values()))
        s1 = S / max(1, int(x0.shape[0]))
        need = min(need, 2 * O + sum(_nbytes(t) for t in outs if t.dtype != torch.float32) + w * s1
                   + 10 * max(s1, R5_CHUNK_BYTES))
    if need > MEM_HEADROOM * float(free):
        return "vram" if dev.type == "cuda" else "ram"
    return None


# ── strategies (2.2.3) ───────────────────────────────────────────────────────────────────────────────────────────
class RescueFailed(Exception):
    """The repair ran and cannot be completed safely: pass 0 is returned, the class is vetoed for the session.
    ``reason`` (r1 L2): ``headroom`` (R7 output still touches 0/1), ``shape`` (a pass returned another shape),
    ``pending`` (a pass returned a pending task or a subgraph), ``error`` (unknown strategy)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason


class RescueSkip(Exception):
    """The input does not fit the recipe (r1 M2: a flat input for R7): pass 0 is returned, NO veto,
    ``rescue_skipped`` with ``reason``."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason


Call = Callable[[Dict[str, torch.Tensor]], Awaitable[Dict[int, torch.Tensor]]]


def _interior(p: torch.Tensor) -> torch.Tensor:
    return (p > 0) & (p < 1)


def _full_range(ts) -> Tuple[float, float]:
    lo, hi = math.inf, -math.inf
    for t in ts:
        a, b = torch.aminmax(t)
        lo, hi = min(lo, float(a)), max(hi, float(b))
    return lo, hi


def _check_shape(o: Dict[int, torch.Tensor], p: Dict[int, torch.Tensor]) -> None:
    for i, t in p.items():
        if i not in o or not isinstance(o[i], torch.Tensor) or tuple(o[i].shape) != tuple(t.shape):
            raise RescueFailed("shape", "a repair pass returned a different shape")


async def run(sid: str, n: int, entry: Entry, xs: Dict[str, torch.Tensor], p: Dict[int, torch.Tensor],
              call: Call, max_calls: Optional[int] = None,
              r5_key: Optional[tuple] = None) -> Tuple[Dict[int, torch.Tensor], int]:
    """Repaired IMAGE outputs {slot: tensor} and the number of node calls INCLUDING pass 0. Works in float32 on the
    tensors' own device; ``p`` is never modified in place. ``max_calls`` (r2 L-2): the cost gate's budget; R7 skips
    its headroom retry when the retry would exceed it (r3: then ``RescueSkip("cost")``, no veto). ``r5_key`` (S7):
    the probe-cache key from ``r5_key()`` (None = probe every run)."""
    pf = {i: t.float() for i, t in p.items()}
    b = entry.bias_lsb * LSB
    if sid == "R5":
        return await _run_r5(entry, xs, p, call, r5_key)
    if sid == "R2":
        return {i: torch.where(_interior(t), t + b, t).clamp_(0, 1) for i, t in pf.items()}, 1

    if sid == "R1":
        def plane(x, hi):
            y = x.float().clamp(0, 1) * 255.0
            k = torch.floor(y)
            return ((k + 0.25) / 255.0) if hi else (y - k)
        o_lo = await call({k: plane(x, False) for k, x in xs.items()})
        _check_shape(o_lo, p)
        calls = 2
        base = pf
        if entry.input_cast != "truncate":      # the node rounds: f(x) != f(hi), one more call
            base = await call({k: plane(x, True) for k, x in xs.items()})
            _check_shape(base, p)
            base = {i: t.float() for i, t in base.items()}
            calls = 3
        return {i: (base[i] + o_lo[i].float() * LSB).clamp_(0, 1) for i in pf}, calls

    if sid == "R3":
        acc = {i: t.clone() for i, t in pf.items()}
        for k in range(1, n):
            d = (k / n) * LSB
            o = await call({name: x.float() + d for name, x in xs.items()})
            _check_shape(o, p)
            for i in acc:
                acc[i].add_(o[i].float()).sub_(d)
            del o
        out = {}
        for i, a in acc.items():
            r = a.div_(n).add_(b)
            pi = pf[i]
            out[i] = torch.where(_interior(pi), r, pi).clamp_(0, 1)
        return out, n

    if sid == "R4":
        _lo, hi = _full_range(xs.values())
        ns = min(MAX_SLICES, int(math.ceil(hi))) if hi > 1.0 else 1
        acc = {i: t.clone() for i, t in pf.items()}          # pass 0 == slice 0 (the node clips its input)
        for s in range(1, ns):
            o = await call({name: (x.float() - s).clamp_(0, 1) for name, x in xs.items()})
            _check_shape(o, p)
            for i in acc:
                acc[i].add_(o[i].float())
            del o
        return acc, ns

    if sid == "R7":
        lo, hi = _full_range(xs.values())
        span = hi - lo
        if not math.isfinite(span) or span <= 1e-6:
            raise RescueSkip("condition", "flat input: R7 needs a value range")
        a = 0.5 / span
        bb = 0.25 - lo * a
        calls = 1
        for attempt in range(2):
            if attempt and max_calls is not None and calls + 1 > max_calls:
                # r3 (r2 verifier nit 5): the retry is not within the cost limit -> a cost SKIP, never a veto
                raise RescueSkip("cost", "R7 headroom retry exceeds maxCostX")
            o = await call({name: x.float() * a + bb for name, x in xs.items()})
            calls += 1
            _check_shape(o, p)
            olo, ohi = _full_range(o[i] for i in p)
            if olo > TOUCH_EPS and ohi < 1.0 - TOUCH_EPS:
                return {i: (o[i].float() - bb) / a for i in p}, calls
            a = a / 2.0
            bb = 0.5 - a * (lo + hi) / 2.0
        raise RescueFailed("headroom", "R7 headroom: the normalised output still touches 0 or 1")
    raise RescueFailed("error", f"unknown strategy {sid}")


# ── R5 (S7): pointwise per-channel LUT from a two-hold probe (design 2.2.3, review item 10) ───────────────────
# Valid ONLY for per-channel-independent pointwise ops (allow-listed by class; cross-channel ops never in v1). Probe:
# one image of the real input's H x W; pixel i carries level k = i % 256 in channel c = (i // 256) % C at
# min((k + R5_DELTA) / 255, 1), the other channels held at 0.25 (first call) and 0.75 (second call). Every (c, k) is on
# several pixels. The LUT is valid only when the two holds agree within R5_HOLD_TOL_LSB and every (c, k) gives the
# same value on all its pixels (pointwise); else ``rescue_failed`` (the class's R5 is vetoed). The LUT is cached per
# (class, widget values, device, H, W, C). Repair = linear interpolation of the LUT at the real input (knots at k/255
# for an 8-bit input cast, at the probe points for a float input), plus the output-cast offset; where pass 0 is
# clipped (<= 0 or >= 1) pass 0 is kept (the node's own clip). A LUT step above R5_MAX_STEP_LSB from an unclipped
# knot (a steep curve: the envelope's scalar bias cannot cover it, measured S7) -> ``condition`` skip, no veto.
R5_HOLDS = (0.25, 0.75)
R5_DELTA = 0.25                   # probe point inside the 8-bit bin, in LSB (never on a cast boundary)
R5_HOLD_TOL_LSB = 1.0             # design 2.2.3: the two holds must agree within 1 LSB
R5_MAX_STEP_LSB = 2.0             # S7 measured: steps <= 2 LSB pass the envelope, steeper curves fail it
R5_CHUNK_BYTES = 16 * 2**20       # L9.654: float32 bytes of input interpolated at once
R5_CACHE_MAX = 256                # design 5: R5 LUT cache LRU 256
_R5_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()


def r5_key(class_type: str, values: Dict[str, Any], xs: Dict[str, torch.Tensor]) -> Optional[tuple]:
    """Probe-cache key: class, widget values (``json.dumps(sort_keys, default=str)``), image H, W, C, device. None
    (probe every run) when a non-IMAGE input is a tensor (its value is not in the key)."""
    try:
        w = {}
        for k, v in (values or {}).items():
            if k in xs:
                continue
            if isinstance(v, torch.Tensor):
                return None
            w[k] = v
        x = next(iter(xs.values()))
        return (class_type, json.dumps(w, sort_keys=True, default=str), str(x.device), tuple(x.shape[1:]))
    except Exception:  # noqa: BLE001
        return None


def r5_cached(key: Optional[tuple]) -> bool:
    """L9.634: True when the probe LUT for ``key`` is cached, so this R5 run is ONE call (pass 0 + the LUT apply)."""
    if key is None:
        return False
    with _LOCK:
        return key in _R5_CACHE


def _r5_probe(H: int, W: int, C: int, hold: float, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    i = torch.arange(H * W)
    k = i % 256
    c = (i // 256) % C
    img = torch.full((H * W, C), float(hold), dtype=torch.float32)
    img[i, c] = ((k.double() + R5_DELTA) / 255.0).clamp(max=1.0).float()
    return img.view(1, H, W, C).to(device), k, c


def _r5_lut(out: torch.Tensor, k: torch.Tensor, c: torch.Tensor, C: int) -> Tuple[torch.Tensor, float]:
    """(LUT [C, 256] = mean output per (channel, level), largest spread between pixels of one (c, k) in LSB)."""
    o = out.detach().cpu().reshape(-1, out.shape[-1])
    v = o[torch.arange(o.shape[0]), c].double()          # float64 sums: no drift on millions of pixels
    key = c * 256 + k
    n = C * 256
    s = torch.zeros(n, dtype=torch.float64).index_add_(0, key, v)
    cnt = torch.zeros(n, dtype=torch.float64).index_add_(0, key, torch.ones_like(v))
    mx = torch.full((n,), -math.inf, dtype=torch.float64).scatter_reduce(0, key, v, "amax")
    mn = torch.full((n,), math.inf, dtype=torch.float64).scatter_reduce(0, key, v, "amin")
    return (s / cnt).float().view(C, 256), float((mx - mn).max()) / LSB


def _r5_apply(x: torch.Tensor, p0: torch.Tensor, lut: torch.Tensor, grid_knots: bool,
              off_lsb: float) -> torch.Tensor:
    """Interpolate the LUT at ``x``. Knots (in 8-bit units): k for an 8-bit input cast (the node sees k/255), the probe
    points k + R5_DELTA for a float input; the last knot is 255 (the probe is clamped to 1). Where pass 0 ``p0`` is
    clipped, pass 0 is returned. L9.654: a large input goes through in chunks of images, then of rows (every
    step is elementwise, so the result is bit-identical): the int64 indices and float temporaries are a chunk's size. One-channel images stay
    whole: torch's vectorised lerp on contiguous data rounds a chunk's last elements differently (measured)."""
    dim = 0 if x.shape[0] > 1 else 1
    m = int(x.shape[dim])
    step = max(1, R5_CHUNK_BYTES // max(1, _nbytes(x) // max(1, m)))
    if m > step and x.shape[-1] > 1:
        res = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        for i in range(0, m, step):
            k = min(step, m - i)
            res.narrow(dim, i, k).copy_(_r5_apply(x.narrow(dim, i, k), p0.narrow(dim, i, k), lut, grid_knots, off_lsb))
        return res
    dev = x.device
    y = lut.to(device=dev, dtype=torch.float32) + off_lsb * LSB
    kp = torch.arange(256, dtype=torch.float32, device=dev) + (0.0 if grid_knots else R5_DELTA)
    kp[255] = 255.0
    pos = x.float().clamp(0, 1) * 255.0
    idx = (pos - (0.0 if grid_knots else R5_DELTA)).floor().clamp_(0, 254).long()
    k0 = kp[idx]
    fr = ((pos - k0) / (kp[idx + 1] - k0)).clamp_(0, 1)
    out = torch.empty(x.shape, dtype=torch.float32, device=dev)
    for ch in range(x.shape[-1]):
        yc = y[ch]
        i0 = idx[..., ch]
        out[..., ch] = torch.lerp(yc[i0], yc[i0 + 1], fr[..., ch])
    out.clamp_(0, 1)
    pf = p0.to(device=dev, dtype=torch.float32)
    return torch.where((pf <= 0) | (pf >= 1), pf, out)


async def _run_r5(entry: Entry, xs: Dict[str, torch.Tensor], p: Dict[int, torch.Tensor], call: Call,
                  key: Optional[tuple]) -> Tuple[Dict[int, torch.Tensor], int]:
    if len(xs) != 1 or len(p) != 1:
        raise RescueSkip("condition", "R5 needs one IMAGE input and one IMAGE output")
    name, x = next(iter(xs.items()))
    oi, p0 = next(iter(p.items()))
    _B, H, W, C = (int(v) for v in x.shape)
    if tuple(p0.shape) != tuple(x.shape) or H * W < 256 * C:
        raise RescueSkip("condition", "R5 needs a same-size output and >= 256 pixels per channel")
    calls = 1
    with _LOCK:
        lut = _R5_CACHE.get(key) if key is not None else None
        if lut is not None:
            _R5_CACHE.move_to_end(key)
    if lut is None:
        luts, spread = [], 0.0
        for h in R5_HOLDS:
            img, k, c = _r5_probe(H, W, C, h, x.device)
            o = await call({name: img})
            calls += 1
            t = o.get(oi)
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(img.shape):
                raise RescueFailed("shape", "an R5 probe pass returned a different shape")
            y, sp = _r5_lut(t, k, c, C)
            luts.append(y)
            spread = max(spread, sp)
        hold = float((luts[0] - luts[1]).abs().max()) / LSB
        if not (hold <= R5_HOLD_TOL_LSB + 1e-6 and spread <= R5_HOLD_TOL_LSB + 1e-6):
            raise RescueFailed("envelope", f"R5 probe: not per-channel pointwise (hold {hold:.2f}, spread "
                                           f"{spread:.2f} LSB)")
        lut = luts[0]
        if key is not None:
            with _LOCK:
                _R5_CACHE[key] = lut
                while len(_R5_CACHE) > R5_CACHE_MAX:
                    _R5_CACHE.popitem(last=False)
    left = lut[:, :-1]
    steps = (lut[:, 1:] - left).abs()[(left > 0) & (left < 1)]   # a step from a clipped knot keeps pass 0
    step = float(steps.max()) / LSB if steps.numel() else 0.0
    if step > R5_MAX_STEP_LSB + 1e-3:
        raise RescueSkip("condition", f"R5: the curve is too steep for a verified repair ({step:.1f} LSB per level)")
    # output offset: the plain result's 0.5 LSB per truncating cast, minus the input cast's half step (the LUT
    # interpolation itself replaces the truncated input)
    off = entry.bias_lsb - (0.5 if entry.input_cast == "truncate" else 0.0)
    return {oi: _r5_apply(x, p0, lut, entry.input_cast != "float", off)}, calls


def _lost_finite(p: torch.Tensor, r: torch.Tensor) -> int:
    """L9.654: values that are finite in pass 0 and NaN / inf in the repair, over the WHOLE tensors (every comparison
    with NaN is False, so the sampled tests below cannot see them). The count runs only when ``r`` has any."""
    lo, hi = torch.aminmax(r)                    # NaN propagates
    if math.isfinite(float(lo)) and math.isfinite(float(hi)):
        return 0
    return sum(int((torch.isfinite(p[i]) & ~torch.isfinite(r[i])).sum()) for i in range(int(r.shape[0])))


def envelope(p: torch.Tensor, r: torch.Tensor, bias_lsb: float, key: str) -> Tuple[int, float]:
    """(violations of 4096 samples, max |r - (p + b)| in LSB8 where p is inside (0,1)). Design 2.2.4."""
    ps = detect.sample(p, key).float()
    rs = detect.sample(r, key).float()
    tol = ENV_TOL_LSB * LSB + 1e-6
    inside = _interior(ps)
    dev = (rs - (ps + bias_lsb * LSB)).abs()
    fin = torch.isfinite(rs) | ~torch.isfinite(ps)       # the rest is counted by _lost_finite, on every value
    v = fin & ((inside & (dev > tol)) | ((ps >= 1) & (rs < 1 - tol)) | ((ps <= 0) & (rs > tol)))
    inside = inside & fin
    mx = float(dev[inside].max()) / LSB if bool(inside.any()) else 0.0
    return int(v.sum()) + _lost_finite(p, r), round(mx, 3)


def envelope_check(p: torch.Tensor, r: torch.Tensor, bias_lsb: float, key: str) -> Tuple[str, int, int, float]:
    """r3 three-tier verification (2.2.4) on the same 4096 samples: (tier, outliers > 1.5 LSB, hard > 3 LSB, max LSB).
    tier ``ok`` = no hard violation and at most ``ENV_OUTLIERS_OK`` outliers (the result is used); ``marginal`` =
    no hard violation and ``ENV_OUTLIERS_OK`` < outliers <= ``ENV_OUTLIERS_CLEAR`` (plain kept, vetoed only when it
    repeats); ``clear`` = any hard violation (L9.654: also any value of the whole tensor that is finite in pass 0 and
    NaN / inf in the repair), a moved 0/1 boundary value, or more outliers (plain kept, vetoed)."""
    ps = detect.sample(p, key).float()
    rs = detect.sample(r, key).float()
    tol = ENV_TOL_LSB * LSB + 1e-6
    hard_tol = ENV_HARD_LSB * LSB + 1e-6
    fin = torch.isfinite(rs) | ~torch.isfinite(ps)       # the rest is counted by _lost_finite, on every value
    inside = _interior(ps) & fin
    dev = (rs - (ps + bias_lsb * LSB)).abs()
    outl = int((inside & (dev > tol)).sum())
    hard = int((inside & (dev > hard_tol)).sum())
    bound = int((fin & (((ps >= 1) & (rs < 1 - tol)) | ((ps <= 0) & (rs > tol)))).sum())
    lost = _lost_finite(p, r)
    hard += lost
    outl += lost
    mx = round(float(dev[inside].max()) / LSB, 3) if bool(inside.any()) else 0.0
    if hard or bound or outl > ENV_OUTLIERS_CLEAR:
        tier = "clear"
    elif outl > ENV_OUTLIERS_OK:
        tier = "marginal"
    else:
        tier = "ok"
    return tier, outl + bound, hard + bound, mx


def env_bias(sid: str, entry: Entry) -> float:
    """Expected mean offset of the repaired result from pass 0, in LSB8: R1 adds the low plane (+0.5 on average),
    R2/R3 add the node's measured bias; R4/R7 match pass 0 inside (0,1)."""
    if sid == "R1":
        return 0.5
    if sid in ("R2", "R3", "R5"):
        return entry.bias_lsb             # R5: the plain result's 0.5-LSB-per-truncating-cast offset (S7, measured)
    return 0.0


# ── messages / actions (contract 3, 5; <= 120 chars) ─────────────────────────────────────────────────────────────
SKIP_MESSAGES = {
    "not_allowlisted": "Not repaired: this node has no safe repair recipe.",
    "condition": "Not repaired: the repair recipe does not cover this node's current settings or inputs.",
    "input_8bit": "Not repaired: the source is 8-bit, so there is little to recover.",
    "input_generated": "Not repaired: the image is generated in the graph (bit depth unknown); force repair on this "
                       "node to try.",
    "source_unknown": "Not repaired: the source bit depth is unknown; force repair on this node to try.",
    "ram": "Not repaired: not enough free memory for the repair passes.",
    "vram": "Not repaired: not enough free GPU memory for the repair passes.",
    "async": "Not repaired: async nodes cannot be re-run safely.",
    "list": "Not repaired: list inputs or outputs cannot be repaired in this version.",
    "impure": "Not repaired: this node is an output, has a seed, or changed its own input.",
    "vetoed": "Not repaired: this repair recipe failed its check on this node type earlier this session.",
    "hdr_not_supported": "Not repaired: there is no HDR repair recipe for this node.",
    "hdr_rescue_off": "Not repaired: HDR repair is switched off (Precision guard: keep HDR).",
    "ui_output": "Not repaired: this node also returns a preview or UI output, so it is not re-run.",
    "carrier": "Not repaired: the node outputs bfloat16, which cannot hold more than 8 bits.",
    "error": "Not repaired: guard error; the original output is kept (see log).",
    # L9.643 universal repair (appended)
    "slow": "Not repaired: this node took over 1 s; repair re-runs only fast node types without a recipe.",
    "no_gain": "Not repaired: re-running this node did not recover finer detail, so the plain result is kept.",
    "nondeterministic": "Not repaired: this node gives a different result on the same input, so it is never re-run.",
    "side_effect": "Not repaired: this node wrote a file or used the network on its run, so it is never re-run.",
}


def skip_message(reason: str, est: Optional[float] = None, max_x: Optional[float] = None,
                 basis: Optional[str] = None) -> str:
    if reason == "cost" and est is not None and basis == "learned":
        return f"Not repaired: this repair took ~{est:.1f}x this node's time on an earlier run; the limit is {max_x:g}x."
    if reason == "cost" and est is not None:
        return f"Not repaired: repair would take ~{est:.1f}x this node's time; the limit is {max_x:g}x."
    return SKIP_MESSAGES.get(reason, "Not repaired.")


def rescued_message(sid: str, bits: Optional[float], cost_x: float) -> str:
    """``cost_x`` = the static estimate for the calls that really ran (r2 L-2)."""
    b = f"~{bits:g}-bit" if bits else "finer"
    return f"Repaired (experimental, {sid}): {b} precision kept at {cost_x:.1f}x this node's time."


FAILED_MESSAGE = "Repair failed its check against the plain result; the original output is kept."
FAILED_MESSAGES = {
    "envelope": FAILED_MESSAGE,
    "headroom": "Repair failed: the HDR recipe found no headroom on this input; the original output is kept.",
    "shape": "Repair failed: a repair pass returned another image size; the original output is kept.",
    "pending": "Repair failed: a repair pass returned a pending task or subgraph; the original output is kept.",
    "error": "Repair failed with a guard error; the original output is kept (see log).",
    "nondeterministic": "Repair stopped: this node gave a different result on the same input; it is never re-run.",
    "side_effect": "Repair stopped: a repair pass wrote a file or used the network; this node is never re-run.",
}


def failed_message(reason: str) -> str:
    return FAILED_MESSAGES.get(reason, FAILED_MESSAGE)


# ── GET /c2c/precision/registry "allow" (contract 2) ─────────────────────────────────────────────────────────────
def allow_body() -> Dict[str, Any]:
    """``{class_type: {"strategies": [row...], "experimental": true}}``. An ``R3`` recipe is listed once per
    ``repairLevel`` (fast = R2, balanced = R3 n=4, max = R3 n=16) so every row has scalar ``cost_calls`` and
    ``ceiling_bits``. ``level`` is null for level-independent rows. ``runtime_check`` true = the recipe also needs a
    condition on the real inputs (e.g. no resize inside the node) that the UI cannot see. ``cost_calls_max`` (r2 L-2)
    = worst-case calls (R7: one headroom retry; it runs only if it fits maxCostX). R4 rows: both null (slices follow
    the input range)."""
    out: Dict[str, Any] = {}
    for ct, e in ALLOW.items():
        rows = []
        for applies, group in (("sdr", e.sdr), ("hdr", e.hdr)):
            for s in group:
                when = [{"widget": w, "op": op, "value": v} for w, op, v in s.when]
                levels = (("fast", "balanced", "max") if s.sid == "R3" else (None,))
                for lv in levels:
                    sid, n, key = resolve(s.sid, lv or "balanced")
                    r4 = sid == "R4"
                    row = {"id": sid, "applies": applies, "when": when, "level": lv,
                           "ceiling_bits": e.ceiling.get(key),
                           "cost_calls": None if r4 else calls_for(sid, n, e, 0),
                           "cost_calls_max": None if r4 else max_calls_for(sid, n, e, 0),
                           "evidence": e.evidence, "runtime_check": s.check is not None}
                    if sid == "R3":
                        row["n"] = n
                    rows.append(row)
        out[ct] = {"strategies": rows, "experimental": True}
    return out
