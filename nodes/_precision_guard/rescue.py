"""L9.605 S4 - L2 repair (EXPERIMENTAL, opt-in; design docs/design/L9.605/README.md section 2.2, owner decision D2).

Repair runs inside H3 (hooks.py): pass 0 is always the plain call ``f(x)``; further passes re-call the ORIGINAL
``get_output_data`` with transformed IMAGE inputs and the IMAGE outputs are recombined. Node classes are never
modified, the global RNG is never used, every repair is checked against pass 0 (verification envelope 2.2.4) and a
failed check returns pass 0 unchanged and vetoes the class for the session.

Strategies (2.2.3): R1 bit-plane split, R2 analytic bias, R3 subtractive dither (n = 4 / 16), R4 HDR slices, R7
affine range-normalise. R5 (LUT probe) is slice S7 and not built. Allow-list (2.2.5): only entries with a measured
level-count JSON in ``docs/evidence/L9.605/S4_levels_<class>.json`` ship.
"""
from __future__ import annotations

import inspect
import logging
import math
import threading
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import torch

from . import detect

log = logging.getLogger("C2C.PrecisionGuard")

LSB = 1.0 / 255.0
ENV_TOL_LSB = 1.5                 # 2.2.4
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
    __slots__ = ("sdr", "hdr", "n_q", "input_cast", "bias_lsb", "ceiling", "overhead_x", "evidence")

    def __init__(self, sdr=(), hdr=(), n_q=1, input_cast="truncate", bias_lsb=None, ceiling=None, overhead_x=1.15,
                 evidence=None):
        self.sdr, self.hdr = tuple(sdr), tuple(hdr)
        self.n_q, self.input_cast = n_q, input_cast
        self.bias_lsb = (0.5 * n_q) if bias_lsb is None else float(bias_lsb)
        self.ceiling = dict(ceiling or {})      # {"R1": bits, "R2": .., "R3n4": .., "R3n16": .., "R4": .., "R7": ..}
        self.overhead_x = float(overhead_x)     # measured cost of ONE pass incl. transform, relative to pass 0
        self.evidence = evidence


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


# Numbers are MEASURED (CPU, 1x64x1024x3, tests/_l9605_s4_driver.py on the real installed nodes; JSON per class in
# docs/evidence/L9.605/S4_levels_<class>.json): ``ceiling`` = effective bits (ENOB from the RMSE against a float
# reference of the same op), ``overhead_x`` = the largest measured cost of one extra pass relative to pass 0,
# ``bias_lsb`` = the measured mean offset of pass 0 (R2/R3 correction). Experimental until the gpu96 A/B (D2).
ALLOW: Dict[str, Entry] = {
    # core, float-internal, the only loss is the final clamp -> R7 (REVIEW e3, REV1 e6)
    "ImageSharpen": Entry(hdr=(Strat("R7"),), n_q=0, input_cast="float", bias_lsb=0.0,
                          ceiling={"R7": 17.4}, overhead_x=1.6, evidence=EVIDENCE.format("ImageSharpen")),
    "ImageBlend": Entry(hdr=(Strat("R7", [("blend_mode", "==", "normal")]),), n_q=0, input_cast="float",
                        bias_lsb=0.0, ceiling={"R7": 20.9}, overhead_x=3.1, evidence=EVIDENCE.format("ImageBlend")),
    # custom-scripts (MIT): uint8 truncating cast -> PIL LANCZOS (8-bit) -> /255. No HDR recipe (negative lobes).
    # ConstrainImage|pysssss is OUTPUT_IS_LIST: no repair for lists in v1 (4.6), so only the video variant ships.
    "ConstrainImageforVideo|pysssss": Entry(sdr=(Strat("R3"),), n_q=1, input_cast="truncate", bias_lsb=0.58,
                                            ceiling={"R2": 7.9, "R3n4": 9.8, "R3n16": 11.0}, overhead_x=1.15,
                                            evidence=EVIDENCE.format("ConstrainImageforVideo")),
    # KJNodes (GPL-3.0, only called): uint8 truncating tensor2pil -> paste / alpha_composite -> /255
    "BatchUncrop": Entry(
        sdr=(Strat("R1", [("border_blending", "==", 0.0), ("crop_rescale", "==", 1.0)], _uncrop_no_resize),
             Strat("R3")),
        hdr=(Strat("R4", [("crop_rescale", "==", 1.0)], _uncrop_no_resize),),
        n_q=1, input_cast="truncate", bias_lsb=0.5,
        ceiling={"R1": 14.9, "R2": 7.9, "R3n4": 9.9, "R3n16": 11.9, "R4": 6.9}, overhead_x=1.6,
        evidence=EVIDENCE.format("BatchUncrop")),
}

_VETO: set = set()
_LEARNED: Dict[Tuple[str, str], float] = {}     # measured per-pass cost ratio per (class, strategy key)
_LOCK = threading.Lock()


def reset_session() -> None:
    with _LOCK:
        _VETO.clear()
        _LEARNED.clear()


def is_vetoed(class_type: str) -> bool:
    with _LOCK:
        return class_type in _VETO


def veto(class_type: str) -> None:
    with _LOCK:
        _VETO.add(class_type)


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


def resolve(sid: str, level: str) -> Tuple[str, int, str]:
    """(strategy id, n, ceiling key). R3 rows follow ``repairLevel``; R1/R4/R7 are level independent."""
    if sid == "R3":
        if level == "fast":
            return "R2", 1, "R2"
        n = R3_N.get(level, 4)
        return "R3", n, f"R3n{n}"
    return sid, 1, sid


def calls_for(sid: str, n: int, entry: Entry, n_slices: int = 0) -> int:
    """Node calls INCLUDING pass 0."""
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
    return 1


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
            return None, "hdr_off"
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


# ── cost + memory gates (design 2.2.2 gates 4-5, 5.2) ────────────────────────────────────────────────────────────
def estimate_cost(class_type: str, key: str, calls: int, entry: Entry) -> float:
    """Predicted run time / plain run time. Pass 0 = 1; each extra pass = the measured per-pass ratio (learned in this
    session from the last repair of the class, else the entry's measured ``overhead_x``)."""
    with _LOCK:
        per = _LEARNED.get((class_type, key), entry.overhead_x)
    return 1.0 + max(0, calls - 1) * per


def learn(class_type: str, key: str, calls: int, cost_x: float) -> None:
    if calls > 1 and cost_x > 0:
        with _LOCK:
            _LEARNED[(class_type, key)] = max(0.0, (cost_x - 1.0) / (calls - 1))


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
    if need > MEM_HEADROOM * float(free):
        return "vram" if dev.type == "cuda" else "ram"
    return None


# ── strategies (2.2.3) ───────────────────────────────────────────────────────────────────────────────────────────
class RescueFailed(Exception):
    """The repair cannot be completed safely (R7 headroom, a pass that changed shape...): pass 0 is returned."""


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
            raise RescueFailed("a repair pass returned a different shape")


async def run(sid: str, n: int, entry: Entry, xs: Dict[str, torch.Tensor], p: Dict[int, torch.Tensor],
              call: Call) -> Tuple[Dict[int, torch.Tensor], int]:
    """Repaired IMAGE outputs {slot: tensor} and the number of node calls INCLUDING pass 0. Works in float32 on the
    tensors' own device; ``p`` is never modified in place."""
    pf = {i: t.float() for i, t in p.items()}
    b = entry.bias_lsb * LSB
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
            raise RescueFailed("flat input")
        a = 0.5 / span
        bb = 0.25 - lo * a
        calls = 1
        for attempt in range(2):
            o = await call({name: x.float() * a + bb for name, x in xs.items()})
            calls += 1
            _check_shape(o, p)
            olo, ohi = _full_range(o[i] for i in p)
            if olo > TOUCH_EPS and ohi < 1.0 - TOUCH_EPS:
                return {i: (o[i].float() - bb) / a for i in p}, calls
            a = a / 2.0
            bb = 0.5 - a * (lo + hi) / 2.0
        raise RescueFailed("R7 headroom: the normalised output still touches 0 or 1")
    raise RescueFailed(f"unknown strategy {sid}")


def envelope(p: torch.Tensor, r: torch.Tensor, bias_lsb: float, key: str) -> Tuple[int, float]:
    """(violations of 4096 samples, max |r - (p + b)| in LSB8 where p is inside (0,1)). Design 2.2.4."""
    ps = detect.sample(p, key).float()
    rs = detect.sample(r, key).float()
    tol = ENV_TOL_LSB * LSB + 1e-6
    inside = _interior(ps)
    dev = (rs - (ps + bias_lsb * LSB)).abs()
    v = (inside & (dev > tol)) | ((ps >= 1) & (rs < 1 - tol)) | ((ps <= 0) & (rs > tol))
    mx = float(dev[inside].max()) / LSB if bool(inside.any()) else 0.0
    return int(v.sum()), round(mx, 3)


def env_bias(sid: str, entry: Entry) -> float:
    """Expected mean offset of the repaired result from pass 0, in LSB8: R1 adds the low plane (+0.5 on average),
    R2/R3 add the node's measured bias; R4/R7 match pass 0 inside (0,1)."""
    if sid == "R1":
        return 0.5
    if sid in ("R2", "R3"):
        return entry.bias_lsb
    return 0.0


# ── messages / actions (contract 3, 5; <= 120 chars) ─────────────────────────────────────────────────────────────
SKIP_MESSAGES = {
    "not_allowlisted": "Not repaired: this node has no safe repair recipe.",
    "condition": "Not repaired: the repair recipe does not cover this node's current settings or inputs.",
    "input_8bit": "Not repaired: the source is 8-bit or generated, so there is little to recover.",
    "source_unknown": "Not repaired: the source bit depth is unknown; force repair on this node to try.",
    "ram": "Not repaired: not enough free memory for the repair passes.",
    "vram": "Not repaired: not enough free GPU memory for the repair passes.",
    "async": "Not repaired: async nodes cannot be re-run safely.",
    "list": "Not repaired: list inputs or outputs cannot be repaired in this version.",
    "impure": "Not repaired: this node is an output, has a seed, or changed its own input.",
    "vetoed": "Not repaired: repair of this node type failed its check earlier this session.",
    "hdr_not_supported": "Not repaired: there is no HDR repair recipe for this node.",
    "error": "Not repaired: guard error; the original output is kept (see log).",
}


def skip_message(reason: str, est: Optional[float] = None, max_x: Optional[float] = None,
                 hdr_off: bool = False) -> str:
    if reason == "cost" and est is not None:
        return f"Not repaired: repair would take ~{est:.1f}x this node's time; the limit is {max_x:g}x."
    if hdr_off:
        return "Not repaired: HDR repair is switched off (Precision guard: keep HDR)."
    return SKIP_MESSAGES.get(reason, "Not repaired.")


def rescued_message(sid: str, bits: Optional[float], cost_x: float) -> str:
    b = f"~{bits:g}-bit" if bits else "finer"
    return f"Repaired (experimental, {sid}): {b} precision kept at {cost_x:.1f}x this node's time."


FAILED_MESSAGE = "Repair failed its check against the plain result; the original output is kept."


# ── GET /c2c/precision/registry "allow" (contract 2) ─────────────────────────────────────────────────────────────
def allow_body() -> Dict[str, Any]:
    """``{class_type: {"strategies": [row...], "experimental": true}}``. An ``R3`` recipe is listed once per
    ``repairLevel`` (fast = R2, balanced = R3 n=4, max = R3 n=16) so every row has scalar ``cost_calls`` and
    ``ceiling_bits``. ``level`` is null for level-independent rows. ``runtime_check`` true = the recipe also needs a
    condition on the real inputs (e.g. no resize inside the node) that the UI cannot see."""
    out: Dict[str, Any] = {}
    for ct, e in ALLOW.items():
        rows = []
        for applies, group in (("sdr", e.sdr), ("hdr", e.hdr)):
            for s in group:
                when = [{"widget": w, "op": op, "value": v} for w, op, v in s.when]
                levels = (("fast", "balanced", "max") if s.sid == "R3" else (None,))
                for lv in levels:
                    sid, n, key = resolve(s.sid, lv or "balanced")
                    row = {"id": sid, "applies": applies, "when": when, "level": lv,
                           "ceiling_bits": e.ceiling.get(key), "cost_calls": calls_for(sid, n, e, 0) if sid != "R4"
                           else None, "evidence": e.evidence, "runtime_check": s.check is not None}
                    if sid == "R3":
                        row["n"] = n
                    rows.append(row)
        out[ct] = {"strategies": rows, "experimental": True}
    return out
