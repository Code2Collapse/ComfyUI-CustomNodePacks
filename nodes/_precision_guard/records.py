"""L9.605 S1/S3 - verdicts, severity tiers, node records and events (design 2.1.4, NEON_CONTRACT section 3).

The backend always records (``GET /c2c/precision/last``); events go only to the client that queued the prompt.
One lock protects the prompt store and the last-record-per-node map.
"""
from __future__ import annotations

import math
import threading
from collections import Counter, OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from . import provenance

EPS = 1e-4
MAX_PROMPTS = 32
MAX_LAST = 4096
MAX_WORKFLOW_ID = 128          # L9.618: a root graph id is a UUID (36 chars); longer = not one

_LOCK = threading.Lock()
_PROMPTS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_LAST_BY_NODE: "OrderedDict[Tuple[str, str], Dict[str, Any]]" = OrderedDict()

_MESSAGES = {
    "quantised": "Output snapped to 8-bit levels inside this node; finer input detail is lost here.",
    "quantised_8": "Output snapped to 8-bit levels; the source is 8-bit (or generated), so little is lost.",
    "quantised_unknown": "Output snapped to 8-bit levels; the source bit depth is unknown, so the loss may matter.",
    "clamped": "HDR values (above 1 or below 0) were clipped by this node.",
    "overshoot_clipped": "Resize ringing just outside 0..1 was clipped here (SDR source; normal).",
    "quantised+clamped": "Output snapped to 8-bit and HDR values were clipped by this node.",
    "carrier": "bfloat16 image: it cannot hold more than about 8 bits of precision.",
}


def _outside(r: Optional[Tuple[float, float]]) -> bool:
    return bool(r) and (r[0] < -EPS or r[1] > 1.0 + EPS)


def _inside(r: Optional[Tuple[float, float]]) -> bool:
    return bool(r) and (r[0] >= -EPS and r[1] <= 1.0 + EPS)


def verdict(in_stats: Optional[Dict[str, Any]], out_stats: Dict[str, Any], source: Dict[str, Any],
            in_hdr: bool) -> Tuple[str, str, Optional[str]]:
    """(verdict, severity, reason) per the 2.1.4 table. S1 has no repair: reasons are input_8bit / source_unknown / not_allowlisted."""
    if out_stats["grid"] == "carrier":
        return "carrier", "info", "not_allowlisted"
    quant = bool(in_stats) and in_stats["grid"] == "fine" and out_stats["grid"] == "8bit"
    clip = bool(in_stats) and _outside(in_stats.get("range")) and _inside(out_stats.get("range"))
    deep = (source.get("bits") or 0) > 8 or bool(in_hdr)
    q_sev = "warn" if deep else "info"
    if clip and in_hdr:
        if quant:
            return "quantised+clamped", "warn", "not_allowlisted"
        return "clamped", "warn", "not_allowlisted"
    if quant:
        if deep:
            return "quantised", q_sev, "not_allowlisted"
        # contract 3: input_8bit means the source IS 8-bit / generated; an unknown source says so instead
        return "quantised", q_sev, ("source_unknown" if source.get("kind") == "unknown" else "input_8bit")
    if clip:
        return "overshoot_clipped", "info", "not_allowlisted"
    if out_stats["grid"] == "undetermined" and not in_stats:
        return "undetermined", "none", None
    if in_stats and in_stats["grid"] == "undetermined" and out_stats["grid"] == "undetermined":
        return "undetermined", "none", None
    return "ok", "none", None


def message_for(v: str, severity: str, reason: Optional[str] = None) -> Optional[str]:
    if v == "quantised" and reason == "source_unknown":
        return _MESSAGES["quantised_unknown"]
    if v == "quantised" and severity != "warn":
        return _MESSAGES["quantised_8"]
    return _MESSAGES.get(v)


def actions_for(v: str, severity: str) -> List[Dict[str, Any]]:
    """Never a dead end (feedback_no_dead_end_blocks): every warn/info record carries at least one action. The S3
    advisor adds replace_node / insert_after / set_widget."""
    if severity == "none":
        return []
    # contract 5.3: the UI adds "Stop checking this node" (set_override off) itself on every badge - not repeated here
    return [{"kind": "open_doc", "anchor": v.replace("+", "-")}]


def json_safe(v: Any) -> Any:
    """``v`` with every NaN / Infinity replaced by None (L9.654): Python writes them as bare ``NaN`` / ``Infinity``, which
    the browser's ``JSON.parse`` rejects."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    return v


def build(prompt_id: str, uid: str, display: str, class_type: str, v: str, severity: str, reason: Optional[str],
          in_stats: Optional[Dict[str, Any]], out_stats: Optional[Dict[str, Any]], source: Dict[str, Any],
          ms: float, epoch: int, message: Optional[str] = None,
          actions: Optional[List[Dict[str, Any]]] = None, rescue: Optional[Dict[str, Any]] = None,
          plain_verdict: Optional[str] = None) -> Dict[str, Any]:
    """``message`` / ``actions`` override the L1 defaults (S3 advisor verdicts carry their own). S4: ``rescue`` (the
    repair that ran) and ``plain_verdict`` (the verdict of the plain pass 0) on rescued / rescue_skipped /
    rescue_failed records; ``plain_verdict`` is absent on every other record."""
    def _rng(s):
        r = (s or {}).get("range")
        return [round(r[0], 6), round(r[1], 6)] if r else None
    rec = {"v": 1, "prompt_id": prompt_id, "node_id": str(uid), "display_node_id": str(display),
           "class_type": class_type, "verdict": v, "severity": severity,
           "in_grid": (in_stats or {}).get("grid", "none"), "out_grid": (out_stats or {}).get("grid", "none"),
           "in_range": _rng(in_stats), "out_range": _rng(out_stats),
           "source": provenance.public(source), "rescue": dict(rescue) if rescue else None, "reason": reason,
           "message": message if message is not None else message_for(v, severity, reason),
           "actions": list(actions) if actions is not None else actions_for(v, severity),
           "ms": round(float(ms), 3), "cached": False, "epoch": int(epoch)}
    if plain_verdict is not None:
        rec["plain_verdict"] = plain_verdict
    return json_safe(rec)


# ── store ──────────────────────────────────────────────────────────────────────────────────────────────────────
def begin(prompt_id: str, workflow_id: Optional[str] = None) -> None:
    """``workflow_id`` (L9.618, contract v1.3.1): the root graph id the front end sent in
    ``extra_data.extra_pnginfo.workflow.id``; None when absent."""
    with _LOCK:
        _PROMPTS[prompt_id] = {"prompt_id": prompt_id, "records": [], "summary": None, "workflow_id": workflow_id}
        _PROMPTS.move_to_end(prompt_id)
        while len(_PROMPTS) > MAX_PROMPTS:
            _PROMPTS.popitem(last=False)


def add(rec: Dict[str, Any], remember: bool = True) -> None:
    with _LOCK:
        p = _PROMPTS.get(rec["prompt_id"])
        if p is None:
            p = _PROMPTS[rec["prompt_id"]] = {"prompt_id": rec["prompt_id"], "records": [], "summary": None,
                                              "workflow_id": None}
        p["records"].append(rec)
        if remember:
            key = (rec["node_id"], rec["class_type"])
            _LAST_BY_NODE[key] = rec
            _LAST_BY_NODE.move_to_end(key)
            while len(_LAST_BY_NODE) > MAX_LAST:
                _LAST_BY_NODE.popitem(last=False)


def node_ids(prompt_id: str) -> set:
    with _LOCK:
        p = _PROMPTS.get(prompt_id)
        return {r["node_id"] for r in p["records"]} if p else set()


def cached_copy(prompt_id: str, uid: str, display: str, class_type: str, epoch: int) -> Optional[Dict[str, Any]]:
    with _LOCK:
        last = _LAST_BY_NODE.get((str(uid), class_type))
    if last is None:
        return None
    rec = dict(last, prompt_id=prompt_id, display_node_id=str(display), cached=True, ms=0.0, epoch=int(epoch))
    return rec


def replace(rec: Dict[str, Any]) -> None:
    """S3 late probe: replace this node's record in its prompt (and the last-record map); a stored summary is
    recomputed (it is not re-sent)."""
    with _LOCK:
        p = _PROMPTS.get(rec["prompt_id"])
        if p is not None:
            for i, r in enumerate(p["records"]):
                if r["node_id"] == rec["node_id"] and not r.get("cached"):
                    p["records"][i] = rec
                    break
            else:
                p["records"].append(rec)
            if p["summary"] is not None:
                p["summary"] = _summary(prompt_id=rec["prompt_id"], recs=list(p["records"]),
                                        epoch=p["summary"].get("epoch", rec.get("epoch", 0)))
        key = (rec["node_id"], rec["class_type"])
        _LAST_BY_NODE[key] = rec
        _LAST_BY_NODE.move_to_end(key)


def _rescue_ms(recs: List[Dict[str, Any]]) -> float:
    """S4: time spent in repair passes (pass 0 excluded); cached re-sends count 0."""
    return round(sum(float((r.get("rescue") or {}).get("ms") or 0) for r in recs if not r.get("cached")), 3)


def _summary(prompt_id: str, recs: List[Dict[str, Any]], epoch: int) -> Dict[str, Any]:
    return {"v": 1, "prompt_id": prompt_id, "checked": len(recs),
            "by_verdict": dict(Counter(r["verdict"] for r in recs)),
            "by_severity": dict(Counter(r["severity"] for r in recs if r["severity"] != "none")),
            "guard_ms": round(sum(float(r.get("ms") or 0) for r in recs), 3), "rescue_ms": _rescue_ms(recs),
            "epoch": int(epoch)}


def finish(prompt_id: str, epoch: int) -> Optional[Dict[str, Any]]:
    with _LOCK:
        p = _PROMPTS.get(prompt_id)
        if p is None:
            return None
        recs = list(p["records"])
        s = {"v": 1, "prompt_id": prompt_id, "checked": len(recs),
             "by_verdict": dict(Counter(r["verdict"] for r in recs)),
             "by_severity": dict(Counter(r["severity"] for r in recs if r["severity"] != "none")),
             "guard_ms": round(sum(float(r.get("ms") or 0) for r in recs), 3), "rescue_ms": _rescue_ms(recs),
             "epoch": int(epoch)}
        p["summary"] = s
        return s


def last(prompt_id: Optional[str] = None, workflow_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The prompt ``prompt_id``, else the most recent prompt. With ``workflow_id`` (L9.618): the most recent prompt
    queued from that workflow (or ``prompt_id`` only when it belongs to it); None when there is none."""
    with _LOCK:
        if not _PROMPTS:
            return None
        if prompt_id is None:
            if workflow_id is None:
                p = next(reversed(_PROMPTS.values()))
            else:
                p = next((q for q in reversed(_PROMPTS.values()) if q.get("workflow_id") == workflow_id), None)
        else:
            p = _PROMPTS.get(prompt_id)
            if p is not None and workflow_id is not None and p.get("workflow_id") != workflow_id:
                p = None
        if p is None:
            return None
        return {"prompt_id": p["prompt_id"], "workflow_id": p.get("workflow_id"),
                "records": [dict(r) for r in p["records"]],
                "summary": dict(p["summary"]) if p["summary"] else None}


def clear() -> None:
    with _LOCK:
        _PROMPTS.clear()
        _LAST_BY_NODE.clear()
