"""L9.605 S1 - executor hooks H1-H4 (design section 2, 2.1.5). Detect only; every original result is returned
untouched (same objects). No class attribute of any node is ever replaced.

| Hook | Target (core 0.46.3 / 0.39.0, both READ) | Job |
|---|---|---|
| H1 | ``execution.PromptExecutor.execute_async`` | per-prompt config snapshot + per-node overrides (ContextVar) |
| H2 | ``execution.execute`` | per-node context; cached-node re-send (``cached:true``) |
| H3 | ``execution.get_output_data`` | detect (inputs sampled BEFORE the call: nodes may mutate inputs) |
| H4 | ``execution.get_output_from_returns`` | detect for async nodes that finish later (pending branch) |

S3 adds the L3 I/O advisor inside H3 (``advisor.py``: reader probes, writer checks, verified actions).
S4 adds L2 repair inside H3 (``rescue.py``; EXPERIMENTAL, opt-in: only when the node's effective mode is ``repair``)
and H5 = ``comfy_execution.caching.CacheKeySetInputSignature.get_immediate_node_signature``: the cache key of a node
whose output repair may change gets a salt (design 4.1), so toggling repair re-runs only that node and its
descendants. S5 adds H6 = ``comfy.utils.lanczos`` (``lanczos_float.py``; ``lanczosFloat``, on by default since L9.635):
installed only when its signature is exactly ``(samples, width, height)``; it calls the original unless the prompt's
snapshot has ``lanczosFloat`` on AND H2 marked the executing node as a registry lanczos caller, and H5 salts the cache
key of exactly those callers while it is on (an unregistered node keeps core lanczos, so its cache never goes stale).
Each hook is installed only if ``inspect.signature`` of the current target (following ``__wrapped__``) starts with the
parameter names the guard uses; otherwise it is skipped and ``hooks`` reports it. Every guard exception is caught,
logged once per class, and the executor sees the original result.
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import logging
import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

from . import advisor, config, detect, lanczos_float, provenance, records, registry, rescue, universal

log = logging.getLogger("C2C.PrecisionGuard")

MARK = "__c2c_precision__"
VALID_OVERRIDES = ("off", "detect", "repair")

# parameter-name prefixes the wrappers rely on (0.46.3 and 0.39.0 are identical, READ)
EXPECTED = {
    "execute_async": ("self", "prompt", "prompt_id", "extra_data", "execute_outputs"),
    "execute": ("server", "dynprompt", "caches", "current_item", "extra_data", "executed", "prompt_id",
                "execution_list", "pending_subgraph_results", "pending_async_nodes"),
    "get_output_data": ("prompt_id", "unique_id", "obj", "input_data_all"),
    "get_output_from_returns": ("return_values", "obj"),
    "cache_salt": ("self", "dynprompt", "node_id", "ancestor_order_mapping"),
    "lanczos": ("samples", "width", "height"),          # EXACT match (design 2.4), not a prefix
}
EXACT = frozenset({"lanczos"})
# Positions whose parameter NAME is not checked (the wrapper never reads them by keyword; core passes them by
# position). Live 2026-12-22: ComfyUI-Apt_Preset re-wraps execution.execute as (server_obj, dynprompt, ...), which
# skipped H2 and switched lanczosFloat off on the owner's server.
ANY_NAME = {"execute": frozenset({0})}
SYNC = frozenset({"get_output_from_returns", "lanczos"})

_PROMPT: "contextvars.ContextVar[Optional[PromptCtx]]" = contextvars.ContextVar("c2c_precision_prompt", default=None)
_NODE: "contextvars.ContextVar[Optional[NodeCtx]]" = contextvars.ContextVar("c2c_precision_node", default=None)
_IN_H3: "contextvars.ContextVar[bool]" = contextvars.ContextVar("c2c_precision_in_h3", default=False)
# L9.605 S6 r4: True for the whole of a prompt H1 saw, also when it started with the guard off (``_PROMPT`` is None then)
IN_PROMPT: "contextvars.ContextVar[bool]" = contextvars.ContextVar("c2c_precision_in_prompt", default=False)
# S4: >= 1 while a repair pass re-calls get_output_data (Tensor Inspector skips those calls, design 2.2.1)
PASS_INDEX: "contextvars.ContextVar[int]" = contextvars.ContextVar("c2c_precision_pass", default=0)

HOOKS: Dict[str, bool] = {"execute_async": False, "execute": False, "get_output_data": False,
                          "get_output_from_returns": False, "cache_salt": False, "lanczos": False}
_ORIG: Dict[str, Any] = {}
_STASH: Dict[Tuple[str, str], Dict[str, Any]] = {}
_LOGGED: set = set()


class PromptCtx:
    __slots__ = ("prompt_id", "snap", "overrides", "server")

    def __init__(self, prompt_id, snap, overrides, server):
        self.prompt_id, self.snap, self.overrides, self.server = prompt_id, snap, overrides, server


class NodeCtx:
    __slots__ = ("uid", "class_type", "display", "dynprompt", "reached", "src_hdr", "writer_note")

    def __init__(self, uid, class_type, display, dynprompt):
        self.uid, self.class_type, self.display, self.dynprompt = uid, class_type, display, dynprompt
        self.reached = False
        self.src_hdr = None        # L9.605 S6 r4: writer input provenance HDR (set in H3 before the node runs)
        self.writer_note = None    # L9.605 S6 r4: (encoded range, transformed) the writer reported (note_writer)


def node_reports(snap_mode: str) -> bool:
    """L9.605 S6 r4 (P5): whether the guard checks the node running now. Inside a prompt the H1 snapshot and the
    node's own mode decide - a prompt that started with the guard off stays off even if a config POST lands
    mid-prompt. ``snap_mode`` (the live snapshot's mode) is used only outside any prompt (a direct call)."""
    pctx = _PROMPT.get()
    if pctx is None:
        return False if IN_PROMPT.get() else snap_mode != "off"
    if not pctx.snap.get("ioAdvisor", True):
        return False
    nctx = _NODE.get()
    if nctx is not None:
        return _node_mode(pctx, nctx.uid) != "off"
    if HOOKS["execute"]:
        return False               # H2 is installed and gave this node no context: its mode is off
    return pctx.snap.get("effective_mode", "off") != "off"


def writer_src_hdr() -> Optional[bool]:
    """Provenance HDR of the writer running now (design 2.6: provenance first), or None: no guard context, or the
    node already reported its master encode (a second encode, e.g. the review copy, is judged on its data only)."""
    nctx = _NODE.get()
    if nctx is None or nctx.writer_note is not None or nctx.src_hdr is None:
        return None
    return bool(nctx.src_hdr)


def note_writer(rng, transformed: bool) -> None:
    """L9.605 S6 r4: the writer (Save Video C2C) hands the guard the range its encoder received and whether its own
    output transform changed the values; the S3 advisor judges ``io_hdr_clamp`` from it with the same helper
    (``provenance.writer_hdr``). The first call per node wins (the master file, not the review copy)."""
    nctx = _NODE.get()
    if nctx is not None and nctx.writer_note is None:
        nctx.writer_note = (tuple(rng) if rng is not None else None, bool(transformed))


def _log_once(key: str, exc: BaseException) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        log.warning("[precision] guard error (%s), original result kept: %s: %s", key, type(exc).__name__, exc)


def workflow_id_of(extra_data: Any) -> Optional[str]:
    """L9.618 (contract v1.3.1): the root graph id the front end sends as ``extra_data.extra_pnginfo.workflow.id``
    (READ: frontend 1.53 api.queuePrompt puts the serialized workflow there; saved workflows carry a UUID ``id``).
    None when absent, not a string, empty, or longer than ``records.MAX_WORKFLOW_ID``."""
    try:
        wf = ((extra_data or {}).get("extra_pnginfo") or {}).get("workflow")
        wid = wf.get("id") if isinstance(wf, dict) else None
    except Exception:  # noqa: BLE001
        return None
    if isinstance(wid, str) and 0 < len(wid) <= records.MAX_WORKFLOW_ID:
        return wid
    return None


# ── per-node overrides from extra_data.extra_pnginfo.workflow (design 3.2) ──────────────────────────────────────
def parse_overrides(extra_data: Any) -> Dict[str, str]:
    """{api node id: off|detect|repair}. Top-level ``nodes[].id`` -> ``"<id>"``; subgraph definition nodes ->
    ``"<instance id>:<inner id>"`` (recursively). A property inside a definition applies to every instance."""
    out: Dict[str, str] = {}
    try:
        wf = ((extra_data or {}).get("extra_pnginfo") or {}).get("workflow")
        if not isinstance(wf, dict):
            return out
        defs = {}
        for sg in ((wf.get("definitions") or {}).get("subgraphs") or []):
            if isinstance(sg, dict) and sg.get("id") is not None:
                defs[str(sg["id"])] = sg.get("nodes") or []

        def walk(nodes, prefix, depth):
            for n in nodes or []:
                if not isinstance(n, dict) or n.get("id") is None:
                    continue
                nid = f"{prefix}{n['id']}"
                v = (n.get("properties") or {}).get("c2c_precision")
                if v in VALID_OVERRIDES:
                    out[nid] = v
                sub = defs.get(str(n.get("type")))
                if sub is not None and depth < 16:
                    walk(sub, nid + ":", depth + 1)
        walk(wf.get("nodes"), "", 0)
    except Exception as exc:  # noqa: BLE001
        _log_once("overrides", exc)
    return out


def _node_mode(pctx: PromptCtx, uid: str) -> str:
    m = None
    if pctx.overrides:
        # An override on a subgraph instance ("7") covers its contents ("7:3", "7:3:1"): nearest ancestor wins.
        key = str(uid)
        while m is None:
            m = pctx.overrides.get(key)
            if ":" not in key:
                break
            key = key.rsplit(":", 1)[0]
    if m is None:
        return pctx.snap["effective_mode"]
    if m == "repair" and not config.repair_available():
        return "detect"
    return m


def _send(pctx: PromptCtx, event: str, data: Dict[str, Any]) -> None:
    srv = pctx.server
    sid = getattr(srv, "client_id", None)
    if srv is None or sid is None:
        return
    try:
        srv.send_sync(event, data, sid)
    except Exception as exc:  # noqa: BLE001
        _log_once("send", exc)


# ── detection ─────────────────────────────────────────────────────────────────────────────────────────────────
def _input_side(class_type: str, img_in, vid_in, input_data_all) -> Tuple[Optional[Dict[str, Any]], list]:
    items = []
    for name in img_in:
        for e in detect.pick_elements((input_data_all or {}).get(name, [])):
            items.append(detect.stats(e, f"{class_type}|in:{name}"))
    vids = []
    for name in vid_in:
        vids.extend(detect.pick_elements((input_data_all or {}).get(name, [])))
    return detect.combine(items, "fine"), vids


def _send_to(srv, sid, event: str, data: Dict[str, Any]) -> None:
    if srv is None or sid is None:
        return
    try:
        srv.send_sync(event, data, sid)
    except Exception as exc:  # noqa: BLE001
        _log_once("send", exc)


def _io_verdict(pctx: PromptCtx, nctx: NodeCtx, cls, prompt_inputs, in_stats, src, in_hdr, info_out=None):
    """S3 L3 advisor verdict (reader / writer), or None. Honours ``ioAdvisor``. ``info_out``: writer format facts."""
    if not pctx.snap.get("ioAdvisor", True):
        return None
    if advisor.is_reader(nctx.class_type):
        return advisor.reader_verdict(nctx.class_type, src, nctx.uid)
    if advisor.is_writer(nctx.class_type):
        return advisor.writer_verdict(nctx.class_type, cls, prompt_inputs, in_stats, src, in_hdr, nctx.uid,
                                      info_out=info_out, enc=getattr(nctx, "writer_note", None))
    return None


def _analyse(pctx: PromptCtx, nctx: NodeCtx, outs, img_in, in_stats, vids, output, t_spent: float,
             cls=None, override: Optional[Dict[str, Any]] = None) -> None:
    t0 = time.perf_counter()
    items = []
    for i in outs:
        if isinstance(output, (list, tuple)) and i < len(output):
            for e in detect.pick_elements(output[i]):
                items.append(detect.stats(e, f"{nctx.class_type}|out:{i}"))
    out_stats = detect.combine(items, "8bit")
    writer = advisor.is_writer(nctx.class_type)
    if out_stats is None and not writer:
        return
    prompt_inputs = {}
    try:
        prompt_inputs = nctx.dynprompt.get_node(nctx.uid).get("inputs") or {} if nctx.dynprompt is not None else {}
    except Exception:  # noqa: BLE001
        prompt_inputs = {}
    late = False
    late_state = None
    if advisor.is_reader(nctx.class_type):
        # S3: probe the reader's source (<= PROBE_BUDGET_S, else reported late); an 8-bit reader OUTPUTS 8-bit
        late_state = {"added": False, "pending": None, "lock": threading.Lock()}
        srv = pctx.server
        sid = getattr(srv, "client_id", None)

        def on_late(probed, _st=late_state):
            with _st["lock"]:
                if not _st["added"]:
                    _st["pending"] = (probed,)
                    return
            _late_update(pctx, nctx, cls, in_stats, out_stats, probed, srv, sid)
        target = advisor.reader_target(nctx.class_type, prompt_inputs, cls)
        probed, _pms, late = advisor.probe_timed(target, on_late)
        src, out_prov = advisor.reader_provenance(nctx.class_type, probed)
        in_hdr = bool(src.get("hdr"))
    else:
        src = provenance.for_node(nctx.class_type, prompt_inputs, img_in, vids)
        in_hdr = bool(src.get("hdr")) or provenance.data_hdr((in_stats or {}).get("range"))
        out_prov = dict(src, hdr=in_hdr or provenance.data_hdr((out_stats or {}).get("range")))
    if out_stats is not None:
        v, sev, reason = records.verdict(in_stats, out_stats, src, in_hdr)
    else:
        v, sev, reason = "ok", "none", None
    msg = acts = None
    finfo: Dict[str, Any] = {}
    io = _io_verdict(pctx, nctx, cls, prompt_inputs, in_stats, src, in_hdr, finfo)
    if io is None and out_stats is None:
        return                                    # a writer whose format / widgets cannot be read: no record
    rec_out = out_stats
    if io is not None and writer and finfo:
        # L9.618 (c): a saver's out side is the written file, not its pass-through IMAGE output ("fine -> fine")
        rec_out = advisor.file_side(in_stats, finfo) or out_stats
    if io is not None and (io[0] != "ok" or out_stats is None):
        v, sev, reason, msg, acts = io
    rescue_info = plain = None
    if override is not None:                      # S4: the repair outcome (rescued / rescue_skipped / rescue_failed)
        v, sev, reason = override["verdict"], override["severity"], override["reason"]
        msg, acts = override["message"], override["actions"]
        rescue_info, plain = override.get("rescue"), override.get("plain_verdict")
    elif io is None and sev == "warn" and v in rescue.REPAIRABLE:
        hint = _repair_hint(pctx, nctx, prompt_inputs, in_hdr, cls)
        if hint:                                  # detect mode on an allow-listed node: offer "Try repair"
            reason, acts = "mode", [{"kind": "set_override", "value": "repair"}] + records.actions_for(v, sev)
        elif reason == "not_allowlisted" and rescue.entry_for(nctx.class_type) is not None:
            # r3 (r2 verifier nit 6): the class HAS recipes, none covers these settings / inputs (or it was vetoed).
            # L9.618 NIT-3: "vetoed" only when the strategy that WOULD run for these settings was vetoed
            sid = rescue.hint_strategy(nctx.class_type, prompt_inputs, in_hdr,
                                       str(pctx.snap.get("repairLevel", "balanced")))
            reason = "vetoed" if sid is not None and rescue.is_vetoed(nctx.class_type, sid) else "condition"
    source = dict(src, hdr=in_hdr)
    provenance.put(nctx.uid, nctx.class_type, out_prov)
    ms = t_spent + (time.perf_counter() - t0) * 1000.0
    rec = records.build(pctx.prompt_id, nctx.uid, nctx.display, nctx.class_type, v, sev, reason, in_stats,
                        rec_out, source, ms, pctx.snap["epoch"], message=msg, actions=acts, rescue=rescue_info,
                        plain_verdict=plain)
    records.add(rec)
    _send(pctx, "c2c.precision.node", rec)
    if late_state is not None and late:
        with late_state["lock"]:
            late_state["added"] = True
            pend = late_state["pending"]
        if pend is not None:
            _late_update(pctx, nctx, cls, in_stats, out_stats, pend[0], pctx.server,
                         getattr(pctx.server, "client_id", None))


def _repair_hint(pctx: PromptCtx, nctx: NodeCtx, prompt_inputs, in_hdr: bool, cls=None) -> bool:
    """Detect mode, warn verdict, allow-listed class with a recipe for these settings -> reason ``mode`` + action.
    L9.643: also an eligible class without a recipe while ``universal`` is on (unless the class is known not to gain)."""
    if not config.repair_available() or _node_mode(pctx, nctx.uid) != "detect":
        return False
    if rescue.entry_for(nctx.class_type) is None:
        if not pctx.snap.get("universal") or cls is None or universal.eligibility(nctx.class_type, cls) is not None:
            return False
        if universal.nondeterministic(nctx.class_type, cls):
            return False
        return any(not universal.dropped(nctx.class_type, cls, s) for s in (("R7",) if in_hdr else ("R5", "R3")))
    # L9.618 NIT-3: only the strategy these settings select counts (another vetoed recipe does not hide the hint,
    # and a vetoed matching one does)
    sid = rescue.hint_strategy(nctx.class_type, prompt_inputs, in_hdr, str(pctx.snap.get("repairLevel", "balanced")))
    return sid is not None and not rescue.is_vetoed(nctx.class_type, sid)


# ── S4 repair (design 2.2) ──────────────────────────────────────────────────────────────────────────────────────
class RepairPlan:
    __slots__ = ("entry", "refuse", "xs", "fp", "src", "in_hdr", "forced", "values", "input_data_all", "universal",
                 "cls")


def _repair_pre(pctx: PromptCtx, nctx: NodeCtx, cls, obj, input_data_all, img_in, in_stats, vids):
    """Gates that need no node call (2.2.2 gates 1-2, provenance). None = class not allow-listed (plain record).
    L9.643: a class that is not allow-listed gets a UNIVERSAL plan when ``universal`` is on and the class passes the
    static exclusions (universal.eligibility); without a deep source (and no per-node force) no plan is built."""
    entry, refuse = rescue.pre_gate(nctx.class_type, cls, obj, input_data_all, img_in)
    uni = False
    if entry is None:
        # a class marked side_effect keeps its plan: _repair_universal refuses it and the record names the reason
        if not pctx.snap.get("universal") or universal.eligibility(nctx.class_type, cls) not in (None, "side_effect"):
            return None
        uni, entry, refuse = True, universal.ENTRY, None
        if rescue._is_list(cls, input_data_all):
            refuse = "list"
        elif rescue._is_async(obj, cls):
            refuse = "async"
        elif not rescue.image_inputs(input_data_all, img_in):
            refuse = "condition"
    rp = RepairPlan()
    rp.entry, rp.refuse, rp.input_data_all = entry, refuse, input_data_all
    rp.universal, rp.cls = uni, cls
    rp.xs = rescue.image_inputs(input_data_all, img_in)
    rp.values = rescue.widget_values(input_data_all)
    prompt_inputs = {}
    try:
        prompt_inputs = (nctx.dynprompt.get_node(nctx.uid).get("inputs") or {}) if nctx.dynprompt is not None else {}
    except Exception:  # noqa: BLE001
        prompt_inputs = {}
    rp.src = provenance.for_node(nctx.class_type, prompt_inputs, img_in, vids)
    rp.in_hdr = bool(rp.src.get("hdr")) or provenance.data_hdr((in_stats or {}).get("range"))
    rp.forced = pctx.overrides.get(nctx.uid) == "repair" if pctx.overrides else False
    if not rp.forced and pctx.overrides:          # an override on the subgraph instance covers its inner nodes
        key = nctx.uid
        while ":" in key and not rp.forced:
            key = key.rsplit(":", 1)[0]
            rp.forced = pctx.overrides.get(key) == "repair"
    if uni and not rp.forced and not ((rp.src.get("bits") or 0) > 8 or rp.in_hdr):
        return None                               # L9.643 14.12: shallow source, no force -> plain record, no cost
    rp.fp = rescue.fingerprint(rp.xs) if (refuse is None and rp.xs) else {}
    return rp


def _cuda_sync() -> None:
    """L9.638: wait for queued CUDA work so pass 0 is timed with its kernels. MEASURED on gpu96 (CUDA, core 0.47):
    unsynchronised, pass 0 timed only the launch and its kernels landed in the next synchronising check, so ImageBlend
    4K learned 17.7-38x against a real on/off ratio of 5.8-6.1x. Only on a repair plan (the output check right after
    pass 0 synchronises anyway); never initialises CUDA."""
    try:
        import torch  # type: ignore
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        _log_once("cuda-sync", exc)


def _interrupt_types():
    try:
        import comfy.model_management as mm  # type: ignore
        return (mm.InterruptProcessingException,)
    except Exception:  # noqa: BLE001
        return ()


def _doc(anchor: str) -> Dict[str, Any]:
    return {"kind": "open_doc", "anchor": anchor}


async def _repair(pctx: PromptCtx, nctx: NodeCtx, plan, rp: RepairPlan, res, t0_s: float, call_orig,
                  t_det_s: float = 0.0):
    """Run gates 3-5, the strategy passes and the envelope. Returns (result, override or None). On any refusal or
    failure the ORIGINAL ``res`` object is returned unchanged. ``t_det_s`` (L9.638): the guard's time before pass 0
    (input check + repair pre-gates, H3's ``t_in``); it is part of the learned cost."""
    t_r0 = time.perf_counter()                     # L9.638: from here on everything except pass 0 is guard time
    _, outs, img_in, in_stats, vids, cls = plan
    output = res[0]
    p: Dict[int, Any] = {}
    for i in outs:
        if isinstance(output, (list, tuple)) and i < len(output) and isinstance(output[i], list) \
                and len(output[i]) == 1 and detect.is_image_tensor(output[i][0]):
            p[i] = output[i][0]
    if not p:
        return res, None
    ct = nctx.class_type
    t_c = time.perf_counter()
    out0 = detect.combine([detect.stats(t, f"{ct}|out:{i}") for i, t in p.items()], "8bit")
    t_chk = time.perf_counter() - t_c              # L9.638: the output check; H3 runs it once more after the repair
    if out0 is None:
        return res, None
    v0, sev0, _r0 = records.verdict(in_stats, out0, rp.src, rp.in_hdr)
    if v0 not in rescue.REPAIRABLE:
        return res, None                           # nothing lost in pass 0: plain record, no repair

    def skip(reason, msg=None, acts=None):
        a = list(acts or []) + [_doc("rescue_skipped")]
        return res, {"verdict": "rescue_skipped", "severity": sev0, "reason": reason,
                     "message": msg or rescue.skip_message(reason), "actions": a, "rescue": None,
                     "plain_verdict": v0}

    if len(res) > 1 and res[1]:
        return skip("ui_output")                   # r1 L7: a node with a UI / preview output is never re-run
    if rp.refuse:
        return skip(rp.refuse)
    deep = (rp.src.get("bits") or 0) > 8 or rp.in_hdr
    if not rp.forced and not deep:                 # gate 3: a global repair never runs on 8-bit / generated sources
        r = _shallow_reason(rp.src)
        return skip(r, acts=[{"kind": "set_override", "value": "repair"}] if r != "input_8bit" else None)
    if not rescue.unchanged(rp.xs, rp.fp):
        return skip("impure")                      # pass 0 changed its own input: a re-run would see other data
    if getattr(rp, "universal", False):            # L9.643: a class without a recipe
        return await _repair_universal(pctx, nctx, rp, res, p, v0, skip, t0_s, t_r0, t_chk, t_det_s, call_orig)
    snap = pctx.snap
    row, why = rescue.select(rp.entry, rp.values, rp.in_hdr, bool(snap.get("hdrRescue", True)))
    if row is None:
        if why == "hdr_rescue_off":                # r1 L3: its own reason code
            return skip("hdr_rescue_off", acts=[{"kind": "set_setting", "id": "c2c.precision.hdrRescue",
                                                 "value": True}])
        return skip(why)
    sid, n, ckey = rescue.resolve(row.sid, str(snap.get("repairLevel", "balanced")))
    if rescue.is_vetoed(ct, sid):                  # r2 M-1: only THIS strategy failed earlier; the others still run
        return skip("vetoed")
    if sid in ("R1", "R2", "R3", "R5") and not rp.in_hdr and rescue.on_8bit_grid(rp.xs):
        # r1 M1: the image data is ON the 8-bit grid (whatever the provenance or a per-node override says): measured,
        # no shipped level beats plain on such a source, so nothing is changed
        return skip("input_8bit")
    out_dt = {p[i].dtype for i in p}
    if sid in ("R1", "R2", "R3", "R5") and min(rescue.carrier_bits(dt) for dt in out_dt) <= 8.0:
        return skip("carrier")                     # r1 L1: a bf16 output cannot hold the recovered bits
    n_slices = 0
    if sid == "R4":
        _lo, hi = rescue._full_range(rp.xs.values())
        n_slices = min(rescue.MAX_SLICES, int(math.ceil(hi))) if hi > 1.0 else 1
    calls = rescue.calls_for(sid, n, rp.entry, n_slices)
    r5k = rescue.r5_key(ct, rp.values, rp.xs) if sid == "R5" else None
    if sid == "R5" and rescue.r5_cached(r5k):
        calls = 1                                  # L9.634: a cached probe LUT = no probe calls (only pass 0 + apply)
    max_x = float(snap.get("maxCostX", 6) or 6)
    # L9.634: the gate uses max(prior, learned) per (class, strategy, device type). The prior is the static CPU number
    # (r1 M3, unchanged on CPU) or the measured device prior; a learned value comes only from an earlier FINISHED
    # repair in this process (a clock glitch above rescue.LEARN_MAX_X is never learned)
    dev = rescue.device_type(rp.xs)
    ov_x, basis = rescue.gate_overhead(ct, sid, rp.entry, dev)
    est = rescue.estimate_with(ov_x, calls)
    # r2 L-2: the largest number of calls whose estimate fits the limit (R7 retries only within it)
    budget = max(calls, rescue.max_calls_for(sid, n, rp.entry, n_slices))
    while budget > calls and rescue.estimate_with(ov_x, budget) > max_x + 1e-9:
        budget -= 1
    if est > max_x + 1e-9:
        acts = []
        need = int(math.ceil(est))
        if need <= 32:
            acts.append({"kind": "set_setting", "id": "c2c.precision.maxCostX", "value": need})
        return skip("cost", rescue.skip_message("cost", est, max_x, basis), acts)
    mem = rescue.memory_gate(ct, sid, rp.xs, list(p.values()))
    if mem:
        return skip(mem)

    k_pass = [0]

    async def call(new_imgs):
        ida = dict(rp.input_data_all)
        for name, t in new_imgs.items():
            ida[name] = [t]
        k_pass[0] += 1
        tok = PASS_INDEX.set(k_pass[0])
        try:
            r = await call_orig(ida)
        finally:
            PASS_INDEX.reset(tok)
        out, ui, hs, pend = r
        if pend or hs:
            raise rescue.RescueFailed("pending", "a repair pass returned a pending task or a subgraph")
        got = {}
        for i in p:
            v = out[i] if i < len(out) else None
            got[i] = v[0] if isinstance(v, list) and len(v) == 1 else None
        return got

    t1 = time.perf_counter()
    failed = None
    try:
        rep, ncalls = await rescue.run(sid, n, rp.entry, rp.xs, p, call, max_calls=budget,
                                       r5_key=r5k)
    except _interrupt_types():
        raise                                        # Stop / interrupt: never swallowed
    except rescue.RescueSkip as exc:                 # r1 M2: input outside the recipe (flat): no veto
        if exc.reason == "cost":                     # r3: the R7 retry does not fit maxCostX -> cost skip, no veto
            est_max = rescue.estimate_with(ov_x, rescue.max_calls_for(sid, n, rp.entry, n_slices))
            need = int(math.ceil(est_max))
            acts = [{"kind": "set_setting", "id": "c2c.precision.maxCostX", "value": need}] if need <= 32 else []
            return skip("cost", rescue.skip_message("cost", est_max, max_x, basis), acts)
        return skip(exc.reason)
    except rescue.RescueFailed as exc:
        rep, ncalls, failed = None, k_pass[0] + 1, exc
    except Exception as exc:  # noqa: BLE001 - a pass raised: plain result kept
        _log_once(f"repair:{ct}", exc)
        return skip("error")
    t_rep = time.perf_counter() - t1
    # ceiling (r1 M1): the number measured for THIS kind of source; null when that was never measured
    if deep:
        ceiling = rp.entry.ceiling.get(ckey)
    elif (rp.src.get("bits") or 0) == 8:
        ceiling = rp.entry.ceiling_8bit.get(ckey)
    else:
        ceiling = None                               # unknown / generated source: never measured
    # r2 L-2: cost_x is the static estimate for the calls that REALLY ran (an R7 headroom retry counts)
    info = {"strategy": sid, "calls": int(ncalls), "cost_x": rescue.estimate_cost(ct, ckey, int(ncalls), rp.entry),
            "ceiling_bits": ceiling,
            "envelope_violations": None, "envelope_check": None, "ms": round(t_rep * 1000.0, 3)}
    if sid == "R3":
        info["n"] = n
    # L9.634 (appended, optional): the gate's estimate and its basis; the measured fields are filled in by _learn
    info.update({"cost_x_gate": rescue.estimate_with(ov_x, int(ncalls)), "cost_basis": basis, "device": dev,
                 "cost_x_measured": None, "cost_note": None})
    # L9.638 (appended, optional, contract v1.3.4): guard detection time inside cost_x_measured, ms
    info["cost_detect_ms"] = None

    def _learn():
        """Record the REAL on/off multiplier for the next decision (L9.638): (guard time + pass 0) / pass 0, where the
        guard time = the input check before pass 0 (``t_det_s``) + the pass-0 output check and gates + the repair
        passes + the envelope + the final output check of the returned image (H3 ``_analyse``, which runs after this;
        counted as the measured pass-0 output check ``t_chk``: the same statistics on an output of the same shape)."""
        try:
            det = max(0.0, float(t_det_s or 0.0)) + (t1 - t_r0) + t_chk
            mx = rescue.measured_cost(t0_s, det + (time.perf_counter() - t1))
            if mx is None:
                return
            info["cost_x_measured"] = round(mx, 2)
            info["cost_detect_ms"] = round(det * 1000.0, 3)
            rescue.learn(ct, sid, dev, int(ncalls), mx)
            if mx > max_x + 1e-9:
                info["cost_note"] = (f"This repair took {mx:.1f}x this node's time, above the {max_x:g}x limit; "
                                     f"the next run of this node type on {dev} is checked against the measured cost.")
        except Exception as exc:  # noqa: BLE001 - learning never changes the result
            _log_once(f"learn:{ct}", exc)
    if failed is not None:                           # r1 L2: a non-envelope failure has its own reason
        rescue.veto(ct, sid)
        _learn()
        log.info("[precision] repair %s on %s failed (%s): %s", sid, ct, failed.reason, failed)
        return res, {"verdict": "rescue_failed", "severity": "warn", "reason": failed.reason,
                     "message": rescue.failed_message(failed.reason), "actions": [_doc("rescue_failed")],
                     "rescue": info, "plain_verdict": v0}
    # r1 L1: cast to the plain output dtype FIRST; the envelope and the ceiling are about what is really returned.
    # S8 (gpu96): and to the plain output's DEVICE - R5 interpolates on the input's device, so a CUDA input into a
    # node that returns a CPU tensor (LayerStyle tensor2pil / pil2tensor, e.g. under --gpu-only) made the envelope
    # raise "Expected all tensors to be on the same device" and the repair was silently dropped (measured)
    cast = {i: rep[i].to(device=p[i].device, dtype=p[i].dtype) for i in p}
    eb = rescue.env_bias(sid, rp.entry)
    viol = 0
    vmax = 1.0
    tiers = []
    for i in p:
        tier, vi, _hard, _mx = rescue.envelope_check(p[i], cast[i], eb, f"{ct}|env:{i}")
        tiers.append(tier)
        viol += vi
        try:
            vmax = max(vmax, float(cast[i].float().abs().max()))
        except Exception:  # noqa: BLE001
            pass
    info["envelope_violations"] = viol
    # r3 (verifier r2 finding 2): ok / marginal / clear. A clear failure vetoes the strategy at once; a marginal one
    # keeps pass 0 and vetoes only when it repeats (rescue.ENV_MARGINAL_VETO); a few outliers are accepted
    info["envelope_check"] = "clear" if "clear" in tiers else ("marginal" if "marginal" in tiers else "ok")
    _learn()
    if info["envelope_check"] != "ok":
        if info["envelope_check"] == "clear":
            rescue.veto(ct, sid)
        else:
            rescue.note_marginal(ct, sid)
        return res, {"verdict": "rescue_failed", "severity": "warn", "reason": "envelope",
                     "message": rescue.failed_message("envelope"), "actions": [_doc("rescue_failed")],
                     "rescue": info, "plain_verdict": v0}
    rescue.note_good(ct, sid)                        # L9.618 NIT-4: 8 in a row clear this strategy's marginal count
    if ceiling is not None:
        reach = min(rescue.carrier_bits(dt, vmax) for dt in out_dt)
        info["ceiling_bits"] = min(float(ceiling), reach)
    new_out = list(output)
    for i, t in cast.items():
        new_out[i] = [t]
    new_res = (new_out,) + tuple(res[1:])
    return new_res, {"verdict": "rescued", "severity": "info", "reason": None,
                     "message": rescue.rescued_message(sid, info["ceiling_bits"], info["cost_x_gate"]),
                     "actions": [_doc("rescued")],
                     "rescue": info, "plain_verdict": v0}


async def _repair_universal(pctx: PromptCtx, nctx: NodeCtx, rp: RepairPlan, res, p, v0, skip, t0_s: float,
                            t_r0: float, t_chk: float, t_det_s: float, call_orig):
    """L9.643 universal repair (design 14.4-14.7): a class with no recipe. Gates: pass-0 ceiling, 8-bit grid, carrier,
    class state (nondeterministic / dropped strategies), cost (universal prior or learned), memory; then the replay
    (until qualified), the strategy passes, the envelope (bias 0 after the mean match) and the gain. Any refusal or
    failure returns the ORIGINAL ``res``."""
    ct, cls, snap = nctx.class_type, rp.cls, pctx.snap
    output = res[0]
    level = str(snap.get("repairLevel", "balanced"))
    if universal.side_effect(ct, cls):
        return skip("side_effect")
    if t0_s > universal.U_PASS0_MAX_S:
        return skip("slow")
    if universal.nondeterministic(ct, cls):
        return skip("nondeterministic")
    if rp.in_hdr and not bool(snap.get("hdrRescue", True)):
        return skip("hdr_rescue_off", acts=[{"kind": "set_setting", "id": "c2c.precision.hdrRescue", "value": True}])
    if not rp.in_hdr and rescue.on_8bit_grid(rp.xs):
        return skip("input_8bit")
    out_dt = {p[i].dtype for i in p}
    if not rp.in_hdr and min(rescue.carrier_bits(dt) for dt in out_dt) <= 8.0:
        return skip("carrier")
    cands = [s for s in universal.candidates(rp.xs, p, rp.in_hdr) if not universal.dropped(ct, cls, s)]
    if not cands:
        return skip("vetoed")
    sid = cands[0]
    n = universal.resolve(sid, level)
    replay = not universal.qualified(ct, cls, sid)
    r5k = rescue.r5_key(ct, rp.values, rp.xs) if sid == "R5" else None
    calls = universal.calls_for(sid, n, rescue.r5_cached(r5k)) + (1 if replay else 0)
    max_x = float(snap.get("maxCostX", 6) or 6)
    dev = rescue.device_type(rp.xs)
    ov_x, basis = universal.gate_overhead(ct, sid, dev)
    est = rescue.estimate_with(ov_x, calls)
    budget = calls + (1 if sid == "R7" else 0)       # R7 may retry once within the limit
    free = universal.cost_free(t0_s, ov_x, budget)   # L9.643 14.4: a sub-0.25 s repair is never refused on the ratio
    while not free and budget > calls and rescue.estimate_with(ov_x, budget) > max_x + 1e-9:
        budget -= 1
    if est > max_x + 1e-9 and not free:
        need = int(math.ceil(est))
        acts = [{"kind": "set_setting", "id": "c2c.precision.maxCostX", "value": need}] if need <= 32 else []
        return skip("cost", rescue.skip_message("cost", est, max_x, basis), acts)
    mem = rescue.memory_gate(ct, sid, rp.xs, list(p.values()))
    if mem:
        return skip(mem)

    k_pass = [0]

    async def call(new_imgs):
        ida = dict(rp.input_data_all)
        for name, t in new_imgs.items():
            ida[name] = [t]
        k_pass[0] += 1
        tok = PASS_INDEX.set(k_pass[0])
        try:
            with universal.watch() as wk:
                r = await call_orig(ida)
        finally:
            PASS_INDEX.reset(tok)
        if wk.events:
            universal.mark_side_effect(ct, cls, wk.events)
            raise rescue.RescueFailed("side_effect", "a repair pass wrote a file / used the network")
        out, ui, hs, pend = r
        if pend or hs:
            raise rescue.RescueFailed("pending", "a repair pass returned a pending task or a subgraph")
        got = {}
        for i in p:
            v = out[i] if i < len(out) else None
            got[i] = v[0] if isinstance(v, list) and len(v) == 1 else None
        return got

    info = {"strategy": sid, "calls": None, "cost_x": None, "ceiling_bits": None, "envelope_violations": None,
            "envelope_check": None, "ms": None, "cost_x_gate": None, "cost_basis": basis, "device": dev,
            "cost_x_measured": None, "cost_note": None, "cost_detect_ms": None,
            # L9.643 (appended, optional, contract v1.3.5)
            "universal": True, "gain": None, "shift_lsb": None, "replay": None, "qualified": not replay}
    if sid == "R3":
        info["n"] = n
    t1 = time.perf_counter()

    def _learn(ncalls):
        try:
            det = max(0.0, float(t_det_s or 0.0)) + (t1 - t_r0) + t_chk
            mx = rescue.measured_cost(t0_s, det + (time.perf_counter() - t1))
            if mx is None:
                return
            info["cost_x_measured"] = round(mx, 2)
            info["cost_detect_ms"] = round(det * 1000.0, 3)
            rescue.learn(ct, sid, dev, int(ncalls), mx)
            if mx > max_x + 1e-9:
                info["cost_note"] = (f"This repair took {mx:.1f}x this node's time, above the {max_x:g}x limit; "
                                     f"the next run of this node type on {dev} is checked against the measured cost.")
        except Exception as exc:  # noqa: BLE001 - learning never changes the result
            _log_once(f"learn:{ct}", exc)

    def failed(reason, ncalls):
        info["calls"] = int(ncalls)
        info["cost_x"] = info["cost_x_gate"] = rescue.estimate_with(ov_x, int(ncalls))
        info["ms"] = round((time.perf_counter() - t1) * 1000.0, 3)
        _learn(ncalls)
        return res, {"verdict": "rescue_failed", "severity": "warn", "reason": reason,
                     "message": rescue.failed_message(reason), "actions": [_doc("rescue_failed")],
                     "rescue": info, "plain_verdict": v0}

    try:
        if replay:
            o = await call({})
            same = universal.replay_same(p, o, f"{ct}|replay")
            info["replay"] = "ok" if same else "mismatch"
            del o
            if not same:
                universal.mark_nondeterministic(ct, cls)
                log.info("[precision] universal: %s gave another result on the same input: never re-run", ct)
                return failed("nondeterministic", 2)
        rep, ncalls, extra = await universal.run(sid, n, ct, rp.values, rp.xs, p, call,
                                                 max_calls=budget - (1 if replay else 0))
        ncalls = int(ncalls) + (1 if replay else 0)
    except _interrupt_types():
        raise
    except rescue.RescueSkip as exc:
        if exc.reason == "cost":
            need = int(math.ceil(rescue.estimate_with(ov_x, calls + 1)))
            acts = [{"kind": "set_setting", "id": "c2c.precision.maxCostX", "value": need}] if need <= 32 else []
            return skip("cost", rescue.skip_message("cost", rescue.estimate_with(ov_x, calls + 1), max_x, basis),
                        acts)
        return skip(exc.reason)
    except rescue.RescueFailed as exc:
        if exc.reason == "not_pointwise":            # R5 probe: a spatial op -> R5 dropped, R3 next run (no record noise)
            universal.veto(ct, cls, sid)
            return skip("condition")
        universal.veto(ct, cls, sid)
        log.info("[precision] universal repair %s on %s failed (%s): %s", sid, ct, exc.reason, exc)
        return failed(exc.reason, k_pass[0] + 1)
    except Exception as exc:  # noqa: BLE001 - a pass raised: plain result kept
        _log_once(f"repair:{ct}", exc)
        return skip("error")
    if not rescue.unchanged(rp.xs, rp.fp):
        return skip("impure")                        # a repair pass changed the node's input in place
    info["calls"] = ncalls
    info["cost_x"] = rescue.estimate_with(ov_x, ncalls)
    info["cost_x_gate"] = info["cost_x"]
    info["ms"] = round((time.perf_counter() - t1) * 1000.0, 3)
    info["gain"], info["shift_lsb"] = extra.get("gain"), extra.get("shift_lsb")
    cast = {i: rep[i].to(device=p[i].device, dtype=p[i].dtype) for i in p}
    viol, tiers = 0, []
    for i in p:
        tier, vi, _hard, _mx = rescue.envelope_check(p[i], cast[i], 0.0, f"{ct}|env:{i}")
        tiers.append(tier)
        viol += vi
    if not universal.shift_ok(extra):
        tiers.append("clear")
    info["envelope_violations"] = viol
    info["envelope_check"] = "clear" if "clear" in tiers else ("marginal" if "marginal" in tiers else "ok")
    _learn(ncalls)
    if info["envelope_check"] != "ok":
        if info["envelope_check"] == "clear":
            universal.veto(ct, cls, sid)
        else:
            universal.note_marginal(ct, cls, sid)
        return res, {"verdict": "rescue_failed", "severity": "warn", "reason": "envelope",
                     "message": rescue.failed_message("envelope"), "actions": [_doc("rescue_failed")],
                     "rescue": info, "plain_verdict": v0}
    if float(info["gain"] or 0.0) < universal.U_GAIN_MIN:
        universal.note_no_gain(ct, cls, sid)
        return skip("no_gain")
    info["qualified"] = universal.note_good(ct, cls, sid)
    new_out = list(output)
    for i, t in cast.items():
        new_out[i] = [t]
    new_res = (new_out,) + tuple(res[1:])
    return new_res, {"verdict": "rescued", "severity": "info", "reason": None,
                     "message": rescue.rescued_message(sid, None, info["cost_x_gate"]),
                     "actions": [_doc("rescued")], "rescue": info, "plain_verdict": v0}


def _shallow_reason(src: Dict[str, Any]) -> str:
    """Why a GLOBAL repair does not run on a source that is not deeper than 8 bits (r2 L-6): ``input_8bit`` only for a
    known 8-bit source, ``input_generated`` for an image made in the graph, else ``source_unknown``."""
    kind = src.get("kind") or "unknown"
    bits = src.get("bits")
    if bits is not None and bits <= 8:
        return "input_8bit"
    if kind == "generated":
        return "input_generated"
    return "source_unknown"


def _override_record(pctx: PromptCtx, nctx: NodeCtx, plan, override: Dict[str, Any], rp=None, output=None) -> None:
    """Rescued / rescue_skipped / rescue_failed record when ``_analyse`` raised after the repair decision (r1 L5).
    r2 L-3: it carries the real source (kind / bits / hdr), the output range / grid, stores provenance, and never shows
    a ceiling for an unknown source."""
    try:
        in_stats = plan[3] if plan is not None and len(plan) > 3 else None
        outs = plan[1] if plan is not None and len(plan) > 1 else ()
        src = dict(rp.src, hdr=bool(rp.in_hdr)) if rp is not None and isinstance(getattr(rp, "src", None), dict) \
            else dict(provenance.UNKNOWN)
        out_stats = None
        try:
            items = []
            for i in outs:
                if isinstance(output, (list, tuple)) and i < len(output):
                    for e in detect.pick_elements(output[i]):
                        items.append(detect.stats(e, f"{nctx.class_type}|out:{i}"))
            out_stats = detect.combine(items, "8bit")
        except Exception as exc:  # noqa: BLE001
            _log_once(f"H3-override-out:{nctx.class_type}", exc)
        try:
            provenance.put(nctx.uid, nctx.class_type,
                           dict(src, hdr=bool(src.get("hdr")) or provenance.data_hdr((out_stats or {}).get("range"))))
        except Exception as exc:  # noqa: BLE001
            _log_once(f"H3-override-prov:{nctx.class_type}", exc)
        info = dict(override["rescue"]) if override.get("rescue") else None
        msg = override["message"]
        if info is not None and (src.get("kind") or "unknown") == "unknown" and info.get("ceiling_bits") is not None:
            info["ceiling_bits"] = None              # never measured for an unknown source: not claimed
            if override["verdict"] == "rescued":
                cx = info.get("cost_x_gate") or info.get("cost_x") or 0.0
                msg = rescue.rescued_message(info["strategy"], None, float(cx))
        rec = records.build(pctx.prompt_id, nctx.uid, nctx.display, nctx.class_type, override["verdict"],
                            override["severity"], override["reason"], in_stats, out_stats, src, 0.0,
                            pctx.snap["epoch"], message=msg, actions=override["actions"],
                            rescue=info, plain_verdict=override.get("plain_verdict"))
        records.add(rec)
        _send(pctx, "c2c.precision.node", rec)
    except Exception as exc:  # noqa: BLE001
        _log_once(f"H3-override:{nctx.class_type}", exc)


def _late_update(pctx: PromptCtx, nctx: NodeCtx, cls, in_stats, out_stats, probed, srv, sid) -> None:
    """A reader's probe finished after the 20 ms budget: update provenance and the stored record, re-send the node
    event with ``late:true`` (probe thread; the records store and the LRU are lock-protected)."""
    try:
        src, out_prov = advisor.reader_provenance(nctx.class_type, probed)
        provenance.put(nctx.uid, nctx.class_type, out_prov)
        in_hdr = bool(src.get("hdr"))
        if out_stats is not None:
            v, sev, reason = records.verdict(in_stats, out_stats, src, in_hdr)
        else:
            v, sev, reason = "ok", "none", None
        msg = acts = None
        io = _io_verdict(pctx, nctx, cls, {}, in_stats, src, in_hdr)
        if io is not None and io[0] != "ok":
            v, sev, reason, msg, acts = io
        rec = records.build(pctx.prompt_id, nctx.uid, nctx.display, nctx.class_type, v, sev, reason, in_stats,
                            out_stats, dict(src, hdr=in_hdr), 0.0, pctx.snap["epoch"], message=msg, actions=acts)
        rec["late"] = True
        records.replace(rec)
        _send_to(srv, sid, "c2c.precision.node", rec)
    except Exception as exc:  # noqa: BLE001
        _log_once(f"late:{nctx.class_type}", exc)


def _by_design(pctx: PromptCtx, nctx: NodeCtx) -> None:
    rec = records.build(pctx.prompt_id, nctx.uid, nctx.display, nctx.class_type, "by_design", "none", None,
                        None, None, provenance.get(nctx.uid), 0.0, pctx.snap["epoch"])
    records.add(rec)
    _send(pctx, "c2c.precision.node", rec)


def _cls_of(obj):
    return obj if isinstance(obj, type) else type(obj)


# ── wrappers ──────────────────────────────────────────────────────────────────────────────────────────────────
def _make_h1(orig):
    sig = inspect.signature(inspect.unwrap(orig))

    @functools.wraps(orig, updated=())
    async def execute_async(*args, **kwargs):
        pctx = None
        lz = False
        try:
            b = sig.bind_partial(*args, **kwargs)
            self_ = b.arguments.get("self")
            prompt = b.arguments.get("prompt")
            prompt_id = b.arguments.get("prompt_id")
            extra = b.arguments.get("extra_data") or {}
            snap = config.snapshot()
            lz = bool(snap.get("lanczosFloat")) and HOOKS["lanczos"]   # S5: per-prompt, independent of mode
            ov = parse_overrides(extra)
            if snap["effective_mode"] != "off" or any(v != "off" for v in ov.values()):
                pctx = PromptCtx(str(prompt_id), snap, ov, getattr(self_, "server", None))
                records.begin(pctx.prompt_id, workflow_id_of(extra))
        except Exception as exc:  # noqa: BLE001
            _log_once("H1", exc)
            pctx = None
        tok = _PROMPT.set(pctx)
        tok_lz = lanczos_float.ACTIVE.set(lz)
        tok_in = IN_PROMPT.set(True)
        try:
            return await orig(*args, **kwargs)
        finally:
            IN_PROMPT.reset(tok_in)
            lanczos_float.ACTIVE.reset(tok_lz)
            _PROMPT.reset(tok)
            if pctx is not None:
                try:
                    for k in [k for k in _STASH if k[0] == pctx.prompt_id]:
                        _STASH.pop(k, None)          # an async node that never finished: dropped
                    _resend_cached(pctx, self_, prompt)
                    s = records.finish(pctx.prompt_id, pctx.snap["epoch"])
                    if s is not None:
                        _send(pctx, "c2c.precision.summary", s)
                except Exception as exc:  # noqa: BLE001
                    _log_once("H1-summary", exc)
    setattr(execute_async, MARK, True)
    return execute_async


def _resend_cached(pctx: PromptCtx, executor: Any, prompt: Any) -> None:
    """Nodes served from cache whose ``execute`` never ran (core lists them in its ``execution_cached`` message,
    ``execution.py:807`` in 0.46.3, ``:772`` in 0.39.0): re-send their last record with ``cached:true`` (design
    2.1.5). Nodes whose cache hit went through ``execute`` are re-sent by H2 already."""
    ids = []
    for ev, data in list(getattr(executor, "status_messages", None) or []):
        if ev == "execution_cached" and isinstance(data, dict):
            ids.extend(data.get("nodes") or [])
    if not ids or not isinstance(prompt, dict):
        return
    done = records.node_ids(pctx.prompt_id)
    for uid in ids:
        uid = str(uid)
        if uid in done or _node_mode(pctx, uid) == "off":
            continue
        ct = (prompt.get(uid) or {}).get("class_type")
        if not ct:
            continue
        # The cached path has no dynprompt here: a subgraph-expanded id "7:3" belongs to the badge of top-level node "7"
        # (contract 3/4: badges are keyed by display_node_id).
        rec = records.cached_copy(pctx.prompt_id, uid, uid.split(":", 1)[0], ct, pctx.snap["epoch"])
        if rec is not None:
            records.add(rec, remember=False)
            _send(pctx, "c2c.precision.node", rec)


def _arg(args, kwargs, i, name):
    if name in kwargs:
        return kwargs[name]
    return args[i] if len(args) > i else None


def _lanczos_allow(args, kwargs) -> bool:
    """S5 round 2: the executing node may get float lanczos only when H5 salts it (registry.lanczos_salt, the same
    static test on the same dynprompt node), so no unsalted node's cached output can depend on the flag."""
    try:
        dynprompt = _arg(args, kwargs, 1, "dynprompt")
        uid = _arg(args, kwargs, 3, "current_item")
        node = dynprompt.get_node(uid)
        return bool(registry.lanczos_salt(node.get("class_type"), node.get("inputs") or {}))
    except Exception as exc:  # noqa: BLE001
        _log_once("H2-lanczos", exc)
        return False


def _make_h2(orig):
    @functools.wraps(orig, updated=())
    async def execute(*args, **kwargs):
        tok_lz = lanczos_float.NODE_ALLOW.set(_lanczos_allow(args, kwargs)) if lanczos_float.ACTIVE.get() else None
        try:
            return await _execute(*args, **kwargs)
        finally:
            if tok_lz is not None:
                lanczos_float.NODE_ALLOW.reset(tok_lz)

    async def _execute(*args, **kwargs):
        pctx = _PROMPT.get()
        if pctx is None:
            return await orig(*args, **kwargs)
        nctx = None
        was_pending = True
        try:
            dynprompt = _arg(args, kwargs, 1, "dynprompt")
            uid = _arg(args, kwargs, 3, "current_item")
            if _node_mode(pctx, uid) != "off":
                psub = _arg(args, kwargs, 8, "pending_subgraph_results") or {}
                pasync = _arg(args, kwargs, 9, "pending_async_nodes") or {}
                was_pending = uid in psub or uid in pasync
                node = dynprompt.get_node(uid)
                # Contract 3: badges are keyed by the top-level node; a front-end-flattened subgraph id "7:3" and an
                # expanded id both map to "7" (same mapping as the cached path).
                display = str(dynprompt.get_display_node_id(uid)).split(":", 1)[0]
                nctx = NodeCtx(str(uid), node["class_type"], str(display), dynprompt)
        except Exception as exc:  # noqa: BLE001
            _log_once("H2", exc)
            nctx = None
        tok = _NODE.set(nctx)
        try:
            result = await orig(*args, **kwargs)
        finally:
            _NODE.reset(tok)
        if nctx is not None and not nctx.reached and not was_pending:
            try:
                status = result[0] if isinstance(result, tuple) and result else None
                if getattr(status, "name", status) == "SUCCESS":
                    rec = records.cached_copy(pctx.prompt_id, nctx.uid, nctx.display, nctx.class_type,
                                              pctx.snap["epoch"])
                    if rec is not None:
                        records.add(rec, remember=False)
                        _send(pctx, "c2c.precision.node", rec)
            except Exception as exc:  # noqa: BLE001
                _log_once("H2-cached", exc)
        return result
    setattr(execute, MARK, True)
    return execute


def _make_h3(orig):
    @functools.wraps(orig, updated=())
    async def get_output_data(prompt_id, unique_id, obj, input_data_all, *args, **kwargs):
        pctx = _PROMPT.get()
        nctx = _NODE.get()
        if pctx is None or nctx is None or str(unique_id) != nctx.uid:
            if pctx is not None and nctx is None and HOOKS["execute"] is False:
                # H3 without H2 (design 2): detect only, no display id
                try:
                    cls = _cls_of(obj)
                    nctx = NodeCtx(str(unique_id), getattr(cls, "__name__", "?"), str(unique_id), None)
                    if _node_mode(pctx, unique_id) == "off":
                        nctx = None
                except Exception:  # noqa: BLE001
                    nctx = None
            if nctx is None or str(unique_id) != nctx.uid:
                return await orig(prompt_id, unique_id, obj, input_data_all, *args, **kwargs)
        nctx.reached = True
        plan = rplan = None
        t_in = 0.0
        try:
            t0 = time.perf_counter()
            cls = _cls_of(obj)
            outs, img_in, vid_in = detect.slots(cls)
            # S3: a writer on the I/O table is checked even without an IMAGE output (SaveImage, VHS Video Combine)
            io_writer = advisor.is_writer(nctx.class_type) and bool(pctx.snap.get("ioAdvisor", True))
            if outs or io_writer:
                kind = registry.classify(nctx.class_type, cls)
                if kind is not None:
                    plan = ("by_design",)
                else:
                    in_stats, vids = _input_side(nctx.class_type, img_in, vid_in, input_data_all)
                    plan = ("detect", outs, img_in, in_stats, vids, cls)
                    if io_writer and not advisor.is_reader(nctx.class_type):
                        _writer_provenance(nctx, img_in, vids)
                    if outs and HOOKS["cache_salt"] and _node_mode(pctx, nctx.uid) == "repair":
                        rplan = _repair_pre(pctx, nctx, cls, obj, input_data_all, img_in, in_stats, vids)
            t_in = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:  # noqa: BLE001
            _log_once(f"H3-in:{nctx.class_type}", exc)
            plan = rplan = None
        tok = _IN_H3.set(True)
        try:
            if rplan is not None:
                _cuda_sync()                         # L9.638: pass 0 timed with its GPU work, not only its launch
            t_p0 = time.perf_counter()
            if rplan is not None and getattr(rplan, "universal", False):
                with universal.watch() as w0:      # L9.643 14.3b: side effects seen in pass 0 -> never re-run
                    res = await orig(prompt_id, unique_id, obj, input_data_all, *args, **kwargs)
                if w0.events:
                    universal.mark_side_effect(nctx.class_type, rplan.cls, w0.events)
            else:
                res = await orig(prompt_id, unique_id, obj, input_data_all, *args, **kwargs)
            if rplan is not None:
                _cuda_sync()
            t_p0 = time.perf_counter() - t_p0
            override = None
            if plan is not None and rplan is not None:
                out_, ui_, hs_, pend_ = res
                if not pend_ and not hs_:
                    async def call_orig(ida):
                        return await orig(prompt_id, unique_id, obj, ida, *args, **kwargs)
                    try:
                        res, override = await _repair(pctx, nctx, plan, rplan, res, t_p0, call_orig,
                                                      t_det_s=t_in / 1000.0)
                    except _interrupt_types():
                        raise
                    except Exception as exc:  # noqa: BLE001 - the plain result is kept
                        _log_once(f"repair:{nctx.class_type}", exc)
                        override = None
        finally:
            _IN_H3.reset(tok)
        if plan is None:
            return res
        try:
            if plan[0] == "by_design":
                _by_design(pctx, nctx)
                return res
            output, _ui, has_subgraph, pending = res
            if pending:
                _STASH[(pctx.prompt_id, nctx.uid)] = {"plan": plan, "t": t_in}
            elif not has_subgraph:
                _, outs, img_in, in_stats, vids, cls_ = plan
                _analyse(pctx, nctx, outs, img_in, in_stats, vids, output, t_in, cls_, override=override)
        except Exception as exc:  # noqa: BLE001
            _log_once(f"H3:{nctx.class_type}", exc)
            if override is not None:                 # r1 L5: never a repaired output without its record
                _override_record(pctx, nctx, plan, override, rplan, res[0] if isinstance(res, tuple) else None)
        return res
    setattr(get_output_data, MARK, True)
    return get_output_data


def _writer_provenance(nctx: NodeCtx, img_in, vids) -> None:
    """L9.605 S6 r4: a writer's input provenance before it runs, so its own save warning can apply design 2.6
    (provenance first) like the advisor does after it (same ``provenance.for_node`` call as ``_analyse``)."""
    try:
        pi = nctx.dynprompt.get_node(nctx.uid).get("inputs") or {} if nctx.dynprompt is not None else {}
        nctx.src_hdr = bool(provenance.for_node(nctx.class_type, pi, img_in, vids).get("hdr"))
    except Exception as exc:  # noqa: BLE001
        _log_once(f"writer-prov:{nctx.class_type}", exc)


def _make_h4(orig):
    @functools.wraps(orig, updated=())
    def get_output_from_returns(return_values, obj, *args, **kwargs):
        res = orig(return_values, obj, *args, **kwargs)
        if _IN_H3.get():
            return res
        pctx = _PROMPT.get()
        nctx = _NODE.get()
        if pctx is None or nctx is None:
            return res
        nctx.reached = True
        try:
            st = _STASH.pop((pctx.prompt_id, nctx.uid), None)
            if st is not None:
                output, _ui, has_subgraph = res
                if not has_subgraph:
                    _, outs, img_in, in_stats, vids, cls_ = st["plan"]
                    _analyse(pctx, nctx, outs, img_in, in_stats, vids, output, st["t"], cls_)
        except Exception as exc:  # noqa: BLE001
            _log_once(f"H4:{nctx.class_type}", exc)
        return res
    setattr(get_output_from_returns, MARK, True)
    return get_output_from_returns


def _salt(pctx: PromptCtx, dynprompt, node_id):
    """Design 4.1: ``("__c2c_precision__", strategy ids, repairLevel, hdrRescue, maxCostX, registry_version)`` for a
    node whose output repair may change under this prompt's snapshot; None otherwise (detect / off never salt)."""
    if _node_mode(pctx, node_id) != "repair":
        return None
    if not dynprompt.has_node(node_id):
        return None
    node = dynprompt.get_node(node_id)
    ids = rescue.salt_strategies(node.get("class_type"), node.get("inputs") or {})
    if not ids and pctx.snap.get("universal") and universal.salt_ok(node.get("class_type")):
        ids = universal.SALT                       # L9.643 14.9: an eligible class without a recipe
    if not ids:
        return None
    s = pctx.snap
    return ("__c2c_precision__", ids, str(s.get("repairLevel")), bool(s.get("hdrRescue")),
            float(s.get("maxCostX") or 0), registry.REGISTRY_VERSION)


def _lanczos_salt(dynprompt, node_id):
    """S5 (design 2.4 / 4.1): ``("__c2c_precision__", "lanczosFloat", version)`` for a lanczos caller of the registry
    while this prompt runs with ``lanczosFloat`` on; None otherwise."""
    if not lanczos_float.ACTIVE.get() or not dynprompt.has_node(node_id):
        return None
    node = dynprompt.get_node(node_id)
    if not registry.lanczos_salt(node.get("class_type"), node.get("inputs") or {}):
        return None
    return ("__c2c_precision__", "lanczosFloat", lanczos_float.VERSION)


def _make_h5(orig):
    @functools.wraps(orig, updated=())
    async def get_immediate_node_signature(self, dynprompt, node_id, ancestor_order_mapping, *args, **kwargs):
        sig = await orig(self, dynprompt, node_id, ancestor_order_mapping, *args, **kwargs)
        pctx = _PROMPT.get()
        if pctx is None and not lanczos_float.ACTIVE.get():
            return sig
        if not isinstance(sig, list):
            return sig
        add = []
        try:
            if pctx is not None:
                salt = _salt(pctx, dynprompt, node_id)
                if salt is not None:
                    add.append(salt)
        except Exception as exc:  # noqa: BLE001
            _log_once("H5", exc)
        try:
            lz = _lanczos_salt(dynprompt, node_id)
            if lz is not None:
                add.append(lz)
        except Exception as exc:  # noqa: BLE001
            _log_once("H5-lanczos", exc)
        return sig + add if add else sig
    setattr(get_immediate_node_signature, MARK, True)
    return get_immediate_node_signature


# ── install / uninstall ───────────────────────────────────────────────────────────────────────────────────────
def signature_ok(fn, expected, exact: bool = False, any_name=frozenset()) -> bool:
    try:
        params = tuple(inspect.signature(inspect.unwrap(fn)).parameters.values())
    except (TypeError, ValueError):
        return False
    names = tuple(p.name for p in params)
    if exact:
        return names == tuple(expected)
    if not any_name:
        return names[:len(expected)] == tuple(expected)
    if len(params) < len(expected):
        return False
    for i, want in enumerate(expected):
        p = params[i]
        if p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            return False
        if i not in any_name and p.name != want:
            return False
    return True


def _make_h6(orig):
    return lanczos_float.make_wrapper(orig, MARK)


def _targets():
    import execution as ex  # type: ignore
    pe = getattr(ex, "PromptExecutor", None)
    try:
        from comfy_execution import caching as _caching  # type: ignore
        ck = getattr(_caching, "CacheKeySetInputSignature", None)
    except Exception:  # noqa: BLE001
        ck = None
    try:
        import comfy.utils as _cu  # type: ignore
    except Exception:  # noqa: BLE001
        _cu = None
    return {
        "execute_async": (pe, "execute_async", _make_h1),
        "execute": (ex, "execute", _make_h2),
        "get_output_data": (ex, "get_output_data", _make_h3),
        "get_output_from_returns": (ex, "get_output_from_returns", _make_h4),
        "cache_salt": (ck, "get_immediate_node_signature", _make_h5),
        "lanczos": (_cu, "lanczos", _make_h6),
    }


def _sync_repair_flag() -> None:
    need = ("execute_async", "get_output_data", "cache_salt")
    config.set_repair_hooks(all(HOOKS[k] for k in need), missing=[k for k in need if not HOOKS[k]])
    need_lz = ("execute_async", "execute", "cache_salt", "lanczos")   # H2 sets the per-node gate
    config.set_lanczos_hooks(all(HOOKS[k] for k in need_lz), missing=[k for k in need_lz if not HOOKS[k]])


def install() -> Dict[str, bool]:
    """Install H1-H6 where the signature matches (H6 lanczos: exact signature). No-op under the kill switch. Idempotent."""
    if config.killed():
        log.info("[precision] C2C_PRECISION=0: Precision Guard not installed")
        return dict(HOOKS)
    try:
        targets = _targets()
    except Exception as exc:  # noqa: BLE001 - no core executor (outside ComfyUI)
        log.info("[precision] core execution module unavailable: %s", exc)
        return dict(HOOKS)
    for key, (owner, attr, make) in targets.items():
        try:
            if owner is None:
                continue
            cur = owner.__dict__.get(attr) if isinstance(owner, type) else getattr(owner, attr, None)
            if cur is None:
                log.warning("[precision] %s missing in core: hook %s skipped", attr, key)
                continue
            if getattr(cur, MARK, False):
                HOOKS[key] = True
                continue
            want_async = key not in SYNC
            if want_async != inspect.iscoroutinefunction(inspect.unwrap(cur)) \
                    or not signature_ok(cur, EXPECTED[key], exact=key in EXACT,
                                     any_name=ANY_NAME.get(key, frozenset())):
                log.warning("[precision] core %s signature changed: hook %s skipped", attr, key)
                continue
            _ORIG[key] = (owner, attr, cur)
            setattr(owner, attr, make(cur))
            HOOKS[key] = True
        except Exception as exc:  # noqa: BLE001
            _log_once(f"install:{key}", exc)
    _sync_repair_flag()
    log.info("[precision] hooks: %s", {k: v for k, v in HOOKS.items()})
    return dict(HOOKS)


def uninstall() -> None:
    """Restore an attribute only if its current value is the guard's own wrapper."""
    for key, (owner, attr, orig) in list(_ORIG.items()):
        cur = owner.__dict__.get(attr) if isinstance(owner, type) else getattr(owner, attr, None)
        if cur is not None and getattr(cur, MARK, False) and getattr(cur, "__wrapped__", None) is orig:
            setattr(owner, attr, orig)
            HOOKS[key] = False
            _ORIG.pop(key, None)
    _sync_repair_flag()
