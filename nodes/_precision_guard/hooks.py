"""L9.605 S1 - executor hooks H1-H4 (design section 2, 2.1.5). Detect only; every original result is returned
untouched (same objects). No class attribute of any node is ever replaced.

| Hook | Target (core 0.46.3 / 0.39.0, both READ) | Job |
|---|---|---|
| H1 | ``execution.PromptExecutor.execute_async`` | per-prompt config snapshot + per-node overrides (ContextVar) |
| H2 | ``execution.execute`` | per-node context; cached-node re-send (``cached:true``) |
| H3 | ``execution.get_output_data`` | detect (inputs sampled BEFORE the call: nodes may mutate inputs) |
| H4 | ``execution.get_output_from_returns`` | detect for async nodes that finish later (pending branch) |

S3 adds the L3 I/O advisor inside H3 (``advisor.py``: reader probes, writer checks, verified actions).
H5 (cache-key salt) and H6 (lanczos) belong to S4 / S5 and are not installed here.
Each hook is installed only if ``inspect.signature`` of the current target (following ``__wrapped__``) starts with the
parameter names the guard uses; otherwise it is skipped and ``hooks`` reports it. Every guard exception is caught,
logged once per class, and the executor sees the original result.
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import logging
import threading
import time
from typing import Any, Dict, Optional, Tuple

from . import advisor, config, detect, provenance, records, registry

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
}

_PROMPT: "contextvars.ContextVar[Optional[PromptCtx]]" = contextvars.ContextVar("c2c_precision_prompt", default=None)
_NODE: "contextvars.ContextVar[Optional[NodeCtx]]" = contextvars.ContextVar("c2c_precision_node", default=None)
_IN_H3: "contextvars.ContextVar[bool]" = contextvars.ContextVar("c2c_precision_in_h3", default=False)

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
    __slots__ = ("uid", "class_type", "display", "dynprompt", "reached")

    def __init__(self, uid, class_type, display, dynprompt):
        self.uid, self.class_type, self.display, self.dynprompt = uid, class_type, display, dynprompt
        self.reached = False


def _log_once(key: str, exc: BaseException) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        log.warning("[precision] guard error (%s), original result kept: %s: %s", key, type(exc).__name__, exc)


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
    if m == "repair" and not config.REPAIR_AVAILABLE:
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


def _io_verdict(pctx: PromptCtx, nctx: NodeCtx, cls, prompt_inputs, in_stats, src, in_hdr):
    """S3 L3 advisor verdict (reader / writer), or None. Honours ``ioAdvisor``."""
    if not pctx.snap.get("ioAdvisor", True):
        return None
    if advisor.is_reader(nctx.class_type):
        return advisor.reader_verdict(nctx.class_type, src, nctx.uid)
    if advisor.is_writer(nctx.class_type):
        return advisor.writer_verdict(nctx.class_type, cls, prompt_inputs, in_stats, src, in_hdr, nctx.uid)
    return None


def _analyse(pctx: PromptCtx, nctx: NodeCtx, outs, img_in, in_stats, vids, output, t_spent: float,
             cls=None) -> None:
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
    io = _io_verdict(pctx, nctx, cls, prompt_inputs, in_stats, src, in_hdr)
    if io is None and out_stats is None:
        return                                    # a writer whose format / widgets cannot be read: no record
    if io is not None and (io[0] != "ok" or out_stats is None):
        v, sev, reason, msg, acts = io
    source = dict(src, hdr=in_hdr)
    provenance.put(nctx.uid, nctx.class_type, out_prov)
    ms = t_spent + (time.perf_counter() - t0) * 1000.0
    rec = records.build(pctx.prompt_id, nctx.uid, nctx.display, nctx.class_type, v, sev, reason, in_stats,
                        out_stats, source, ms, pctx.snap["epoch"], message=msg, actions=acts)
    records.add(rec)
    _send(pctx, "c2c.precision.node", rec)
    if late_state is not None and late:
        with late_state["lock"]:
            late_state["added"] = True
            pend = late_state["pending"]
        if pend is not None:
            _late_update(pctx, nctx, cls, in_stats, out_stats, pend[0], pctx.server,
                         getattr(pctx.server, "client_id", None))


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
        try:
            b = sig.bind_partial(*args, **kwargs)
            self_ = b.arguments.get("self")
            prompt = b.arguments.get("prompt")
            prompt_id = b.arguments.get("prompt_id")
            extra = b.arguments.get("extra_data") or {}
            snap = config.snapshot()
            ov = parse_overrides(extra)
            if snap["effective_mode"] != "off" or any(v != "off" for v in ov.values()):
                pctx = PromptCtx(str(prompt_id), snap, ov, getattr(self_, "server", None))
                records.begin(pctx.prompt_id)
        except Exception as exc:  # noqa: BLE001
            _log_once("H1", exc)
            pctx = None
        tok = _PROMPT.set(pctx)
        try:
            return await orig(*args, **kwargs)
        finally:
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


def _make_h2(orig):
    @functools.wraps(orig, updated=())
    async def execute(*args, **kwargs):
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
        plan = None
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
            t_in = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:  # noqa: BLE001
            _log_once(f"H3-in:{nctx.class_type}", exc)
            plan = None
        tok = _IN_H3.set(True)
        try:
            res = await orig(prompt_id, unique_id, obj, input_data_all, *args, **kwargs)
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
                _analyse(pctx, nctx, outs, img_in, in_stats, vids, output, t_in, cls_)
        except Exception as exc:  # noqa: BLE001
            _log_once(f"H3:{nctx.class_type}", exc)
        return res
    setattr(get_output_data, MARK, True)
    return get_output_data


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


# ── install / uninstall ───────────────────────────────────────────────────────────────────────────────────────
def signature_ok(fn, expected) -> bool:
    try:
        names = tuple(inspect.signature(inspect.unwrap(fn)).parameters)
    except (TypeError, ValueError):
        return False
    return names[:len(expected)] == tuple(expected)


def _targets():
    import execution as ex  # type: ignore
    pe = getattr(ex, "PromptExecutor", None)
    return {
        "execute_async": (pe, "execute_async", _make_h1),
        "execute": (ex, "execute", _make_h2),
        "get_output_data": (ex, "get_output_data", _make_h3),
        "get_output_from_returns": (ex, "get_output_from_returns", _make_h4),
    }


def install() -> Dict[str, bool]:
    """Install H1-H4 where the signature matches. No-op under the kill switch. Idempotent."""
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
            cur = getattr(owner, attr, None)
            if cur is None:
                log.warning("[precision] %s missing in core: hook %s skipped", attr, key)
                continue
            if getattr(cur, MARK, False):
                HOOKS[key] = True
                continue
            want_async = key != "get_output_from_returns"
            if want_async != inspect.iscoroutinefunction(inspect.unwrap(cur)) \
                    or not signature_ok(cur, EXPECTED[key]):
                log.warning("[precision] core %s signature changed: hook %s skipped", attr, key)
                continue
            _ORIG[key] = (owner, attr, cur)
            setattr(owner, attr, make(cur))
            HOOKS[key] = True
        except Exception as exc:  # noqa: BLE001
            _log_once(f"install:{key}", exc)
    log.info("[precision] hooks: %s", {k: v for k, v in HOOKS.items()})
    return dict(HOOKS)


def uninstall() -> None:
    """Restore an attribute only if its current value is the guard's own wrapper."""
    for key, (owner, attr, orig) in list(_ORIG.items()):
        cur = getattr(owner, attr, None)
        if cur is not None and getattr(cur, MARK, False) and getattr(cur, "__wrapped__", None) is orig:
            setattr(owner, attr, orig)
            HOOKS[key] = False
            _ORIG.pop(key, None)
