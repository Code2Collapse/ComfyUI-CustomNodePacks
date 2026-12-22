"""C2C Farm job telemetry (L9.450 #16): per-job SLA, JSONL telemetry export, failure webhook.

Everything here is opt-in from C2C Farm Submit / Job History; with the new inputs at their defaults nothing in this
module runs.

- SLA: a job THIS submission spooled is cancelled on the farm when it is still not finished ``sla_minutes`` after
  submission (a reused job belongs to an earlier submission and is never cancelled from here).
- JSONL: one JSON line per finished job, appended to a file inside ComfyUI's output folder
  (``output/c2c_farm_telemetry/``). The line never holds the workflow, URLs, tokens or webhook secrets.
- Failure webhook: the id of an outbound endpoint registered in the C2C webhook settings
  (``/c2c/webhook/outbound/add``). The workflow stores only that id; URL and secret stay in the C2C webhook store /
  secrets vault. The URL is never written to a log line, the JSONL file or a node output.

What is measured, and how (say it, do not overstate it):
- ``remote_exec_s``: ``execution_start`` -> ``execution_success`` / ``execution_error`` timestamps of the backend's
  own ``/history`` status messages (ComfyUI ``PromptExecutor.add_message`` stamps them in ms).
- ``node_times_s``: per node, from the backend's ``executing`` websocket events as this client receives them
  (client-observed wall time; cached nodes send none). Absent without ``websocket-client``.
- ``vram_used_peak_gb``: the highest backend GPU memory in use seen by polling ``/system_stats`` every
  ``sample_s`` seconds while the job ran. A SAMPLED, backend-wide figure (other jobs on that backend count too).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import time

log = logging.getLogger("C2C.Farm.telemetry")

SUBDIR = "c2c_farm_telemetry"
WEBHOOK_EVENT = "farm_job_failed"
_GB = float(2 ** 30)
_write_lock = threading.Lock()


# ── paths ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _output_dir() -> str:
    import folder_paths  # ComfyUI; tests monkeypatch _output_dir
    return folder_paths.get_output_directory()


def resolve_jsonl_path(name: str, what: str = "telemetry_jsonl") -> str:
    """A file name / relative path inside output/c2c_farm_telemetry/, ending in .jsonl. Absolute paths and paths that
    leave that folder are refused (a workflow must not be able to write anywhere on the machine)."""
    name = (name or "").strip().strip('"').replace("\\", "/")
    if not name:
        raise ValueError(f"C2C Farm: {what} is empty.")
    if os.path.isabs(name) or name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        raise ValueError(f"C2C Farm: {what} must be a file name inside output/{SUBDIR}/ (for example "
                         f"'farm.jsonl'), not an absolute path: {name!r}.")
    if not name.lower().endswith(".jsonl"):
        raise ValueError(f"C2C Farm: {what} must end in .jsonl, got {name!r}.")
    base = os.path.realpath(os.path.join(_output_dir(), SUBDIR))
    path = os.path.realpath(os.path.join(base, name))
    if os.path.commonpath([base, path]) != base:
        raise ValueError(f"C2C Farm: {what} {name!r} leaves output/{SUBDIR}/; use a plain file name.")
    return path


def append_jsonl(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = json.dumps(record, sort_keys=True, default=str)
    with _write_lock, open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def write_jsonl(path: str, records: list) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _write_lock, open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    return len(records)


def read_jsonl(path: str) -> tuple[list, int]:
    """Records of a telemetry file and the number of unreadable lines (reported, never fatal)."""
    if not os.path.isfile(path):
        raise ValueError(f"C2C Job History: no telemetry file {os.path.basename(path)!r} in output/{SUBDIR}/ yet. "
                         f"It is written by C2C Farm Submit (telemetry_jsonl) when a job finishes.")
    out, bad = [], 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(r, dict):
                out.append(r)
            else:
                bad += 1
    return out, bad


# ── measurements ─────────────────────────────────────────────────────────────────────────────────────────────────────
def vram_used_gb(capacity: dict) -> float | None:
    """GPU memory in use on a backend (sum over its GPUs) from an adapter.capacity() entry; None when not reported."""
    used = []
    for g in (capacity or {}).get("gpus") or []:
        t, f = g.get("vram_total"), g.get("vram_free")
        if isinstance(t, (int, float)) and isinstance(f, (int, float)):
            used.append(max(0.0, float(t) - float(f)))
    return round(sum(used) / _GB, 3) if used else None


def remote_timing(history_entry: dict | None) -> dict:
    """Backend execution time and cached nodes from a /history/{id} entry's status messages."""
    msgs = ((history_entry or {}).get("status") or {}).get("messages") or []
    start = end = None
    cached = None
    for m in msgs:
        if not (isinstance(m, (list, tuple)) and len(m) > 1 and isinstance(m[1], dict)):
            continue
        ev, d = m[0], m[1]
        ts = d.get("timestamp")
        if ev == "execution_start" and isinstance(ts, (int, float)):
            start = ts
        elif ev in ("execution_success", "execution_error", "execution_interrupted") and isinstance(ts, (int, float)):
            end = ts
        elif ev == "execution_cached":
            cached = len(d.get("nodes") or [])
    out = {}
    if start is not None and end is not None and end >= start:
        out["remote_exec_s"] = round((end - start) / 1000.0, 3)
    if cached is not None:
        out["cached_nodes"] = cached
    return out


def node_times(timeline: list | None, prompt: dict | None) -> list:
    """[(node_id, t_start_s), ..., (None, t_end_s)] executing events -> per-node seconds with class types, slowest
    first. The last node without a closing event is left out (its time is unknown)."""
    if not timeline:
        return []
    prompt = prompt or {}
    acc: dict[str, float] = {}
    for (nid, t0), (_n2, t1) in zip(timeline, timeline[1:]):
        if nid is None or t1 is None or t0 is None or t1 < t0:
            continue
        acc[str(nid)] = acc.get(str(nid), 0.0) + (t1 - t0)
    rows = [{"node_id": k, "class_type": (prompt.get(k) or {}).get("class_type") if isinstance(prompt.get(k), dict)
             else None, "seconds": round(v, 3)} for k, v in acc.items()]
    rows.sort(key=lambda r: -r["seconds"])
    return rows


def build_record(job, *, sla_minutes: int, sla_breached: bool, vram_peak_gb, timing: dict, nodes: list,
                 finished_at: float | None = None) -> dict:
    """One JSONL line. Never the workflow itself, URLs, tokens or secrets: ids, names, numbers and the error text."""
    finished_at = float(finished_at if finished_at is not None else time.time())
    rec = {
        "schema": "c2c.farm.telemetry/1",
        "job_id": job.job_id, "remote_id": getattr(job, "remote_id", None),
        "backend": job.backend_name, "compute_profile": job.compute_profile, "project_name": job.project_name,
        "user": job.user, "priority": int(job.priority), "status": job.status,
        "error": (str(job.error)[:500] if job.error else None),
        "submitted_at": job.submitted_at, "finished_at": round(finished_at, 3),
        "duration_s": round(finished_at - float(job.submitted_at), 3),
        "sla_minutes": int(sla_minutes), "sla_breached": bool(sla_breached),
        "vram_used_peak_gb": vram_peak_gb, "vram_note": "sampled backend-wide GPU memory in use, not per job",
        "outputs": len(getattr(job, "result_paths", None) or []),
        "prompt_nodes": len(getattr(job, "prompt_json", None) or {}),
        "node_times_s": nodes,
    }
    rec.update(timing or {})
    return rec


def _pct(vals: list, q: float):
    if not vals:
        return None
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[k], 3)


def summarise(records: list, *, user: str = "", project: str = "", limit: int = 50, bad_lines: int = 0) -> dict:
    sel = [r for r in records if (not user or r.get("user") == user) and (not project or
                                                                         r.get("project_name") == project)]
    sel = sel[-int(limit):] if limit else sel
    durs = [float(r["duration_s"]) for r in sel if isinstance(r.get("duration_s"), (int, float))]
    vram = [float(r["vram_used_peak_gb"]) for r in sel if isinstance(r.get("vram_used_peak_gb"), (int, float))]
    by_status: dict[str, int] = {}
    for r in sel:
        by_status[str(r.get("status"))] = by_status.get(str(r.get("status")), 0) + 1
    by_class: dict[str, list] = {}
    for r in sel:
        for n in r.get("node_times_s") or []:
            if isinstance(n, dict) and isinstance(n.get("seconds"), (int, float)):
                by_class.setdefault(str(n.get("class_type") or "?"), []).append(float(n["seconds"]))
    slow = sorted(({"class_type": k, "runs": len(v), "total_s": round(sum(v), 3), "max_s": round(max(v), 3)}
                   for k, v in by_class.items()), key=lambda d: -d["total_s"])[:10]
    return {"jobs": len(sel), "by_status": by_status,
            "sla_breaches": sum(1 for r in sel if r.get("sla_breached")),
            "duration_s": {"p50": _pct(durs, 0.5), "p95": _pct(durs, 0.95), "max": max(durs) if durs else None},
            "vram_used_peak_gb_max": max(vram) if vram else None,
            "slowest_node_classes": slow, "unreadable_lines": int(bad_lines)}


# ── failure webhook (reuses the C2C outbound webhook store; URL never logged) ──────────────────────────────────────
def _webhooks():
    try:
        from ...nodes import webhook_routes as W
    except ImportError:  # loaded as _cnp_farm_pkg in tests, or by path
        import importlib
        W = importlib.import_module(__name__.rsplit(".renderfarm.", 1)[0] + ".nodes.webhook_routes")
    return W


def check_webhook_id(oid: str) -> str:
    """The endpoint id when it is registered; a plain error otherwise (raised before anything is spooled)."""
    oid = (oid or "").strip()
    W = _webhooks()
    if not W._outbound:
        try:
            W._load()
        except Exception as exc:  # noqa: BLE001
            log.debug("webhook store not readable: %s", exc)
    if oid not in W._outbound:
        known = ", ".join(sorted(W._outbound)) or "none registered"
        raise ValueError(f"C2C Farm: failure_webhook_id {oid!r} is not an outbound webhook (known ids: {known}). "
                         f"Add the endpoint in the C2C webhook settings (URL and secret are kept there, never in "
                         f"the workflow) and put its id here.")
    return oid


def send_failure_webhook(oid: str, record: dict, timeout: float = 10.0, opener=None) -> str:
    """POST {"event", "data", "ts"} to the endpoint, signed with X-C2C-Signature when it has a secret. Returns the
    HTTP status or 'error:<ExceptionClass>'. Never raises, never logs the URL."""
    import urllib.request
    W = _webhooks()
    ep = W._outbound.get(oid)
    if ep is None:
        W._log_call("outbound", oid, WEBHOOK_EVENT, "error", "endpoint removed")
        return "error:missing"
    body = json.dumps({"event": WEBHOOK_EVENT, "data": record, "ts": time.time()}, default=str).encode()
    headers = {"Content-Type": "application/json", "User-Agent": "C2C-Webhook"}
    secret = W.A.get_secret(W._SEC_OUT + oid)
    if secret:
        headers["X-C2C-Signature"] = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    req = urllib.request.Request(ep["url"], data=body, headers=headers, method="POST")
    try:
        with (opener or urllib.request.urlopen)(req, timeout=timeout) as r:
            status = str(getattr(r, "status", None) or r.getcode())
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", None)
        status = f"error:{code}" if code else f"error:{type(exc).__name__}"
    W._log_call("outbound", oid, WEBHOOK_EVENT, status)
    if status.startswith("error"):
        log.warning("C2C Farm: failure webhook %s for job %s did not deliver (%s)", oid, record.get("job_id"),
                    status)
    return status


# ── per-job monitor ──────────────────────────────────────────────────────────────────────────────────────────────────
class JobMonitor:
    """Watches one job: SLA cancel, VRAM sampling, then (once finished) the JSONL line and the failure webhook.

    Runs in its own daemon thread so it also works with wait_for_completion off. ``result`` holds the record once
    ``finished`` is set."""

    def __init__(self, job, *, adapter_fn, cancel_fn=None, sla_minutes: int = 0, jsonl_path: str | None = None,
                 webhook_id: str | None = None, sample_s: float = 5.0, audit=None):
        self.job, self._adapter_fn, self._cancel = job, adapter_fn, cancel_fn
        self.sla_minutes, self.jsonl_path, self.webhook_id = int(sla_minutes), jsonl_path, webhook_id
        self.sample_s, self._audit = float(sample_s), audit
        self.sla_breached = False
        self.vram_peak = None
        self.result: dict | None = None
        self.webhook_status: str | None = None
        self.finished = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"c2c-farm-monitor-{job.job_id}", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _adapter(self):
        try:
            return self._adapter_fn(self.job.backend_name)
        except Exception:  # noqa: BLE001 - telemetry is best-effort
            return None

    def _sample(self):
        if not self.jsonl_path:
            return
        ad = self._adapter()
        if ad is None or not hasattr(ad, "capacity"):
            return
        try:
            v = vram_used_gb(ad.capacity())
        except Exception:  # noqa: BLE001
            return
        if v is not None and (self.vram_peak is None or v > self.vram_peak):
            self.vram_peak = v

    def _breach(self):
        self.sla_breached = True
        msg = (f"SLA exceeded: not finished {self.sla_minutes} min after submission; cancelled on the farm "
               f"(status was {self.job.status})")
        log.warning("C2C Farm: job %s %s", self.job.job_id, msg)
        ok = False
        if self._cancel is not None:
            try:
                ok = bool(self._cancel(self.job.job_id))
            except Exception as exc:  # noqa: BLE001
                log.warning("C2C Farm: SLA cancel of %s failed: %s", self.job.job_id, type(exc).__name__)
        if not self.job.done.wait(timeout=30):
            self.job.status = "failed"                        # cancel did not land: report it as a failure anyway
            self.job.done.set()
        self.job.error = msg + ("" if ok else " - farm cancel NOT confirmed, check the backend")
        if self._audit is not None:
            try:
                self._audit.update_status(self.job.job_id, self.job.status, error=self.job.error)
            except Exception:  # noqa: BLE001
                pass

    def _run(self):
        try:
            deadline = (float(self.job.submitted_at) + self.sla_minutes * 60.0) if self.sla_minutes > 0 else None
            while True:
                wait = self.sample_s
                if deadline is not None:
                    wait = max(0.0, min(wait, deadline - time.time()))
                if self.job.done.wait(timeout=wait):
                    break
                if deadline is not None and time.time() >= deadline:
                    self._breach()
                    break
                if self.job.status == "running":
                    self._sample()
            self._finish()
        except Exception as exc:  # noqa: BLE001 - never take the farm down
            log.warning("C2C Farm: telemetry monitor for %s stopped: %s", self.job.job_id, exc)
        finally:
            self.finished.set()

    def _finish(self):
        timing, nodes = {}, []
        ad = self._adapter()
        rid = getattr(self.job, "remote_id", None)
        if self.jsonl_path and ad is not None and rid:
            try:
                if hasattr(ad, "history_entry"):
                    timing = remote_timing(ad.history_entry(rid))
            except Exception:  # noqa: BLE001
                timing = {}
            try:
                if hasattr(ad, "node_timeline"):
                    nodes = node_times(ad.node_timeline(rid), getattr(self.job, "prompt_json", None))
            except Exception:  # noqa: BLE001
                nodes = []
        self.result = build_record(self.job, sla_minutes=self.sla_minutes, sla_breached=self.sla_breached,
                                   vram_peak_gb=self.vram_peak, timing=timing, nodes=nodes)
        if self.jsonl_path:
            try:
                append_jsonl(self.jsonl_path, self.result)
            except OSError as exc:
                log.warning("C2C Farm: could not write telemetry for %s: %s", self.job.job_id, exc)
        if self.webhook_id and (self.job.status == "failed" or self.sla_breached):
            self.webhook_status = send_failure_webhook(self.webhook_id, self.result)
