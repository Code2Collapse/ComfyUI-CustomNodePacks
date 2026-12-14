"""L9.82 slice 4: IndependentJobWorkers - job graph units on TileService workers (A20 Part 16).

* ``worker_devices``: one worker per CUDA device. Without CUDA: ``C2C_DISTRIBUTED_SIMULATE=N`` gives N CPU workers
  (tests / simulation only), otherwise one CPU worker, i.e. the same graph runs serially.
* ``replicas_from_patcher``: one model replica per device from core ``comfy.multigpu.create_multigpu_deepclones`` (the
  clones C2C Multi-GPU Split uses); a unit reaches the replica of its worker through ``current_context().device``.
* ``run_graph``: every pass hands all READY units of a ``jobgraph.JobGraph`` to the service as ONE job, then applies the
  outcomes in task order, so ``graph.order`` and every result are the same with 1 or N workers. The dependency rule
  stays in ``jobgraph`` (k+1 is never READY before k is ACCEPTED).

Unit errors are rejections handled by the graph (retry with a NEW seed); the service retries only infrastructure
failures (lost worker, lease timeout) with the SAME seed on another worker. Nothing here is a GPU speed claim.
Design: docs/research/l982_gpu_distributed_design_2026-12-07.md section 5 (workspace root).
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from . import enabled, kill_switch_reason
from . import jobgraph as J
from . import tasks as T

TASK_TYPE = "c2c_job_unit"
_local = threading.local()


def current_context() -> Optional[T.WorkerContext]:
    """The TileService WorkerContext of the unit running on this thread (None in a serial run)."""
    return getattr(_local, "ctx", None)


def simulate_count(simulate: Optional[int] = None) -> int:
    if simulate is None:
        try:
            simulate = int(os.environ.get("C2C_DISTRIBUTED_SIMULATE", "0") or 0)
        except ValueError:
            simulate = 0
    return max(0, int(simulate))


def worker_devices(simulate: Optional[int] = None) -> List[str]:
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001 - no torch / broken CUDA: CPU path
        pass
    n = simulate_count(simulate)
    return ["cpu"] * n if n > 0 else ["cpu"]


def replicas_from_patcher(patcher, max_gpus: int, cloner: Optional[Callable] = None) -> Dict[str, Any]:
    """{device: ModelPatcher} - the primary clone plus core's per-device deep clones (key "multigpu")."""
    if cloner is None:
        from comfy.multigpu import create_multigpu_deepclones as cloner
    clone = cloner(patcher, max_gpus)
    out = {str(clone.load_device): clone}
    for mm in clone.get_additional_models_with_key("multigpu"):
        out.setdefault(str(mm.load_device), mm)
    return out


def _is_tensors(x) -> bool:
    import torch
    if isinstance(x, torch.Tensor):
        return True
    return isinstance(x, (tuple, list)) and len(x) > 0 and all(isinstance(t, torch.Tensor) for t in x)


class _Dispatch:
    """Executor + side store of one run_graph call (non-tensor results, unit errors, attempt timings)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls: Dict[str, tuple] = {}            # task_id -> (fn, inputs, seed)
        self.side: Dict[str, Any] = {}               # task_id -> non-tensor result
        self.errors: Dict[str, str] = {}             # task_id -> unit error text
        self.attempts: List[dict] = []
        self.starts: List[tuple] = []                # (unit id, perf_counter start) for ordering checks

    def attempts_report(self) -> List[dict]:
        """Attempts with their duration; one still running (a lost worker's thread) counts up to now."""
        now = time.perf_counter()
        with self.lock:
            return [{"unit": a["unit"], "worker": a["worker"], "attempt": a["attempt"],
                     "s": a["s"] if a["s"] is not None else round(now - a["_t0"], 6), "unfinished": a["s"] is None}
                    for a in self.attempts]

    def execute(self, task: T.TaskManifest, ctx: T.WorkerContext):
        import torch
        fn, inputs, seed = self.calls[task.task_id]
        uid = task.tile_or_window_id
        t0 = time.perf_counter()
        rec = {"unit": uid, "worker": ctx.worker_id, "attempt": ctx.attempt, "s": None, "_t0": t0}
        with self.lock:
            self.starts.append((uid, t0))
            self.attempts.append(rec)
        _local.ctx = ctx
        ok = True
        try:
            out = fn(inputs, seed)
        except T.TaskCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - a unit error is a graph rejection, not a service retry
            ok = False
            with self.lock:
                self.errors[task.task_id] = f"{type(exc).__name__}: {exc}"
            out = None
        finally:
            _local.ctx = None
            rec["s"] = round(time.perf_counter() - t0, 6)
        if ok and _is_tensors(out):
            with self.lock:
                self.errors.pop(task.task_id, None)
            return out
        if ok:
            with self.lock:
                self.side[task.task_id] = out
        return torch.zeros(0)                        # sentinel: the real outcome is in side / errors


def _strip_logs(snap: dict) -> dict:
    snap = dict(snap)
    snap["workers"] = {k: {kk: vv for kk, vv in v.items() if kk != "log"} for k, v in snap["workers"].items()}
    return snap


def run_graph(graph: J.JobGraph, service: Optional[T.TileService] = None, devices: Optional[list] = None,
              timeout: Optional[float] = None, simulate: Optional[int] = None) -> dict:
    """Run ``graph`` on TileService workers; returns graph.report() plus a "workers" section."""
    graph.validate()
    if not enabled():
        rep = graph.run()
        rep["workers"] = {"fallback": "serial: " + kill_switch_reason(), "devices": []}
        return rep
    own = service is None
    t0 = time.perf_counter()
    if own:
        service = T.TileService(devices or worker_devices(simulate))
    startup_s = time.perf_counter() - t0
    d = _Dispatch()
    service.register_executor(TASK_TYPE, d.execute)
    passes, jobs = 0, []
    try:
        while True:
            todo = graph.ready()
            if not todo:
                break
            passes += 1
            job_id = T.new_job_id("jg")
            manifests = []
            for i, uid in enumerate(todo):
                u = graph.units[uid]
                inputs, seed = graph._begin(u)
                tid = f"{uid}#{u.attempts}"
                d.calls[tid] = (u.fn, inputs, seed)
                manifests.append(T.TaskManifest(job_id=job_id, task_id=tid, order=i, task_type=TASK_TYPE,
                                                tile_or_window_id=uid, seed=seed))
            service.submit(manifests)
            state = service.wait(job_id, timeout=timeout)
            if state not in T.TERMINAL:
                service.cancel(job_id)
            _drain(service, job_id)                       # a FAILED job may still have tasks in flight
            info = service.job(job_id)
            res = {r.task_id: r for r in service.results(job_id)}
            for m in manifests:                           # task order: deterministic for any worker count
                u = graph.units[m.tile_or_window_id]
                if m.task_id in d.errors:
                    graph._finish(u, None, d.errors[m.task_id])
                elif m.task_id in d.side:
                    graph._finish(u, d.side[m.task_id])
                elif m.task_id in res:
                    graph._finish(u, res[m.task_id].output)
                else:
                    why = info.get("error") or f"service job {state}"
                    graph._finish(u, None, f"worker failure: {why}")
            jobs.append({"job_id": job_id, "state": info["state"], "retries": info["retries"],
                         "failures": info["failures"]})
            service.close(job_id)
        snap = _strip_logs(service.snapshot())
    finally:
        if own:
            service.shutdown()
    failed = {(f["task_id"], f["attempt"]) for j in jobs for f in j["failures"]}
    attempts = d.attempts_report()
    retry_s = sum(a["s"] for a in attempts
                  if any(a["unit"] == tid.split("#")[0] and a["attempt"] == att for tid, att in failed))
    rep = graph.report()
    rep["workers"] = {"devices": [w["device"] for w in snap["workers"].values()], "passes": passes,
                      "startup_s": round(startup_s, 6), "attempts": attempts,
                      "retry_overhead_s": round(retry_s, 6), "jobs": jobs, "service_snapshot": snap,
                      "starts": d.starts}
    return rep


def _drain(service: T.TileService, job_id: str, limit_s: float = 30.0) -> None:
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        with service._lock:
            busy = any(e.task.job_id == job_id for e in service._running.values())
        if not busy:
            return
        time.sleep(0.01)
