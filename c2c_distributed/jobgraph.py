"""L9.82 slice 3: distributed job graph with the accept gate (A20 Part 16 dependency rule).

Pure Python DAG over job units; no node code, no backend. ``run`` executes units serially; ``workers.run_graph``
(slice 4) hands READY units to TileService workers through ``_begin`` / ``_finish``. The dependency rule lives ONLY in
this module, so every backend follows it:

* a unit becomes READY only when every dependency is ACCEPTED (PRODUCED is not enough), so continuation segment k+1
  never starts before segment k's last frame / latent state has been accepted;
* acceptance is a predicate (QC) or ``"manual"`` (``approve`` / ``reject``); both are supported, the choice of which
  one H3 continuation uses is owner question Q5 and is not made here;
* a rejection retries with a new deterministic seed up to ``max_retries``; when exhausted the unit is REJECTED and
  every transitive downstream unit is BLOCKED with the reason (no silent dead end).

Design: docs/research/l982_gpu_distributed_design_2026-12-07.md section 6 (workspace root).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

PENDING, READY, RUNNING, PRODUCED, ACCEPTED, REJECTED, BLOCKED = (
    "PENDING", "READY", "RUNNING", "PRODUCED", "ACCEPTED", "REJECTED", "BLOCKED")
MANUAL = "manual"
SEED_STEP = 1000003

Accept = Union[str, Callable[[Any], Union[bool, Tuple[bool, str]]]]


@dataclass
class JobUnit:
    id: str
    kind: str
    deps: List[str]
    fn: Callable[[Dict[str, Any], int], Any]
    accept: Accept = lambda _r: True
    seed: int = 0
    max_retries: int = 2
    state: str = PENDING
    result: Any = None
    attempts: int = 0
    seeds_tried: List[int] = field(default_factory=list)
    reason: str = ""
    history: List[str] = field(default_factory=list)

    def _set(self, state: str, reason: str = "") -> None:
        self.state = state
        if reason:
            self.reason = reason
        self.history.append(state)


class JobGraph:
    def __init__(self, seed_step: int = SEED_STEP) -> None:
        self.units: Dict[str, JobUnit] = {}
        self.seed_step = int(seed_step)
        self.order: List[str] = []

    # ── building ────────────────────────────────────────────────────────────────────────────────────────────
    def add(self, unit: JobUnit) -> JobUnit:
        if unit.id in self.units:
            raise ValueError(f"duplicate job unit id {unit.id!r}")
        if unit.accept != MANUAL and not callable(unit.accept):
            raise ValueError(f"unit {unit.id!r}: accept must be a predicate or 'manual'")
        self.units[unit.id] = unit
        return unit

    def validate(self) -> None:
        for u in self.units.values():
            missing = [d for d in u.deps if d not in self.units]
            if missing:
                raise ValueError(f"unit {u.id!r} depends on unknown unit(s) {missing}")
        colour: Dict[str, int] = {}

        def visit(uid: str, path: List[str]) -> None:
            colour[uid] = 1
            for d in self.units[uid].deps:
                if colour.get(d) == 1:
                    cyc = path[path.index(d):] + [d] if d in path else [uid, d]
                    raise ValueError("dependency cycle: " + " -> ".join(cyc))
                if d not in colour:
                    visit(d, path + [d])
            colour[uid] = 2

        for uid in self.units:
            if uid not in colour:
                visit(uid, [uid])

    # ── scheduling ──────────────────────────────────────────────────────────────────────────────────────────
    def ready(self) -> List[str]:
        out = []
        for u in self.units.values():
            if u.state in (PENDING, READY) and all(self.units[d].state == ACCEPTED for d in u.deps):
                out.append(u.id)
        return out

    def _downstream(self, uid: str) -> List[str]:
        seen: List[str] = []
        frontier = [uid]
        while frontier:
            cur = frontier.pop(0)
            for u in self.units.values():
                if cur in u.deps and u.id not in seen:
                    seen.append(u.id)
                    frontier.append(u.id)
        return seen

    def _block_downstream(self, uid: str) -> None:
        why = f"blocked by {uid}: {self.units[uid].reason}"
        for d in self._downstream(uid):
            u = self.units[d]
            if u.state not in (ACCEPTED, REJECTED, BLOCKED):
                u._set(BLOCKED, why)

    def _begin(self, u: JobUnit) -> Tuple[Dict[str, Any], int]:
        """Mark a READY unit RUNNING; return its inputs (accepted dependency results) and this attempt's seed."""
        seed = u.seed + u.attempts * self.seed_step
        u.attempts += 1
        u.seeds_tried.append(seed)
        u._set(RUNNING)
        return {d: self.units[d].result for d in u.deps}, seed

    def _finish(self, u: JobUnit, result: Any, error: Optional[str] = None) -> None:
        """Apply one attempt's outcome: an error is a rejection (reason kept), else PRODUCED then the accept gate."""
        if error is not None:                             # a failed run is a rejection, with the reason kept
            u.result = None
            self._rejected(u, error)
            return
        u.result = result
        u._set(PRODUCED)
        if u.accept == MANUAL:
            return
        verdict = u.accept(u.result)
        ok, why = verdict if isinstance(verdict, tuple) else (bool(verdict), "")
        if ok:
            self._accepted(u)
        else:
            self._rejected(u, why or "rejected by accept predicate")

    def _execute(self, u: JobUnit) -> None:
        inputs, seed = self._begin(u)
        try:
            result = u.fn(inputs, seed)
        except Exception as exc:
            self._finish(u, None, f"{type(exc).__name__}: {exc}")
            return
        self._finish(u, result)

    def _accepted(self, u: JobUnit) -> None:
        u._set(ACCEPTED, "")
        u.reason = ""
        self.order.append(u.id)

    def _rejected(self, u: JobUnit, reason: str) -> None:
        if u.attempts <= u.max_retries:
            u._set(READY, reason)                         # retried with the next seed on the next run() pass
            return
        u._set(REJECTED, f"{reason} (after {u.attempts} attempt(s))")
        self._block_downstream(u.id)

    def run(self) -> dict:
        self.validate()
        while True:
            todo = self.ready()
            if not todo:
                break
            for uid in todo:
                u = self.units[uid]
                if u.state in (PENDING, READY):
                    self._execute(u)
        return self.report()

    # ── manual gate ─────────────────────────────────────────────────────────────────────────────────────────
    def _waiting(self, uid: str) -> JobUnit:
        u = self.units[uid]
        if u.state != PRODUCED or u.accept != MANUAL:
            raise ValueError(f"unit {uid!r} is not waiting for manual approval (state {u.state})")
        return u

    def approve(self, uid: str) -> None:
        self._accepted(self._waiting(uid))

    def reject(self, uid: str, reason: str = "rejected manually") -> None:
        self._rejected(self._waiting(uid), reason)

    # ── output ──────────────────────────────────────────────────────────────────────────────────────────────
    def report(self) -> dict:
        units = {u.id: {"kind": u.kind, "state": u.state, "attempts": u.attempts, "seeds_tried": list(u.seeds_tried),
                        "reason": u.reason, "deps": list(u.deps)} for u in self.units.values()}
        waiting = [u.id for u in self.units.values() if u.state == PRODUCED and u.accept == MANUAL]
        blocked = [u.id for u in self.units.values() if u.state in (BLOCKED, REJECTED)]
        done = all(u.state in (ACCEPTED, REJECTED, BLOCKED) for u in self.units.values())
        return {"order": list(self.order), "units": units, "done": done, "waiting_manual": waiting,
                "blocked": blocked}

    def results(self) -> Dict[str, Any]:
        return {u.id: u.result for u in self.units.values() if u.state == ACCEPTED}


def chain(segments: List[Tuple[str, Callable[[Dict[str, Any], int], Any]]], accept: Accept = lambda _r: True,
          seed: int = 0, max_retries: int = 2, kind: str = "segment", graph: Optional[JobGraph] = None) -> JobGraph:
    """Continuation helper: segment k+1 depends on segment k (seeds seed, seed+1, ...)."""
    g = graph or JobGraph()
    prev: Optional[str] = None
    for i, (uid, fn) in enumerate(segments):
        g.add(JobUnit(uid, kind, [prev] if prev else [], fn, accept, seed + i, max_retries))
        prev = uid
    return g
