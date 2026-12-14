"""Reproducible GPU benchmark harness (ledger L9.217, A26 4.8).

A benchmark is a list of CONFIGURATIONS of one workload; the first is the baseline (normally one GPU). For every
configuration it records: physical GPUs used (UUID / name), model load time, peak VRAM per GPU, peak system RAM, per-
step and total runtime, communication time, idle time per worker, scheduling overhead, output shape and numerical
difference from the baseline, PSNR vs the baseline, seam and temporal-flicker figures, failed / retried tasks, and
speed-up / scaling efficiency against the baseline.

A workload is ``fn(cfg, rec) -> output tensor``; it reports its own phases through ``rec``:
    with rec.phase("load"): ...           model loading (counted as load time)
    with rec.step(): ...                  one sampler step / one unit of work (per-step times)
    with rec.comm(): ...                  time spent exchanging tensors between devices
    rec.service(svc, job_info)            a TileService run: per-worker busy / idle, failures, retries

LABELS - never stronger than the hardware: MEASURED_ON_<n>_GPUS (n distinct physical GPUs), SINGLE_GPU_ONLY (one
physical GPU, whatever the worker count: several workers on one GPU say nothing about scaling), CPU_ONLY, SIMULATED
(C2C_DISTRIBUTED_SIMULATE). Speed-up and scaling efficiency are only reported for MEASURED_ON_<n>_GPUS rows.
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import torch


class Recorder:
    def __init__(self):
        self.phases: dict = {}
        self.steps: list = []
        self.comm_s = 0.0
        self.services: list = []

    @contextlib.contextmanager
    def phase(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.phases[name] = self.phases.get(name, 0.0) + time.perf_counter() - t0

    @contextlib.contextmanager
    def step(self):
        _sync_all()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            _sync_all()
            self.steps.append(time.perf_counter() - t0)

    @contextlib.contextmanager
    def comm(self):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.comm_s += time.perf_counter() - t0

    def service(self, svc, job_info: dict, wall_s: float) -> None:
        snap = svc.snapshot()
        workers = {}
        for wid, w in snap["workers"].items():
            slots = w.get("slots", 1)
            workers[wid] = {"device": w["device"], "busy_s": w.get("busy_s", 0.0),
                            "idle_s": max(0.0, wall_s * slots - w.get("busy_s", 0.0)), "tasks": w.get("completed", 0)}
        busiest = max((w["busy_s"] for w in workers.values()), default=0.0)
        self.services.append({"workers": workers, "failures": len(job_info.get("failures", [])),
                              "retries": job_info.get("retries", 0),
                              "scheduling_overhead_s": max(0.0, wall_s - busiest)})


def _sync_all() -> None:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


class _RamSampler:
    def __init__(self, every: float = 0.02):
        self.every, self.peak, self._stop = every, 0, threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        try:
            import psutil
            proc = psutil.Process()
        except Exception:  # noqa: BLE001
            return
        while not self._stop.is_set():
            self.peak = max(self.peak, proc.memory_info().rss)
            self._stop.wait(self.every)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=2)


def gpu_identity(devices) -> list:
    out = []
    for d in devices:
        d = torch.device(d)
        if d.type != "cuda":
            continue
        p = torch.cuda.get_device_properties(d)
        out.append({"device": str(d), "name": p.name, "uuid": str(getattr(p, "uuid", "")) or None})
    return out


def label(devices, simulated: bool = False) -> str:
    if simulated or os.environ.get("C2C_DISTRIBUTED_SIMULATE"):
        return "SIMULATED"
    ids = gpu_identity(devices)
    n = len({g["uuid"] or g["device"] for g in ids})
    if n == 0:
        return "CPU_ONLY"
    return "SINGLE_GPU_ONLY" if n == 1 else f"MEASURED_ON_{n}_GPUS"


def psnr(a: torch.Tensor, b: torch.Tensor) -> Optional[float]:
    a, b = a.double(), b.double()
    rng = float(b.max() - b.min()) or 1.0
    mse = float(((a - b) ** 2).mean())
    return None if mse == 0 else 10.0 * __import__("math").log10(rng * rng / mse)


def flicker(video: torch.Tensor) -> Optional[float]:
    """Std over time of the detrended per-frame mean (video [T, ...]); None for one frame."""
    if video.dim() < 2 or video.shape[0] < 3:
        return None
    m = video.double().reshape(video.shape[0], -1).mean(1)
    t = torch.arange(m.numel(), dtype=torch.float64)
    a = ((t - t.mean()) * (m - m.mean())).sum() / ((t - t.mean()) ** 2).sum()
    return float((m - (m.mean() + a * (t - t.mean()))).std())


def run(workload: Callable, configs: list, *, name: str, out: Optional[str] = None, seam: Optional[Callable] = None,
        is_video: bool = False) -> dict:
    """Run every config (the first = baseline), return the report (also written to ``out`` as JSON)."""
    rows, base_out, base_time = [], None, None
    for cfg in configs:
        devices = cfg.get("devices", [])
        rec = Recorder()
        if torch.cuda.is_available():
            torch.cuda.init()                                   # peak-memory calls need an initialised context
            for d in devices:
                dd = torch.device(d)
                if dd.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dd.index if dd.index is not None else 0)
        with _RamSampler() as ram:
            t0 = time.perf_counter()
            output = workload(cfg, rec)
            _sync_all()
            total = time.perf_counter() - t0
        lab = label(devices, bool(cfg.get("simulated")))
        row = {"config": {k: v for k, v in cfg.items() if k not in ("devices",)},
               "devices": [str(d) for d in devices], "gpus": gpu_identity(devices), "label": lab,
               "load_s": round(rec.phases.get("load", 0.0), 4), "total_s": round(total, 4),
               "steps": len(rec.steps), "step_s_median": round(sorted(rec.steps)[len(rec.steps) // 2], 5)
               if rec.steps else None, "comm_s": round(rec.comm_s, 4), "peak_ram_bytes": ram.peak or None,
               "peak_vram_bytes": {str(d): int(torch.cuda.max_memory_allocated(torch.device(d).index or 0))
                                   for d in devices if torch.device(d).type == "cuda"},
               "service": rec.services, "output_shape": list(output.shape),
               "output_dtype": str(output.dtype).replace("torch.", "")}
        if base_out is None:
            base_out, base_time = output.detach().cpu(), total
            row["baseline"] = True
        else:
            o = output.detach().cpu()
            row["max_abs_diff_vs_baseline"] = float((o.double() - base_out.double()).abs().max()) \
                if o.shape == base_out.shape else None
            row["psnr_vs_baseline_db"] = psnr(o, base_out) if o.shape == base_out.shape else None
            if lab.startswith("MEASURED_ON_"):
                n = int(lab.split("_")[2])
                row["speed_up"] = round(base_time / total, 3)
                row["scaling_efficiency"] = round(base_time / total / n, 3)
            else:
                row["speed_up"] = row["scaling_efficiency"] = None
                row["why_no_speed_up"] = f"{lab}: speed-up is only reported for distinct physical GPUs"
        if seam is not None:
            row["seam_ratio"] = seam(output)
        if is_video:
            row["flicker"] = flicker(output)
        rows.append(row)
    rep = {"benchmark": name, "host": platform.platform(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "rows": rows,
           "verdict": "PERFORMANCE_VERIFIED" if any(r["label"].startswith("MEASURED_ON_") and r.get("speed_up")
                                                    for r in rows) else "NOT VERIFIED (no multi-GPU measurement)"}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rep


# ── wave-1 modes (L9.416 / L9.418): ready for a real multi-GPU run; labels follow the rules above ───────────────────

def vae_decode_workload(vae, samples: torch.Tensor, context: int = 2, overlap: int = 1, blend: str = "linear"):
    """Workload for run(): cfg {"gpus": n, "devices": [...]} decodes `samples` with C2C Parallel VAE Decode
    (gpus 1 = the VAE's own decode = the baseline). Per-chunk times are not separated: total = the decode tail."""
    from . import vae_parallel as vp

    def wl(cfg, rec):
        with rec.step():
            out, _ = vp.decode(vae, samples, gpus=int(cfg.get("gpus", 1)), context=context, overlap=overlap,
                               blend=blend)
        return out
    return wl


def expert_pipeline_workload(model_high, model_low, positive, negative, latent: dict, steps: int = 20,
                             cfg_scale: float = 3.5, switch: int = 10, sampler: str = "euler",
                             scheduler: str = "simple", seed: int = 0):
    """Workload for run(): cfg {"gpus": 1|2, "pipelined": bool, "devices": [...]}. Baseline = gpus 1 (both experts on
    one GPU, sequential). Report samples/min from total_s and the batch size of `latent`."""
    from . import expert_pipe as ep

    def wl(cfg, rec):
        low, _devs, _line = ep.place_low_expert(model_low, model_high, int(cfg.get("gpus", 1)))
        with rec.step():
            out = ep.sample_two_stage(model_high, low, positive, negative, latent, seed, steps, cfg_scale, sampler,
                                      scheduler, switch, pipelined=bool(cfg.get("pipelined", True)))
        return out["samples"]
    return wl


# ── L9.82 slice 8: the A20 Part 16 benchmark schema (design section 9) ──────────────────────────────────────────────
# Every field is present. A value that was not measured is {"value": null, "reason": ...}, never 0.

PART16_FIELDS = ("label", "e2e_s", "segment_s", "startup_s", "peak_vram_bytes", "peak_ram_bytes", "cpu_util_pct",
                 "gpu_util_pct", "inter_gpu_bytes", "worker_idle_s", "quality", "retry_overhead_s")


def not_measured(reason: str) -> dict:
    if not reason:
        raise ValueError("a field that was not measured needs a reason")
    return {"value": None, "reason": reason}


def part16_record(**measured) -> dict:
    unknown = sorted(set(measured) - set(PART16_FIELDS))
    if unknown:
        raise ValueError(f"unknown Part 16 field(s) {unknown}")
    return {f: measured[f] if f in measured else not_measured("not reported by this workload")
            for f in PART16_FIELDS}


def validate_part16(rec: dict) -> dict:
    missing = [f for f in PART16_FIELDS if f not in rec]
    if missing:
        raise ValueError(f"Part 16 record misses {missing}")
    for f in PART16_FIELDS:
        v = rec[f]
        if v is None:
            raise ValueError(f"{f}: null without a reason (write not_measured(reason))")
        if isinstance(v, dict) and "value" in v and v["value"] is None and not v.get("reason"):
            raise ValueError(f"{f}: null without a reason")
    return rec


class _CpuSampler:
    """Process CPU % (psutil, 4 Hz) - mean over the run; None when psutil is missing."""

    def __init__(self, every: float = 0.25):
        self.every, self.samples, self._stop = every, [], threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self.ok = True

    def _loop(self):
        try:
            import psutil
            proc = psutil.Process()
            proc.cpu_percent(None)
        except Exception:  # noqa: BLE001
            self.ok = False
            return
        while not self._stop.wait(self.every):
            self.samples.append(proc.cpu_percent(None))

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=2)

    def value(self):
        if not self.ok:
            return not_measured("psutil not installed")
        if not self.samples:
            return not_measured("run shorter than one 0.25 s sample")
        return round(sum(self.samples) / len(self.samples), 2)


def _flat(results: dict):
    parts = []
    for k in sorted(results):
        v = results[k]
        for t in (v if isinstance(v, (tuple, list)) else (v,)):
            if isinstance(t, torch.Tensor):
                parts.append(t.detach().cpu().double().flatten())
    return torch.cat(parts) if parts else None


def run_part16(graph_factory: Callable, configs: list, *, name: str, out: Optional[str] = None) -> dict:
    """Run a job graph (``graph_factory() -> JobGraph``) with workers.run_graph for each config
    ({"devices": [...], "simulated": bool}); the first config is the quality baseline."""
    from . import workers as W
    rows, base = [], None
    for cfg in configs:
        devices = list(cfg.get("devices") or ["cpu"])
        g = graph_factory()
        with _RamSampler() as ram, _CpuSampler() as cpu:
            t0 = time.perf_counter()
            rep = W.run_graph(g, devices=devices)
            e2e = time.perf_counter() - t0
        wk = rep["workers"]
        seg: dict = {}
        for a in wk.get("attempts", []):
            seg[a["unit"]] = round(seg.get(a["unit"], 0.0) + a["s"], 6)
        snap = wk.get("service_snapshot") or {"workers": {}}
        idle = {wid: round(max(0.0, e2e * w.get("slots", 1) - w.get("busy_s", 0.0)), 6)
                for wid, w in snap["workers"].items()}
        cuda = [d for d in devices if torch.device(d).type == "cuda"]
        flat = _flat(g.results())
        if base is None:
            base = flat
            quality = {"baseline": True, "max_abs_diff": 0.0, "psnr_db": None}
        elif flat is None or base is None or flat.shape != base.shape:
            quality = not_measured("results are not tensors of the baseline's shape")
        else:
            quality = {"baseline": False, "max_abs_diff": float((flat - base).abs().max()), "psnr_db": psnr(flat, base)}
        rec = part16_record(
            label=label(devices, bool(cfg.get("simulated"))),
            e2e_s=round(e2e, 6), segment_s=seg, startup_s=wk.get("startup_s", not_measured("serial fallback")),
            peak_vram_bytes={d: int(torch.cuda.max_memory_allocated(torch.device(d))) for d in cuda}
            if cuda else not_measured("no CUDA device in this config"),
            peak_ram_bytes=ram.peak or not_measured("psutil not installed"),
            cpu_util_pct=cpu.value(),
            gpu_util_pct=not_measured("no CUDA device in this config") if not cuda
            else not_measured("pynvml sampling not wired into run_part16 yet"),
            inter_gpu_bytes=not_measured("independent workers exchange no tensors between devices; comm.py has no "
                                         "byte counter"),
            worker_idle_s=idle, quality=quality, retry_overhead_s=wk.get("retry_overhead_s", not_measured("serial fallback")))
        rows.append({"config": {k: v for k, v in cfg.items() if k != "devices"}, "devices": devices,
                     "graph_done": rep["done"], "order": rep["order"], "part16": validate_part16(rec)})
    result = {"benchmark": name, "schema": "c2c.part16/1", "host": platform.platform(), "torch": torch.__version__,
              "rows": rows, "verdict": "NOT VERIFIED (no multi-GPU measurement)"
              if not any(r["part16"]["label"].startswith("MEASURED_ON_") for r in rows) else "MEASURED"}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result
