"""Operation adapters for Image Batching's Universal mode (L2.54, owner A14 2026-10-15).

An adapter re-implements ONE known operation (core, third-party or C2C) so that it gives the SAME result faster, and
Universal uses it only where it was proven so on this machine:

* fingerprint - the SHA-256 of the original function's source; a changed original (a core update) is never adapted
  until the adapter is revalidated against it;
* self-test - before first use the adapter runs against the ORIGINAL on small random inputs covering the borders and
  the parameter extremes; any difference disables it for the session, with the reason in the diagnostics;
* measured choice - the first eligible call per (operation, shape bucket, device) times the original and the adapter
  once on a slice of at most four frames and keeps the faster; the choice is persisted
  (user/default/c2c/autobatch_profiles.json) and re-measured when the fingerprint, the adapter version, the device,
  torch's version or the bucket changes, or when a run is more than twice as slow as predicted;
* no side effects - adapters are pure tensor functions that never mutate their inputs, so a failure before a result
  exists falls back to the original call; a genuine error from the original is raised unchanged.

Kill switch: ``C2C_AUTOBATCH_ADAPTERS=0``. Design: docs/evidence/L2.54/design_universal_image_batching.md (work area).
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F

log = logging.getLogger("C2C.autobatch.adapters")

PROFILE_VERSION = 1
SLICE_FRAMES = 4
REMEASURE_IF_SLOWER = 2.0


def adapters_enabled() -> bool:
    return os.environ.get("C2C_AUTOBATCH_ADAPTERS", "").strip() != "0"


# ── adapters ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def grow_mask_batched(mask: torch.Tensor, expand: int, tapered_corners: bool) -> torch.Tensor:
    """Core Grow Mask in one pass over the batch: per iteration a 3x3 max (min for negative expand) - the cross
    footprint when tapered, the full square otherwise. Core runs scipy.ndimage.grey_dilation / grey_erosion frame by
    frame with mode 'reflect'; for a 3x3 window the reflected neighbour is the edge pixel itself, which the max / min
    already includes, so ignoring out-of-frame pixels selects exactly the same values (bit-identical, tested)."""
    h, w = int(mask.shape[-2]), int(mask.shape[-1])
    x = mask.reshape((-1, 1, h, w))
    n = abs(int(expand))
    if n == 0:
        return x.reshape((-1, h, w)).clone()
    neg = expand < 0
    if neg:
        x = -x
    for _ in range(n):
        if tapered_corners:
            p = F.pad(x, (1, 1, 1, 1), mode="replicate")
            x = torch.maximum(torch.maximum(torch.maximum(p[..., 1:-1, :-2], p[..., 1:-1, 2:]),
                                            torch.maximum(p[..., :-2, 1:-1], p[..., 2:, 1:-1])), x)
        else:
            x = F.max_pool2d(x, 3, stride=1, padding=1)
    if neg:
        x = -x
    return x.reshape((-1, h, w))


def feather_mask_strips(mask: torch.Tensor, left: int, top: int, right: int, bottom: int) -> torch.Tensor:
    """Core Feather Mask with one multiply per border strip instead of one per column / row. Core multiplies each
    pixel of the strip by the Python float (i+1)/n, which torch rounds to the tensor's dtype; here the same ramp is a
    tensor of that dtype, applied in core's order (left, right, top, bottom), so every product is the same IEEE
    operation (bit-identical, tested, overlapping strips included). Measured 1.2-26x faster on CPU
    (docs/evidence/L2.54/feather_adapter_probe.json)."""
    out = mask.reshape((-1, mask.shape[-2], mask.shape[-1])).clone()
    h, w = int(out.shape[-2]), int(out.shape[-1])
    left, right, top, bottom = min(left, w), min(right, w), min(top, h), min(bottom, h)
    kw = {"dtype": out.dtype, "device": out.device}
    if left:
        out[:, :, :left] *= torch.tensor([(x + 1.0) / left for x in range(left)], **kw)
    if right:
        out[:, :, w - right:] *= torch.tensor([(x + 1) / right for x in range(right)][::-1], **kw)
    if top:
        out[:, :top, :] *= torch.tensor([(y + 1) / top for y in range(top)], **kw)[:, None]
    if bottom:
        out[:, h - bottom:, :] *= torch.tensor([(y + 1) / bottom for y in range(bottom)][::-1], **kw)[:, None]
    return out


QUANTIZE_DITHERS = ("none", "floyd-steinberg", "bayer-2", "bayer-4", "bayer-8", "bayer-16")


def quantize_frames_parallel(args: Mapping[str, Any], original: Callable[..., Any]) -> torch.Tensor:
    """Core Quantize Image converts and quantizes each frame on its own with PIL, one after the other. Here the SAME
    function (the original node, one frame per call) runs frame by frame in a thread pool: PIL releases the GIL while
    it quantizes, the frames do not depend on each other and PIL is deterministic, so the result is the original's
    (bit-identical, tested) - measured 5.8-7.6x faster at 720p / 1080p on 8 threads
    (docs/evidence/L2.54/quantize_adapter_probe.json). The output keeps the frame order (and the alpha channel the
    original appends)."""
    from concurrent.futures import ThreadPoolExecutor

    image = args["image"]
    frames = list(torch.split(image, 1, dim=0))
    workers = max(1, min(len(frames), 8, os.cpu_count() or 1))

    def one(frame: torch.Tensor) -> torch.Tensor:
        out = _first_tensor(original(**{**args, "image": frame}))
        if out is None:
            raise RuntimeError("the original returned no image")
        return out

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="c2c-quantize") as ex:
        return torch.cat(list(ex.map(one, frames)), dim=0)


def _node_output(value: Any) -> Any:
    """A V3 NodeOutput, as the original V3 node returns (a plain tuple outside ComfyUI, for the tests)."""
    try:
        from comfy_api.latest import io  # noqa: WPS433 - core only exists inside ComfyUI
    except Exception:  # noqa: BLE001
        return (value,)
    return io.NodeOutput(value)


def _first_tensor(result: Any) -> torch.Tensor | None:
    """The first output tensor of a V3 NodeOutput / V1 tuple."""
    for attr in ("result", "args"):
        val = getattr(result, attr, None)
        if isinstance(val, (tuple, list)) and val and torch.is_tensor(val[0]):
            return val[0]
    if isinstance(result, (tuple, list)) and result and torch.is_tensor(result[0]):
        return result[0]
    return None


@dataclass
class Adapter:
    class_id: str
    version: int
    supports: Callable[[Mapping[str, Any]], bool]
    run: Callable[[Mapping[str, Any]], torch.Tensor]
    wrap: Callable[[torch.Tensor], Any]
    selftest_cases: Callable[[], list[dict[str, Any]]]
    frame_input: str
    exact: bool = True
    # True: run(args, original) - the adapter calls the node's own function (e.g. per frame in parallel) instead of
    # re-implementing it, so no code of the original is copied and the result is the original's by construction
    needs_original: bool = False
    state: dict[str, Any] = field(default_factory=dict)

    def call(self, args: Mapping[str, Any], original: Callable[..., Any]) -> torch.Tensor:
        return self.run(args, original) if self.needs_original else self.run(args)


def _grow_cases() -> list[dict[str, Any]]:
    g = torch.Generator().manual_seed(7)
    cases = []
    for (n, h, w) in ((3, 9, 11), (2, 1, 5), (2, 6, 1)):
        m = (torch.rand(n, h, w, generator=g) > 0.6).float() * torch.rand(n, h, w, generator=g)
        m[:, 0, :] = torch.rand(n, w, generator=g)
        for expand in (0, 1, 3, -1, -2):
            for tapered in (True, False):
                cases.append({"mask": m.clone(), "expand": expand, "tapered_corners": tapered})
    return cases


def _grow_supports(args: Mapping[str, Any]) -> bool:
    m = args.get("mask")
    return (torch.is_tensor(m) and m.dtype in (torch.float32, torch.float16, torch.float64) and m.ndim in (2, 3)
            and isinstance(args.get("expand"), int) and isinstance(args.get("tapered_corners"), bool)
            and m.device.type == "cpu")   # core's own path is CPU-only (m.numpy()); a GPU mask runs the original


_SIDES = ("left", "top", "right", "bottom")


def _feather_cases() -> list[dict[str, Any]]:
    g = torch.Generator().manual_seed(11)
    cases = []
    for (n, h, w) in ((3, 9, 11), (2, 1, 5), (2, 6, 1)):
        m = torch.rand(n, h, w, generator=g)
        for dt in (torch.float32, torch.float64):
            for sides in ((0, 0, 0, 0), (1, 1, 1, 1), (3, 0, 5, 2), (8, 8, 8, 8), (40, 2, 40, 2)):
                cases.append({"mask": m.to(dt), **dict(zip(_SIDES, sides))})
    return cases


def _feather_supports(args: Mapping[str, Any]) -> bool:
    m = args.get("mask")
    return (torch.is_tensor(m) and m.dtype in (torch.float32, torch.float64) and m.ndim in (2, 3)
            and all(isinstance(args.get(k), int) and not isinstance(args.get(k), bool) and args[k] >= 0 for k in _SIDES)
            # half precision: core multiplies in float and rounds once, a half ramp would round twice. GPU: not yet
            # validated on a GPU (design slice 3), so a CUDA mask runs the original.
            and m.device.type == "cpu")


def _quantize_cases() -> list[dict[str, Any]]:
    g = torch.Generator().manual_seed(13)
    cases = []
    for (n, h, w, c) in ((3, 12, 17, 3), (2, 5, 4, 4), (2, 1, 9, 3)):
        img = torch.rand(n, h, w, c, generator=g)
        for colors, dither in ((256, "none"), (4, "floyd-steinberg"), (16, "bayer-4"), (8, "bayer-2"), (2, "none")):
            cases.append({"image": img.clone(), "colors": colors, "dither": dither})
    return cases


def _quantize_supports(args: Mapping[str, Any]) -> bool:
    img = args.get("image")
    colors = args.get("colors")
    return (torch.is_tensor(img) and img.ndim == 4 and int(img.shape[0]) >= 2 and int(img.shape[-1]) in (3, 4)
            and img.dtype == torch.float32 and img.device.type == "cpu"     # the original converts with .numpy()
            and isinstance(colors, int) and not isinstance(colors, bool) and 1 <= colors <= 256
            and args.get("dither") in QUANTIZE_DITHERS)


ADAPTERS: dict[str, Adapter] = {
    "GrowMask": Adapter(
        class_id="GrowMask", version=1, supports=_grow_supports,
        run=lambda a: grow_mask_batched(a["mask"], a["expand"], a["tapered_corners"]),
        wrap=_node_output, selftest_cases=_grow_cases, frame_input="mask",
    ),
    "FeatherMask": Adapter(
        class_id="FeatherMask", version=1, supports=_feather_supports,
        run=lambda a: feather_mask_strips(a["mask"], a["left"], a["top"], a["right"], a["bottom"]),
        wrap=_node_output, selftest_cases=_feather_cases, frame_input="mask",
    ),
    "ImageQuantize": Adapter(
        class_id="ImageQuantize", version=1, supports=_quantize_supports, run=quantize_frames_parallel,
        wrap=_node_output, selftest_cases=_quantize_cases, frame_input="image", needs_original=True,
    ),
}


# ── validation, measured choice, persistence ────────────────────────────────────────────────────────────────────────

_LOCK = threading.Lock()
_PROFILES: dict[str, dict[str, Any]] | None = None
_PROFILE_PATH: Path | None = None
DECISIONS: list[dict[str, Any]] = []          # the last calls, for the diagnostics (bounded)


def fingerprint(func: Callable[..., Any]) -> str:
    try:
        src = inspect.getsource(func)
    except (OSError, TypeError):
        src = repr(getattr(func, "__code__", func))
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def _profile_path() -> Path | None:
    override = os.environ.get("C2C_AUTOBATCH_PROFILES", "").strip()
    if override:
        return Path(override)
    try:
        import folder_paths  # noqa: WPS433

        return Path(folder_paths.get_user_directory()) / "default" / "c2c" / "autobatch_profiles.json"
    except Exception:
        return None


def _profiles() -> dict[str, dict[str, Any]]:
    global _PROFILES, _PROFILE_PATH
    if _PROFILES is None:
        _PROFILE_PATH = _profile_path()
        _PROFILES = {}
        if _PROFILE_PATH and _PROFILE_PATH.is_file():
            try:
                data = json.loads(_PROFILE_PATH.read_text(encoding="utf-8"))
                if data.get("version") == PROFILE_VERSION:
                    _PROFILES = dict(data.get("profiles") or {})
            except Exception:  # noqa: BLE001 - an unreadable file only costs a re-measure
                _PROFILES = {}
    return _PROFILES


def _save_profiles() -> None:
    path = _PROFILE_PATH
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": PROFILE_VERSION, "profiles": _PROFILES}, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001
        log.debug("[C2C autobatch] profiles not saved: %s", exc)


def bucket(t: torch.Tensor) -> str:
    frames = int(t.shape[0]) if t.ndim >= 3 else 1
    pixels = int(t.shape[-1]) * int(t.shape[-2]) if t.ndim >= 2 else int(t.numel())
    return f"{str(t.dtype).replace('torch.', '')}|px2^{max(0, int(math.log2(max(1, pixels))))}|f2^{max(0, int(math.log2(max(1, frames))))}"


def profile_key(adapter: Adapter, fp: str, t: torch.Tensor) -> str:
    return "|".join([adapter.class_id, f"v{adapter.version}", fp[:16], t.device.type,
                     f"torch{torch.__version__.split('+')[0]}", bucket(t)])


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b))


def validate(adapter: Adapter, original: Callable[..., Any]) -> tuple[bool, str]:
    """Self-test against the original, once per original fingerprint. Inputs must come back unmodified."""
    fp = fingerprint(original)
    st = adapter.state
    if st.get("fp") == fp and "ok" in st:
        return st["ok"], st["reason"]
    ok, reason = True, "self-test passed"
    try:
        for case in adapter.selftest_cases():
            before = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in case.items()}
            ref = _first_tensor(original(**case))
            got = adapter.call(case, original)
            if ref is None or not _same(ref, got):
                ok, reason = False, f"differs from the original for {{{', '.join(f'{k}={v}' for k, v in case.items() if not torch.is_tensor(v))}}}"
                break
            if any(torch.is_tensor(v) and not torch.equal(v, case[k]) for k, v in before.items()):
                ok, reason = False, "mutated its input"
                break
    except Exception as exc:  # noqa: BLE001
        ok, reason = False, f"self-test failed: {exc}"
    st.update(fp=fp, ok=ok, reason=reason)
    if not ok:
        log.warning("[C2C autobatch] adapter for %s disabled: %s", adapter.class_id, reason)
    return ok, reason


def emit_decision(entry: dict[str, Any]) -> None:
    """Tag a decision with the node that is running (core sets server.last_node_id before each node) and send it to
    the browser as ``c2c.autobatch.decision`` for the node badge + the sidebar table. Never raises."""
    try:
        from server import PromptServer  # noqa: WPS433

        srv = getattr(PromptServer, "instance", None)
        if srv is None:
            return
        entry.setdefault("node", getattr(srv, "last_node_id", None))
        if getattr(srv, "client_id", None) is not None and entry.get("node") is not None:
            srv.send_sync("c2c.autobatch.decision", dict(entry), srv.client_id)
    except Exception:  # noqa: BLE001 - diagnostics must never break a run
        pass


def _record(entry: dict[str, Any]) -> None:
    emit_decision(entry)
    DECISIONS.append(entry)
    del DECISIONS[:-50]


def try_adapter(class_id: str, original: Callable[..., Any], args: Mapping[str, Any]) -> tuple[bool, Any]:
    """(True, result) when the adapter produced the result; (False, None) -> the caller runs its normal path.
    ``original(**kwargs)`` must call the node's ORIGINAL function (not the wrapper)."""
    adapter = ADAPTERS.get(class_id)
    if adapter is None or not adapters_enabled() or not adapter.supports(args):
        return False, None
    ok, reason = validate(adapter, original)
    t = args[adapter.frame_input]
    if not ok:
        _record({"label": class_id, "strategy": "original", "reason": f"adapter off: {reason}"})
        return False, None
    fp = adapter.state["fp"]
    key = profile_key(adapter, fp, t)
    frames = int(t.shape[0]) if t.ndim >= 3 else 1
    with _LOCK:
        prof = _profiles().get(key)
    if prof is None:
        # measure once on a slice of at most SLICE_FRAMES frames: original vs adapter, same inputs, same result
        k = min(frames, SLICE_FRAMES)
        sl = dict(args)
        sl[adapter.frame_input] = t[:k] if t.ndim >= 3 else t
        t0 = time.perf_counter()
        ref = _first_tensor(original(**sl))
        t1 = time.perf_counter()
        got = adapter.call(sl, original)
        t2 = time.perf_counter()
        if ref is None or not _same(ref, got):
            adapter.state.update(ok=False, reason="differed from the original on a real input")
            _record({"label": class_id, "strategy": "original", "reason": "adapter off: differed on a real input"})
            return False, None
        orig_pf, adap_pf = (t1 - t0) / k, (t2 - t1) / k
        prof = {"choice": "adapter" if adap_pf < orig_pf else "original",
                "original_s_per_frame": orig_pf, "adapter_s_per_frame": adap_pf, "measured_frames": k,
                "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with _LOCK:
            _profiles()[key] = prof
            _save_profiles()
    if prof["choice"] != "adapter":
        _record({"label": class_id, "strategy": "original", "frames": frames, "reason": "original measured faster here",
                 "speedup_predicted": round(prof["original_s_per_frame"] / max(1e-12, prof["adapter_s_per_frame"]), 2)})
        return False, None
    t0 = time.perf_counter()
    try:
        out = adapter.call(args, original)
    except Exception as exc:  # noqa: BLE001 - no side effects happened: the original runs instead
        _record({"label": class_id, "strategy": "original", "reason": f"adapter error, fell back: {exc}"})
        return False, None
    took = time.perf_counter() - t0
    predicted = prof["adapter_s_per_frame"] * frames
    if predicted > 0 and took > REMEASURE_IF_SLOWER * predicted and took > 0.05:
        with _LOCK:
            _profiles().pop(key, None)        # measure again next time
    _record({"label": class_id, "strategy": "adapter", "frames": frames, "device": t.device.type,
             "seconds": round(took, 4),
             "speedup_predicted": round(prof["original_s_per_frame"] / max(1e-12, prof["adapter_s_per_frame"]), 2)})
    return True, adapter.wrap(out)


def status() -> dict[str, Any]:
    return {
        "enabled": adapters_enabled(),
        "chunk_adapters": {k: {"version": a.version, "validated": a.state.get("ok"), "reason": a.state.get("reason")}
                           for k, a in CHUNK_ADAPTERS.items()},
        "adapters": {k: {"version": a.version, "validated": a.state.get("ok"), "reason": a.state.get("reason")}
                     for k, a in ADAPTERS.items()},
        "profiles": dict(_profiles()),
        "decisions": list(DECISIONS),
    }


# ── zero-loss CHUNK adapters (L9.527) ───────────────────────────────────────────────────────────────────────────────
#
# Five nodes the generic chunker either refuses (non-frame outputs: ImageResizeKJv2's width / height) or can get WRONG
# (CropByBBoxes indexes its per-frame bbox list by the chunk-local frame number; ImageBlend skips its resize when a
# 1-frame tail chunk happens to have the second image's shape; ImageCompositeMasked repeats source / mask to the
# destination's / source's batch). A chunk adapter knows the node's batch rules: which inputs are sliced, which stay
# whole, which outputs are stitched and which are constant, and the smallest legal chunk. It never re-implements the
# node: each chunk is the ORIGINAL call, so the result is the unbatched one by construction - and it is still
# self-tested against the unbatched call (torch.equal, dtype, shape) for chunk sizes 1, 2, 3 before the first use and
# again whenever the original's source changes. Arguments outside ``supports`` run the original unchunked.
# OOM: a chunk that runs out of memory is retried at half the size (never below the legal minimum).

def _batch0(t: Any) -> int:
    return int(t.shape[0]) if torch.is_tensor(t) and t.ndim >= 3 else 1


@dataclass
class ChunkAdapter:
    class_id: str
    version: int
    # args -> None (unsupported: run the original unchunked) or a plan dict:
    #   {"n": frames, "slice": {name: "frames" | "bboxes"}, "min_chunk": int, "outputs": ["cat" | "const", ...]}
    plan: Callable[[Mapping[str, Any]], dict[str, Any] | None]
    selftest_cases: Callable[[], list[dict[str, Any]]]
    v3: bool = True
    state: dict[str, Any] = field(default_factory=dict)


def _slice_args(args: Mapping[str, Any], plan: Mapping[str, Any], s: int, e: int) -> dict[str, Any]:
    out = dict(args)
    for name, how in plan["slice"].items():
        v = args[name]
        if how == "frames":
            out[name] = v[s:e]
        elif how == "bboxes":   # core CropByBBoxes: frame i uses bboxes[min(i, len - 1)]
            out[name] = [v[min(i, len(v) - 1)] for i in range(s, e)]
    return out


def _result_values(result: Any) -> tuple[Any, ...]:
    for attr in ("result", "args"):
        val = getattr(result, attr, None)
        if isinstance(val, (tuple, list)):
            return tuple(val)
    if isinstance(result, (tuple, list)):
        return tuple(result)
    raise TypeError(f"unexpected node result {type(result).__name__}")


def _merge(parts: list[tuple[Any, ...]], kinds: list[str], sizes: list[int]) -> tuple[Any, ...]:
    merged = []
    for i, kind in enumerate(kinds):
        vals = [p[i] for p in parts]
        if kind == "auto":   # per-frame when every chunk returned one frame per input frame, else a constant
            per_frame = all(torch.is_tensor(v) and v.ndim >= 3 and int(v.shape[0]) == k for v, k in zip(vals, sizes))
            kind = "cat" if per_frame else "const"
        if kind == "cat":
            merged.append(torch.cat(vals, dim=0) if len(vals) > 1 else vals[0])
        else:   # constant per call: every chunk must agree, else the plan was wrong -> caller falls back
            first = vals[0]
            for v in vals[1:]:
                same = torch.equal(first, v) if torch.is_tensor(first) and torch.is_tensor(v) else first == v
                if not same:
                    raise AutobatchAdapterMismatch(f"output {i} differs between chunks")
            merged.append(first)
    return tuple(merged)


class AutobatchAdapterMismatch(RuntimeError):
    pass


def _is_oom_exc(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if isinstance(oom, type) and isinstance(exc, oom):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def run_chunks(adapter: ChunkAdapter, original: Callable[..., Any], args: Mapping[str, Any], plan: Mapping[str, Any],
               chunk: int, on_oom: Callable[[int, int], None] | None = None) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Call ``original`` chunk by chunk and stitch. Returns (values, info). OOM halves the chunk (>= min_chunk)."""
    n, lo = int(plan["n"]), max(1, int(plan.get("min_chunk", 1)))
    chunk = max(lo, min(int(chunk), n))
    parts: list[tuple[Any, ...]] = []
    s, calls, sizes, ooms = 0, 0, [], 0
    while s < n:
        e = min(n, s + chunk)
        if 0 < n - e < lo:              # never leave a tail below the legal minimum: fold it into this chunk
            e = n
        try:
            res = original(**_slice_args(args, plan, s, e))
        except Exception as exc:  # noqa: BLE001
            if _is_oom_exc(exc) and chunk > lo and e - s > lo:
                new = max(lo, chunk // 2)
                if on_oom is not None:
                    on_oom(chunk, new)
                chunk = new
                ooms += 1
                continue
            raise
        parts.append(_result_values(res))
        calls += 1
        sizes.append(e - s)
        s = e
    return _merge(parts, list(plan["outputs"]), sizes), {"chunks": calls, "chunk_sizes": sizes, "final_chunk": chunk,
                                                         "oom_retries": ooms}


def _wrap_values(adapter: ChunkAdapter, values: tuple[Any, ...]) -> Any:
    if not adapter.v3:
        return values
    try:
        from comfy_api.latest import io  # noqa: WPS433
    except Exception:  # noqa: BLE001
        return values
    return io.NodeOutput(*values)


# per-node plans ------------------------------------------------------------------------------------------------------

def _is_cpu_float(t: Any) -> bool:
    return torch.is_tensor(t) and t.is_floating_point() and t.device.type == "cpu"


def _plan_mask_to_image(a: Mapping[str, Any]) -> dict[str, Any] | None:
    m = a.get("mask")
    if not (_is_cpu_float(m) and m.ndim == 3):
        return None
    return {"n": int(m.shape[0]), "slice": {"mask": "frames"}, "min_chunk": 1, "outputs": ["cat"]}


def _plan_composite(a: Mapping[str, Any]) -> dict[str, Any] | None:
    d, s, m = a.get("destination"), a.get("source"), a.get("mask")
    if not (_is_cpu_float(d) and _is_cpu_float(s) and d.ndim == 4 and s.ndim == 4):
        return None
    n, sb = int(d.shape[0]), int(s.shape[0])
    if sb not in (1, n):                 # core repeats / truncates source to the destination's batch
        return None
    sl: dict[str, str] = {"destination": "frames"}
    if sb == n and n > 1:
        sl["source"] = "frames"
    if m is not None:
        if not _is_cpu_float(m):
            return None
        mb = int(m.reshape((-1, m.shape[-2], m.shape[-1])).shape[0])
        # core repeats the source to the destination's batch FIRST, then the mask to that batch (measured: a 1-frame
        # source with a per-frame mask uses every mask frame)
        if mb == n and m.ndim == 3 and n > 1:
            sl["mask"] = "frames"
        elif mb != 1:
            return None
    return {"n": n, "slice": sl, "min_chunk": 1, "outputs": ["cat"]}


def _plan_blend(a: Mapping[str, Any]) -> dict[str, Any] | None:
    i1, i2 = a.get("image1"), a.get("image2")
    if not (_is_cpu_float(i1) and _is_cpu_float(i2) and i1.ndim == 4 and i2.ndim == 4):
        return None
    if a.get("blend_mode") not in ("normal", "multiply", "screen", "overlay", "soft_light", "difference"):
        return None
    b1, b2 = int(i1.shape[0]), int(i2.shape[0])
    n = max(b1, b2)
    if b1 not in (1, n) or b2 not in (1, n):
        return None
    sl = {k: "frames" for k, b in (("image1", b1), ("image2", b2)) if b == n and n > 1}
    # core resizes image2 when the shapes differ: with a 1-frame side and equal H/W that happens only because the
    # batches differ, so a 1-frame chunk would skip it -> chunks of at least 2 frames there
    same_hw = tuple(i1.shape[1:3]) == tuple(i2.shape[1:3])
    min_chunk = 2 if (same_hw and b1 != b2) else 1
    return {"n": n, "slice": sl, "min_chunk": min_chunk, "outputs": ["cat"]}


def _plan_crop_bboxes(a: Mapping[str, Any]) -> dict[str, Any] | None:
    img, bb = a.get("image"), a.get("bboxes")
    if not (_is_cpu_float(img) and img.ndim == 4):
        return None
    n = int(img.shape[0])
    if isinstance(bb, dict):            # one box for every frame: passed whole to each chunk
        return {"n": n, "slice": {"image": "frames"}, "min_chunk": 1, "outputs": ["cat"]}
    if not isinstance(bb, list) or not bb:
        return None
    for i in range(n):                  # an empty frame is skipped by core and an all-empty call returns the input:
        fb = bb[min(i, len(bb) - 1)]    # frames would not line up -> only lists with a box in every frame
        if not isinstance(fb, list) or not fb or not all(isinstance(b, dict) for b in fb):
            return None
    return {"n": n, "slice": {"image": "frames", "bboxes": "bboxes"}, "min_chunk": 1, "outputs": ["cat"]}


def _plan_resize_kj(a: Mapping[str, Any]) -> dict[str, Any] | None:
    img, m = a.get("image"), a.get("mask")
    if not (_is_cpu_float(img) and img.ndim == 4):
        return None
    if a.get("device", "cpu") != "cpu" or a.get("upscale_method") == "nvidia_rtx_vsr":
        return None
    n, h, w = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
    sl = {"image": "frames"}
    mask_out = "auto"                   # no mask: the 64x64 placeholder, or KJ's pad mask (one per frame)
    if m is not None:
        if not _is_cpu_float(m):
            return None
        placeholder = tuple(m.shape[-2:]) == (64, 64) and (h != 64 or w != 64)
        if placeholder:
            pass                        # KJ drops it: as if there were no mask
        elif m.ndim == 3 and int(m.shape[0]) == n:
            sl["mask"] = "frames"
            mask_out = "cat"
        else:                           # a 1-frame mask stays 1 frame in KJ's output: chunking would repeat it
            return None
    return {"n": n, "slice": sl, "min_chunk": 1, "outputs": ["cat", "const", "const", mask_out]}


# self-test inputs: small, HDR (> 1 and < 0), odd frame counts -------------------------------------------------------

def _hdr(shape: tuple[int, ...], seed: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(*shape, generator=g) * 3.0 - 0.5).to(dtype)


def _cases_mask_to_image() -> list[dict[str, Any]]:
    return [{"mask": _hdr((5, 6, 7), 1)}, {"mask": _hdr((3, 4, 5), 2, torch.float16)}]


def _cases_composite() -> list[dict[str, Any]]:
    d = _hdr((5, 8, 9, 3), 3)
    return [
        {"destination": d, "source": _hdr((5, 4, 5, 3), 4), "x": 2, "y": 1, "resize_source": False,
         "mask": _hdr((5, 4, 5), 5).clamp(0, 1)},
        {"destination": d, "source": _hdr((1, 4, 5, 4), 6), "x": 0, "y": 3, "resize_source": False, "mask": None},
        {"destination": d, "source": _hdr((1, 4, 5, 3), 6), "x": 6, "y": 5, "resize_source": False,
         "mask": _hdr((5, 4, 5), 5).clamp(0, 1)},
        {"destination": d, "source": _hdr((5, 3, 3, 3), 7), "x": 1, "y": 1, "resize_source": True,
         "mask": _hdr((1, 6, 6), 8).clamp(0, 1)},
    ]


def _cases_blend() -> list[dict[str, Any]]:
    a = _hdr((5, 6, 7, 3), 9)
    cases = []
    for mode in ("normal", "multiply", "screen", "overlay", "soft_light", "difference"):
        cases.append({"image1": a, "image2": _hdr((5, 6, 7, 3), 10), "blend_factor": 0.4, "blend_mode": mode})
    cases.append({"image1": a, "image2": _hdr((1, 6, 7, 3), 11), "blend_factor": 0.7, "blend_mode": "overlay"})
    cases.append({"image1": a, "image2": _hdr((1, 4, 9, 4), 12), "blend_factor": 0.5, "blend_mode": "soft_light"})
    cases.append({"image1": _hdr((1, 6, 7, 3), 13), "image2": _hdr((5, 6, 7, 3), 14), "blend_factor": 0.5,
                  "blend_mode": "screen"})
    return cases


def _cases_crop_bboxes() -> list[dict[str, Any]]:
    img = _hdr((5, 20, 24, 3), 15)
    per = [[{"x": 2 + i, "y": 1, "width": 9, "height": 7 + i}] for i in range(3)]     # shorter than the batch
    return [
        {"image": img, "bboxes": per, "output_width": 64, "output_height": 64, "padding": 2, "keep_aspect": "pad"},
        {"image": img, "bboxes": per, "output_width": 72, "output_height": 64, "padding": 0,
         "keep_aspect": "stretch"},
        {"image": img, "bboxes": {"x": 3, "y": 2, "width": 10, "height": 8}, "output_width": 64,
         "output_height": 64, "padding": 1, "keep_aspect": "stretch"},
    ]


def _cases_resize_kj() -> list[dict[str, Any]]:
    img = _hdr((5, 12, 16, 3), 16)
    base = {"image": img, "width": 20, "height": 10, "pad_color": "0, 0, 0", "crop_position": "center",
            "divisible_by": 2, "unique_id": None, "device": "cpu"}
    return [
        {**base, "upscale_method": "bilinear", "keep_proportion": "stretch", "mask": None},
        {**base, "upscale_method": "bicubic", "keep_proportion": "pad", "mask": _hdr((5, 12, 16), 17).clamp(0, 1)},
        {**base, "upscale_method": "area", "keep_proportion": "crop", "mask": None},
        {**base, "upscale_method": "nearest-exact", "keep_proportion": "resize", "mask": None},
    ]


CHUNK_ADAPTERS: dict[str, ChunkAdapter] = {
    "MaskToImage": ChunkAdapter("MaskToImage", 1, _plan_mask_to_image, _cases_mask_to_image),
    "ImageCompositeMasked": ChunkAdapter("ImageCompositeMasked", 1, _plan_composite, _cases_composite),
    "ImageBlend": ChunkAdapter("ImageBlend", 1, _plan_blend, _cases_blend),
    "CropByBBoxes": ChunkAdapter("CropByBBoxes", 1, _plan_crop_bboxes, _cases_crop_bboxes),
    "ImageResizeKJv2": ChunkAdapter("ImageResizeKJv2", 1, _plan_resize_kj, _cases_resize_kj, v3=False),
}

SELFTEST_CHUNKS = (1, 2, 3)


def _values_equal(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if torch.is_tensor(x) or torch.is_tensor(y):
            if not (torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape and x.dtype == y.dtype
                    and bool(torch.equal(x, y))):
                return False
        elif x != y:
            return False
    return True


def validate_chunk_adapter(adapter: ChunkAdapter, original: Callable[..., Any]) -> tuple[bool, str]:
    """Unbatched vs chunked (1, 2, 3 frames) on the adapter's cases; once per original fingerprint."""
    fp = fingerprint(original)
    st = adapter.state
    if st.get("fp") == fp and "ok" in st:
        return st["ok"], st["reason"]
    ok, reason = True, "self-test passed"
    try:
        for case in adapter.selftest_cases():
            plan = adapter.plan(case)
            if plan is None:
                ok, reason = False, "a self-test case is not supported by its own plan"
                break
            ref = _result_values(original(**case))
            for k in SELFTEST_CHUNKS:
                got, _ = run_chunks(adapter, original, case, plan, k)
                if not _values_equal(ref, got):
                    ok, reason = False, f"chunk {k} differs from the unbatched call"
                    break
            if not ok:
                break
    except Exception as exc:  # noqa: BLE001
        ok, reason = False, f"self-test failed: {type(exc).__name__}: {exc}"
    st.update(fp=fp, ok=ok, reason=reason)
    if not ok:
        log.warning("[C2C autobatch] chunk adapter for %s disabled: %s", adapter.class_id, reason)
    return ok, reason


def frame_tensors(adapter: ChunkAdapter, args: Mapping[str, Any], plan: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    return {k: args[k] for k, how in plan["slice"].items() if how == "frames" and torch.is_tensor(args[k])}


def run_chunk_adapter(class_id: str, original: Callable[..., Any], args: Mapping[str, Any],
                      choose_chunk: Callable[[dict[str, torch.Tensor], int], int | None]) -> tuple[bool, Any]:
    """(True, result) when the adapter ran the node (chunked or as one call); (False, None) -> run the original
    unchunked (never the generic chunker: these nodes' batch rules are not generic). ``choose_chunk(frames, n)``
    returns the chunk size (None or >= n: one call)."""
    adapter = CHUNK_ADAPTERS.get(class_id)
    if adapter is None or not adapters_enabled():
        return False, None
    try:
        plan = adapter.plan(args)
    except Exception:  # noqa: BLE001 - an odd argument the plan did not foresee: the original runs unchunked
        plan = None
    if plan is None or int(plan["n"]) <= 1:
        return False, None
    n = int(plan["n"])
    chunk = choose_chunk(frame_tensors(adapter, args, plan), n)
    ok, reason = validate_chunk_adapter(adapter, original)
    if not ok:
        _record({"label": class_id, "strategy": "original", "reason": f"chunk adapter off: {reason}"})
        return False, None
    if chunk is None or chunk >= n:
        chunk = n                         # one call, but an OOM still halves it

    def _oom(old: int, new: int) -> None:
        log.warning("[C2C autobatch] %s: out of memory at %d frames, retrying at %d", class_id, old, new)

    t0 = time.perf_counter()
    try:
        values, info = run_chunks(adapter, original, args, plan, chunk, on_oom=_oom)
    except AutobatchAdapterMismatch as exc:   # no side effects: the original runs instead
        adapter.state.update(ok=False, reason=f"differed on a real input: {exc}")
        _record({"label": class_id, "strategy": "original", "reason": "chunk adapter off: differed on a real input"})
        return False, None
    if info["chunks"] > 1:
        _record({"label": class_id, "strategy": "chunked-adapter", "frames": n, "chunks": info["chunks"],
                 "chunk_size": info["final_chunk"], "oom_retries": int(info["oom_retries"]), "seconds": round(time.perf_counter() - t0, 4)})
    return True, _wrap_values(adapter, values)
