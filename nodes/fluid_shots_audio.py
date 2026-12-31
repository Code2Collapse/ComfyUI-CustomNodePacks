"""Fluid Shots & Audio FX — temporal normalizer pair + audio reverser.

FluidShotEncoderMEC  — measures optical-flow motion per frame pair (Farneback)
    and inserts flow-warped in-between frames wherever pixel displacement
    exceeds `max_px_per_frame`, producing a constant-speed video that AI video
    models (Wan 2.1/2.2) can track without face-morphing. Emits a TIMEMAP.
FluidShotDecoderMEC  — selects exactly the frames of the AI output that
    correspond to the ORIGINAL input frames (index-list retiming, the same
    `images[indexes]` pattern as VHS issue #389's Rerate snippet), restoring
    the original frame count and speed-ramp pacing.
AudioReverserMEC     — reverses AUDIO ({"waveform": [B,C,S], "sample_rate"})
    via torch.flip on the sample dim; emits a TIMEMAP with the timestamp map.

TIMEMAP is a plain dict passed natively between nodes (custom type string).

Design notes (research-grounded):
  * Per-pair insert counts mirror ComfyUI-Frame-Interpolation's list-multiplier
    scheduling (generic_frame_loop pads/uses one multiplier per frame pair).
  * Interpolation is flow-warp + cross-fade (cv2.remap along ±t·flow); falls
    back to linear blend, then frame duplication, if OpenCV/flow fails.
  * AUDIO dict contract verified against comfy_extras/nodes_audio.py and VHS.
"""

import json
import math
import logging
import os
import re

import numpy as np
import torch
try:                                                   # L9.111: Stop reaches the per-frame loops
    from ._interrupt_check import check as _ic_check
except ImportError:  # loaded by file path (tests / tools)
    try:
        from _interrupt_check import check as _ic_check
    except ImportError:
        def _ic_check() -> None:
            return None

logger = logging.getLogger(__name__)

_MAX_INSERTS_PER_PAIR = 16   # safety cap so one cut can't explode the batch
_MAX_OUT_FACTOR = 4          # L9.264: the whole clip may grow to at most 4x its frames (+16), or RAM runs out
_FLOW_PROC_LONG_SIDE = 384   # downscale for Farneback speed; magnitudes rescaled
# Frame grids (audit 2026-11-27): the encoder's output count is B + the in-betweens, which is generally NOT on a
# model's frame grid (Wan 4n+1, MiniMax H3 17n+5). A model that trims or pads the batch to its grid makes the
# decoder fall back to its proportional, approximate mapping (its info output says by how much). For exact timing,
# keep the frame count unchanged between encoder and decoder.


def _to_gray_u8(frame_t, scale):
    """IMAGE frame [H,W,C] float 0-1 -> downscaled gray uint8 numpy."""
    import cv2
    a = (frame_t.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    if scale < 1.0:
        a = cv2.resize(a, (max(8, int(a.shape[1] * scale)), max(8, int(a.shape[0] * scale))),
                       interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def _flow_and_motion(g0, g1, rescale):
    """Farneback flow between gray frames -> (flow [h,w,2], motion_px @ full res).

    Motion metric = 95th-percentile flow magnitude (robust to static borders),
    rescaled back to full-resolution pixels.
    """
    import cv2
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None,
                                        0.5, 3, 21, 3, 5, 1.2, 0)
    mag = np.linalg.norm(flow, axis=2)
    motion = float(np.percentile(mag, 95.0)) * rescale
    return flow, motion


MOTION_METRICS = ("global p95", "local tiles")   # L9.171: appended choice; "global p95" = the metric above
_TILES = 4


def _motion_from_flow(flow, rescale, metric):
    """Motion of one pair in full-resolution pixels. "global p95": the 95th percentile of the whole flow magnitude
    (the metric of _flow_and_motion). "local tiles": the frame cut into a 4x4 grid, the largest of the tiles' 95th
    percentiles - a small fast subject on a still background then counts as fast (A25 spec item 90.1)."""
    mag = np.linalg.norm(flow, axis=2)
    if metric != "local tiles":
        return float(np.percentile(mag, 95.0)) * rescale
    h, w = mag.shape[:2]
    best = 0.0
    for ty in range(_TILES):
        for tx in range(_TILES):
            tile = mag[ty * h // _TILES:(ty + 1) * h // _TILES, tx * w // _TILES:(tx + 1) * w // _TILES]
            if tile.size:
                best = max(best, float(np.percentile(tile, 95.0)))
    return best * rescale


def _cut_distance(g0, g1):
    """Bhattacharyya distance (0 = same, 1 = unrelated) of two gray frames' 64-bin histograms (A25 spec item 90.2)."""
    import cv2
    h0 = cv2.calcHist([g0], [0], None, [64], [0, 256])
    h1 = cv2.calcHist([g1], [0], None, [64], [0, 256])
    return float(cv2.compareHist(h0, h1, cv2.HISTCMP_BHATTACHARYYA))


def _audio_parts(audio):
    """(waveform as [B,C,S], restore fn) so retimed audio keeps the rank it came in with."""
    w = audio["waveform"]
    if w.ndim == 3:
        return w, lambda x: x
    if w.ndim == 2:
        return w.unsqueeze(0), lambda x: x.squeeze(0)
    return w.reshape(1, 1, -1), lambda x: x.reshape(-1)


def retime_audio(audio, positions, batch):
    """Audio made on the expanded timeline (`batch` frames) brought back onto the source frames (A25 spec item 89.1).

    Source frame k sat at expanded position positions[k]; between those knots the map is linear, after the last knot
    it runs on at speed 1. Each output sample is linearly interpolated from the expanded waveform."""
    if audio is None:
        return None
    if not (isinstance(audio, dict) and torch.is_tensor(audio.get("waveform"))):
        raise ValueError("FluidShotDecoder: audio must be an AUDIO dict with a 'waveform' tensor.")
    w, restore = _audio_parts(audio)
    n_src = len(positions)
    S = int(w.shape[-1])
    if n_src < 2 or batch < 1 or S < 2:
        return audio
    spf = S / float(batch)
    s_out = int(round(n_src * spf))
    u = np.arange(s_out, dtype=np.float64) / spf
    knots = np.arange(n_src, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    v = np.interp(u, knots, pos)
    after = u > knots[-1]
    v[after] = pos[-1] + (u[after] - knots[-1])
    x = np.clip(v * spf, 0.0, S - 1.0)
    i0 = np.floor(x).astype(np.int64)
    i1 = np.minimum(i0 + 1, S - 1)
    frac = torch.from_numpy((x - i0).astype(np.float32)).to(device=w.device, dtype=w.dtype)
    out = (w.index_select(-1, torch.from_numpy(i0).to(w.device)) * (1.0 - frac)
           + w.index_select(-1, torch.from_numpy(i1).to(w.device)) * frac)
    res = dict(audio)
    res["waveform"] = restore(out)
    return res


def integrity_report(images, selected, count_mismatch, missing):
    """Missing / repeated / out-of-order / identical-content frames of the decoder's pick (A25 spec item 89.2).
    Compared one frame pair at a time (no copy of the batch)."""
    repeated, non_mono, dup = [], [], []
    with torch.no_grad():
        for k in range(1, len(selected)):
            if selected[k] == selected[k - 1]:
                repeated.append(k)
                continue
            if selected[k] < selected[k - 1]:
                non_mono.append(k)
            if float((images[selected[k]] - images[selected[k - 1]]).abs().max()) <= 1e-6:
                dup.append(k)
    return {"ok": not (count_mismatch or missing or repeated or non_mono or dup),
            "count_mismatch": bool(count_mismatch), "missing": list(missing), "repeated": repeated,
            "non_monotonic": non_mono, "content_duplicates": dup}


def _warp_mid(a_u8, b_u8, flow, t):
    """Flow-warp intermediate at fraction t between full-res RGB frames (uint8 or float32; the result is float32
    in the same value range).

    Backward-warp approximation: A sampled at p - t*F, B at p + (1-t)*F,
    cross-faded. flow is at processing scale; rescaled to full res here.
    """
    import cv2
    h, w = a_u8.shape[:2]
    fh, fw = flow.shape[:2]
    fx = cv2.resize(flow[..., 0], (w, h), interpolation=cv2.INTER_LINEAR) * (w / fw)
    fy = cv2.resize(flow[..., 1], (w, h), interpolation=cv2.INTER_LINEAR) * (h / fh)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    a_w = cv2.remap(a_u8, gx - t * fx, gy - t * fy, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    b_w = cv2.remap(b_u8, gx + (1.0 - t) * fx, gy + (1.0 - t) * fy, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return ((1.0 - t) * a_w.astype(np.float32) + t * b_w.astype(np.float32))


# ── L9.631: production speed-ramp round trip (owner spec 2026-12-22, relayed by Neon) ───────────────────────────────
# Every addition below is appended and optional. At the defaults (mode auto_flow, interp_engine farneback, frame_grid
# none, max_out_factor 4, nothing wired) the frames and the TIMEMAP are bit-identical to the node before L9.631.

ENC_MODES = ("auto_flow", "uniform", "manual_curve", "external_curve")
INTERP_ENGINES = ("farneback", "auto (RIFE -> RAFT -> DIS -> Farneback)", "rife", "raft_bidirectional", "opencv_dis",
                  "duplicate (analysis only)", "best flow (occlusion-safe)")   # the last one appended 2026-12-31
_ENGINE_KEY = {INTERP_ENGINES[0]: "farneback", INTERP_ENGINES[1]: "auto", INTERP_ENGINES[2]: "rife",
               INTERP_ENGINES[3]: "raft_bidirectional", INTERP_ENGINES[4]: "opencv_dis",
               INTERP_ENGINES[5]: "duplicate", INTERP_ENGINES[6]: "flow_hq"}
FRAME_GRIDS = ("none", "MiniMax H3", "Wan", "LTX")
_GRID_KEY = {"MiniMax H3": "MiniMax H3 (17n+5)", "Wan": "Wan 2.x (4n+1)", "LTX": "LTX / LTX-2 (8n+1)"}
RESTORE_MODES = ("exact_pick", "shutter_blend", "flow_motion_blur", "flow_motion_blur (clean)")
COUNT_CHANGES = ("stretched over the clip", "cut or added at the end")   # the first one = the old behaviour
_MAX_PAIR_FACTOR = float(_MAX_INSERTS_PER_PAIR + 1)   # one pair can become at most 17 output steps
_FLOW_HQ_LONG_SIDE = 1024    # RAFT / DIS flow is estimated at most at this size, then scaled to the plate
_CONSISTENCY_PX = 1.5        # fwd/bwd flow disagreement (plate pixels) above which a pixel counts as occluded


class CurveError(ValueError):
    """A ramp curve that cannot be read. The message says what is wrong in plain words."""


def _frame_grid_mod():
    try:
        from . import _frame_grid as fg
    except ImportError:  # loaded by file path (tests / tools)
        import _frame_grid as fg  # type: ignore
    return fg


def _flow_hq_mod():
    try:
        from . import _fluid_flow_hq as hq
    except ImportError:  # loaded by file path (tests / tools)
        import _fluid_flow_hq as hq  # type: ignore
    return hq


def _finite(x, what):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise CurveError(f"{what} must be a number, got {x!r}.") from None
    if not math.isfinite(v):
        raise CurveError(f"{what} must be a finite number, got {x!r}.")
    return v


def _clamp_factors(factors, notes):
    out, low, high = [], 0, 0
    for f in factors:
        if f < 1.0:
            low += 1
            f = 1.0
        elif f > _MAX_PAIR_FACTOR:
            high += 1
            f = _MAX_PAIR_FACTOR
        out.append(float(f))
    if low:
        notes.append(f"{low} frame pair(s) asked for a speed-up (slowdown below 1x); the encoder never drops source "
                     f"frames, so they stay at 1x.")
    if high:
        notes.append(f"{high} frame pair(s) asked for more than {_MAX_PAIR_FACTOR:g}x; capped at {_MAX_PAIR_FACTOR:g}x "
                     f"({_MAX_INSERTS_PER_PAIR} in-betweens per pair).")
    return out


def _factors_from_speed_knots(knots, n_pairs, relative):
    """[(frame, speed)] -> slowdown factor per pair. speed = source frames per output frame (1 = as shot, 0.25 =
    4x slower, the Nuke OFlow / Resolve meaning); linear between knots, held flat outside them, sampled at each pair's
    middle (i + 0.5)."""
    if not knots:
        raise CurveError("the curve has no keys.")
    pts = sorted((_finite(f, "a key's frame"), _finite(s, "a key's speed")) for f, s in knots)
    if relative:
        f0 = pts[0][0]
        pts = [(f - f0, s) for f, s in pts]
    for f, s in pts:
        if s <= 0.0:
            raise CurveError(f"speed must be above 0 (0 is a freeze, below 0 plays backwards); the key at frame {f:g} "
                             f"has speed {s:g}. A freeze or reverse cannot be restored exactly.")
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    mids = np.arange(n_pairs, dtype=np.float64) + 0.5
    return list(1.0 / np.interp(mids, xs, ys))


def _factors_from_map(points, n_src):
    """[(out_frame, src_frame)] retime map (Nuke TimeWarp lookup, CSV out_frame,src_frame) -> slowdown per pair.

    Frame numbers are taken relative to the first key. Source frame k sits where the map reaches k (inverse,
    linear between keys); past the last key the clip runs on at speed 1."""
    if len(points) < 2:
        raise CurveError("a retime map needs at least two keys (output frame, source frame).")
    pts = sorted((_finite(o, "an output frame"), _finite(s, "a source frame")) for o, s in points)
    o0, s0 = pts[0]
    o = np.array([p[0] - o0 for p in pts], dtype=np.float64)
    s = np.array([p[1] - s0 for p in pts], dtype=np.float64)
    if np.any(np.diff(o) <= 0):
        raise CurveError("the retime map has two keys on the same output frame.")
    if np.any(np.diff(s) <= 0):
        k = int(np.argmax(np.diff(s) <= 0))
        raise CurveError(f"the retime map does not move forward between output frames {o[k] + o0:g} and "
                         f"{o[k + 1] + o0:g} (source {s[k] + s0:g} -> {s[k + 1] + s0:g}). A freeze or a reverse "
                         f"cannot be restored exactly.")
    ks = np.arange(n_src, dtype=np.float64)
    pos = np.interp(ks, s, o)
    after = ks > s[-1]
    pos[after] = o[-1] + (ks[after] - s[-1])
    return list(np.diff(pos))


def _factors_from_ramp_json(obj, n_pairs, relative=False):
    """JSON ramp: a list of {frame, speed} (or {frame, factor}) knots and/or {start, end, factor} ranges, or a dict
    with "knots" / "ranges" lists. Ranges are applied after the knots and win where they overlap."""
    if isinstance(obj, dict):
        items = list(obj.get("knots") or obj.get("keys") or []) + list(obj.get("ranges") or [])
        if not items:
            raise CurveError('the JSON object needs a "knots" or "ranges" list.')
    elif isinstance(obj, list):
        items = obj
    else:
        raise CurveError("the ramp JSON must be a list of knots/ranges or an object with \"knots\" / \"ranges\".")
    knots, ranges = [], []
    for it in items:
        if not isinstance(it, dict):
            raise CurveError(f"every ramp entry must be an object, got {it!r}.")
        if "start" in it or "end" in it:
            if "factor" not in it:
                raise CurveError(f"a range needs start, end and factor: {it!r}.")
            a = _finite(it.get("start", 0), "a range start")
            b = _finite(it.get("end", n_pairs + 1), "a range end")
            if b <= a:
                raise CurveError(f"a range must end after it starts: {it!r}.")
            ranges.append((a, b, _finite(it["factor"], "a range factor")))
        elif "frame" in it:
            if "speed" in it:
                sp = _finite(it["speed"], "a knot speed")
            elif "factor" in it:
                fa = _finite(it["factor"], "a knot factor")
                if fa <= 0:
                    raise CurveError(f"a knot factor must be above 0: {it!r}.")
                sp = 1.0 / fa
            else:
                raise CurveError(f"a knot needs frame and speed (or factor): {it!r}.")
            knots.append((it["frame"], sp))
        elif ("out_frame" in it or "out" in it) and ("src_frame" in it or "src" in it):
            raise CurveError("mixing a retime map (out_frame/src_frame) with knots/ranges is not supported.")
        else:
            raise CurveError(f"unrecognised ramp entry {it!r}: use {{frame, speed}} or {{start, end, factor}}.")
    factors = _factors_from_speed_knots(knots, n_pairs, relative) if knots else [1.0] * n_pairs
    for a, b, f in ranges:
        for i in range(n_pairs):
            if a <= i < b:
                factors[i] = f
    return factors


def _json_map_points(obj):
    items = obj if isinstance(obj, list) else (obj.get("map") if isinstance(obj, dict) else None)
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        return None
    first = items[0]
    if not (("out_frame" in first or "out" in first) and ("src_frame" in first or "src" in first)):
        return None
    pts = []
    for it in items:
        try:
            pts.append((it["out_frame"] if "out_frame" in it else it["out"],
                        it["src_frame"] if "src_frame" in it else it["src"]))
        except (KeyError, TypeError):
            raise CurveError(f"every map entry needs out_frame and src_frame: {it!r}.") from None
    return pts


_NUKE_SKIP = re.compile(r"^[A-Za-z]$|^[stuv]-?[\d.]+(e-?\d+)?$")


def _parse_nuke_curve(text):
    """Keys of the first `curve ...` in Nuke .nk text. `x<n>` sets the frame, each number is the value at the current
    frame and moves it on by 1; interpolation letters (K L C R Z ...) and slopes (s/t/u/v<n>) are skipped."""
    m = re.search(r"curve\b([^{}]*)", text)
    if not m:
        raise CurveError("no Nuke curve found.")
    x, keys = 1.0, []
    for tok in m.group(1).split():
        if tok.startswith("x") and len(tok) > 1:
            x = _finite(tok[1:], f"the Nuke frame {tok!r}")
            continue
        if _NUKE_SKIP.match(tok):
            continue
        try:
            v = float(tok)
        except ValueError:
            raise CurveError(f"cannot read {tok!r} in the Nuke curve.") from None
        if not math.isfinite(v):
            raise CurveError(f"the Nuke curve has a non-finite value {tok!r}.")
        keys.append((x, v))
        x += 1.0
    if len(keys) < 2:
        raise CurveError("the Nuke curve needs at least two keys.")
    return keys


def _parse_csv_curve(text):
    """Resolve / AE style CSV. Header `frame,speed` (speed%/percent = percent) or `out_frame,src_frame`; without a
    header two numeric columns are read as frame,speed."""
    rows = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    kind, pct, data = "speed", False, []
    for n, ln in enumerate(rows):
        cells = [c.strip().strip('"') for c in re.split(r"[,;\t]|\s+", ln) if c.strip()]
        try:
            vals = [float(c.rstrip("%")) for c in cells]
        except ValueError:
            if n == 0 and not data:
                head = " ".join(cells).lower()
                if "src" in head or "source" in head:
                    kind = "map"
                elif "speed" in head or "%" in head or "percent" in head:
                    kind = "speed"
                    pct = "%" in head or "percent" in head
                else:
                    raise CurveError(f"unknown CSV header {ln!r}: use frame,speed or out_frame,src_frame.")
                continue
            raise CurveError(f"CSV line {n + 1} is not numbers: {ln!r}.") from None
        if len(vals) < 2:
            raise CurveError(f"CSV line {n + 1} needs two columns: {ln!r}.")
        if any("%" in c for c in cells[1:2]):
            pct = True
        data.append((vals[0], vals[1]))
    if len(data) < 2 and kind == "map":
        raise CurveError("the CSV map needs at least two rows.")
    if not data:
        raise CurveError("the CSV has no rows.")
    if kind == "speed" and pct:
        data = [(f, s / 100.0) for f, s in data]
    return kind, data


def parse_external_curve(text, n_src):
    """external_curve_text -> (slowdown factor per pair, format name). Raises CurveError in plain words."""
    t = (text or "").strip()
    if not t:
        raise CurveError("external_curve_text is empty. Paste a Nuke curve, a frame,speed / out_frame,src_frame "
                         "CSV, or JSON.")
    n_pairs = max(0, n_src - 1)
    nuke = re.search(r"\bcurve\b", t) is not None
    if t[0] in "[{" and not (nuke and t.startswith("{")):
        try:
            obj = json.loads(t)
        except json.JSONDecodeError as exc:
            raise CurveError(f"the JSON does not parse ({exc.msg} at line {exc.lineno}, column {exc.colno}).") \
                from None
        pts = _json_map_points(obj)
        if pts is not None:
            return _factors_from_map(pts, n_src), "json map"
        return _factors_from_ramp_json(obj, n_pairs), "json ramp"
    if nuke:
        keys = _parse_nuke_curve(t)
        low = t.lower()
        if "lookup" in low or "speed" not in low:
            return _factors_from_map(keys, n_src), "nuke lookup"
        return _factors_from_speed_knots(keys, n_pairs, relative=True), "nuke speed"
    kind, data = _parse_csv_curve(t)
    if kind == "map":
        return _factors_from_map(data, n_src), "csv map"
    return _factors_from_speed_knots(data, n_pairs, relative=True), "csv speed"


def parse_ramp_curve_json(text, n_src):
    t = (text or "").strip()
    if not t:
        raise CurveError("ramp_curve_json is empty. Draw a curve on the node or paste [{\"frame\": 0, \"speed\": 0.5}, "
                         "...] or [{\"start\": 10, \"end\": 20, \"factor\": 4}].")
    try:
        obj = json.loads(t)
    except json.JSONDecodeError as exc:
        raise CurveError(f"ramp_curve_json does not parse ({exc.msg} at line {exc.lineno}, column {exc.colno}).") \
            from None
    pts = _json_map_points(obj)
    if pts is not None:
        return _factors_from_map(pts, n_src)
    return _factors_from_ramp_json(obj, max(0, n_src - 1))


def plan_inserts(factors):
    """Slowdown per pair -> in-betweens per pair. Source frame k lands on round(sum of the factors before it), and
    every source frame keeps its own output frame, so the original frames are restored exactly."""
    pos, r_prev, out = 0.0, 0, []
    for f in factors:
        pos += float(f)
        r = max(r_prev + 1, int(math.floor(pos + 0.5)))
        out.append(min(_MAX_INSERTS_PER_PAIR, r - r_prev - 1))
        r_prev = r_prev + 1 + out[-1]
    return out


# ── interpolation engines ──────────────────────────────────────────────────────────────────────────────────────────
_RIFE_CACHE = {}


def _load_rife():
    """(IFNet model, path) from ComfyUI's models/frame_interpolation via the core loader, or (None, reason). Never
    downloads anything. Tests replace this function."""
    try:
        import folder_paths
        names = [n for n in folder_paths.get_filename_list("frame_interpolation") if "rife" in n.lower()]
    except Exception as exc:  # noqa: BLE001
        return None, f"no ComfyUI model folders ({type(exc).__name__})"
    if not names:
        return None, "no RIFE weights in models/frame_interpolation"
    path = folder_paths.get_full_path("frame_interpolation", sorted(names)[0])
    if path in _RIFE_CACHE:
        return _RIFE_CACHE[path], path
    try:
        import comfy.utils
        from comfy_extras.nodes_frame_interpolation import FrameInterpolationModelLoader
        from comfy_extras.frame_interpolation_models.ifnet import IFNet
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        model = FrameInterpolationModelLoader._detect_and_load(sd)
        if not isinstance(model, IFNet):
            return None, f"{path} is not a RIFE (IFNet) model"
        model = model.eval().float()
    except Exception as exc:  # noqa: BLE001
        return None, f"RIFE weights {path} did not load ({type(exc).__name__}: {exc})"
    _RIFE_CACHE.clear()
    _RIFE_CACHE[path] = model
    return model, path


def _torch_device():
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:  # noqa: BLE001
        return torch.device("cpu")


@torch.no_grad()
def _rife_mid(model, a, b, t):
    """RIFE in-between of two [H,W,C] frames at their own float values (no clamp: the result blends warped copies of
    the inputs, so HDR values pass through). C must be 3."""
    dev = next(model.parameters()).device
    h, w = int(a.shape[0]), int(a.shape[1])
    align = int(getattr(model, "pad_align", 64) or 1)
    ph, pw = (-h) % align, (-w) % align

    def prep(x):
        y = x.detach().to(device=dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        return torch.nn.functional.pad(y, (0, pw, 0, ph), mode="replicate") if (ph or pw) else y
    out = model(prep(a), prep(b), timestep=float(t))
    return out[0, :, :h, :w].permute(1, 2, 0).float().cpu()


def _raft_available():
    try:
        from .propainter_bridge import load_raft
    except Exception as exc:  # noqa: BLE001
        return False, f"RAFT code not importable ({type(exc).__name__})"
    try:
        load_raft()
        return True, "RAFT"
    except Exception as exc:  # noqa: BLE001
        return False, f"RAFT weights unavailable ({type(exc).__name__}: {exc})"


def _dis_available():
    try:
        import cv2
        return hasattr(cv2, "DISOpticalFlow_create"), "OpenCV DIS"
    except ImportError:
        return False, "OpenCV is not installed"


def _flow_pair_cv2_dis(a, b):
    """Fallback when compute_flow is not importable: DIS a->b and b->a on 8-bit gray copies (estimation only)."""
    import cv2

    def g(x):
        y = (x[..., :3].detach().float().cpu().clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
        return cv2.cvtColor(y, cv2.COLOR_RGB2GRAY) if y.shape[-1] == 3 else y[..., 0]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga, gb = g(a), g(b)
    f = torch.from_numpy(dis.calc(ga, gb, None)).float()
    r = torch.from_numpy(dis.calc(gb, ga, None)).float()
    return f, r


def _bidir_flow(a, b, engine):
    """Forward (a->b: a(x) ~ b(x + fwd)) and backward (b->a: b(x) ~ a(x + bwd)) flow at the plate's size, [H,W,2]
    pixels. Estimated on a copy at most _FLOW_HQ_LONG_SIDE long (RAFT / DIS read 0..1 gray or 0..255; the plate itself
    is never clamped)."""
    H, W = int(a.shape[0]), int(a.shape[1])
    s = min(1.0, _FLOW_HQ_LONG_SIDE / float(max(H, W)))
    a3, b3 = a[..., :3].float().cpu(), b[..., :3].float().cpu()
    if a3.shape[-1] < 3:
        a3, b3 = a3[..., :1].expand(-1, -1, 3), b3[..., :1].expand(-1, -1, 3)
    if s < 1.0:
        h, w = max(8, int(round(H * s))), max(8, int(round(W * s)))
        rs = lambda x: torch.nn.functional.interpolate(x.permute(2, 0, 1)[None], size=(h, w), mode="area")[0] \
            .permute(1, 2, 0)
        a3, b3 = rs(a3), rs(b3)
    backend = "auto" if engine == "raft_bidirectional" else "opencv_dis"
    try:
        from .propainter_flow_refine import compute_flow
    except Exception:  # noqa: BLE001 - loaded by file path: DIS straight from OpenCV
        if backend != "opencv_dis":
            raise
        fwd, bwd = _flow_pair_cv2_dis(a3, b3)
    else:
        fwd, _w, _c, bwd = compute_flow(a3[None], b3[None], return_bwd=True, backend=backend)
        fwd, bwd = fwd[0].float(), bwd[0].float()
    if fwd.shape[0] != H or fwd.shape[1] != W:
        h, w = int(fwd.shape[0]), int(fwd.shape[1])
        up = lambda f: torch.nn.functional.interpolate(f.permute(2, 0, 1)[None], size=(H, W), mode="bilinear",
                                                       align_corners=False)[0].permute(1, 2, 0)
        k = torch.tensor([W / float(w), H / float(h)], dtype=torch.float32)
        fwd, bwd = up(fwd) * k, up(bwd) * k
    return fwd.contiguous(), bwd.contiguous()


def _sample(img_hwc, disp_hw2):
    """img sampled at x + disp(x) (bilinear, border), raw float values (convex weights: no new extremes)."""
    H, W = int(img_hwc.shape[0]), int(img_hwc.shape[1])
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    gx = (xx + disp_hw2[..., 0]) * (2.0 / max(W - 1, 1)) - 1.0
    gy = (yy + disp_hw2[..., 1]) * (2.0 / max(H - 1, 1)) - 1.0
    grid = torch.stack((gx, gy), dim=-1)[None]
    out = torch.nn.functional.grid_sample(img_hwc.permute(2, 0, 1)[None].float(), grid, mode="bilinear",
                                          padding_mode="border", align_corners=True)
    return out[0].permute(1, 2, 0)


def _consistency(fwd, bwd, thr):
    """1 where a pixel's forward flow is cancelled by the backward flow where it lands (visible in both frames)."""
    back = _sample(bwd, fwd)
    return ((fwd + back).norm(dim=-1) < thr).float()[..., None]


def _bidir_mid(a, b, fwd, bwd, va, vb, t):
    """Occlusion-aware in-between at t (Super SloMo flow approximation, Jiang et al. 2018): both frames are warped to
    t; each counts where it is visible (fwd/bwd consistency), weighted (1-t) / t. Convex weights on raw float32 plates:
    values above 1 or below 0 pass through untouched."""
    ft0 = -(1.0 - t) * t * fwd + t * t * bwd
    ft1 = (1.0 - t) * (1.0 - t) * fwd - t * (1.0 - t) * bwd
    a_w, b_w = _sample(a, ft0), _sample(b, ft1)
    w0 = (1.0 - t) * _sample(va, ft0)
    w1 = t * _sample(vb, ft1)
    den = w0 + w1
    both_hidden = den < 1e-6
    w0 = torch.where(both_hidden, torch.full_like(w0, 1.0 - t), w0)
    w1 = torch.where(both_hidden, torch.full_like(w1, t), w1)
    return (w0 * a_w + w1 * b_w) / (w0 + w1)


_PATH_RE = re.compile(r"(?:[A-Za-z]:)?[\\/](?:[^\s'\"\\/:]+[\\/])+([^\s'\"\\/:]+)")


def _short_why(why) -> str:
    """One line, no absolute paths (bare file names only), at most 200 characters: the reason lands in the shared
    motion_report_json, so a pasted report never carries this machine's folders."""
    first = next((ln.strip() for ln in str(why).splitlines() if ln.strip()), "unavailable")
    first = _PATH_RE.sub(lambda m: m.group(1), first)
    return first if len(first) <= 200 else first[:197] + "..."


def _resolve_engine(key, notes):
    """The engine to run for the requested key, after the availability fallback (never crashes)."""
    chain = {"auto": ["rife", "raft_bidirectional", "opencv_dis", "farneback"],
             "rife": ["rife", "raft_bidirectional", "opencv_dis", "farneback"],
             "raft_bidirectional": ["raft_bidirectional", "opencv_dis", "farneback"],
             "opencv_dis": ["opencv_dis", "farneback"]}.get(key, [key])
    rife = None
    for eng in chain:
        if eng == "rife":
            rife, why = _load_rife()
            if rife is not None:
                return eng, rife
            notes.append(f"RIFE not used: {_short_why(why)}.")
        elif eng == "raft_bidirectional":
            ok, why = _raft_available()
            if ok:
                return eng, None
            notes.append(f"RAFT not used: {_short_why(why)}.")
        elif eng == "opencv_dis":
            ok, why = _dis_available()
            if ok:
                return eng, None
            notes.append(f"DIS not used: {_short_why(why)}.")
        else:
            return eng, None
    return "farneback", None


def _expand_audio(audio, src_of_output, n_src, pad_frames):
    """Inverse of retime_audio: audio on the source frames stretched onto the slowed timeline. Output frame j plays the
    source time src_of_output[j] (linear between output frames); grid-pad frames get silence. Resampling, like a tape
    slowed down: pitch drops with the slowdown, and retime_audio undoes it."""
    if audio is None:
        return None
    if not (isinstance(audio, dict) and torch.is_tensor(audio.get("waveform"))):
        raise ValueError("FluidShotEncoder: audio must be an AUDIO dict with a 'waveform' tensor.")
    w, restore = _audio_parts(audio)
    S = int(w.shape[-1])
    n_out = len(src_of_output)
    if n_src < 1 or S < 2 or n_out < 1:
        return audio
    spf = S / float(n_src)
    s_out = int(round(n_out * spf))
    u = np.arange(s_out, dtype=np.float64) / spf
    knots = np.arange(n_out, dtype=np.float64)
    src = np.asarray(src_of_output, dtype=np.float64)
    v = np.interp(u, knots, src)
    after = u > knots[-1]
    v[after] = src[-1] + (u[after] - knots[-1])
    x = np.clip(v * spf, 0.0, S - 1.0)
    i0 = np.floor(x).astype(np.int64)
    i1 = np.minimum(i0 + 1, S - 1)
    frac = torch.from_numpy((x - i0).astype(np.float32)).to(device=w.device, dtype=w.dtype)
    out = (w.index_select(-1, torch.from_numpy(i0).to(w.device)) * (1.0 - frac)
           + w.index_select(-1, torch.from_numpy(i1).to(w.device)) * frac)
    if pad_frames > 0:
        out = torch.nn.functional.pad(out, (0, int(round(pad_frames * spf))))
    res = dict(audio)
    res["waveform"] = restore(out)
    return res


def _json_safe(obj):
    try:
        return json.loads(json.dumps(obj, default=lambda o: None))
    except (TypeError, ValueError):
        return None


# ── one schedule for several encoders (L9.681, owner 2026-12-29) ───────────────────────────────────────────────────
_LEADER_KEY = "c2c_fluid_time_map"      # where an encoder puts its TIMEMAP inside the video_info it passes on
_KEEP_MOTION_BYTES = 512 * 1024 * 1024  # RAFT / DIS flow kept for followers; later pairs keep the small Farneback flow


class _TimeMap(dict):
    """The TIMEMAP dict, plus what does not belong in JSON: the motion each in-between was made with. A second encoder
    that follows this one warps its own frames (a matte) with that motion, so its edges land on the plate's edges.
    A TIMEMAP that went through JSON is a plain dict: the schedule still holds, the follower measures its own flow."""
    motion = None        # {pair: ("flow", [h,w,2] fp32) | ("bidir", engine, fwd, bwd) | ("duplicate",)}
    size = None          # (H, W) of the leader's frames
    pair_px = None       # motion per pair, for the node's graph


def _small_flow(f):
    """[H,W,2] pixels -> float16 at most _FLOW_HQ_LONG_SIDE long, still in pixels of its own size."""
    H, W = int(f.shape[0]), int(f.shape[1])
    s = min(1.0, _FLOW_HQ_LONG_SIDE / float(max(H, W)))
    return _resize_flow(f, max(1, int(round(H * s))), max(1, int(round(W * s)))).half()


def _resize_flow(f, H, W):
    h, w = int(f.shape[0]), int(f.shape[1])
    f = f.float()
    if (h, w) == (H, W):
        return f
    y = torch.nn.functional.interpolate(f.permute(2, 0, 1)[None], size=(H, W), mode="bilinear",
                                        align_corners=False)[0].permute(1, 2, 0)
    return (y * torch.tensor([W / float(w), H / float(h)], dtype=torch.float32)).contiguous()


def _leader_time_map(follow_time_map, video_info, n_src, notes):
    """(leader TIMEMAP, "time_map" | "video_info") or (None, None). Raises when the two clips cannot be in step."""
    if follow_time_map is not None:
        tm, source = follow_time_map, "time_map"
        if not (isinstance(tm, dict) and tm.get("kind") == "fluid_shot"):
            raise ValueError("Fluid Shot Encoder: follow_time_map is not a Fluid Shot TIMEMAP. Wire the time_map "
                             "output of the other Fluid Shot Encoder.")
    else:
        tm, source = (video_info.get(_LEADER_KEY) if isinstance(video_info, dict) else None), "video_info"
        if not (isinstance(tm, dict) and tm.get("kind") == "fluid_shot"):
            return None, None
    count, out = int(tm.get("src_count") or 0), int(tm.get("out_count") or 0)
    if source == "video_info" and n_src == out != count:
        notes.append("video_info comes from an encoder that already slowed this clip: its schedule is not used again.")
        return None, None
    if n_src != count:
        raise ValueError(f"Fluid Shot Encoder: this clip has {n_src} frames, but the encoder it follows (through "
                         f"{source}) had {count}. Both must get the same frames: load the matte with the same start, "
                         f"count and frame rate as the plate, or unplug {source} to slow this clip on its own.")
    pos = [int(p) for p in tm.get("original_positions") or []]
    pad = int(tm.get("grid_pad_tail") or 0)
    if len(pos) != count or (pos and (pos[0] != 0 or any(b <= a for a, b in zip(pos, pos[1:]))
                                      or pad < 0 or pos[-1] + 1 + pad != out)):
        raise ValueError(f"Fluid Shot Encoder: the TIMEMAP from {source} is damaged (its frame positions do not add "
                         f"up). Run the leading encoder again.")
    return tm, source


def _retimed_video_info(video_info, n_frames):
    """video_info with the frame count (and duration) of `n_frames`; fps unchanged (the slowed clip plays longer)."""
    if not isinstance(video_info, dict):
        return video_info
    vi = dict(video_info)
    vi.pop(_LEADER_KEY, None)                 # the schedule belongs to the encoder that made it
    for cnt, dur, fps in (("loaded_frame_count", "loaded_duration", "loaded_fps"),
                          ("frame_count", "duration", "fps")):
        if cnt in vi:
            vi[cnt] = int(n_frames)
            try:
                f = float(vi.get(fps) or 0.0)
                if dur in vi and f > 0:
                    vi[dur] = n_frames / f
            except (TypeError, ValueError):
                pass
    return vi


def _mask_batch(mask, B, H, W, who):
    if mask is None:
        return None
    if not torch.is_tensor(mask):
        raise ValueError(f"{who}: mask must be a MASK tensor.")
    m = mask
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.ndim == 4 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.ndim != 3:
        raise ValueError(f"{who}: mask must be [B,H,W], got shape {tuple(mask.shape)}.")
    if int(m.shape[1]) != H or int(m.shape[2]) != W:
        raise ValueError(f"{who}: the mask is {int(m.shape[2])}x{int(m.shape[1])} but the images are {W}x{H}; "
                         f"resize the mask to the images first.")
    if int(m.shape[0]) == 1 and B > 1:
        m = m.expand(B, -1, -1)
    elif int(m.shape[0]) != B:
        raise ValueError(f"{who}: the mask has {int(m.shape[0])} frames but the images have {B}; wire a mask with "
                         f"the same frame count (or a single frame).")
    return m


def _pad_edges(x, multiple):
    """[B,H,W,...] with the right and bottom edge repeated up to a multiple of `multiple`. The picture itself stays at
    the top left, pixel for pixel, so cropping to the old size undoes it exactly."""
    ph, pw = (-int(x.shape[1])) % multiple, (-int(x.shape[2])) % multiple
    if ph:
        x = torch.cat([x, x[:, -1:].expand(-1, ph, *x.shape[2:])], dim=1)
    if pw:
        x = torch.cat([x, x[:, :, -1:].expand(-1, -1, pw, *x.shape[3:])], dim=2)
    return x


def _unpad_box(time_map, H, W):
    """((h, w) to crop the processed frames to, a note) from the encoder's edge padding. A whole-picture scale (an
    upscaler) is followed when it lands on whole pixels; any other size is left alone and said."""
    info = time_map.get("edge_pad")
    src = info.get("src") if isinstance(info, dict) else getattr(time_map, "size", None)
    if not src:
        return None, ""
    sh, sw = int(src[0]), int(src[1])
    if not isinstance(info, dict):
        if (H, W) != (sh, sw):
            return None, (f" Size changed: the encoder got {sw}x{sh}, these frames are {W}x{H}. If the model cropped "
                          f"them, the picture is shifted; set pad_to_multiple on the encoder so nothing is cropped.")
        return None, ""
    ph, pw = int(info["padded"][0]), int(info["padded"][1])
    k = H / float(ph)
    ch, cw = sh * k, sw * k
    if abs(pw * k - W) > 1e-6 or abs(ch - round(ch)) > 1e-6 or abs(cw - round(cw)) > 1e-6:
        return None, (f" Edge padding NOT removed: the encoder made {pw}x{ph}, these frames are {W}x{H}, which is not "
                      f"a whole-pixel scale of it.")
    return (int(round(ch)), int(round(cw))), f" Edge padding removed: {W}x{H} -> {int(round(cw))}x{int(round(ch))}."


def _roi_small(roi, i, shape_hw):
    """ROI of pair i (union of both frames) at the flow's size, as a boolean array."""
    import cv2
    n = int(roi.shape[0])
    r = torch.maximum(roi[min(i, n - 1)], roi[min(i + 1, n - 1)]).detach().float().cpu().numpy()
    r = cv2.resize(r, (int(shape_hw[1]), int(shape_hw[0])), interpolation=cv2.INTER_AREA)
    return r > 0.5


def _motion_in_roi(flow, rescale, metric, sel):
    mag = np.linalg.norm(flow, axis=2)
    if not sel.any():
        return None
    if metric != "local tiles":
        return float(np.percentile(mag[sel], 95.0)) * rescale
    h, w = mag.shape[:2]
    best = 0.0
    for ty in range(_TILES):
        for tx in range(_TILES):
            ys, xs = slice(ty * h // _TILES, (ty + 1) * h // _TILES), slice(tx * w // _TILES, (tx + 1) * w // _TILES)
            tsel = sel[ys, xs]
            if tsel.any():
                best = max(best, float(np.percentile(mag[ys, xs][tsel], 95.0)))
    return best * rescale


class _Followed(Exception):
    """Leaves the motion measurement of one pair early: the leading encoder already decided its in-betweens."""


class FluidShotEncoderMEC:
    """Normalize speed ramps: insert flow-warped frames where motion is fast."""

    TEMPORAL = True   # the whole clip is one job (never chunked by auto-batching)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Video frames [B,H,W,C] 0-1. Speed-ramped source."}),
                "max_px_per_frame": ("FLOAT", {
                    "default": 5.0, "min": 0.5, "max": 100.0, "step": 0.5,
                    "tooltip": "Max allowed pixel displacement between consecutive output frames "
                               "(95th-percentile optical-flow magnitude). Fast sections get "
                               "flow-warped in-betweens until each step is under this."}),
            },
            "optional": {
                # L9.171 (A25 spec item 90) - appended; at the defaults the frames and the TIMEMAP are as before
                "scene_cut_threshold": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "0 = off. Above 0: a pair of frames whose gray histograms differ by at least this "
                               "(Bhattacharyya distance, 0 = same .. 1 = unrelated; hard cuts are usually above "
                               "0.4) is a scene cut and gets no in-betweens, so two shots are never blended. The cut "
                               "pairs are listed in the TIMEMAP (scene_cuts)."}),
                "motion_metric": (list(MOTION_METRICS), {
                    "default": "global p95",
                    "tooltip": "global p95: motion = 95th percentile of the whole frame's flow (as before). local "
                               "tiles: the frame is cut into a 4x4 grid and the fastest tile counts, so a small fast "
                               "subject (a hand, a ball) on a still background also gets in-betweens."}),
                # L9.631 (owner speed-ramp spec 2026-12-22) - appended; the defaults keep the node as before
                "mode": (list(ENC_MODES), {"default": "auto_flow", "tooltip":
                    "auto_flow: in-betweens where the measured motion is above max_px_per_frame (as before). "
                    "uniform: every pair slowed by slow_factor. manual_curve: slowdown drawn on the node "
                    "(ramp_curve_json). external_curve: a Nuke TimeWarp/OFlow curve, a Resolve/AE CSV or JSON "
                    "pasted into external_curve_text. Every mode keeps each source frame unchanged on its own output "
                    "frame, so the decoder restores the original timing exactly."}),
                "slow_factor": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 16.0, "step": 0.25, "tooltip":
                    "uniform mode: how many times slower (2 = twice as many frames). Fractional factors place the "
                    "source frames on the nearest output frame."}),
                "interp_engine": (list(INTERP_ENGINES), {"default": INTERP_ENGINES[0], "tooltip":
                    "How the in-betweens are made. farneback: as before. auto: RIFE if its weights are in "
                    "models/frame_interpolation, else RAFT (ProPainter weights), else OpenCV DIS, else Farneback. "
                    "raft_bidirectional / opencv_dis: forward + backward flow with an occlusion (consistency) mask. "
                    "best flow (occlusion-safe): RAFT (when its weights are on disk) and DIS together, checked pixel "
                    "by pixel; uncovered background comes only from the frame that shows it, so there is no ghost; "
                    "sharp cubic sampling. The best choice for slow motion. "
                    "duplicate: the nearest source frame repeated, no synthetic pixels (analysis only). All warp the "
                    "raw float plate: HDR values above 1 and below 0 are kept. A missing engine falls back along the "
                    "chain; motion_report_json says which ran."}),
                "frame_grid": (list(FRAME_GRIDS), {"default": "none", "tooltip":
                    "Pad the slowed clip (last frame held) to a count the model accepts: MiniMax H3 17n+5, Wan 4n+1, "
                    "LTX 8n+1. The TIMEMAP records unpadded_out_count and grid_pad_tail so the decoder trims the "
                    "pad first and the timing stays exact."}),
                "max_out_factor": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 16.0, "step": 0.5, "tooltip":
                    "Safety cap: the slowed clip may have at most this many times the source frames (+16), or the "
                    "encoder stops with an error before RAM runs out."}),
                "ramp_curve_json": ("STRING", {"default": "", "tooltip":
                    "manual_curve mode: JSON list of {\"frame\": f, \"speed\": s} knots (speed 0.25 = 4x slower, "
                    "linear between knots) and/or {\"start\": a, \"end\": b, \"factor\": k} ranges (pairs a..b-1 "
                    "slowed k times). Frames are 0-based source frames. Written by the curve editor on the node."}),
                "external_curve_text": ("STRING", {"default": "", "multiline": True, "tooltip":
                    "external_curve mode: a Nuke curve ({curve x1 1 x50 25}; TimeWarp lookup = output -> source "
                    "frame, a text containing 'speed' and not 'lookup' = OFlow speed), a CSV with a header "
                    "frame,speed (speed% for percent) or out_frame,src_frame, or JSON. Frame numbers are relative "
                    "to the first key."}),
                "mask": ("MASK", {"tooltip": "Retimed in lockstep with the images (same in-between schedule and the "
                                             "same warp)."}),
                "roi_mask": ("MASK", {"tooltip": "auto_flow: measure motion only inside this mask (white), so a "
                                                 "camera pan in the background does not add in-betweens."}),
                "audio": ("AUDIO", {"tooltip": "Stretched onto the slowed timeline (the inverse of the decoder's "
                                               "audio retime) for audio-video models; grid-pad frames get silence."}),
                "video_info": ("*", {"tooltip": "Load Video's video_info: passed on with the slowed frame count "
                                                "(fps unchanged); the original is kept in the TIMEMAP for the "
                                                "decoder. From another Fluid Shot Encoder: this clip follows that "
                                                "encoder's timing frame for frame (see follow_time_map)."}),
                # L9.681 - appended, a socket only (no saved widget value moves)
                "follow_time_map": ("TIMEMAP", {"tooltip":
                    "The time_map of another Fluid Shot Encoder (the plate). This clip (a matte, a depth or control "
                    "video) then gets the same in-betweens on the same frames, made with the plate's motion, and the "
                    "same end padding; the timing settings of this node are not used. Both clips need the same number "
                    "of frames. Wins over video_info."}),
                # 2026-12-31 - appended last; 0 = as before
                "pad_to_multiple": ("INT", {"default": 0, "min": 0, "max": 128, "step": 8, "tooltip":
                    "0 = off. Above 0: the right and bottom edges are repeated until width and height are a multiple "
                    "of this (32 is safe for MiniMax H3, Wan and LTX), so the model has nothing to crop. A cropped "
                    "or resized picture comes back shifted. Fluid Shot Decoder removes the added edge again, so "
                    "every pixel returns to its place."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "TIMEMAP", "MASK", "AUDIO", "*", "STRING")
    RETURN_NAMES = ("normalized_images", "time_map", "normalized_mask", "normalized_audio", "video_info",
                    "motion_report_json")
    OUTPUT_TOOLTIPS = ("The frames with flow-warped in-betweens on fast sections (more frames than the input).",
                       "Where each original frame sits in the new batch - wire to Fluid Shot Decoder.",
                       "The wired mask on the slowed timeline (nothing when no mask is wired).",
                       "The wired audio stretched onto the slowed timeline (nothing when no audio is wired).",
                       "The wired video_info with the slowed frame count (nothing when none is wired).",
                       "JSON: motion per pair, in-betweens per pair, scene cuts, the engine that ran, notes, and the "
                       "TIMEMAP itself (paste it into the decoder's time_map_json to decode in another workflow).")
    FUNCTION = "encode"
    CATEGORY = "MEC/Temporal"
    DESCRIPTION = ("Analyzes optical-flow speed and inserts in-between frames on fast "
                   "sections so motion per frame is constant — safe for Wan-style AI video. "
                   "Pair with Fluid Shot Decoder to restore the original timing exactly.")

    def execute(self, images, max_px_per_frame, scene_cut_threshold=0.0, motion_metric="global p95", **kwargs):
        """Python API kept as before: returns (normalized_images, time_map). The graph runs encode()."""
        return self.encode(images, max_px_per_frame, scene_cut_threshold, motion_metric, **kwargs)["result"][:2]

    def encode(self, images, max_px_per_frame, scene_cut_threshold=0.0, motion_metric="global p95",
               mode="auto_flow", slow_factor=2.0, interp_engine=INTERP_ENGINES[0], frame_grid="none",
               max_out_factor=4.0, ramp_curve_json="", external_curve_text="", mask=None, roi_mask=None, audio=None,
               video_info=None, follow_time_map=None, pad_to_multiple=0):
        if motion_metric not in MOTION_METRICS:
            raise ValueError(f"FluidShotEncoder: unknown motion_metric {motion_metric!r}; use one of "
                             f"{', '.join(MOTION_METRICS)}.")
        if mode not in ENC_MODES:
            raise ValueError(f"FluidShotEncoder: unknown mode {mode!r}; use one of {', '.join(ENC_MODES)}.")
        if interp_engine not in _ENGINE_KEY:
            raise ValueError(f"FluidShotEncoder: unknown interp_engine {interp_engine!r}; use one of "
                             f"{', '.join(INTERP_ENGINES)}.")
        if frame_grid not in FRAME_GRIDS:
            raise ValueError(f"FluidShotEncoder: unknown frame_grid {frame_grid!r}; use one of "
                             f"{', '.join(FRAME_GRIDS)}.")
        engine_key = _ENGINE_KEY[interp_engine]
        notes = []
        cut_thr = float(scene_cut_threshold or 0.0)
        extended = cut_thr > 0.0 or motion_metric != "global p95"
        scene_cuts, pair_motion, all_motion, inserts = [], [], [], []
        if images.ndim == 3:
            images = images.unsqueeze(0)
        B = images.shape[0]
        H, W = int(images.shape[1]), int(images.shape[2])
        mask_b = _mask_batch(mask, int(B), H, W, "FluidShotEncoder")
        leader, follow_source = _leader_time_map(follow_time_map, video_info, int(B), notes)
        lead_motion = {}
        if leader is not None:
            if roi_mask is not None:
                notes.append("roi_mask is not used while this encoder follows another one.")
                roi_mask = None
            extended, cut_thr = False, 0.0
            lead_motion, lead_size = getattr(leader, "motion", None) or {}, getattr(leader, "size", None)
            if lead_motion and abs(lead_size[1] / lead_size[0] - W / H) > 0.01 * W / H:
                lead_motion = {}
                notes.append("This clip has another picture shape than the one it follows: same timing, but the "
                             "in-betweens use this clip's own motion.")
            elif not lead_motion and int(leader["out_count"]) > int(B):
                notes.append("The followed TIMEMAP carries no motion (it was loaded from text): same timing, but the "
                             "in-betweens use this clip's own motion.")
        kept, kept_bytes = {}, 0
        roi_b = None
        if roi_mask is not None and mode == "auto_flow":
            roi_b = roi_mask if roi_mask.ndim == 3 else roi_mask.unsqueeze(0)
        elif roi_mask is not None:
            notes.append("roi_mask is used by auto_flow only; ignored in this mode.")

        out_frames = [images[i] for i in range(min(int(B), 1))]
        out_masks = [mask_b[i] for i in range(min(int(B), 1))] if mask_b is not None else None
        original_positions = [0] if B >= 1 else []
        src_of_output = [0.0] if B >= 1 else []
        engine_used, engines_ran, rife_model = "farneback", set(), None

        if B >= 2:
            try:
                import cv2  # noqa: F401
            except ImportError:
                # L9.264 (CNP-NODES-2 audit): every pair's flow failed silently and the clip came back unchanged
                raise RuntimeError("Fluid Shot Encoder needs OpenCV (opencv-python) for optical flow, and it is not "
                                   "installed in ComfyUI's Python. Install opencv-python and run again.") from None
            max_out = int(math.floor(float(max_out_factor) * B + 1e-9)) + 16
            scale = min(1.0, _FLOW_PROC_LONG_SIDE / float(max(H, W)))
            rescale = 1.0 / scale if scale > 0 else 1.0
            max_px = max(0.5, float(max_px_per_frame))
            planned = None
            try:
                if leader is not None:
                    lp = [int(p) for p in leader["original_positions"]]
                    planned = [b - a - 1 for a, b in zip(lp, lp[1:])]
                    scene_cuts = [int(c) for c in leader.get("scene_cuts") or []]
                    lead_px = getattr(leader, "pair_px", None) or leader.get("pair_motion") or []
                    all_motion = list(lead_px) if len(lead_px) == B - 1 else [None] * (int(B) - 1)
                elif mode == "uniform":
                    planned = plan_inserts([max(1.0, float(slow_factor))] * (B - 1))
                elif mode == "manual_curve":
                    planned = plan_inserts(_clamp_factors(parse_ramp_curve_json(ramp_curve_json, int(B)), notes))
                elif mode == "external_curve":
                    fac, fmt = parse_external_curve(external_curve_text, int(B))
                    notes.append(f"external curve read as {fmt}.")
                    planned = plan_inserts(_clamp_factors(fac, notes))
            except CurveError as exc:
                field = "ramp_curve_json" if mode == "manual_curve" else "external_curve_text"
                raise ValueError(f"Fluid Shot Encoder: {field} cannot be used - {exc}") from None
            if engine_key != "farneback" and any(k not in lead_motion for k, n in enumerate(planned or [1]) if n):
                engine_used, rife_model = _resolve_engine(engine_key, notes)

            prev_gray = None
            for i in range(B - 1):
                _ic_check()
                a_t, b_t = images[i], images[i + 1]
                n_insert, flow, is_cut = 0, None, False
                measure = leader is None or (planned[i] > 0 and i not in lead_motion)
                try:
                    if not measure:
                        raise _Followed
                    g0 = prev_gray if prev_gray is not None else _to_gray_u8(a_t, scale)
                    g1 = _to_gray_u8(b_t, scale)
                    prev_gray = g1
                    flow, motion = _flow_and_motion(g0, g1, rescale)
                    if leader is not None:
                        raise _Followed
                    if roi_b is not None:
                        m_roi = _motion_in_roi(flow, rescale, motion_metric, _roi_small(roi_b, i, flow.shape[:2]))
                        if m_roi is None:
                            if not any(nt.startswith("roi_mask empty") for nt in notes):
                                notes.append("roi_mask empty on some pairs: the whole frame was measured there.")
                            m_roi = _motion_from_flow(flow, rescale, motion_metric) \
                                if motion_metric != "global p95" else motion
                        motion = m_roi
                    elif motion_metric != "global p95":
                        motion = _motion_from_flow(flow, rescale, motion_metric)
                    if extended:
                        pair_motion.append(round(float(motion), 4))
                    all_motion.append(round(float(motion), 4))
                    if cut_thr > 0.0 and _cut_distance(g0, g1) >= cut_thr:
                        scene_cuts.append(i)          # L9.171: a scene cut gets no in-betweens
                        motion = 0.0
                        is_cut = True
                    if motion > max_px and planned is None:
                        n_insert = min(_MAX_INSERTS_PER_PAIR,
                                       int(math.ceil(motion / max_px)) - 1)
                except _Followed:                     # the leader decided the timing; no motion statistics needed
                    if not measure:
                        prev_gray = None
                except Exception as exc:  # noqa: BLE001 — flow failure = no inserts
                    if len(all_motion) < i + 1:
                        all_motion.append(None)
                    logger.warning("FluidShotEncoder: flow failed on pair %d (%s); "
                                   "passing through.", i, exc)
                if planned is not None:
                    n_insert = 0 if is_cut else int(planned[i])
                inserts.append(int(n_insert))

                if leader is None and n_insert > 0 and len(out_frames) + n_insert + (B - 1 - i) > max_out:
                    raise RuntimeError(
                        f"Fluid Shot Encoder would make more than {max_out} frames from {B} (pair {i}: {n_insert} "
                        f"in-betweens). Raise max_px_per_frame (now {max_px:g}) or split the clip at the fast cut."
                        if mode == "auto_flow" else
                        f"Fluid Shot Encoder would make more than {max_out} frames from {B} (pair {i}: {n_insert} "
                        f"in-betweens, mode {mode}). Raise max_out_factor (now {float(max_out_factor):g}), lower the "
                        f"slowdown, or split the clip.")
                if n_insert > 0:
                    ts = [k / float(n_insert + 1) for k in range(1, n_insert + 1)]
                    keep = []
                    used = self._synth(engine_used, rife_model, images, mask_b, i, flow, ts, out_frames, out_masks,
                                       notes, given=lead_motion.get(i), keep=keep)
                    engines_ran.add(used)
                    size = sum(x.element_size() * x.nelement() for x in keep[0] if torch.is_tensor(x)) if keep else 0
                    if keep and kept_bytes + size > _KEEP_MOTION_BYTES:
                        keep, size = [], 0
                    if keep or flow is not None:
                        kept[i] = keep[0] if keep else ("flow", np.asarray(flow, dtype=np.float32))
                        kept_bytes += size
                    for t in ts:
                        src_of_output.append(float(i) + t)

                out_frames.append(b_t)
                if out_masks is not None:
                    out_masks.append(mask_b[i + 1])
                original_positions.append(len(out_frames) - 1)
                src_of_output.append(float(i + 1))

        if B >= 1:
            normalized = torch.stack(out_frames, dim=0)
        else:
            normalized = images
        unpadded = int(normalized.shape[0])
        grid_pad = 0
        if leader is not None:
            frame_grid = str(leader.get("frame_grid") or "none")
        if frame_grid != "none" and unpadded >= 1:
            if leader is not None:
                grid_pad = int(leader.get("grid_pad_tail") or 0)
            else:
                fg = _frame_grid_mod()
                plan = fg.plan_fit(unpadded, fg.GRIDS[_GRID_KEY[frame_grid]])
                grid_pad = int(plan.pad)
            if grid_pad > 0:
                normalized = torch.cat([normalized, normalized[-1:].expand(grid_pad, -1, -1, -1)], dim=0)
                if out_masks is not None:
                    out_masks.extend([out_masks[-1]] * grid_pad)
                src_of_output.extend([src_of_output[-1]] * grid_pad)
        norm_mask = torch.stack(out_masks, dim=0) if out_masks else (mask_b if mask_b is not None else None)
        multiple = int(pad_to_multiple or 0)
        if leader is not None:
            multiple = int((leader.get("edge_pad") or {}).get("multiple") or 0)
        if multiple > 1 and B >= 1:
            normalized = _pad_edges(normalized, multiple)
            norm_mask = _pad_edges(norm_mask, multiple) if norm_mask is not None else None

        tm = _TimeMap({"kind": "fluid_shot", "src_count": int(B),
                       "out_count": int(normalized.shape[0]),
                       "original_positions": original_positions,
                       "src_of_output": src_of_output})
        tm.motion, tm.size, tm.pair_px = kept, (H, W), list(all_motion)
        if leader is not None:                    # the settings that made this timing are the leader's, not ours
            tm.update({k: leader[k] for k in ("motion_metric", "pair_motion", "scene_cuts", "slow_factor")
                       if k in leader})
            tm["following"] = follow_source
            mode = str(leader.get("mode") or "auto_flow")
        if extended and B >= 2:                   # L9.171: only when a new feature is on (old TIMEMAPs unchanged)
            tm.update(motion_metric=motion_metric, pair_motion=pair_motion)
            if cut_thr > 0.0:
                tm["scene_cuts"] = scene_cuts
        # L9.631: new keys only when a new feature is on
        if mode != "auto_flow":
            tm.update(mode=mode, pair_inserts=list(inserts))
            if mode == "uniform" and leader is None:
                tm["slow_factor"] = float(slow_factor)
        if multiple > 1:
            tm["edge_pad"] = {"multiple": multiple, "src": [H, W],
                              "padded": [int(normalized.shape[1]), int(normalized.shape[2])]}
        used_name = "+".join(sorted(engines_ran)) if engines_ran else engine_used
        if engine_key != "farneback":
            tm.update(interp_engine=engine_key, engine_used=used_name)
        if roi_b is not None:
            tm["roi_mask"] = True
        if frame_grid != "none":
            tm.update(frame_grid=frame_grid, unpadded_out_count=unpadded, grid_pad_tail=grid_pad)
        if follow_source == "video_info" and isinstance(leader.get("video_info"), dict):
            video_info = dict(leader["video_info"])          # the info from before the leader slowed it
        if isinstance(video_info, dict) and _LEADER_KEY in video_info:
            video_info = {k: v for k, v in video_info.items() if k != _LEADER_KEY}
        if video_info is not None:
            tm["video_info"] = _json_safe(video_info)

        out_audio = _expand_audio(audio, src_of_output[:unpadded] if grid_pad else src_of_output, int(B), grid_pad) \
            if audio is not None else None
        out_vi = _retimed_video_info(video_info, int(normalized.shape[0])) if video_info is not None else None
        if isinstance(out_vi, dict):
            if multiple > 1:
                out_vi.update({k: v for k, v in (("loaded_width", int(normalized.shape[2])),
                                                 ("loaded_height", int(normalized.shape[1]))) if k in out_vi})
            out_vi[_LEADER_KEY] = tm
        report = {"mode": mode, "interp_engine": engine_key, "engine_used": used_name,
                  "src_count": int(B), "out_count": int(normalized.shape[0]), "unpadded_out_count": unpadded,
                  "grid_pad": grid_pad, "frame_grid": frame_grid, "pair_motion": all_motion, "inserts": inserts,
                  "scene_cuts": scene_cuts, "max_px_per_frame": float(max_px_per_frame), "notes": notes,
                  "time_map": tm}
        ui = {"c2c_fluid_enc": [{"src_count": int(B), "out_count": int(normalized.shape[0]),
                                 "unpadded_out_count": unpadded, "grid_pad": grid_pad, "pair_motion": all_motion,
                                 "inserts": inserts, "scene_cuts": scene_cuts, "engine_used": used_name,
                                 "mode": mode, "frame_grid": frame_grid}]}
        if leader is not None:
            report["following"] = follow_source
            ui["c2c_fluid_enc"][0].update(following=True, follow_source=follow_source)
        logger.info("FluidShotEncoder: %d -> %d frames (max %.1fpx/frame).",
                    B, normalized.shape[0], max(0.5, float(max_px_per_frame)))
        return {"ui": ui, "result": (normalized, tm, norm_mask, out_audio, out_vi, json.dumps(report))}

    @staticmethod
    def _synth(engine, rife_model, images, mask_b, i, flow, ts, out_frames, out_masks, notes,
               given=None, keep=None):
        """Append the in-betweens of pair i (and of the mask, same schedule and warp). Returns the engine that ran.
        given: the motion of the encoder this one follows. keep: list that receives the motion used here."""
        a_t, b_t = images[i], images[i + 1]
        if given is not None:
            engine = {"flow": "farneback", "duplicate": "duplicate"}.get(given[0]) or given[1]
            if given[0] == "flow":
                flow = np.asarray(given[1], dtype=np.float32)
        if engine in ("raft_bidirectional", "opencv_dis", "rife", "duplicate", "flow_hq"):
            try:
                mids, mmids, pair = [], [], None
                if engine == "duplicate":
                    for t in ts:
                        src = i if t < 0.5 else i + 1
                        mids.append(images[src].clone())
                        if mask_b is not None:
                            mmids.append(mask_b[src].clone())
                elif engine == "flow_hq":
                    hq = _flow_hq_mod()
                    if given is not None:
                        pair = hq.PairMotion.from_kept(given, int(a_t.shape[0]), int(a_t.shape[1]), _torch_device())
                    else:
                        pair = hq.PairMotion.measure(a_t, b_t, _torch_device())
                        said = f"best flow: motion from {pair.source}."
                        if said not in notes and len(notes) < 40:
                            notes.append(said)
                    packed = given if given is not None else pair.pack() if keep is not None else None
                    for t in ts:
                        _ic_check()
                        mids.append(pair.apply(a_t, b_t, t).to(images.dtype))
                        if mask_b is not None:
                            mmids.append(pair.apply(mask_b[i][..., None], mask_b[i + 1][..., None], t)[..., 0]
                                         .to(mask_b.dtype))
                elif engine == "rife":
                    if int(a_t.shape[-1]) != 3:
                        raise ValueError(f"RIFE needs 3 channels, the images have {int(a_t.shape[-1])}")
                    for t in ts:
                        _ic_check()  # L9.525: Stop button
                        mids.append(_rife_mid(rife_model, a_t, b_t, t).to(images.dtype))
                        if mask_b is not None:
                            m3a = mask_b[i][..., None].expand(-1, -1, 3)
                            m3b = mask_b[i + 1][..., None].expand(-1, -1, 3)
                            mmids.append(_rife_mid(rife_model, m3a, m3b, t).mean(dim=-1).to(mask_b.dtype))
                else:
                    a, b = a_t.detach().float().cpu(), b_t.detach().float().cpu()
                    if given is not None:
                        fwd, bwd = (_resize_flow(f, int(a.shape[0]), int(a.shape[1])) for f in given[2:4])
                    else:
                        fwd, bwd = _bidir_flow(a, b, engine)
                    s = max(1.0, max(int(a.shape[0]), int(a.shape[1])) / float(_FLOW_HQ_LONG_SIDE))
                    va, vb = _consistency(fwd, bwd, _CONSISTENCY_PX * s), _consistency(bwd, fwd, _CONSISTENCY_PX * s)
                    for t in ts:
                        _ic_check()  # L9.525: Stop button
                        mids.append(_bidir_mid(a, b, fwd, bwd, va, vb, t).to(images.dtype))
                        if mask_b is not None:
                            ma = mask_b[i].detach().float().cpu()[..., None]
                            mb = mask_b[i + 1].detach().float().cpu()[..., None]
                            mmids.append(_bidir_mid(ma, mb, fwd, bwd, va, vb, t)[..., 0].to(mask_b.dtype))
                out_frames.extend(m.to(images.device) for m in mids)
                if out_masks is not None:
                    out_masks.extend(m.to(mask_b.device) for m in mmids)
                if keep is not None and engine != "rife":     # RIFE gives no flow: followers get the Farneback one
                    keep.append(("duplicate",) if engine == "duplicate" else packed if engine == "flow_hq" else given if given is not None else
                                ("bidir", engine, _small_flow(fwd), _small_flow(bwd)))
                return engine
            except Exception as exc:  # noqa: BLE001 - this pair falls back to the farneback warp
                msg = f"{engine} failed on pair {i} ({type(exc).__name__}: {exc}); Farneback used there."
                logger.warning("FluidShotEncoder: %s", msg)
                if len(notes) < 40:
                    notes.append(msg)
        # farneback: exactly the pre-L9.631 path
        if keep is not None and given is not None and given[0] == "flow":
            keep.append(given)
        a_f = a_t.detach().cpu().float().numpy()
        b_f = b_t.detach().cpu().float().numpy()
        for t in ts:
            try:
                mid = _warp_mid(a_f, b_f, flow, t)
                mid_t = torch.from_numpy(mid.astype(np.float32))
            except Exception:  # noqa: BLE001 — warp failed: linear blend
                try:
                    mid_t = (1.0 - t) * a_t + t * b_t
                except Exception:  # noqa: BLE001 — last resort: duplicate
                    mid_t = a_t
            out_frames.append(mid_t.to(images.dtype))
        if out_masks is not None:
            ma = mask_b[i].detach().cpu().float().numpy()[..., None]
            mb = mask_b[i + 1].detach().cpu().float().numpy()[..., None]
            for t in ts:
                try:
                    mm = _warp_mid(ma, mb, flow, t)
                    mm_t = torch.from_numpy(np.asarray(mm, dtype=np.float32).reshape(ma.shape[0], ma.shape[1]))
                except Exception:  # noqa: BLE001
                    mm_t = (1.0 - t) * mask_b[i].float().cpu() + t * mask_b[i + 1].float().cpu()
                out_masks.append(mm_t.to(mask_b.dtype).to(mask_b.device))
        return "farneback"


# ── decoder ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _media_roots():
    try:
        import folder_paths
        return [os.path.realpath(p) for p in (folder_paths.get_input_directory(), folder_paths.get_output_directory(),
                                              folder_paths.get_temp_directory()) if p]
    except Exception:  # noqa: BLE001
        return []


def load_time_map_json(text):
    """time_map_json: a TIMEMAP as JSON text (or the encoder's motion_report_json), or the path of a .json file inside
    ComfyUI's input, output or temp folder. Raises ValueError in plain words."""
    t = (text or "").strip()
    if not t:
        return None
    if t[0] not in "{[":
        roots = _media_roots()
        if not roots:
            raise ValueError("FluidShotDecoder: time_map_json looks like a file path, but ComfyUI's input/output/temp "
                             "folders are not known here; paste the JSON text instead.")
        cands = [t] if os.path.isabs(t) else [os.path.join(r, t) for r in roots]
        path = None
        for c in cands:
            rc = os.path.realpath(c)
            inside = any(os.path.commonpath([rc, r]) == r for r in roots
                         if os.path.splitdrive(rc)[0].lower() == os.path.splitdrive(r)[0].lower())
            if inside and os.path.isfile(rc):
                path = rc
                break
            if not inside and os.path.isabs(t):
                raise ValueError(f"FluidShotDecoder: time_map_json path {t!r} is outside ComfyUI's input, output and "
                                 f"temp folders; only files there are read.")
        if path is None:
            raise ValueError(f"FluidShotDecoder: time_map_json file {t!r} was not found in ComfyUI's input, output "
                             f"or temp folder.")
        with open(path, "r", encoding="utf-8") as fh:
            t = fh.read()
    try:
        obj = json.loads(t)
    except json.JSONDecodeError as exc:
        raise ValueError(f"FluidShotDecoder: time_map_json does not parse ({exc.msg} at line {exc.lineno}, column "
                         f"{exc.colno}).") from None
    if isinstance(obj, dict) and obj.get("kind") != "fluid_shot" and isinstance(obj.get("time_map"), dict):
        obj = obj["time_map"]                   # the encoder's motion_report_json
    if not (isinstance(obj, dict) and obj.get("kind") == "fluid_shot"):
        raise ValueError("FluidShotDecoder: time_map_json is not a Fluid Shot TIMEMAP (kind 'fluid_shot').")
    return obj


def _shutter_weights(center, width, B):
    """Box-filter weights of the output frames for an exposure of `width` frames centred on frame `center` (frame j
    covers [j-0.5, j+0.5]). Width below 1 frame -> the centre frame alone (exact)."""
    if width <= 1e-9:
        return [(center, 1.0)]
    lo, hi = center - width / 2.0, center + width / 2.0
    out = []
    for j in range(max(0, int(math.floor(lo - 0.5))), min(B - 1, int(math.ceil(hi + 0.5))) + 1):
        ov = min(hi, j + 0.5) - max(lo, j - 0.5)
        if ov > 1e-9:
            out.append((j, ov))
    if not out:
        return [(center, 1.0)]
    s = sum(w for _, w in out)
    return [(j, w / s) for j, w in out]


def _local_interval(pf, k):
    d = []
    if k + 1 < len(pf):
        d.append(pf[k + 1] - pf[k])
    if k > 0:
        d.append(pf[k] - pf[k - 1])
    return max(0.0, sum(d) / len(d)) if d else 1.0


class FluidShotDecoderMEC:
    """Restore the original frame count + speed ramp from a normalized batch."""

    TEMPORAL = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "AI-processed frames (the expanded, normalized batch)."}),
            },
            "optional": {
                # L9.631: optional now (same name, type and slot) so time_map_json can stand in for it
                "time_map": ("TIMEMAP", {"tooltip": "From Fluid Shot Encoder. When it is not wired, time_map_json "
                                                    "is used."}),
                # appended (L9.264): saved workflows keep their behaviour (on = the old proportional remap)
                "allow_approximate": ("BOOLEAN", {"default": True, "tooltip":
                    "When the processed batch has a different frame count than the encoder made (e.g. a model "
                    "trimmed it to 4n+1), map the original frames proportionally - their timing is then only "
                    "approximate and the info output says by how much. Off: stop with an error instead."}),
                # L9.171 (A25 spec item 89) - appended
                "audio": ("AUDIO", {"tooltip":
                    "Audio made on the expanded (normalized) timeline, e.g. by an audio-video model. It is retimed "
                    "onto the original frames with the same map as the pictures (linear between the original "
                    "frames' positions, speed 1 after the last one), so it stays in sync with the restored clip."}),
                # L9.631 (owner speed-ramp spec 2026-12-22) - appended
                "restore_mode": (list(RESTORE_MODES), {"default": "exact_pick", "tooltip":
                    "exact_pick: the processed frame of each original frame (as before). shutter_blend: the "
                    "processed frames inside a shutter_angle exposure around each original frame are averaged in "
                    "float32 (motion blur where the clip was slowed; unslowed frames stay exact). flow_motion_blur: "
                    "each picked frame smeared along its optical flow to the neighbouring picks, scaled by how much "
                    "that part was slowed and by shutter_angle. flow_motion_blur (clean): the same exposure rendered "
                    "from pictures along the motion, about one per pixel of travel, with hidden background kept out: "
                    "no separate copies, sharp still background, no shift. Slower."}),
                "shutter_angle": ("FLOAT", {"default": 180.0, "min": 0.0, "max": 360.0, "step": 15.0, "tooltip":
                    "shutter_blend / flow_motion_blur: exposure as a film shutter angle (180 = half the frame "
                    "interval, 360 = all of it, 0 = no blur)."}),
                "mask": ("MASK", {"tooltip": "The processed mask on the slowed timeline; restored with exactly the "
                                             "same pick / blend as the images."}),
                "video_info": ("*", {"tooltip": "Passed on with the original frame count (the TIMEMAP's stored "
                                                "video_info wins when the encoder had one)."}),
                "time_map_json": ("STRING", {"default": "", "tooltip":
                    "A TIMEMAP as JSON (or the encoder's motion_report_json), or a .json file path inside ComfyUI's "
                    "input / output / temp folder, so encoder and decoder can live in separate workflows. A wired "
                    "time_map wins."}),
                # 2026-12-31 - appended last; the default is the old proportional map
                "count_change": (list(COUNT_CHANGES), {"default": COUNT_CHANGES[0], "tooltip":
                    "When the processed batch has another frame count than the encoder made. stretched over the clip: "
                    "the original frames are mapped proportionally (as before; right when the model re-timed the "
                    "clip). cut or added at the end: every frame that is still there is picked at its exact "
                    "position (right when a model cut the clip to its frame grid: Wan, LTX, MiniMax H3); original "
                    "frames that were cut away show the last frame and are listed as missing."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING", "MASK", "*", "STRING")
    RETURN_NAMES = ("images", "info", "audio", "frame_map", "integrity", "mask", "video_info", "time_map_json")
    OUTPUT_TOOLTIPS = ("The processed frames at the original count and pacing.",
                       "How the frames were picked; says how approximate the timing is when the count changed.",
                       "The wired audio retimed onto the original frames (nothing when no audio is wired).",
                       "JSON: for every original frame its position on the expanded timeline and the batch frame "
                       "that was picked.",
                       "JSON check of the pick: missing (outside the batch), repeated, out-of-order and identical-"
                       "content frames, and whether the frame count changed; ok is true only when all are empty.",
                       "The wired mask restored like the images (nothing when no mask is wired).",
                       "video_info with the original frame count (nothing when none is known).",
                       "The TIMEMAP that was used, as JSON (save it to decode elsewhere).")
    FUNCTION = "execute"
    CATEGORY = "MEC/Temporal"
    DESCRIPTION = ("Selects exactly the frames that correspond to the ORIGINAL input "
                   "frames using the encoder's TIMEMAP — restores the original frame "
                   "count and slow-to-fast pacing.")

    def execute(self, images, time_map=None, allow_approximate=True, audio=None, restore_mode="exact_pick",
                shutter_angle=180.0, mask=None, video_info=None, time_map_json="", count_change=COUNT_CHANGES[0]):
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if restore_mode not in RESTORE_MODES:
            raise ValueError(f"FluidShotDecoder: unknown restore_mode {restore_mode!r}; use one of "
                             f"{', '.join(RESTORE_MODES)}.")
        if time_map is None:
            time_map = load_time_map_json(time_map_json)
            if time_map is None:
                raise ValueError("FluidShotDecoder: no TIMEMAP - wire time_map from Fluid Shot Encoder or fill "
                                 "time_map_json.")
        if not (isinstance(time_map, dict) and time_map.get("kind") == "fluid_shot"):
            raise ValueError("FluidShotDecoder: time_map is not a Fluid Shot TIMEMAP "
                             "(wire it from Fluid Shot Encoder).")
        if count_change not in COUNT_CHANGES:
            raise ValueError(f"FluidShotDecoder: unknown count_change {count_change!r}; use one of "
                             f"{', '.join(COUNT_CHANGES)}.")
        tm_json = json.dumps(time_map, default=lambda o: None)
        B = int(images.shape[0])
        mask_b = _mask_batch(mask, B, int(images.shape[1]), int(images.shape[2]), "FluidShotDecoder") \
            if mask is not None else None
        box, size_note = _unpad_box(time_map, int(images.shape[1]), int(images.shape[2]))
        if box is not None:
            images = images[:, :box[0], :box[1]]
            mask_b = mask_b[:, :box[0], :box[1]] if mask_b is not None else None
        positions = [int(p) for p in time_map.get("original_positions", [])]
        if not positions:
            empty = json.dumps({"src_count": 0, "batch": B, "expected": int(time_map.get("out_count", 0) or 0),
                                "exact": False, "frames": []})
            bad = json.dumps({"ok": False, "count_mismatch": False, "missing": [], "repeated": [],
                              "non_monotonic": [], "content_duplicates": [],
                              "note": "the TIMEMAP has no original positions"})
            return (images, "TIMEMAP has no original positions: images passed through unchanged.", audio, empty, bad,
                    mask_b, video_info, tm_json)
        expected = int(time_map.get("out_count", 0))
        untrim = ""
        unpadded = time_map.get("unpadded_out_count")
        if unpadded is not None and int(unpadded) >= 1:
            U = int(unpadded)
            if B >= U:
                if B > U:
                    b_before = B
                    images = images[:U]
                    if mask_b is not None:
                        mask_b = mask_b[:U]
                    if audio is not None and isinstance(audio, dict) and torch.is_tensor(audio.get("waveform")):
                        w = audio["waveform"]
                        keep = int(round(int(w.shape[-1]) * U / float(b_before)))
                        audio = dict(audio, waveform=w[..., :keep])
                    untrim = (f" Grid padding trimmed: {b_before} -> {U} frames"
                              + ("" if b_before == expected else f" (the encoder made {expected})") + ".")
                B = U
            expected = U
        info = f"exact: {len(positions)} original frames selected from {B}." + untrim
        positions_f = [float(p) for p in positions]
        if expected and B != expected:
            if not allow_approximate:
                raise ValueError(
                    f"FluidShotDecoder: the batch has {B} frames but the encoder made {expected}. The model changed "
                    f"the frame count, so the original timing cannot be restored exactly. Turn on allow_approximate "
                    f"to map it proportionally, or keep the frame count unchanged between encoder and decoder.")
        if expected and B != expected and count_change == COUNT_CHANGES[1]:
            lost = sum(1 for p in positions if p > B - 1)
            info = (f"exact timing: batch has {B} frames, the encoder made {expected}; the end was "
                    + ("cut" if B < expected else "extended") + f", {len(positions) - lost} of {len(positions)} "
                    f"original frames are at their exact position"
                    + (f", {lost} at the end were cut away and show the last frame." if lost else "."))
        elif expected and B != expected:
            # AI models may trim/pad the batch (e.g. Wan's 4n+1): scale the map proportionally, then clamp
            ratio = (B - 1) / float(max(1, expected - 1))
            scaled = [p * ratio for p in positions]
            positions = [int(round(p)) for p in scaled]
            positions_f = scaled
            worst = max((abs(p - s) for p, s in zip(positions, scaled)), default=0.0)
            info = (f"APPROXIMATE: batch has {B} frames, the encoder made {expected}; original frames mapped "
                    f"proportionally (rounding error up to {worst:.2f} frame).")
            logger.warning("FluidShotDecoder: %s", info)
        info += size_note
        selected = [min(max(p, 0), B - 1) for p in positions]
        idx = torch.tensor(selected, dtype=torch.long, device=images.device)
        # L9.171 (A25 spec item 89): explicit source -> output correspondence, integrity check, retimed audio
        mismatch = bool(expected and B != expected)
        missing = [k for k, p in enumerate(positions) if p < 0 or p > B - 1]
        fm = {"src_count": len(positions), "batch": B, "expected": expected, "exact": not mismatch,
              "frames": [{"src": k, "out": o, "pos": round(float(pf), 4)}
                         for k, (o, pf) in enumerate(zip(selected, positions_f))]}
        if restore_mode != "exact_pick":
            fm.update(restore_mode=restore_mode, shutter_angle=float(shutter_angle))
        if untrim:
            fm["grid_trimmed"] = True
        frame_map = json.dumps(fm)
        integrity = json.dumps(integrity_report(images, selected, mismatch, missing))
        out_audio = retime_audio(audio, positions_f, B) if audio is not None else None
        out_mask = mask_b.index_select(0, idx.to(mask_b.device)) if mask_b is not None else None
        if restore_mode == "exact_pick":
            out = images.index_select(0, idx)
        else:
            out, out_mask, note = self._restore_blur(restore_mode, images, mask_b, selected, positions_f,
                                                     float(shutter_angle), out_mask,
                                                     [int(c) for c in time_map.get("scene_cuts") or []])
            info += f" {note}"
        out_vi = self._video_info(time_map, video_info, len(positions))
        return (out, info, out_audio, frame_map, integrity, out_mask, out_vi, tm_json)

    @staticmethod
    def _video_info(time_map, video_info, n_src):
        stored = time_map.get("video_info")
        if isinstance(stored, dict):
            return dict(stored)
        if video_info is None:
            return None
        return _retimed_video_info(video_info, n_src)

    @staticmethod
    def _restore_blur(restore_mode, images, mask_b, selected, positions_f, angle, out_mask, cuts=()):
        B = int(images.shape[0])
        frac = max(0.0, min(360.0, angle)) / 360.0
        n = len(selected)
        if restore_mode == RESTORE_MODES[3]:
            return FluidShotDecoderMEC._clean_blur(images, mask_b, selected, positions_f, frac, set(cuts))
        if restore_mode == "flow_motion_blur":
            try:
                return FluidShotDecoderMEC._flow_blur(images, mask_b, selected, positions_f, frac)
            except Exception as exc:  # noqa: BLE001 - no flow: shutter_blend instead
                note = f"flow_motion_blur unavailable ({type(exc).__name__}: {exc}); shutter_blend used."
                logger.warning("FluidShotDecoder: %s", note)
        else:
            note = f"shutter_blend at {angle:g} degrees."
        frames, masks = [], []
        for k in range(n):
            _ic_check()
            width = frac * _local_interval(positions_f, k)
            ws = _shutter_weights(selected[k], width, B)
            if len(ws) == 1:
                frames.append(images[ws[0][0]])
                if mask_b is not None:
                    masks.append(mask_b[ws[0][0]])
                continue
            acc = torch.zeros_like(images[0], dtype=torch.float32)
            for j, w in ws:
                acc += images[j].float() * float(w)
            frames.append(acc.to(images.dtype))
            if mask_b is not None:
                macc = torch.zeros_like(mask_b[0], dtype=torch.float32)
                for j, w in ws:
                    macc += mask_b[j].float() * float(w)
                masks.append(macc.to(mask_b.dtype))
        return torch.stack(frames, 0), (torch.stack(masks, 0) if mask_b is not None else out_mask), note

    @staticmethod
    def _clean_blur(images, mask_b, selected, positions_f, frac, cuts):
        """The exposure of _flow_blur (frac * (1 - 1/slowdown) of the motion between the picks) rendered from pictures
        along the motion (see _fluid_flow_hq.exposure). Nothing is mixed across a scene cut."""
        hq, dev = _flow_hq_mod(), _torch_device()
        n = len(selected)
        width = []
        for k in range(n):
            d = _local_interval(positions_f, k)
            width.append(frac * (1.0 - 1.0 / d) if d > 1.0 else 0.0)
        pairs = {}

        def pair(k):                             # motion from pick k to pick k + 1 (at most two are kept)
            if k < 0 or k + 1 >= n or k in cuts or selected[k] == selected[k + 1]:
                return None
            if k not in pairs:
                pairs[k] = hq.PairMotion.measure(images[selected[k]], images[selected[k + 1]], dev)
            return pairs[k]
        frames, masks = [], []
        for k in range(n):
            _ic_check()
            for old in [q for q in pairs if q < k - 1]:
                del pairs[old]
            c = images[selected[k]]
            before, after = (pair(k - 1), pair(k)) if width[k] > 1e-6 else (None, None)
            if before is None and after is None:
                frames.append(c)
                if mask_b is not None:
                    masks.append(mask_b[selected[k]])
                continue
            p, q = selected[max(k - 1, 0)], selected[min(k + 1, n - 1)]
            extra = tuple(mask_b[j][..., None] for j in (p, selected[k], q)) if mask_b is not None else None
            got = hq.exposure(images[p], c, images[q], before, after, width[k], extra=extra, check=_ic_check)
            frames.append(got[0].to(images.dtype).to(images.device))
            if mask_b is not None:
                masks.append(got[1][..., 0].to(mask_b.dtype).to(mask_b.device))
        note = f"clean flow motion blur at {frac * 360.0:g} degrees."
        return torch.stack(frames, 0), (torch.stack(masks, 0) if mask_b is not None else None), note

    @staticmethod
    def _flow_blur(images, mask_b, selected, positions_f, frac):
        """Each picked frame smeared along its flow to the neighbouring picks (pixels per original frame), over
        frac * (1 - 1/slowdown) of that motion: unslowed frames stay sharp, strongly slowed ones get the full shutter
        blur. Raw float32 samples (no clamp)."""
        n = len(selected)
        frames, masks = [], []
        taps = 4
        for k in range(n):
            _ic_check()
            d = _local_interval(positions_f, k)
            strength = frac * (1.0 - 1.0 / d) if d > 1.0 else 0.0
            c = images[selected[k]]
            if strength <= 1e-6 or n < 2:
                frames.append(c)
                if mask_b is not None:
                    masks.append(mask_b[selected[k]])
                continue
            cf = c.detach().float().cpu()
            m_next = m_prev = None
            if k + 1 < n:
                m_next = _bidir_flow(cf, images[selected[k + 1]].detach().float().cpu(), "opencv_dis")[0]
            if k > 0:
                m_prev = _bidir_flow(cf, images[selected[k - 1]].detach().float().cpu(), "opencv_dis")[0]
            if m_next is None:
                m_next = -m_prev
            if m_prev is None:
                m_prev = -m_next
            us = [strength * 0.5 * q / taps for q in range(1, taps + 1)]
            acc = cf.clone()
            mc = mask_b[selected[k]].detach().float().cpu()[..., None] if mask_b is not None else None
            macc = mc.clone() if mc is not None else None
            for u in us:
                for mv in (m_next, m_prev):
                    acc += _sample(cf, mv * u)
                    if mc is not None:
                        macc += _sample(mc, mv * u)
            cnt = 1 + 2 * len(us)
            frames.append((acc / cnt).to(images.dtype).to(images.device))
            if mc is not None:
                masks.append((macc[..., 0] / cnt).to(mask_b.dtype).to(mask_b.device))
        note = f"flow_motion_blur at {frac * 360.0:g} degrees (OpenCV DIS flow)."
        return torch.stack(frames, 0), (torch.stack(masks, 0) if mask_b is not None else None), note


def _grain_reverse(seg: torch.Tensor, sr: int, grain_ms: float) -> torch.Tensor:
    """Reverse the ORDER of short grains while each grain still plays forwards (L9.173 / A25 spec 79.1).

    Hann grains at 50 % overlap (they sum to exactly 1 at that hop, so a steady signal keeps its level); the
    grain that started at s is written at len - s - G. Notes keep their pitch AND their attack-then-decay shape (plain
    reversal turns every decay into a swell); only the order of events runs backwards. A segment shorter than two
    grains falls back to plain reversal."""
    n = int(seg.shape[-1])
    g = int(round(max(1.0, float(grain_ms)) * sr / 1000.0))
    g = max(4, g + (g % 2))                                    # even, so hop = g / 2 is exact
    if n < 2 * g:
        return torch.flip(seg, dims=[-1])
    hop = g // 2
    # half-sample-shifted periodic Hann: still sums to exactly 1 at hop g/2, and never 0, so an edge sample covered
    # by a single grain is still recovered exactly after normalising by the summed weights
    k = torch.arange(g, dtype=torch.float32, device=seg.device)
    win = (0.5 - 0.5 * torch.cos(2.0 * math.pi * (k + 0.5) / g)).to(seg.dtype)
    pad = (-(n - g)) % hop                                     # grains tile [0, n + pad) exactly
    x = torch.nn.functional.pad(seg, (0, pad))
    real = torch.nn.functional.pad(torch.ones(n, dtype=seg.dtype, device=seg.device), (0, pad))
    m = int(x.shape[-1])
    out = torch.zeros_like(x)
    wsum = torch.zeros(m, dtype=seg.dtype, device=seg.device)
    for s0 in range(0, m - g + 1, hop):
        d0 = m - s0 - g
        out[..., d0:d0 + g] += x[..., s0:s0 + g] * win
        wsum[d0:d0 + g] += win * real[s0:s0 + g]          # the zero tail carries no weight: edges keep their level
    out = out / wsum.clamp_min(1e-12)
    return out[..., pad:pad + n]                               # where plain reversal puts the real samples


_REVERSE_MODES = ("reverse", "grain_reverse (keeps note attacks)")


class AudioReverserMEC:
    """Reverse an AUDIO waveform; emit a timestamp TIMEMAP for video syncing."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "Standard ComfyUI audio "
                                    "({'waveform': [B,C,S], 'sample_rate': int})."}),
            },
            # L9.173 (A25 spec 79): appended, optional; the defaults reverse the whole clip exactly as before
            "optional": {
                "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.01,
                    "tooltip": "Reverse only from this time on (seconds); audio before it plays unchanged. "
                               "0 with end_seconds -1 = the whole clip (as before)."}),
                "end_seconds": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 86400.0, "step": 0.01,
                    "tooltip": "Reverse only up to this time (seconds); audio after it plays unchanged. -1 = the "
                               "end of the clip. The clip keeps its length, and time_map lists the reversed and the "
                               "untouched ranges as segments."}),
                "reverse_mode": (list(_REVERSE_MODES), {"default": _REVERSE_MODES[0],
                    "tooltip": "reverse = every sample backwards (as before; notes swell instead of decaying). "
                               "grain_reverse = the order of short grains runs backwards while each grain plays "
                               "forwards, so notes keep their pitch and attack; only the order of events is "
                               "reversed."}),
                "grain_ms": ("FLOAT", {"default": 80.0, "min": 10.0, "max": 1000.0, "step": 1.0,
                    "tooltip": "grain_reverse only: grain length in milliseconds (50 % overlap). Shorter = finer "
                               "time order, longer = smoother sound. A range shorter than two grains is reversed "
                               "plainly."}),
            },
        }

    RETURN_TYPES = ("AUDIO", "TIMEMAP")
    RETURN_NAMES = ("audio", "time_map")
    OUTPUT_TOOLTIPS = ("The audio played backwards (same sample rate and channels).",
                       "Maps original to reversed timestamps (t_new = duration - t_orig) for syncing video; with a "
                       "time range it also lists each range as a segment.")
    FUNCTION = "execute"
    CATEGORY = "MEC/Audio"
    DESCRIPTION = ("Reverses the audio waveform (torch.flip on the sample dim), "
                   "preserving sample rate and channels. TIMEMAP maps original to "
                   "reversed timestamps (t_new = duration - t_orig). Optional: reverse only a time range, or reverse "
                   "the grain order so notes keep their attacks.")

    def execute(self, audio, start_seconds=0.0, end_seconds=-1.0, reverse_mode=_REVERSE_MODES[0], grain_ms=80.0):
        if not (isinstance(audio, dict) and "waveform" in audio):
            raise ValueError("AudioReverser: expected AUDIO dict with a 'waveform' tensor.")
        w = audio["waveform"]
        sr = int(audio.get("sample_rate", 44100))
        if not torch.is_tensor(w):
            raise ValueError("AudioReverser: 'waveform' is not a tensor.")
        if reverse_mode not in _REVERSE_MODES:
            raise ValueError(f"AudioReverser: reverse_mode must be one of {list(_REVERSE_MODES)}, got {reverse_mode!r}.")
        n = int(w.shape[-1])
        dur = n / float(sr) if sr else 0.0
        s0 = 0 if float(start_seconds) <= 0 else int(round(float(start_seconds) * sr))
        s1 = n if float(end_seconds) < 0 else min(n, int(round(float(end_seconds) * sr)))
        whole = s0 == 0 and s1 == n
        if not whole and s1 - s0 < 2:
            raise ValueError(f"AudioReverser: the range {float(start_seconds):g} s to {float(end_seconds):g} s holds no "
                             f"audio (the clip is {dur:.3f} s long; end_seconds must be after start_seconds, or -1).")
        grain = reverse_mode != _REVERSE_MODES[0]
        seg = w[..., s0:s1]
        seg_rev = _grain_reverse(seg, sr, grain_ms) if grain else torch.flip(seg, dims=[-1])
        rev = seg_rev if whole else torch.cat([w[..., :s0], seg_rev, w[..., s1:]], dim=-1)
        out = dict(audio)
        out["waveform"] = rev
        out["sample_rate"] = sr
        tm = {"kind": "audio_reverse", "sample_rate": sr, "num_samples": n,
              "duration_s": dur, "formula": "t_new = duration_s - t_orig",
              "map_endpoints": [[0.0, dur], [dur, 0.0]]}
        if not whole:                                   # L9.173: piecewise map (the old keys stay, per range)
            a, b = s0 / float(sr), s1 / float(sr)
            segs = []
            if s0 > 0:
                segs.append({"src": [0.0, a], "dst": [0.0, a], "reversed": False})
            segs.append({"src": [a, b], "dst": [b, a], "reversed": True})
            if s1 < n:
                segs.append({"src": [b, dur], "dst": [b, dur], "reversed": False})
            tm.update({"formula": "inside [range_start_s, range_end_s]: t_new = range_start_s + range_end_s - t_orig;"
                                  " elsewhere t_new = t_orig",
                       "range_start_s": a, "range_end_s": b, "segments": segs, "map_endpoints": [[a, b], [b, a]]})
        if grain:
            tm.update({"reverse_mode": "grain_reverse", "grain_ms": float(grain_ms),
                       "note": "grain order reversed, each grain plays forwards: the map holds to +/- grain_ms / 2"})
        return (out, tm)


NODE_CLASS_MAPPINGS = {
    "FluidShotEncoderMEC": FluidShotEncoderMEC,
    "FluidShotDecoderMEC": FluidShotDecoderMEC,
    "AudioReverserMEC": AudioReverserMEC,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FluidShotEncoderMEC": "Fluid Shot Encoder (Temporal Normalizer)",
    "FluidShotDecoderMEC": "Fluid Shot Decoder (Restore Timing)",
    "AudioReverserMEC": "Audio Reverser",
}
