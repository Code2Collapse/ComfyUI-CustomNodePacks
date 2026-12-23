"""QC numbers for the Matte viewer's Result tab (L7.114, owner A14).

Three numbers, each computed on frames scaled to at most QC_SIDE px on the long side (the thresholds were measured
at that scale):

* coverage    - share of the selection (the segmenter's coarse mask, > 0.5) that the final alpha covers (> 0.5).
                Low = the matte lost part of the subject.
* edge detail - gradient energy of the alpha inside the edge band, divided by the coarse mask's. The band is the
                coarse mask dilated minus eroded by BAND_FRACTION of the long side. A binary coarse mask has the
                sharpest possible edge, so a clean soft matte of a hard edge lands below 1; strands of hair (edges the
                coarse mask never had) push it up; a smeared matte drops toward 0.
* flicker     - motion-compensated alpha change inside the edge band: the previous frame's alpha is warped onto the
                current frame with optical flow measured on the plate (OpenCV Farneback), then the mean absolute
                difference is taken in the band. Units: alpha (0..1). Needs 2+ consecutive frames.
* colour agreement (L9.552, info only, no level) - in the alpha's own edge band, mean |alpha - a_cm| where a_cm is
                the alpha the LOCAL subject / background colours predict (mask_matting._colour_band.predict),
                weighted by how far those colours are apart. Lower = the matte agrees with the plate's colours. It
                RANKS mattes of one shot (Spearman 0.83-0.98 against the true error on synthetic clips, 12 scenes)
                but its floor depends on the scene (a perfect matte: 0.02 on sky, 0.13-0.21 on a skin-coloured
                background), so it has no green / amber / red: compare settings, or a frame with its neighbours
                ("outlier"). Owner shot (24 f): growing or shrinking the matte 12 px raised it 0.234 -> 0.292 / 0.318;
                a 25 px blur did NOT (0.227) - it does not judge softness. It is circular for colour_band_matte
                (that option moves the alpha toward this very prediction), so never use it to judge that option.

THRESHOLDS come from measurements on synthetic clips with a known true alpha
(tests/test_viewer_qc.py rebuilds the clips and checks every case still lands in the level written here; the table of
measured values is in docs/design/matte_viewer.md, "QC thresholds"). They are not claims about real footage.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

try:  # L9.547: Stop-button check (no-op without ComfyUI)
    from .._interrupt_check import check as ic_check
except ImportError:  # imported stand-alone
    def ic_check() -> None:
        return None

try:  # L9.562: the node's green progress bar (no-op outside ComfyUI)
    from comfy.utils import ProgressBar as _ComfyProgressBar  # type: ignore
except Exception:  # noqa: BLE001
    _ComfyProgressBar = None

try:  # L9.562: exact boolean dilate / erode (the same pixels as the max pools, ~30x cheaper on the CPU)
    from ..mask_failure_explainer import _bool_dilate, _bool_erode
except Exception:  # noqa: BLE001 - stand-alone import: the max pool pair below
    _bool_dilate = _bool_erode = None

try:
    from .._gpu_oom import is_gpu_oom
except Exception:  # noqa: BLE001
    def is_gpu_oom(exc: BaseException) -> bool:
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

log = logging.getLogger(__name__)

QC_SIDE = 640
BAND_FRACTION = 0.01
#: Pairs of consecutive frames the flicker number is averaged over on a long clip (spread evenly).
MAX_PAIRS = 48
#: colour agreement: edge band half-width and colour-window reach as shares of the QC frame's long side (measured at
#: 8 px / 48 px on 384 px synthetic clips), and the outlier rule: a frame at least AGREE_OUTLIER_RATIO times the clip
#: median AND AGREE_OUTLIER_Z robust deviations (1.4826 * MAD, floored) above it. Measured on the owner shot
#: (2026-12-16, 24 f): the real frames spread 0.223-0.241 (max 1.03x median, ~1.6 deviations); one frame grown 18 px
#: scored 0.320 (1.37x, ~19 deviations) - a plain 1.5x rule missed it.
AGREE_BAND_FRACTION = 0.02
AGREE_REACH_FRACTION = 0.125
AGREE_OUTLIER_RATIO = 1.15
AGREE_OUTLIER_Z = 6.0
AGREE_MAD_FLOOR = 0.002

#: level boundaries: "higher" metrics are green at >= green, amber at >= amber, else red; "lower" the reverse.
#: Chosen between the measured synthetic cases (docs/design/matte_viewer.md section 4).
THRESHOLDS: Dict[str, Dict[str, Any]] = {
    "coverage": {"better": "higher", "green": 0.97, "amber": 0.90, "unit": "share"},
    "edge_detail": {"better": "higher", "green": 0.30, "amber": 0.10, "unit": "ratio"},
    "flicker": {"better": "lower", "green": 0.025, "amber": 0.040, "unit": "alpha"},
}


def level(name: str, value: Optional[float]) -> str:
    """green / amber / red for a number, n/a when there is none."""
    if value is None or not np.isfinite(value):
        return "n/a"
    t = THRESHOLDS[name]
    if t["better"] == "higher":
        return "green" if value >= t["green"] else "amber" if value >= t["amber"] else "red"
    return "green" if value <= t["green"] else "amber" if value <= t["amber"] else "red"


def _to_bhw(m: torch.Tensor) -> torch.Tensor:
    m = m.detach().float().cpu()
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.ndim == 4:
        m = m[..., 0] if m.shape[-1] in (1, 3, 4) else m[:, 0]
    return m.clamp(0, 1)


def _scale(h: int, w: int, side: int = QC_SIDE):
    s = min(1.0, side / float(max(h, w)))
    return max(1, int(round(h * s))), max(1, int(round(w * s)))


def _resize_bhw(m: torch.Tensor, hw) -> torch.Tensor:
    if tuple(m.shape[-2:]) == tuple(hw):
        return m
    return F.interpolate(m.unsqueeze(1), size=hw, mode="area")[:, 0]


def _resize_image(img: torch.Tensor, hw) -> torch.Tensor:
    x = img.detach().float().cpu()[..., :3].permute(0, 3, 1, 2)
    if tuple(x.shape[-2:]) != tuple(hw):
        x = F.interpolate(x, size=hw, mode="area")
    return x.permute(0, 2, 3, 1).clamp(0, 1)


def _qc_device(t: torch.Tensor) -> Optional[torch.device]:
    """L9.562: ComfyUI's CUDA device for the CPU QC maps (band, coverage, edge detail), or None (stay on the CPU).
    C2C_MORPH_GPU=0 - the pack's switch for mask maths on the GPU - keeps them on the CPU."""
    if t.device.type != "cpu" or os.environ.get("C2C_MORPH_GPU", "1") == "0" or not torch.cuda.is_available():
        return None
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
    except Exception:  # noqa: BLE001 - outside ComfyUI
        dev = torch.device("cuda")
    return dev if getattr(dev, "type", "") == "cuda" else None


class _Ticker:
    """L9.562: counts QC steps onto a progress callback ``progress(fraction 0..1)``; a ComfyUI ProgressBar(100) when
    no callback is given (a no-op outside ComfyUI)."""

    def __init__(self, total: int, progress: Optional[Callable[[float], None]] = None):
        self.total, self.done = max(1, int(total)), 0
        self._cb = progress
        if self._cb is None and _ComfyProgressBar is not None:
            try:
                bar = _ComfyProgressBar(100)
                self._cb = lambda f: bar.update_absolute(int(round(100 * f)), 100)
            except Exception:  # noqa: BLE001
                self._cb = None

    def __call__(self, n: int = 1) -> None:
        self.done = min(self.total, self.done + int(n))
        self._report()

    def finish(self) -> None:
        """L9.562 review: the bar ends at 100 % even when a unit was skipped without a tick."""
        if self.done < self.total:
            self.done = self.total
            self._report()

    def _report(self) -> None:
        if self._cb is not None:
            try:
                self._cb(self.done / self.total)
            except Exception:  # noqa: BLE001 - progress never fails the QC
                pass


def _no_tick(n: int = 1) -> None:
    return None


def _no_progress(fraction: float) -> None:
    """A ``progress=`` for measure() run inside another node (its own bar owns the node's progress): no bar here."""
    return None


#: L9.562 review: GPU bytes one QC upload (band numbers, colour agreement) may take; frames go up in chunks of it
_QC_GPU_BYTES = 1 << 30


_VRAM_MARGIN = 1 << 30        # L9.562 review 2: always leave this much VRAM free for the rest of the graph


def _free_vram_bytes() -> Optional[int]:
    """Free VRAM on ComfyUI's device incl. torch's reusable cache (comfy's get_free_memory), None when unknown."""
    try:
        import comfy.model_management as mm
        return int(mm.get_free_memory(mm.get_torch_device()))
    except Exception:  # noqa: BLE001 - outside ComfyUI
        try:
            return int(torch.cuda.mem_get_info()[0]) if torch.cuda.is_available() else None
        except Exception:  # noqa: BLE001
            return None


def _chunk_frames(h: int, w: int, bytes_per_px: int, budget: Optional[int] = None) -> int:
    """Frames per GPU upload: ``budget`` bytes (default _QC_GPU_BYTES, capped by the free VRAM minus _VRAM_MARGIN so a
    busy card is not pushed into an OOM or the driver's slow system-memory fallback); at least one frame."""
    if budget is None:
        budget = _QC_GPU_BYTES
        free = _free_vram_bytes()
        if free is not None:
            budget = min(budget, max(0, free - _VRAM_MARGIN))
    return max(1, int(budget // max(1, h * w * bytes_per_px)))


def edge_band(coarse_bhw: torch.Tensor, radius: int) -> torch.Tensor:
    """Dilated minus eroded binary coarse mask (bool, B,H,W).

    L9.562: exact boolean dilate / erode (outside the frame ignored, as the max pools' -inf padding did): the same band
    bit for bit; the k=2r+1 square CPU max pool cost 30 s of a 35 s QC at 17 x 640^2. Runs on the mask's device."""
    if _bool_dilate is not None:
        b = coarse_bhw > 0.5
        return _bool_dilate(b, int(radius)) & ~_bool_erode(b, int(radius))
    b = (coarse_bhw > 0.5).float().unsqueeze(1)
    k = 2 * radius + 1
    dil = F.max_pool2d(b, k, stride=1, padding=radius)
    ero = 1.0 - F.max_pool2d(1.0 - b, k, stride=1, padding=radius)
    return (dil - ero)[:, 0] > 0.5


def _grad_energy(m: torch.Tensor) -> torch.Tensor:
    gx = torch.zeros_like(m)
    gy = torch.zeros_like(m)
    gx[..., :, :-1] = m[..., :, 1:] - m[..., :, :-1]
    gy[..., :-1, :] = m[..., 1:, :] - m[..., :-1, :]
    return gx * gx + gy * gy


def coverage(alpha: torch.Tensor, coarse: torch.Tensor) -> Optional[float]:
    sel = coarse > 0.5
    n = int(sel.sum())
    if n == 0:
        return None
    return float(((alpha > 0.5) & sel).sum()) / n


def edge_detail(alpha: torch.Tensor, coarse: torch.Tensor, band: torch.Tensor) -> Optional[float]:
    if not bool(band.any()):
        return None
    ec = float(_grad_energy((coarse > 0.5).float())[band].mean())
    if ec <= 1e-9:
        return None
    return float(_grad_energy(alpha)[band].mean()) / ec


def _flow(prev_gray: np.ndarray, cur_gray: np.ndarray):
    import cv2
    # flow from the current frame back to the previous one: where each current pixel came from
    return cv2.calcOpticalFlowFarneback(cur_gray, prev_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def _warp(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    import cv2
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


#: L9.593: a BINARY (hard) matte can follow sub-pixel motion only by flipping whole edge pixels, and the bilinear warp
#: of the previous binary frame is fractional there, so a perfect hard matte of a smoothly turning subject read RED
#: (measured: 0.043 at 2 deg/frame on the 320 x 180 calibration scale, 0.044 even with the EXACT motion field instead of
#: the flow - the error is the resampling of a binary edge, not the flow). For a pair where both frames are binary in
#: the edge band (at most HARD_SOFT_SHARE of the band pixels between HARD_LO and HARD_HI), a pixel counts only by how
#: far its |change| against the warped previous frame exceeds HARD_ROUND (a binary pixel is the ROUNDING of the
#: coverage the warp estimates, so a correct one differs from it by at most 0.5), rescaled so a whole-pixel flip where
#: the warp is itself binary counts 1.0 exactly as on the soft path. Review (L9.593 round 2): the first version allowed
#: any value a +-0.5 px shift explains, which halved a real 1-px edge crawl (0.083 -> 0.042 on a still 640 px ellipse);
#: this measure keeps it at 0.083 there (tests/test_l9593_qc_flicker_clean_track.py). Soft mattes keep the calibrated
#: measure unchanged.
HARD_LO, HARD_HI = 0.02, 0.98
HARD_SOFT_SHARE = 0.02
HARD_ROUND = 0.5


def _hard_pair(prev_a: np.ndarray, cur_a: np.ndarray, band: np.ndarray) -> bool:
    n = int(band.sum())
    if n == 0:
        return False
    for x in (prev_a, cur_a):
        v = x[band]
        if float(((v > HARD_LO) & (v < HARD_HI)).sum()) / n > HARD_SOFT_SHARE:
            return False
    return True


def _binary_excess(cur_a: np.ndarray, warped_prev: np.ndarray) -> np.ndarray:
    """Per-pixel change of a binary matte beyond the rounding of the warped previous frame (see HARD_ROUND): 0 while
    |cur - warped| <= 0.5, 1 for a whole-pixel flip against a binary warp, linear in between."""
    d = np.abs(cur_a.astype(np.float32) - warped_prev.astype(np.float32))
    return np.clip((d - HARD_ROUND) / (1.0 - HARD_ROUND), 0.0, 1.0)


def _hard_change(prev_a: np.ndarray, cur_a: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Per-pixel change of a binary matte against its previous frame warped by the flow (L9.593, _binary_excess)."""
    return _binary_excess(cur_a, _warp(prev_a, flow))


def pairs(n: int, max_pairs: int = MAX_PAIRS) -> List[int]:
    """Indices t (1..n-1) of the consecutive pairs (t-1, t) that are measured: all, or spread evenly."""
    if n < 2:
        return []
    ts = list(range(1, n))
    if len(ts) <= max_pairs:
        return ts
    return sorted({ts[int(round(i * (len(ts) - 1) / (max_pairs - 1)))] for i in range(max_pairs)})


def _shift_of(prev: np.ndarray, cur: np.ndarray):
    """(dy, dx) that moves ``prev``'s alpha-weighted centre onto ``cur``'s, or None when either is empty."""
    sp, sc = float(prev.sum()), float(cur.sum())
    if sp <= 1e-6 or sc <= 1e-6:
        return None
    h, w = prev.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return (float((ys * cur).sum() / sc - (ys * prev).sum() / sp),
            float((xs * cur).sum() / sc - (xs * prev).sum() / sp))


def _translate(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    h, w = img.shape
    try:
        import cv2
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img.astype(np.float32), m, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    except Exception:  # noqa: BLE001 - no OpenCV: whole-pixel roll
        return np.roll(np.roll(img, int(round(dy)), 0), int(round(dx)), 1)


RIGID_WIN = 0.5      # the rigid shift must explain the plate at least twice as well as the flow did


def rigid_change(prev_a, cur_a, prev_g, cur_g, band, plate_err_flow: float, hard: bool = False) -> Optional[float]:
    """The alpha change under a rigid shift, used ONLY when that shift explains the PLATE better than the optical
    flow did (L9.401). The motion model is chosen on the plate, never on the alpha, so genuine matte noise is not
    talked down (calibration case 'noise 0.07' stays amber), a matte jittering over a still plate stays flicker, and
    a flat region sliding as one piece - which flow cannot see, having no texture - is no longer read as flicker.
    None when the shift does not win on the plate. ``hard``: the pair is binary (_hard_pair), measured with
    _binary_excess like the flow path (L9.593 review: a sub-pixel shift of a binary edge is not flicker here either)."""
    sh = _shift_of(prev_a, cur_a)
    if sh is None or (abs(sh[0]) < 0.25 and abs(sh[1]) < 0.25):
        return None
    pg, cg = prev_g.astype(np.float32), cur_g.astype(np.float32)
    moved = float(np.abs(cg - _translate(pg, *sh))[band].mean())
    # only where the flow clearly FAILED on the plate: measured 2026-12-01, a flat box sliding 2 px -> plate error
    # flow 12.6 vs shift 0.0; the textured calibration clip -> flow 3.3 vs shift 2.8 (flow fine: keep it, so
    # genuine matte noise is not measured lower than the thresholds were calibrated with)
    if not moved < RIGID_WIN * plate_err_flow:
        return None
    moved_a = _translate(prev_a, *sh)
    if hard:
        return float(_binary_excess(cur_a, moved_a)[band].mean())
    return float(np.abs(cur_a - moved_a)[band].mean())


def flicker(plate: torch.Tensor, alpha: torch.Tensor, band: torch.Tensor,
            ts: Optional[Sequence[int]] = None, tick: Callable[[int], None] = _no_tick) -> Dict[str, Any]:
    """Mean motion-compensated alpha change in the edge band, and the worst pair.

    L9.562: the Farneback flows run on a few CPU threads at once (OpenCV releases the GIL; each pair is computed
    exactly as before) and the worst pair reuses its flow instead of measuring it again."""
    n = int(alpha.shape[0])
    ts = list(ts) if ts is not None else pairs(n)
    if not ts:
        return {"value": None, "worst": None, "pairs": 0, "flow": "none"}
    try:
        import cv2  # noqa: F401
        have_flow = True
    except Exception:  # noqa: BLE001
        have_flow = False
    gray = (plate[..., :3] * torch.tensor([0.299, 0.587, 0.114])).sum(-1).mul(255).clamp(0, 255)
    gray = gray.to(torch.uint8).numpy()
    a = alpha.numpy().astype(np.float32)
    band = band.cpu()
    vals, worst, per_pair = [], (0.0, None), []
    worst_flow = None
    # L9.562 review: the flows are streamed - at most FLOW_THREADS in flight, each consumed as it arrives and dropped
    # (only the worst pair's flow is kept for flicker_where); every pair ticks, also one without an edge band
    for t, fl in _flow_stream(gray, ts, [bool(band[t].any()) for t in ts] if have_flow else [False] * len(ts)):
        ic_check()  # L9.547: Stop within one frame
        bt = band[t].numpy()
        if not bt.any():
            tick(1)
            continue
        prev = _warp(a[t - 1], fl) if have_flow else a[t - 1]
        hard = bool(have_flow and _hard_pair(a[t - 1], a[t], bt))
        if hard:
            d = float(_binary_excess(a[t], prev)[bt].mean())               # L9.593: binary matte, see HARD_ROUND
        else:
            d = float(np.abs(a[t] - prev)[bt].mean())
        # L9.401: when a rigid shift explains the plate better than the flow (a flat region sliding as one piece),
        # measure the alpha change with that shift instead
        g0 = gray[t - 1].astype(np.float32)
        pe = float(np.abs(gray[t].astype(np.float32) - (_warp(g0, fl) if have_flow else g0))[bt].mean())
        r = rigid_change(a[t - 1], a[t], gray[t - 1], gray[t], bt, pe, hard=hard)
        if r is not None:
            d = r
        vals.append(d)
        per_pair.append([int(t), d])                  # L9.398 M: per-pair values for the timeline markers
        if d > worst[0]:
            worst = (d, t)
            worst_flow = fl
        tick(1)
    if not vals:
        return {"value": None, "worst": None, "pairs": 0, "flow": "farneback" if have_flow else "none"}
    worst_d = {"value": worst[0], "frame": worst[1]}
    if worst[1] is not None and worst[0] > 0:
        try:                                          # L9.552: where the worst pair's change is, and why
            worst_d.update(flicker_where(gray, a, band, int(worst[1]), have_flow, flow=worst_flow))
        except Exception:  # noqa: BLE001 - a report detail never fails the QC
            pass
    return {"value": float(np.mean(vals)), "worst": worst_d, "pairs": len(vals),
            "per_pair": per_pair,
            "flow": "farneback" if have_flow else "none (OpenCV missing: not motion-compensated)"}


_CELL_NAMES = (("top-left", "top-centre", "top-right"), ("middle-left", "centre", "middle-right"),
               ("bottom-left", "bottom-centre", "bottom-right"))
#: L9.552: a band pixel is "hard to track" when the plate itself still differs there after the flow warp by more than
#: this many 8-bit grey levels (fast cloth, motion blur, occlusion: the flow cannot follow, so the alpha change there
#: is not proof the matte jitters)
HARD_TRACK_GREY = 12.0


#: L9.562: Farneback pairs measured at once (OpenCV releases the GIL during the call); review: at most 4 in flight
#: (each flow is ~3 MB at 640 px; the 48 the first version held were ~157 MB)
FLOW_THREADS = max(1, min(4, (os.cpu_count() or 2) // 2))


def _flow_stream(gray: np.ndarray, ts: Sequence[int], need: Sequence[bool]):
    """Yield (t, flow or None) in ``ts`` order; the flow of pair (t-1, t) is computed only where ``need`` is true, at
    most FLOW_THREADS ahead of the consumer on a small thread pool (each the same call as before: the same numbers).
    Pending work is cancelled when the consumer stops (Stop, an error)."""
    ts = list(ts)
    todo = [t for t, n in zip(ts, need) if n]
    workers = max(1, min(FLOW_THREADS, len(todo)))
    if workers == 1:
        for t, n in zip(ts, need):
            ic_check()  # L9.525: Stop button
            yield t, (_flow(gray[t - 1], gray[t]) if n else None)
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(max_workers=workers)
    pending: "deque" = deque()
    nxt = 0
    try:
        for t, n in zip(ts, need):
            if not n:
                yield t, None
                continue
            while nxt < len(todo) and len(pending) < workers:
                u = todo[nxt]
                pending.append(ex.submit(_flow, gray[u - 1], gray[u]))
                nxt += 1
            fut = pending.popleft()
            yield t, fut.result()
    finally:
        for f in pending:
            f.cancel()
        ex.shutdown(wait=True)


def flicker_where(gray: np.ndarray, a: np.ndarray, band: torch.Tensor, t: int, have_flow: bool,
                  flow: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """L9.552: for the pair (t-1, t), where the motion-compensated alpha change in the edge band sits (3x3 grid of
    the frame, share of the change per cell) and what share of it lies where the plate's own flow warp fails
    (HARD_TRACK_GREY). cause = 'fast motion' when at least half the change is at such pixels (the matte follows
    content the flow cannot track - cloth, motion blur), else 'matte jitter' (the plate is steady, the matte moves)."""
    bt = band[t].cpu().numpy()
    fl = (flow if flow is not None else _flow(gray[t - 1], gray[t])) if have_flow else None
    prev = _warp(a[t - 1], fl) if have_flow else a[t - 1]
    if have_flow and _hard_pair(a[t - 1], a[t], bt):           # L9.593: the same change flicker() counted
        diff = _hard_change(a[t - 1], a[t], fl) * bt
    else:
        diff = np.abs(a[t] - prev) * bt
    total = float(diff.sum())
    if total <= 0:
        return {}
    H, W = diff.shape
    ys, xs = [0, H // 3, 2 * H // 3, H], [0, W // 3, 2 * W // 3, W]
    cells = [[round(float(diff[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].sum()) / total, 4) for j in range(3)]
             for i in range(3)]
    i, j = max(((i, j) for i in range(3) for j in range(3)), key=lambda ij: cells[ij[0]][ij[1]])
    g0 = gray[t - 1].astype(np.float32)
    resid = np.abs(gray[t].astype(np.float32) - (_warp(g0, fl) if have_flow else g0))
    hard = float(diff[resid > HARD_TRACK_GREY].sum()) / total
    return {"where": {"cell": _CELL_NAMES[i][j], "share": cells[i][j], "cells": cells},
            "cause": {"name": "fast motion" if hard >= 0.5 else "matte jitter", "hard_to_track_share": round(hard, 4),
                      "grey_threshold": HARD_TRACK_GREY}}


def colour_frames(B: int, ts: Optional[Sequence[int]] = None) -> List[int]:
    """The frames colour agreement measures."""
    return sorted({min(max(int(t), 0), B - 1) for t in ts}) if ts else (
        list(range(B)) if B <= MAX_PAIRS else sorted({int(round(i * (B - 1) / (MAX_PAIRS - 1))) for i in range(MAX_PAIRS)}))


def colour_agreement(plate: torch.Tensor, alpha: torch.Tensor, ts: Optional[Sequence[int]] = None,
                     tick: Callable[[int], None] = _no_tick) -> Dict[str, Any]:
    """Colour agreement per frame (see the module doc). plate (B,H,W,3) and alpha (B,H,W) at QC scale.

    L9.562: the measured frames move to predict()'s GPU once (not per frame and back), their edge bands / trimaps are
    built in one batch, and the per-frame sums stay on the device until one host sync at the end (was 2 per frame).
    C2C_COLOUR_BAND_GPU=0 keeps it all on the CPU (the same numbers as before, bit for bit); an OOM measures on the
    CPU."""
    try:
        from ..mask_matting._colour_band import predict, _work_device
    except Exception as e:  # noqa: BLE001 - MaskOps not importable: the other numbers still work
        tick(len(colour_frames(int(alpha.shape[0]), ts)))          # L9.562 review: the skipped frames still count
        return {"value": None, "level": "info", "why": f"colour model unavailable ({type(e).__name__})"}
    ticked = [0]

    def counted(n: int = 1) -> None:
        ticked[0] += int(n)
        tick(n)

    try:
        return _colour_agreement(plate, alpha, ts, counted, predict, _work_device(alpha))
    except RuntimeError as exc:
        if not is_gpu_oom(exc) or alpha.device.type != "cpu":
            raise
        skip = [ticked[0]]                                         # L9.562 review: the retry does not tick twice

        def tick_rest(n: int = 1) -> None:
            n = int(n)
            used = min(skip[0], n)
            skip[0] -= used
            if n - used > 0:
                tick(n - used)

        log.warning("[viewer] QC colour agreement: GPU out of memory, measuring on the CPU")
    # after the except block (its traceback held the failed chunk's tensors), so the cache really empties
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # L9.565: the CPU device goes to predict() per call (device=), not through the process-global env switch
    return _colour_agreement(plate, alpha, ts, tick_rest, predict, alpha.device)


def _colour_agreement(plate, alpha, ts, tick, predict, dev) -> Dict[str, Any]:
    B = int(alpha.shape[0])
    side = max(int(alpha.shape[-1]), int(alpha.shape[-2]))
    r_band = max(2, int(round(AGREE_BAND_FRACTION * side)))
    reach = max(8, int(round(AGREE_REACH_FRACTION * side)))
    frames = colour_frames(B, ts)
    # L9.562 review: the frames go up in chunks of _QC_GPU_BYTES (alpha, plate, hard mask, band, trimap and predict()'s
    # temporaries ~16 float32 maps a frame), not all 48 at once; bands / trimaps are per frame, so the same numbers
    step = len(frames) if getattr(dev, "type", "cpu") == "cpu" else _chunk_frames(
        int(alpha.shape[-2]), int(alpha.shape[-1]), 64)
    got = []                                                              # (t, ws, e) as device scalars
    for c0 in range(0, len(frames), max(1, step)):
        ic_check()
        fr = frames[c0:c0 + step]
        idx = torch.tensor(fr, dtype=torch.long)
        a_all = alpha[idx].float().to(dev)                                # (F,H,W) - one upload per chunk
        p_all = plate[idx].to(dev)
        hard = (a_all > 0.5).float()
        bands = edge_band(hard, r_band)
        tris = torch.where(bands, torch.full_like(a_all, 0.5), hard)
        del bands, hard
        for j, t in enumerate(fr):
            ic_check()
            a = a_all[j]
            p = predict(p_all[j], a, tris[j], reach, device=dev)    # L9.565: dev == a.device, same as before
            tick(1)
            if p is None:
                continue
            a_cm, w, _ = p
            # the maps come back and are summed on the CPU in float32, exactly as before L9.562 (a CUDA reduction
            # sums in another order: last-digit differences could flip agreement_outlier; review 2)
            got.append((t, w.cpu().sum(), (w * (a - a_cm).abs()).cpu().sum()))
        del a_all, p_all, tris
    per, wsum, esum = [], 0.0, 0.0
    if got:
        sums = torch.stack([torch.stack([ws, e]).cpu() for _, ws, e in got]).tolist()   # host copies of scalars
        for (t, _, _), (ws, e) in zip(got, sums):
            if ws < 1.0:
                continue
            per.append([t, round(e / ws, 4)])
            wsum += ws
            esum += e
    if not per:
        return {"value": None, "level": "info", "why": "no edge with told-apart colours"}
    out: Dict[str, Any] = {"value": round(esum / wsum, 4), "level": "info", "per_frame": per,
                           "band_px": r_band, "reach_px": reach}
    o = agreement_outlier(per)
    if o:
        out["outlier"] = o
    return out


def agreement_outlier(per: Sequence[Sequence[float]]) -> Optional[Dict[str, Any]]:
    """The worst [frame, value] when it stands out of the clip (rule at AGREE_OUTLIER_*), else None."""
    if len(per) < 3:
        return None
    vals = np.array([v for _, v in per], dtype=np.float64)
    med = float(np.median(vals))
    if med <= 0:
        return None
    dev = 1.4826 * max(float(np.median(np.abs(vals - med))), AGREE_MAD_FLOOR)
    worst = max(per, key=lambda r: r[1])
    z = (worst[1] - med) / dev
    if worst[1] >= AGREE_OUTLIER_RATIO * med and z >= AGREE_OUTLIER_Z:
        return {"frame": int(worst[0]), "value": float(worst[1]), "ratio_to_median": round(worst[1] / med, 2),
                "deviations": round(z, 1)}
    return None


def _band_numbers(a: torch.Tensor, c: Optional[torch.Tensor], radius: int, dev: Optional[torch.device],
                  budget: Optional[int] = None):
    """(band on the CPU, coverage, edge detail) - on ``dev`` when given, in frame chunks of ``budget`` bytes (default
    _QC_GPU_BYTES; L9.562 review: not the whole clip in one upload). The band is per frame (the same bits); coverage
    is an integer ratio (the same number); edge detail sums the band's gradient energies in float64 (equal to the
    CPU's float32 mean up to float32 rounding)."""
    if dev is not None:
        B, H, W = (int(x) for x in a.shape)
        step = _chunk_frames(H, W, 48, budget)                 # a, c, band, ~9 float32 temporaries a frame
        bands, n_sel, n_hit, n_band, e_c, e_a = [], 0, 0, 0, 0.0, 0.0
        for s0 in range(0, B, step):
            ic_check()
            ac = a[s0:s0 + step].to(dev)
            if c is None:
                bands.append(edge_band((ac > 0.5).float(), radius).cpu())
                continue
            cc = c[s0:s0 + step].to(dev)
            band = edge_band(cc, radius)
            sel = cc > 0.5
            st = torch.stack([sel.sum(), ((ac > 0.5) & sel).sum(), band.sum()])
            es = torch.stack([_grad_energy(sel.float())[band].sum(dtype=torch.float64),
                              _grad_energy(ac)[band].sum(dtype=torch.float64)])
            k = st.cpu().tolist()
            e = es.cpu().tolist()
            n_sel, n_hit, n_band = n_sel + int(k[0]), n_hit + int(k[1]), n_band + int(k[2])
            e_c, e_a = e_c + e[0], e_a + e[1]
            bands.append(band.cpu())
            del ac, cc, band, sel
        band_all = torch.cat(bands) if bands else torch.zeros((0, H, W), dtype=torch.bool)
        if c is None:
            return band_all, None, None
        cv = (float(n_hit) / n_sel) if n_sel else None
        ed = None
        if n_band:
            ec = e_c / n_band
            if ec > 1e-9:
                ed = (e_a / n_band) / ec
        return band_all, cv, ed
    if c is None:
        return edge_band((a > 0.5).float(), radius).cpu(), None, None
    band = edge_band(c, radius)
    return band.cpu(), coverage(a, c), edge_detail(a, c, band)


def measure(plate: torch.Tensor, alpha: torch.Tensor, coarse: Optional[torch.Tensor] = None,
            ts: Optional[Sequence[int]] = None, progress: Optional[Callable[[float], None]] = None) -> Dict[str, Any]:
    """The three QC numbers with their levels. ``plate`` (B,H,W,3), ``alpha`` / ``coarse`` (B,H,W) of the same B.

    L9.562: ``progress(fraction)`` is called as the measured pairs / frames finish (default: a ComfyUI progress bar);
    one info log line with the time. The band maps run on the GPU when there is one (C2C_MORPH_GPU=0: CPU)."""
    t0 = time.perf_counter()
    ts = list(ts) if ts is not None else None
    a = _to_bhw(alpha)
    B, H, W = (int(s) for s in a.shape)
    n_pairs = len(ts if ts is not None else pairs(B))
    tick = _Ticker(1 + n_pairs + len(colour_frames(B, ts)), progress)
    hw = _scale(H, W)
    a = _resize_bhw(a, hw)
    p = _resize_image(plate[:B], hw)
    radius = max(2, int(round(BAND_FRACTION * max(hw))))
    out: Dict[str, Any] = {"scale": list(hw)[::-1], "band_px": radius, "frames": B}
    c = None
    if coarse is not None and coarse.numel() > 0:
        c = _resize_bhw(_to_bhw(coarse)[:B], hw)
        if c.shape[0] == 1 and B > 1:
            c = c.expand(B, -1, -1)
    dev = _qc_device(a)
    oom = False
    try:
        band, cv, ed = _band_numbers(a, c, radius, dev)
    except RuntimeError as exc:                       # OOM on the GPU: the same numbers on the CPU
        if dev is None or not is_gpu_oom(exc):
            raise
        log.warning("[viewer] QC band: GPU out of memory, measuring on the CPU")
        oom = True
    if oom:                                           # after the except block, so the cache really empties
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dev = None
        band, cv, ed = _band_numbers(a, c, radius, None)
    if c is None:
        out["coverage"] = {"value": None, "level": "n/a", "why": "no coarse mask"}
        out["edge_detail"] = {"value": None, "level": "n/a", "why": "no coarse mask"}
    else:
        out["coverage"] = {"value": cv, "level": level("coverage", cv)}
        out["edge_detail"] = {"value": ed, "level": level("edge_detail", ed)}
    tick(1)
    fl = flicker(p, a, band, ts, tick=tick)
    out["flicker"] = {**fl, "level": level("flicker", fl["value"])}
    if fl["value"] is None:
        out["flicker"]["why"] = "one frame" if B < 2 else "no edge in the measured frames"
    try:  # L9.552: info only - a failure here never costs the three numbers above
        out["colour_agreement"] = colour_agreement(p, a, ts, tick=tick)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "InterruptProcessingException":
            raise
        out["colour_agreement"] = {"value": None, "level": "info", "why": f"failed ({type(e).__name__})"}
    tick.finish()
    log.info("[viewer] QC %d frames (%dx%d, %d pairs) on %s in %.2f s", B, hw[1], hw[0], fl.get("pairs") or 0,
             "GPU" if dev is not None else "CPU", time.perf_counter() - t0)
    return out


# ── L9.398 batch M: one confidence score + the frames to look at ─────────────────────────────────────────────────
_LEVEL_SCORE = {"green": 1.0, "amber": 0.5, "red": 0.0}


def summarise(report: Dict[str, Any], frame_of) -> Dict[str, Any]:
    """Map the measured (local) frame indices to clip frames and add one confidence score.

    ``frame_of(t)`` turns an index into the measured stack into the clip frame the viewer shows. Before this, the
    flicker tooltip named the LOCAL index, not the clip frame (found reading the code 2026-12-01; pinned by
    tests/test_qc_confidence.py, which fails on the old behaviour).
    Adds:
      flagged     [{"frame", "value", "level"}] - pairs whose flicker is amber or red, worst first
      confidence  {"value": 0..1, "level", "from": [...]} - value = mean of green 1 / amber 0.5 / red 0 over the
                  metrics that have one; level = the worst metric's level, and at most amber when any
                  single pair is red; n/a when no metric has a value
    """
    fl = report.get("flicker") or {}
    if fl.get("worst") and fl["worst"].get("frame") is not None:
        fl["worst"]["frame"] = int(frame_of(int(fl["worst"]["frame"])))
    flagged = []
    for t, d in fl.get("per_pair") or []:
        lv = level("flicker", d)
        if lv in ("amber", "red"):
            flagged.append({"frame": int(frame_of(int(t))), "value": float(d), "level": lv})
    if fl.get("per_pair") is not None:
        fl["per_pair"] = [[int(frame_of(int(t))), float(d)] for t, d in fl["per_pair"]]
    ca = report.get("colour_agreement") or {}
    if ca.get("per_frame"):
        ca["per_frame"] = [[int(frame_of(int(t))), float(v)] for t, v in ca["per_frame"]]
    if ca.get("outlier"):
        ca["outlier"]["frame"] = int(frame_of(int(ca["outlier"]["frame"])))
    flagged.sort(key=lambda r: -r["value"])
    report["flagged"] = flagged
    scores = [(k, _LEVEL_SCORE[(report.get(k) or {}).get("level")]) for k in ("coverage", "edge_detail", "flicker")
              if (report.get(k) or {}).get("level") in _LEVEL_SCORE]
    if scores:
        v = float(np.mean([sc for _, sc in scores]))
        worst = min(sc for _, sc in scores)            # the level is the WORST metric's: one amber is never "green"
        lv = {1.0: "green", 0.5: "amber", 0.0: "red"}[worst]
        src = [k for k, _ in scores]
        # one popping frame is averaged away in the clip's mean flicker (a 1-in-16 pop read green, tested); a red
        # pair still caps the confidence at amber so the user is sent to that frame
        if lv == "green" and any(f["level"] == "red" for f in flagged):
            lv = "amber"
            src.append("flicker_pairs")
        report["confidence"] = {"value": v, "level": lv, "from": src}
    else:
        report["confidence"] = {"value": None, "level": "n/a", "from": []}
    return report
