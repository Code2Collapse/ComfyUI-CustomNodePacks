"""L9.577 slice 1: auto clean plate for MaskOpsMEC (BackgroundMattingV2 on the cascade pipeline). Apache-2.0, written
from scratch (masked temporal median + per-channel exposure gain; no code ported). Design:
docs/design/L9.577/README.md (rev 3, review 3 READY TO BUILD) - section numbers below refer to it.

``auto_clean_plate = "off"`` (the default) never enters this module: the node adds no info key and no cache key.

What ``estimate`` does on a locked-off shot (section 5.2), reading the clip only as one-frame slices:
  P0  per-frame coarse matte at the 1280 px gate proxy: area, edge motion (symmetric Hausdorff of consecutive
      mattes), validity (tracked range from the segmenter's own report, empty matte, matte dropout).
  R   consensus reference = masked median of up to 16 valid frames' gate proxies; band-passed block texture gate
      (affine / translation / not measurable) with the noise floor max(sigma_n, 0.5/255) (review 3, R3-1); robust
      (round 2, R3-2 a): the reference frames are gain-normalised (round 3), registered to it and only the densest
      camera position is kept (radius 1.0 -> 0.5 -> 0.25 px, tie: the first frame's position; rebuild, up to 5
      rounds, round 3); round 4: when no majority holds at a tighter radius, a TIGHT minority (a quarter of the
      reference frames, all within the radius of each other) wins (1-in-2 jitter), and reports reference_weak;
      ECC noise-floor self-check.
  A   every frame: coarse phase correlation (320 px, init only) -> masked ECC (affine or translation) -> Gauss-
      Newton refinement with the reference sampled at exact positions by a cubic B-spline (round 2: removes the
      bilinear-warp bias of ECC; round 3: no 1/32 px warp quantisation) against the reference; the rotation / zoom
      / shear terms are kept only when significant (Wald, round 3), else the translation re-solve; motion_t =
      largest corner displacement, skew_t = affine shear; scene change (below min(0.5, 0.6 x the clip's own
      aligned correlation), or a frame-to-frame drop that does not re-align to the previous frame, round 3),
      misaligned and warned frames; skew is significant only with texture in the
      top and the bottom third AND above the clip's own
      spread (median + 4 MAD of unwarned frames) (review 3, R3-2 b).
  X   (round 4) texture-free cut check on every valid frame (``lowfreq_cuts``: 128 px band-passed background,
      frame-to-frame correlation, a cut must persist). A confirmed cut is refused as "not one shot" before any
      "the camera moves" reason. Frames whose misalignment pass A could not check (``frames_unmeasurable_pct``;
      all frames when the background is not measurable) are warned above 50 %; without measurable evidence they are
      not refused (O12, provisional).
  S   K evenly spaced eligible samples; auto margin from the edge motion.
  E+B (static + exposure match) two-pass per-channel gains on 320 px proxies, then every frame's gain, residual
      and row banding; plain static with an unmeasurable gate runs the residual check only (O12, provisional).
  M   bit-packed full-resolution exclusion masks (cv2.dilate, rectangle 2m+1).
  C   band-streamed masked lower median (int16 counts, holes = 0.0, finite).
  F   Telea fill of never-seen pixels (or keep them for the per-pixel synthesis), outputs.

Status words: the gate accuracy and the band code are UNIT TESTED on synthetic clips; image quality is NOT VERIFIED
(experimental until the section 11 A/B)."""
from __future__ import annotations

import base64
import logging
import math
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

logger = logging.getLogger("MEC.MaskMatting.CleanPlate")

MODES = ("off", "static (temporal median)", "static + exposure match")
FILLS = ("telea", "synthesised (as before)")
NAMES = ("auto_clean_plate", "clean_plate_samples", "clean_plate_margin_px", "clean_plate_fill")

# ── constants (section 13 O3: provisional until the section 11 A/B) ──
GATE_PROXY = 1280             # gate proxy long side, px
COARSE_PROXY = 320            # phase-correlation initialiser long side, px
EXPO_PROXY = 320              # exposure proxy long side, px
REF_N = 16
REF_ITERS = 5                 # robust reference: register / reject / rebuild rounds (round 2, R3-2 (a); round 3: 5)
REF_INLIER_PX = 0.25          # robust reference: final cluster radius at every corner, full-res px
REF_RADII = (1.0, 0.5, REF_INLIER_PX)   # round 3: the cluster radius shrinks from wide to REF_INLIER_PX
GATE_TOL_1080 = 0.15          # design rev 3: gate tolerance at 1920 x 1080 ...
GATE_TOL_4K = 0.25            # ... and at 3840 x 2160 (linear in the long side between, clamped outside)
TEX_BLOCK = 32
TEX_MIN_BLOCKS = 16
TEX_T = 4.0
KAPPA = 0.1362                # the band-pass + Sobel chain on unit white noise (MEASURED, probe_texture2.py)
SIGMA_FLOOR = 0.5 / 255.0     # review 3 R3-1: texture-gate noise floor (without it a noise-free flat field is "textured")
FLOOR_MAX_PX = 0.25
CC_SCENE = 0.5
CUT_CANDIDATES = 3            # round 3: frame-to-frame cut candidates registered to their previous frame
CC_REL = 0.6                  # round 3: scene change below min(CC_SCENE, CC_REL x the clip's own aligned correlation)
MOTION_LIMIT_PX = 1.5
WARN_PX = 0.5
SKEW_PX = 0.5
SKEW_MAD_K = 4.0
MISALIGNED_MAX = 0.10
HOLE_REFUSE = 0.25
RESID_WARN = 0.04
BAND_WARN = 0.03
GAP_MAX = 8
GAP_CAP = 0.60
UNGATED_PARTIAL = 0.50
MARGIN_CAP = 64
LK_ITERS = 4                  # Gauss-Newton refinement after ECC (round 2, R3-2 (a); round 3: spline sampling)
LIN_BLOCK = 16                # round 3: cluster size (proxy px) of the robust covariance of the linear warp terms
LIN_CHI2 = 18.47              # round 3: chi-square, 4 dof, p = 0.001: the linear terms are kept above this Wald value
ECC_CRIT = (3, 30, 1e-4)      # cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30 iterations, eps 1e-4
TELEA_RADIUS = 5
TELEA_MAX_SIDE = 1024
_MIB = 1 << 20
BAND_BUDGET = 160 * _MIB
TOTAL_BUDGET = 470 * _MIB
CUDA_BAND_BUDGET = 96 * _MIB
GATE_RESIDUE_BPP = 128         # round 2 (T11): resident RSS after the gate passes, bytes per gate-proxy pixel
LIST_CAP = 64
REF_MINORITY_SHARE = 4        # round 4 (R4-1): a tight minority needs max(3, ceil(n / 4)) of the n reference frames
LF_PROXY = 128                # round 4 (R4-2): long side (px) of the texture-free frame-to-frame cut check
LF_HP_SIGMA = 12.0            # ... its high-pass (normalised Gaussian, LF px): removes lighting ramps and the DC level
LF_SNR = 4.0                  # ... a frame is compared only when its band-passed std is >= 4 x the noise there
LF_MIN_SHARE = 0.03           # ... a pair is compared only when >= 3 % of the LF proxy is background in both frames
LF_TYPICAL_MIN = 0.5          # ... the check runs only when the clip's median frame-to-frame correlation is >= 0.5
UNMEASURABLE_WARN = 0.50      # round 4 (R4-2 / R4-4): warn when more than half the frames' misalignment is unchecked
CLIP_EPS = 1.0 / 512          # round 5 (R5-2): a pixel is clipped when a channel is within this of 1.0 (or of 0.0)
CLIP_GROW = 2                 # ... the clipped area (gate proxy) is grown by this (the 5 x 5 gauss of the gate)
CLIP_MIN_SHARE = 0.01         # ... a frame is re-measured without its clipped pixels when >= 1 % of its background clips


def appended_inputs() -> Dict[str, Any]:
    """The four inputs appended LAST to MaskOpsMEC's optional inputs (section 3; old saves keep their order)."""
    return {
        "auto_clean_plate": (list(MODES), {
            "default": "off",
            "tooltip": "Experimental. Build a clean plate (the shot without the subject) from the clip itself for "
                       "matter = bgmattingv2, instead of the blurred synthesis, when background_plate is not wired. "
                       "Needs a locked-off camera and a subject that moves; the node checks both and says why when it "
                       "falls back. v1: cascade (legacy) pipeline with matter = bgmattingv2 only. Under ONYX or with "
                       "another matter this does nothing yet (the node says so in info). 'static + exposure match' "
                       "also corrects global exposure / white-balance drift. off = as before.",
        }),
        "clean_plate_samples": ("INT", {
            "default": 32, "min": 8, "max": 256, "step": 1,
            "tooltip": "Most frames sampled for the clean plate, evenly spaced over the usable frames (all of them "
                       "when the clip is shorter). Above 128 the median is slow on the CPU (about a minute at 4K).",
        }),
        "clean_plate_margin_px": ("INT", {
            "default": 0, "min": 0, "max": 256, "step": 1,
            "tooltip": "How far the subject's coarse mask is grown before its pixels are left out of the plate. "
                       "0 = auto: max(8, 1% of the short side) plus half the mask edge's per-frame motion (motion "
                       "blur trail), at most 64 px.",
        }),
        "clean_plate_fill": (list(FILLS), {
            "default": "telea",
            "tooltip": "Pixels the clip never shows (the subject covered them in every sample): telea = inpaint them "
                       "in the plate; synthesised (as before) = BGMv2 uses the blurred synthesis on exactly those "
                       "pixels.",
        }),
    }


def is_off(mode: Any) -> bool:
    return str(mode or "off") == "off"


def options(mode: Any, samples: Any, margin_px: Any, fill: Any) -> Optional[Dict[str, Any]]:
    """The validated options, or None when off (nothing below runs). Bad values raise naming the input."""
    m = str(mode or "off")
    if m not in MODES:
        raise ValueError(f"auto_clean_plate {m!r} is not one of {', '.join(MODES)}.")
    if m == "off":
        return None
    f = str(fill or FILLS[0])
    if f not in FILLS:
        raise ValueError(f"clean_plate_fill {f!r} is not one of {', '.join(FILLS)}.")
    k = int(32 if samples is None else samples)
    if not 8 <= k <= 256:
        raise ValueError(f"clean_plate_samples must be from 8 to 256 (got {k}).")
    mp = int(0 if margin_px is None else margin_px)
    if not 0 <= mp <= 256:
        raise ValueError(f"clean_plate_margin_px must be from 0 to 256 (got {mp}); 0 = auto.")
    return {"auto_clean_plate": m, "clean_plate_samples": k, "clean_plate_margin_px": mp, "clean_plate_fill": f}


@dataclass
class PlateResult:
    status: str                                   # ok | partial | refused
    info: Dict[str, Any]
    plate: Optional[torch.Tensor] = None          # [1,H,W,3] float32, source colours, finite (unclamped)
    gains: Optional[torch.Tensor] = None          # [B,3] float32 or None
    frame_ok: Optional[torch.Tensor] = None       # [B] bool
    coverage_n: Optional[torch.Tensor] = None     # [H,W] int16
    grade_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    previews: Dict[str, np.ndarray] = field(default_factory=dict)   # encoded, 1-D uint8
    value_range: Tuple[float, float] = (0.0, 1.0)   # L9.655: what the source clip holds ((0, 1) = SDR)

    @property
    def usable(self) -> bool:
        return self.status in ("ok", "partial") and self.plate is not None

    def output_image(self) -> Optional[torch.Tensor]:
        """The O1 output in source colours, kept inside the source clip's own range (0..1 for an SDR clip)."""
        return None if self.plate is None else self.plate.clamp(*self.value_range).float()


# ══════════════════════════════════════════════════════════════════════
# small helpers
# ══════════════════════════════════════════════════════════════════════
def _cv2():
    import cv2
    return cv2


def _cap(lst: Sequence[int]) -> List[Any]:
    lst = [int(v) for v in lst]
    if len(lst) <= LIST_CAP:
        return lst
    return lst[:LIST_CAP] + [f"+{len(lst) - LIST_CAP} more"]


def _frame_np(img: torch.Tensor, t: int, r0: Optional[int] = None, r1: Optional[int] = None) -> np.ndarray:
    """One frame (or rows of it) as float32 numpy RGB; a view when the clip is a CPU float32 tensor."""
    x = img[t] if r0 is None else img[t, r0:r1]
    x = x[..., :3]
    if x.device.type != "cpu" or x.dtype != torch.float32:
        x = x.detach().to("cpu", torch.float32)
    return x.detach().numpy()


def _mask_np(m: torch.Tensor, t: int) -> np.ndarray:
    x = m[t] if m.ndim == 3 else m
    return x.detach().to("cpu", torch.float32).numpy() > 0.02


def _luma(rgb: np.ndarray) -> np.ndarray:
    out = rgb[..., 0] * np.float32(0.2126)
    out += rgb[..., 1] * np.float32(0.7152)
    out += rgb[..., 2] * np.float32(0.0722)
    return out.astype(np.float32, copy=False)


def _proxy_dims(H: int, W: int, long_side: int) -> Tuple[int, int, float]:
    s = min(1.0, float(long_side) / float(max(H, W)))
    if s >= 1.0:
        return H, W, 1.0
    return max(1, int(round(H * s))), max(1, int(round(W * s))), s


def _resize_area(a: np.ndarray, ph: int, pw: int) -> np.ndarray:
    if a.shape[0] == ph and a.shape[1] == pw:
        return a
    return _cv2().resize(a, (pw, ph), interpolation=_cv2().INTER_AREA)


def _proxy_mask(full: np.ndarray, ph: int, pw: int) -> np.ndarray:
    if full.shape[0] == ph and full.shape[1] == pw:
        return full.copy()
    return _resize_area(full.astype(np.float32), ph, pw) > 0


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m.copy()
    cv2 = _cv2()
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def _hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Hausdorff distance (px) between two bool masks; 0 when either is empty."""
    if not a.any() or not b.any():
        return 0.0
    cv2 = _cv2()
    da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)    # distance to the nearest a pixel
    db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    d1 = float(da[b & ~a].max()) if (b & ~a).any() else 0.0
    d2 = float(db[a & ~b].max()) if (a & ~b).any() else 0.0
    return max(d1, d2)


def _rss() -> Optional[int]:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001
        return None


def _mem() -> Tuple[Optional[int], Optional[str]]:
    """(bytes, what) of this process's own memory. Round 4 (R4-5): on Windows the private bytes (commit charge),
    not the RSS: the working set also counts pages Windows trimmed and the process touched again, so a trim / re-load
    read as an allocation (MEASURED: R2-5 once read 978.8 MiB against 180-292 MiB on reruns). Elsewhere the RSS."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
    except Exception:  # noqa: BLE001
        return None, None
    if sys.platform == "win32" and getattr(mi, "private", None) is not None:
        return int(mi.private), "private bytes"
    return int(mi.rss), "rss"


class _Peak:
    """Sampled private bytes (Windows) or RSS above the start (checked at every pass / band boundary: a lower bound,
    not the OS peak). ``what`` names the measure (info ``peak_extra_mb_measure``)."""

    def __init__(self):
        self.base, self.what = _mem()
        self.peak = 0

    def tick(self):
        r = _mem()[0]
        if r is not None and self.base is not None:
            self.peak = max(self.peak, r - self.base)

    def mb(self) -> Optional[float]:
        return None if self.base is None else round(self.peak / _MIB, 1)


# ══════════════════════════════════════════════════════════════════════
# band planner (section 7)
# ══════════════════════════════════════════════════════════════════════
def fixed_bytes(H: int, W: int, K: int) -> int:
    """Section 7 fixed buffers + (round 2, T11) the gate passes' resident share: RSS that stays after the reference
    and pass A (heap kept by the allocator, cv2 buffers) and that pass C then sits on. MEASURED at 1080p x 64 (fresh
    process, RSS sampler + OS peak): measured peak minus the rev 3 prediction = 63.5 / 69.2 MiB (K = 32 / 64,
    verifier's lazy clip) and 84.3 / 88.1 MiB (K = 32 / 64, a blurred-noise clip), flat in K and tied to the gate
    proxy (1280 x 720 at every input size), so it is budgeted as GATE_RESIDUE_BPP bytes per gate-proxy pixel
    (112.5 MiB, the largest gap + 28 %). Not re-measured at 4K here."""
    eh, ew, _ = _proxy_dims(H, W, EXPO_PROXY)
    gh, gw, _ = _proxy_dims(H, W, GATE_PROXY)
    return (12 * H * W + 2 * H * W + K * H * ((W + 7) // 8) + K * (6 * eh * ew) + K * (eh * ew)
            + GATE_RESIDUE_BPP * gh * gw)


def row_bytes(W: int, K: int) -> int:
    return W * (12 * K + 24)


def plan_bands(H: int, W: int, K: int) -> Dict[str, Any]:
    """R rows per band for the CPU median and the predicted peak extra memory; K is reduced (and said) when fewer
    than 8 rows would fit (section 7: BAND = min(160 MiB, 470 MiB - F), R = max(8, floor(BAND / row)))."""
    K0 = int(K)
    k = K0
    while k >= 2:
        F = fixed_bytes(H, W, k)
        band = min(BAND_BUDGET, TOTAL_BUDGET - F)
        r = band // row_bytes(W, k) if band > 0 else 0
        if r >= 8:
            break
        k -= 1
    k = max(2, k)
    F = fixed_bytes(H, W, k)
    band = min(BAND_BUDGET, TOTAL_BUDGET - F)
    R = int(max(8, band // row_bytes(W, k))) if band > 0 else 8
    R = min(R, H)
    pred = F + R * row_bytes(W, k) + 8 * _MIB
    return {"R": R, "K": k, "samples_reduced_from": (K0 if k != K0 else None),
            "fixed_mib": round(F / _MIB, 1), "peak_mib": round(pred / _MIB, 1)}


# ══════════════════════════════════════════════════════════════════════
# gate pieces (section 5.2 steps 2-3)
# ══════════════════════════════════════════════════════════════════════
def _bandpass(p: np.ndarray) -> np.ndarray:
    cv2 = _cv2()
    return cv2.GaussianBlur(p, (5, 5), 0) - cv2.GaussianBlur(p, (0, 0), 8)


def _grads(bp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cv2 = _cv2()
    return cv2.Sobel(bp, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(bp, cv2.CV_32F, 0, 1, ksize=3) / 8


def _block_sums(a: np.ndarray, nby: int, nbx: int) -> np.ndarray:
    return a[:nby * TEX_BLOCK, :nbx * TEX_BLOCK].reshape(nby, TEX_BLOCK, nbx, TEX_BLOCK).sum(axis=(1, 3),
                                                                                            dtype=np.float32)


def block_sigma(p: np.ndarray, valid: np.ndarray) -> float:
    """Immerkaer noise sigma of a proxy: median of the 25 % lowest 32 px blocks (>= 50 % valid)."""
    cv2 = _cv2()
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(p, -1, k, borderType=cv2.BORDER_REFLECT))
    v = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    nby, nbx = p.shape[0] // TEX_BLOCK, p.shape[1] // TEX_BLOCK
    if nby == 0 or nbx == 0:
        return float(np.sqrt(np.pi / 2) / 6 * (r[v].mean() if v.any() else 0.0))
    cnt = _block_sums(v.astype(np.float32), nby, nbx)
    sm = _block_sums(np.where(v, r, 0).astype(np.float32), nby, nbx)
    ok = cnt >= 0.5 * TEX_BLOCK * TEX_BLOCK
    if not ok.any():
        return float(np.sqrt(np.pi / 2) / 6 * (r[v].mean() if v.any() else 0.0))
    vals = np.sort((sm[ok] / cnt[ok]) * (np.sqrt(np.pi / 2) / 6))
    return float(np.median(vals[: max(1, len(vals) // 4)]))


def texture_gate(ref: np.ndarray, ref_valid: np.ndarray, sigma_n: float) -> Dict[str, Any]:
    """Band-passed block texture gate on the reference proxy (section 5.2 step 2, with review 3 R3-1's floor)."""
    cv2 = _cv2()
    PH, PW = ref.shape
    gx, gy = _grads(_bandpass(ref))
    v = cv2.erode(ref_valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    nby, nbx = PH // TEX_BLOCK, PW // TEX_BLOCK
    thr = (TEX_T * KAPPA * max(float(sigma_n), SIGMA_FLOOR)) ** 2
    res = {"sigma_n_255": round(float(sigma_n) * 255, 3), "sigma_floor_255": round(SIGMA_FLOOR * 255, 3),
           "texture_blocks": 0, "valid_blocks": 0, "texture_share": 0.0, "texture_quadrants": 0,
           "texture_top_third": 0, "texture_bottom_third": 0, "aperture_ratio": None,
           "model": "not measurable", "textured_mask": np.zeros((max(nby, 0), max(nbx, 0)), bool),
           "block_valid": np.zeros((max(nby, 0), max(nbx, 0)), bool)}
    if nby == 0 or nbx == 0:
        return res
    cnt = _block_sums(v.astype(np.float32), nby, nbx)
    vx, vy = np.where(v, gx, 0), np.where(v, gy, 0)
    a = _block_sums(vx * vx, nby, nbx)
    c = _block_sums(vy * vy, nby, nbx)
    b = _block_sums(vx * vy, nby, nbx)
    ok = cnt >= 0.5 * TEX_BLOCK * TEX_BLOCK
    with np.errstate(invalid="ignore", divide="ignore"):
        am, cm, bm = a / np.maximum(cnt, 1), c / np.maximum(cnt, 1), b / np.maximum(cnt, 1)
        lam = 0.5 * (am + cm - np.sqrt((am - cm) ** 2 + 4 * bm ** 2))
    tex = ok & (lam > thr)
    yc = (np.arange(nby) * TEX_BLOCK + TEX_BLOCK / 2.0)[:, None] * np.ones((1, nbx))
    xc = np.ones((nby, 1)) * (np.arange(nbx) * TEX_BLOCK + TEX_BLOCK / 2.0)[None, :]
    quads = [int((tex & (yc < PH / 2) & (xc < PW / 2)).sum()), int((tex & (yc < PH / 2) & (xc >= PW / 2)).sum()),
             int((tex & (yc >= PH / 2) & (xc < PW / 2)).sum()), int((tex & (yc >= PH / 2) & (xc >= PW / 2)).sum())]
    n_tex, n_all = int(tex.sum()), int(ok.sum())
    share = n_tex / max(n_all, 1)
    nq = sum(q >= 4 for q in quads)
    res.update(texture_blocks=n_tex, valid_blocks=n_all, texture_share=round(share, 4), texture_quadrants=int(nq),
               texture_top_third=int((tex & (yc < PH / 3)).sum()),
               texture_bottom_third=int((tex & (yc >= 2 * PH / 3)).sum()), textured_mask=tex, block_valid=ok)
    if n_tex:
        A, C, Bx = float(am[tex].sum()), float(cm[tex].sum()), float(bm[tex].sum())
        d = math.sqrt((A - C) ** 2 + 4 * Bx ** 2)
        lmin, lmax = 0.5 * (A + C - d), 0.5 * (A + C + d)
        res["aperture_ratio"] = round(lmin / lmax, 4) if lmax > 0 else 0.0
    if share >= 0.10 and nq == 4 and n_tex >= TEX_MIN_BLOCKS:
        res["model"] = "affine"
    elif n_tex >= TEX_MIN_BLOCKS and (res["aperture_ratio"] or 0.0) >= 0.1:
        res["model"] = "translation"
    return res


def skew_flags(skew: Dict[int, float], motion: Dict[int, float], measurable: bool) -> Tuple[List[int], float]:
    """Review 3 R3-2 (b), the skew-significance rule: a frame's skew counts only when the shear is measurable
    (affine model, texture in the top AND the bottom third of the frame) and it exceeds max(SKEW_PX, median + 4 MAD
    of the skew of the clip's unwarned frames). On a smooth background with a large hole the shear estimate is noisy
    on every frame (review 3 measured 0.40-0.66 px on unskewed frames); the clip's own spread then raises the bar."""
    vals = [skew[t] for t in motion if motion[t] <= WARN_PX and t in skew]
    thr = SKEW_PX
    if vals:
        med = float(np.median(vals))
        mad = float(np.median(np.abs(np.asarray(vals) - med)))
        thr = max(SKEW_PX, med + SKEW_MAD_K * mad)
    if not measurable:
        return [], thr
    return sorted(t for t in skew if skew[t] > thr), thr


def matte_prepass(matte_bhw, B: int, PH: int, PW: int) -> Tuple[np.ndarray, np.ndarray]:
    """P0 (step 1): per frame the matte's area share and its edge motion e_t (symmetric Hausdorff distance between
    the gate-proxy mattes of t-1 and t, proxy px; 0 when either is empty). One previous proxy matte is kept."""
    area = np.zeros(B, np.float32)
    edge = np.zeros(B, np.float32)
    prev = None
    for t in range(B):
        _ic_check()
        mf = _mask_np(matte_bhw, t)
        area[t] = float(mf.mean())
        pm = _proxy_mask(mf, PH, PW)
        edge[t] = _hausdorff(prev, pm) if prev is not None else 0.0
        prev = pm
    return area, edge


def margins_from_edges(e_full: np.ndarray, short: int, margin_px: int = 0) -> List[int]:
    """Step 4 margin rule: a manual margin as given; auto = max(8, ceil(1 % of the short side)) + ceil(0.5 x
    max(e_t, e_t+1)) (full-res px; half the edge's per-frame motion = a 180-degree shutter trail), at most 64."""
    B = len(e_full)
    if int(margin_px) > 0:
        return [int(margin_px)] * B
    base = max(8, int(math.ceil(0.01 * short)))
    out = []
    for t in range(B):
        e_next = float(e_full[t + 1]) if t + 1 < B else 0.0
        out.append(int(min(MARGIN_CAP, base + math.ceil(0.5 * max(float(e_full[t]), e_next)))))
    return out


def auto_margins(matte_bhw, margin_px: int = 0) -> List[int]:
    """The per-frame exclusion margins (full-res px) ``estimate`` uses for this matte."""
    B, H, W = int(matte_bhw.shape[0]), int(matte_bhw.shape[-2]), int(matte_bhw.shape[-1])
    PH, PW, s = _proxy_dims(H, W, GATE_PROXY)
    _area, edge = matte_prepass(matte_bhw, B, PH, PW)
    return margins_from_edges(edge / s, min(H, W), margin_px)


def gate_tolerance(H: int, W: int) -> float:
    """The design's measured gate tolerance for this resolution (rev 3: 0.15 px at 1080p, 0.25 px at 4K), linear in
    the long side between the two and clamped outside them. Reported as ``gate.tolerance_px`` (round 3)."""
    L = max(int(H), int(W))
    u = min(1.0, max(0.0, (L - 1920) / (3840 - 1920)))
    return round(GATE_TOL_1080 + u * (GATE_TOL_4K - GATE_TOL_1080), 4)


def cc_cut(ccs: Sequence[float]) -> float:
    """Round 3: the scene-change cut-off, min(CC_SCENE, CC_REL x median of ``ccs``) (CC_SCENE when empty)."""
    return min(CC_SCENE, CC_REL * float(np.median(ccs))) if len(ccs) else CC_SCENE


def ref_min_members(nr: int, minority: bool = False) -> int:
    """Members a reference cluster needs: max(3, half the ``nr`` reference frames) (the majority rule), or with
    ``minority`` (round 4, R4-1) max(3, ceil(nr / REF_MINORITY_SHARE)) - a quarter."""
    if minority:
        return max(3, (int(nr) + REF_MINORITY_SHARE - 1) // REF_MINORITY_SHARE)
    return max(3, (int(nr) + 1) // 2)


def ref_cluster(D: np.ndarray, P: np.ndarray, ids: Sequence[int], radius: float, nr: int,
                min_members: Optional[int] = None) -> Optional[List[int]]:
    """Round 3: the densest camera position among the reference frames at ``radius`` (full-res px at every corner).
    ``D`` [n, 4, 2] corner displacements of the frames ``ids`` against the current reference, ``P`` [n, n] their
    pairwise largest corner distance. The anchor is the frame with the most others within ``radius`` (a plurality,
    not the median: with half the frames jittered the median falls between the clusters). TIE RULE (documented,
    deterministic): among equally dense anchors the one whose neighbourhood holds the EARLIEST reference frame wins
    (so on a clip split evenly between two camera positions the reference takes the position of the clip's start),
    then the most central one. Members = frames within ``radius`` of the anchor neighbourhood's median position.
    None when the members are fewer than ``min_members`` (default ``ref_min_members(nr)``: max(3, half the reference
    frames))."""
    cnt = (P <= radius).sum(1)
    best = np.flatnonzero(cnt == cnt.max())
    first = np.array([int(np.flatnonzero(P[b] <= radius).min()) for b in best])
    best = best[first == first.min()]
    anchor = int(best[np.argmin(P[best].sum(1))])
    med = np.median(D[P[anchor] <= radius], axis=0)
    d = np.linalg.norm(D - med[None], axis=2).max(axis=1)
    cand = [int(i) for i, di in zip(ids, d) if di <= radius]
    need = ref_min_members(nr) if min_members is None else int(min_members)
    return cand if len(cand) >= need else None


def ref_tighten(members: Sequence[int], ids: Sequence[int], P: np.ndarray, radius: float,
                min_members: int) -> Optional[List[int]]:
    """Round 5 (R5-1): the tight part of a minority cluster. ``members`` (reference-frame ids, a subset of ``ids``)
    whose largest pairwise corner distance ``P`` exceeds ``radius`` lose their EDGE member - the one farthest from the
    members' medoid (smallest summed distance to the others; ties: the later frame is dropped) - one at a time, while
    at least ``min_members`` stay. None when no tight set of that size exists.

    Round 4 threw the whole cluster away instead: with 1-in-2 jitter one jittered frame often lies inside the radius
    of the static group's median (MEASURED, review 4, J2_immuno_s5101: 6 static frames + frame 35 at 0.48 px, largest
    pairwise 0.593 > 0.5 px), the 0.25 px radius was never tried and the biased 1.0 px reference stayed (0.38 px)."""
    pos = {int(i): k for k, i in enumerate(ids)}
    mem = [int(i) for i in members]
    while len(mem) >= int(min_members):
        ix = [pos[i] for i in mem]
        sub = P[np.ix_(ix, ix)]
        if float(sub.max()) <= radius:
            return mem
        d = sub[int(np.argmin(sub.sum(1)))]
        far = max(range(len(mem)), key=lambda k: (float(d[k]), k))
        del mem[far]
    return None


def _lf_frame(img: torch.Tensor, matte, t: int, lh: int, lw: int, sl: float,
              m: int) -> Tuple[np.ndarray, np.ndarray]:
    """Round 4 (R4-2): one frame for the texture-free cut check - luma at LF_PROXY px (area average), band-passed by a
    normalised Gaussian high-pass over the background only, and the background mask (matte grown by the margin)."""
    cv2 = _cv2()
    small = _resize_area(_frame_np(img, t), lh, lw)
    lum = _luma(np.ascontiguousarray(small, dtype=np.float32))
    ex = _dilate(_proxy_mask(_mask_np(matte, t), lh, lw), int(math.ceil(m * sl)) + 1)
    v = ~ex
    vf = v.astype(np.float32)
    num = cv2.GaussianBlur(lum * vf, (0, 0), LF_HP_SIGMA)
    den = cv2.GaussianBlur(vf, (0, 0), LF_HP_SIGMA)
    hp = (lum - num / np.maximum(den, 1e-3)).astype(np.float32)
    v = v & (den > 0.2)
    hp[~v] = 0.0
    return hp, v


def _lf_cc(a: Tuple[np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray], n_min: int) -> Optional[float]:
    """Zero-mean normalised correlation of two LF frames on the pixels both see; None below ``n_min`` of them."""
    vv = a[1] & b[1]
    if int(vv.sum()) < n_min:
        return None
    x, y = a[0][vv], b[0][vv]
    x = x - x.mean()
    y = y - y.mean()
    den = float(np.sqrt(float(np.dot(x, x)) * float(np.dot(y, y))))
    return float(np.dot(x, y)) / den if den > 0 else None


def lowfreq_cuts(img: torch.Tensor, matte, frames: Sequence[int], margin: Callable[[int], int], sigma_n: float,
                 sigma_scale: float = 1.0) -> Tuple[List[int], Dict[str, Any]]:
    """Round 4 (R4-2): a scene-cut check that needs no measurable texture, on every frame of ``frames``.

    Pass A registers only the frames that leave TEX_MIN_BLOCKS textured blocks uncovered; on a sparse wall behind a
    large subject most frames are skipped there, and a cut between two such walls went through (MEASURED: 34 of 41
    frames unmeasurable, status ok, the plate a mix of two walls). Here each frame's background is compared with the
    neighbouring frames at LF_PROXY px: luma, area-averaged (grain averages out), high-passed over the background
    only (lighting ramps out), zero-mean normalised correlation on the pixels both frames see (gain-invariant: a
    flash or an exposure ramp does not change it; at this scale a 1-2 px camera step is 0.07-0.13 px).

    A cut at frame t (u = the compared frame before t, n = after t, p = before u) needs cc(u, t) below
    min(CC_SCENE, CC_REL x the clip's median frame-to-frame correlation) AND the change to persist: cc(u, n) and
    cc(p, t) low too, cc(t, n) and cc(p, u) not low (a single odd frame is not a cut). A frame is compared only when
    its band-passed background std is LF_SNR x the noise expected there (``sigma_n`` per pixel measured at
    ``sigma_scale`` of the full resolution, divided by the area-averaging factor); the check runs (``ran``) only with
    at least two compared pairs and a median correlation >= LF_TYPICAL_MIN.

    Returns ``(cuts, info)``: the cut frames (sorted) and {'ran', 'frames_compared', 'pairs', 'cc_median',
    'cc_cut', 'cuts', 'why'}."""
    frames = [int(t) for t in frames]
    B, H, W = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
    lh, lw, sl = _proxy_dims(H, W, LF_PROXY)
    noise = float(sigma_n) * min(1.0, sl / max(float(sigma_scale), 1e-6))
    n_min = max(16, int(LF_MIN_SHARE * lh * lw))
    lf: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for t in frames:
        _ic_check()
        hp, v = _lf_frame(img, matte, t, lh, lw, sl, int(margin(t)))
        if int(v.sum()) < n_min:
            continue
        if float(hp[v].std()) < LF_SNR * max(noise, 1e-6):
            continue
        lf[t] = (hp, v)
    seq = [t for t in frames if t in lf]
    info: Dict[str, Any] = {"ran": False, "proxy_px": int(max(lh, lw)), "frames_compared": len(seq), "pairs": 0,
                            "cc_median": None, "cc_cut": None, "cuts": []}
    cons: Dict[int, float] = {}
    for i in range(1, len(seq)):
        c = _lf_cc(lf[seq[i - 1]], lf[seq[i]], n_min)
        if c is not None:
            cons[i] = c
    info["pairs"] = len(cons)
    if len(cons) < 2:
        info["why"] = "too few frames with a visible, structured background"
        return [], info
    med = float(np.median(list(cons.values())))
    info["cc_median"] = round(med, 4)
    if med < LF_TYPICAL_MIN:
        info["why"] = "the frames do not correlate with each other (noise-like background)"
        return [], info
    thr = cc_cut(list(cons.values()))
    info.update(ran=True, cc_cut=round(thr, 4))

    def low(i: int, j: int) -> Optional[bool]:
        if i < 0 or j >= len(seq):
            return None
        c = cons.get(j) if j == i + 1 else _lf_cc(lf[seq[i]], lf[seq[j]], n_min)
        return None if c is None else c < thr

    cuts = []
    for i in sorted(cons):
        if cons[i] >= thr:
            continue
        # u = i - 1, t = i, n = i + 1, p = i - 2
        checks = [low(i - 1, i + 1), low(i - 2, i)]               # the change persists: both must not be False
        same = [low(i, i + 1), low(i - 2, i - 1)]                 # each side is one shot: both must not be True
        if all(c is None for c in checks) or any(c is False for c in checks) or any(c is True for c in same):
            continue
        cuts.append(int(seq[i]))
    info["cuts"] = _cap(cuts)
    return cuts, info


def _znorm(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    if not v.any():
        return np.zeros_like(p, dtype=np.float32)
    m, s = float(p[v].mean()), float(p[v].std())
    z = (p - m) / max(s, 1e-6)
    z[~v] = 0
    return z.astype(np.float32)


def _spline_at(coef: np.ndarray, yx: np.ndarray) -> np.ndarray:
    """Cubic B-spline value at float (row, col) positions ``yx`` [2, N] (exact positions; float32 out)."""
    from scipy import ndimage
    return ndimage.map_coordinates(coef, yx, order=3, prefilter=False, mode="nearest", output=np.float32)


class _Gate:
    """Coarse phase correlation (init only) -> masked ECC -> Gauss-Newton refinement (``solve``), against one
    reference proxy. Round 2 (review 3 R3-2 (a)): cv2.findTransformECC warps the frame with bilinear interpolation,
    whose blur depends on the sub-pixel phase; on a smooth background seen on one side of a large subject the affine
    optimum then trades a spurious zoom / shear for that blur (MEASURED: 0.2 px corner error on 0.4-0.9 px jitter,
    the same clip's static frames 0.03 px). ``refine`` re-solves the same warp (plus gain and offset) in centred
    coordinates, which removes the bias (0.036 px on the same frames). Round 3: see ``solve`` (exact spline
    sampling of the reference) and ``measure`` (linear terms only when significant)."""

    def __init__(self, ref: np.ndarray, scale: float, model: str):
        cv2 = _cv2()
        self.ref = ref
        self.PH, self.PW = ref.shape
        self.s = scale
        self.mode = cv2.MOTION_AFFINE if model == "affine" else cv2.MOTION_TRANSLATION
        self.affine = model == "affine"
        ch, cw, _ = _proxy_dims(self.PH, self.PW, COARSE_PROXY)
        self.cw, self.ch = cw, ch
        self.hann = cv2.createHanningWindow((cw, ch), cv2.CV_32F) if cw >= 2 and ch >= 2 else None
        self.ref_c = _resize_area(ref, ch, cw)
        self.corners = np.array([[0, 0, 1], [self.PW - 1, 0, 1], [0, self.PH - 1, 1], [self.PW - 1, self.PH - 1, 1]],
                                float)
        self.Tb = cv2.GaussianBlur(ref, (5, 5), 0)
        self.Tgx, self.Tgy = _grads(self.Tb)

    def _splines(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cubic B-spline coefficients (float32) of the blurred reference and its two gradients, built once."""
        if getattr(self, "_spl", None) is None:
            from scipy import ndimage
            self._spl = tuple(ndimage.spline_filter(a, order=3, output=np.float32, mode="nearest")
                              for a in (self.Tb, self.Tgx, self.Tgy))
        return self._spl

    def refine(self, p: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
        """The Gauss-Newton re-solve of ``w`` with the gate's own motion model (see ``solve``)."""
        return self.solve(p, v, w, self.affine)[0]

    def solve(self, p: np.ndarray, v: np.ndarray, w: np.ndarray,
              affine: bool) -> Tuple[np.ndarray, Optional[float], Optional[float]]:
        """Masked Gauss-Newton on the warp and a gain / offset with the REFERENCE resampled onto the frame's own
        pixel grid: frame(y) = gain * ref(u y) + offset, u = w^-1, every 2nd row and column of the frame,
        coordinates centred on the measured area, float32 with a column-scaled 8 x 8 normal matrix (T11: no
        double-precision arrays).

        Round 3: round 2 resampled the frame with cv2.warpAffine (Lanczos-4) at every iterate. OpenCV quantises the
        sub-pixel position to 1/32 px (INTER_BITS = 5; MEASURED: a 0.01 px shift leaves the warp bit-identical), so
        the objective is piecewise constant below 0.03 proxy px and Gauss-Newton drifts (MEASURED: a constant step
        per iterate on a noise-only frame, the linear terms 4-6x their asymptotic spread). The reference is now
        sampled at exact float positions by a cubic B-spline (scipy.ndimage, coefficients cached per reference),
        and the frame's samples stay fixed.

        Returns ``(w, wald, cc)``: ``w`` (reference -> frame, as cv2.findTransformECC) unchanged when the system is
        singular or the result is not finite; ``cc`` the zero-mean normalised correlation of the frame and the
        resampled reference (both pre-blurred) at the last iterate, None when no iterate ran; ``wald`` (affine only)
        the Wald statistic of the four linear (rotation / zoom / shear) terms against zero, from a cluster-robust
        sandwich covariance over LIN_BLOCK x LIN_BLOCK proxy blocks (grain and the 5 x 5 pre-blur make the residual
        spatially correlated), so no noise model is assumed."""
        cv2 = _cv2()
        PH, PW = self.PH, self.PW
        f32 = np.float32
        vv = cv2.erode(v.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        vv[1::2] = False                                    # every 2nd row and column: a quarter of the cost
        vv[:, 1::2] = False
        ys, xs = np.nonzero(vv)
        if xs.size < 64:
            return w, None, None
        blk = (ys // LIN_BLOCK) * (PW // LIN_BLOCK + 1) + xs // LIN_BLOCK
        xs = xs.astype(f32)
        ys = ys.astype(f32)
        xc, yc = float(xs.mean()), float(ys.mean())
        xr = (xs - f32(xc)) / f32(PW)                       # centred and scaled: a well-conditioned system
        yr = (ys - f32(yc)) / f32(PH)
        ib = cv2.GaussianBlur(p, (5, 5), 0)[vv]             # the frame's samples: fixed
        try:
            uk = cv2.invertAffineTransform(np.asarray(w, f32)).astype(f32)
        except cv2.error:
            return w, None, None
        cT, cGx, cGy = self._splines()
        last = None
        cc_last = None
        for _ in range(LK_ITERS):
            X = uk[0, 0] * xs + uk[0, 1] * ys + uk[0, 2]
            Y = uk[1, 0] * xs + uk[1, 1] * ys + uk[1, 2]
            ins = (X >= 2) & (X <= PW - 3) & (Y >= 2) & (Y <= PH - 3)
            if int(ins.sum()) < 64:
                return w, None, None
            yx = np.stack([Y[ins], X[ins]])
            tw = _spline_at(cT, yx)
            ii = ib[ins]
            dt = tw - f32(float(tw.mean()))
            di = ii - f32(float(ii.mean()))
            var_t = float(np.dot(dt, dt)) / dt.size
            var_i = float(np.dot(di, di)) / di.size
            if not var_t > 0:
                return w, None, None
            a = float(np.dot(di, dt)) / dt.size / var_t          # gain: frame ~ a * ref + offset
            cc_last = a * math.sqrt(var_t / var_i) if var_i > 0 else None
            gx = f32(a) * _spline_at(cGx, yx)
            gy = f32(a) * _spline_at(cGy, yx)
            if affine:
                xi, yi = xr[ins], yr[ins]
                cols = [gx * xi, gx * yi, gx, gy * xi, gy * yi, gy]
            else:
                cols = [gx, gy]
            J = np.stack(cols + [dt, np.ones_like(dt)], 1)
            r = di - f32(a) * dt
            nrm = np.sqrt((J * J).sum(0))
            if not np.all(nrm > 0):
                return w, None, None
            Js = J / nrm
            M = Js.T @ Js
            try:
                dp = np.linalg.solve(M, Js.T @ r) / nrm
            except np.linalg.LinAlgError:
                return w, None, None
            if not np.all(np.isfinite(dp)):
                return w, None, None
            last = (Js, r, nrm, M, blk[ins])
            if affine:
                d00, d01, dtx, d10, d11, dty = (float(dp[0]) / PW, float(dp[1]) / PH, float(dp[2]),
                                                float(dp[3]) / PW, float(dp[4]) / PH, float(dp[5]))
                uk[0] += (d00, d01, dtx - d00 * xc - d01 * yc)
                uk[1] += (d10, d11, dty - d10 * xc - d11 * yc)
                step = max(abs(dtx), abs(dty), abs(float(dp[0])), abs(float(dp[1])), abs(float(dp[3])),
                           abs(float(dp[4])))
            else:
                uk[0, 2] += float(dp[0])
                uk[1, 2] += float(dp[1])
                step = max(abs(float(dp[0])), abs(float(dp[1])))
            if step < 1e-3:                                 # proxy px
                break
        if not np.all(np.isfinite(uk)):
            return w, None, None
        try:
            wk = cv2.invertAffineTransform(uk).astype(f32)
        except cv2.error:
            return w, None, None
        if not affine:                                      # exactly a translation (no round-off linear part)
            wk[:, :2] = np.eye(2, dtype=f32)
        wald = None
        if affine and last is not None:
            Js, r, nrm, M, bk = last
            try:
                Mi = np.linalg.inv(M.astype(float))          # 8 x 8 only
                _u, inv_b = np.unique(bk, return_inverse=True)
                G = np.stack([np.bincount(inv_b, weights=Js[:, j] * r) for j in range(Js.shape[1])], 1)
                C = Mi @ (G.T @ G) @ Mi                    # sandwich, scaled parameters
                li = [0, 1, 3, 4]
                n_ = nrm.astype(float)[li]
                Cl = C[np.ix_(li, li)] / np.outer(n_, n_)   # unscaled: the same units as dp
                th = np.array([(uk[0, 0] - 1.0) * PW, uk[0, 1] * PH, uk[1, 0] * PW, (uk[1, 1] - 1.0) * PH], float)
                wald = float(th @ np.linalg.solve(Cl, th))
                if not math.isfinite(wald):
                    wald = None
            except np.linalg.LinAlgError:
                wald = None
        return wk, wald, cc_last

    def coarse(self, p: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
        if self.hann is None:
            return 0.0, 0.0
        cv2 = _cv2()
        b = _resize_area(p, self.ch, self.cw)
        vv = _resize_area(v.astype(np.float32), self.ch, self.cw) > 0.999
        (sx, sy), _r = cv2.phaseCorrelate(_znorm(self.ref_c, vv), _znorm(b, vv), self.hann)
        return float(sx) * self.PW / self.cw, float(sy) * self.PH / self.ch

    def measure(self, p: np.ndarray, v: np.ndarray) -> Optional[Dict[str, float]]:
        """{'motion', 'skew', 'cc', 'corners'} in full-res px; None when ECC does not converge."""
        cv2 = _cv2()
        cx, cy = self.coarse(p, v)
        w = np.array([[1, 0, cx], [0, 1, cy]], np.float32)
        try:
            cc, w = cv2.findTransformECC(self.ref, p, w, self.mode, ECC_CRIT, v.astype(np.uint8) * 255, 5)
        except cv2.error:
            return None
        w, wald, cc_r = self.solve(p, v, w, self.affine)
        linear = self.affine
        if self.affine and (wald is None or wald < LIN_CHI2):
            # round 3: the rotation / zoom / shear terms are not significant against their own (cluster-robust)
            # error: report the translation re-solve. Extrapolated to the corners those noise terms dominated the
            # error on low-contrast backgrounds with a large subject (MEASURED with the round-2 solver on the grainy
            # wall clips: affine 0.09-0.135 px, translation 0.01-0.04 px against the clean background).
            c = np.array([0.5 * (self.PW - 1), 0.5 * (self.PH - 1)])
            dc = w[:, :2].astype(float) @ c + w[:, 2] - c   # the displacement at the frame centre, kept
            wt = np.array([[1, 0, dc[0]], [0, 1, dc[1]]], np.float32)
            wt2, _, cc_t = self.solve(p, v, wt, False)
            if wt2 is not wt:
                w, linear, cc_r = wt2, False, cc_t
        w = w.astype(float)
        disp = ((w @ self.corners.T).T - self.corners[:, :2]) / self.s
        skew = abs(w[0, 1] + w[1, 0]) * self.PH / self.s if linear else 0.0
        # round 3: cc = the correlation after the refinement (ECC's own value is taken at its bilinear,
        # less converged warp: MEASURED on a grainy wall, jittered frames 0.50-0.75 there vs 0.90+ static)
        return {"motion": float(np.linalg.norm(disp, axis=1).max()), "skew": float(skew),
                "cc": float(cc_r if cc_r is not None else cc), "cc_ecc": float(cc),
                "corners": disp, "linear": bool(linear), "wald": wald}


# ══════════════════════════════════════════════════════════════════════
# masked median helpers
# ══════════════════════════════════════════════════════════════════════
def _masked_median_stack(stack: np.ndarray, excl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Lower masked median along axis 0 (in place: ``stack`` is overwritten). excl [K,...] bool, broadcastable."""
    stack[np.broadcast_to(excl, stack.shape)] = np.inf
    n = (~excl).sum(0, dtype=np.int16)
    stack.sort(axis=0)
    idx = np.broadcast_to((np.maximum(n - 1, 0) // 2).astype(np.intp), stack.shape[1:])
    med = np.take_along_axis(stack, idx[None], 0)[0]
    return med, n


def band_median(img: torch.Tensor, tk: Sequence[int], ex: np.ndarray, gains: Optional[np.ndarray], R: int,
                plate: np.ndarray, N: np.ndarray, *, device: str = "cpu", torch_path: bool = False,
                on_band: Optional[Callable[[], None]] = None) -> None:
    """Pass C (section 5.2 step 7): band-streamed masked lower median into ``plate`` / ``N`` (in place)."""
    H, W = plate.shape[:2]
    K = len(tk)
    use_torch = torch_path or str(device).startswith("cuda")
    band = np.empty((R, W, 3, K), np.float32)                # once; time is the last, contiguous axis
    for r0 in range(0, H, R):
        _ic_check()
        r1 = min(H, r0 + R)
        r = r1 - r0
        for k in range(K):
            band[:r, :, :, k] = _frame_np(img, int(tk[k]), r0, r1)
            if gains is not None:
                band[:r, :, :, k] /= gains[k]
        n = np.full((r, W), K, np.int16)
        for k in range(K):                                   # one sample's mask at a time
            exk = np.unpackbits(ex[k, r0:r1], axis=-1, count=W).view(bool)
            np.copyto(band[:r, :, :, k], np.inf, where=exk[..., None])
            n -= exk
        if use_torch:
            dev = torch.device(device if str(device).startswith("cuda") else "cpu")
            tb = torch.from_numpy(band[:r]).to(dev)
            vals = torch.sort(tb, dim=-1).values
            idx_t = torch.from_numpy((np.maximum(n - 1, 0) // 2).astype(np.int64)).to(dev)
            idx_t = idx_t[:, :, None, None].expand(r, W, 3, 1)
            plate[r0:r1] = torch.gather(vals, -1, idx_t)[..., 0].cpu().numpy()
            del tb, vals, idx_t
        else:
            band[:r].sort(axis=-1)                           # in place
            idx = (np.maximum(n - 1, 0) // 2)[..., None].astype(np.intp)
            for c in range(3):
                plate[r0:r1, :, c] = np.take_along_axis(band[:r, :, c, :], idx, -1)[..., 0]
        plate[r0:r1][n == 0] = 0.0                           # finite placeholder, never +inf
        N[r0:r1] = n
        if on_band is not None:
            on_band()


def _telea_fill(plate: np.ndarray, hole: np.ndarray) -> None:
    """Telea inpaint of ``hole`` pixels on the hole bbox at <= 1024 px long side; only hole pixels are pasted."""
    if not hole.any():
        return
    cv2 = _cv2()
    H, W = hole.shape
    ys, xs = np.nonzero(hole)
    pad = 4 * TELEA_RADIUS
    y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + 1 + pad)
    crop = plate[y0:y1, x0:x1]
    hcrop = hole[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    sc = min(1.0, TELEA_MAX_SIDE / float(max(ch, cw)))
    if sc < 1.0:
        rh, rw = max(1, int(round(ch * sc))), max(1, int(round(cw * sc)))
        small = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA)
        hsmall = cv2.resize(hcrop.astype(np.float32), (rw, rh), interpolation=cv2.INTER_AREA) > 0
    else:
        small, hsmall = crop, hcrop
    if hsmall.all():                                         # nothing known to fill from: keep the placeholder
        return
    m8 = hsmall.astype(np.uint8) * 255
    filled = np.empty_like(small)
    for c in range(3):
        filled[..., c] = cv2.inpaint(np.ascontiguousarray(small[..., c]), m8, TELEA_RADIUS, cv2.INPAINT_TELEA)
    if sc < 1.0:
        filled = cv2.resize(filled, (cw, ch), interpolation=cv2.INTER_LINEAR)
    crop[hcrop] = filled[hcrop]


# ══════════════════════════════════════════════════════════════════════
# previews + bounded store + route (sections 6 and 12)
# ══════════════════════════════════════════════════════════════════════
_MAX = 16
_MAX_BYTES = 32 * _MIB
_MAX_ENTRY = 3 * _MIB
_PREVIEW_SIDE = 1024
_LAST: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_LOCK = threading.Lock()


def previews(plate: np.ndarray, N: np.ndarray, K: int) -> Dict[str, Any]:
    """Encoded previews (1-D uint8 numpy arrays): plate JPEG q85, coverage and holes 8-bit PNG, long side <= 1024."""
    cv2 = _cv2()
    H, W = N.shape
    ph, pw, _ = _proxy_dims(H, W, _PREVIEW_SIDE)
    rgb = np.clip(plate, 0.0, 1.0)
    rgb = _resize_area(rgb, ph, pw)
    bgr = (rgb[..., ::-1] * 255.0 + 0.5).astype(np.uint8)
    ok1, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cov = _resize_area((N.astype(np.float32) / max(K, 1)), ph, pw)
    ok2, cpng = cv2.imencode(".png", (np.clip(cov, 0, 1) * 255.0 + 0.5).astype(np.uint8))
    hol = _resize_area((N == 0).astype(np.float32), ph, pw) > 0
    ok3, hpng = cv2.imencode(".png", hol.astype(np.uint8) * 255)
    out: Dict[str, Any] = {"width": int(pw), "height": int(ph), "source_width": int(W), "source_height": int(H)}
    if ok1 and ok2 and ok3:
        out.update(plate=jpg.reshape(-1).astype(np.uint8), coverage=cpng.reshape(-1).astype(np.uint8),
                   holes=hpng.reshape(-1).astype(np.uint8))
    return out


def _entry_bytes(e: Dict[str, Any]) -> int:
    n = 0
    for v in (e.get("previews") or {}).values():
        if isinstance(v, np.ndarray):
            n += int(v.nbytes)
    return n


def remember(node_id: Any, info: Dict[str, Any], prev: Optional[Dict[str, Any]]) -> None:
    """Bounded LRU (16 entries, 32 MiB): the info dict and the encoded previews only, never a tensor."""
    if node_id is None:
        return
    key = str(node_id)
    e = {"info": dict(info or {}), "previews": dict(prev or {})}
    if _entry_bytes(e) > _MAX_ENTRY:
        e = {"info": {**e["info"], "previews": "dropped (too large)"}, "previews": {}}
    with _LOCK:
        _LAST.pop(key, None)
        _LAST[key] = e
        total = sum(_entry_bytes(v) for v in _LAST.values())
        while _LAST and (len(_LAST) > _MAX or total > _MAX_BYTES):
            _k, old = _LAST.popitem(last=False)
            total -= _entry_bytes(old)


def last(node_id: Any) -> Optional[Dict[str, Any]]:
    with _LOCK:
        e = _LAST.get(str(node_id))
        if e is not None:
            _LAST.move_to_end(str(node_id))
        return e


def store_stats() -> Dict[str, int]:
    with _LOCK:
        return {"entries": len(_LAST), "bytes": sum(_entry_bytes(v) for v in _LAST.values())}


def payload(node_id: Any) -> Optional[Dict[str, Any]]:
    """The route's 200 body (section 12), or None (404)."""
    e = last(node_id)
    if e is None:
        return None
    body: Dict[str, Any] = {"id": str(node_id)}
    pv = e.get("previews") or {}
    for k in ("source_width", "source_height", "width", "height"):
        if k in pv:
            body[k] = pv[k]
    for k, mime in (("plate", "image/jpeg"), ("coverage", "image/png"), ("holes", "image/png")):
        v = pv.get(k)
        if isinstance(v, np.ndarray) and v.size:
            body[k] = f"data:{mime};base64," + base64.b64encode(bytes(v)).decode("ascii")
    body["info"] = e.get("info") or {}
    return body


async def clean_plate_handler(request):  # noqa: ANN001
    """GET /c2c/maskops/clean_plate?id=<executing node id>. Local UI only; reads the bounded store."""
    from aiohttp import web
    try:
        from .._local_ui_guard import refuse_remote
    except Exception:  # noqa: BLE001
        refuse_remote = None
    if refuse_remote is None:
        return web.json_response({"error": "LOCAL_UI_ONLY", "message": "local guard unavailable"}, status=403)
    deny = refuse_remote(request, "The clean plate route")
    if deny is not None:
        return deny
    nid = request.rel_url.query.get("id", "")
    body = payload(nid)
    if body is None:
        return web.json_response({"id": nid, "error": "no auto clean plate recorded for this node yet",
                                  "fix": "Set auto_clean_plate and queue the workflow once."}, status=404)
    return web.json_response(body)


def register_routes() -> bool:
    try:
        from server import PromptServer
    except Exception:  # noqa: BLE001
        return False
    inst = getattr(PromptServer, "instance", None)
    routes = getattr(inst, "routes", None) if inst else None
    if routes is None or not hasattr(routes, "get"):
        return False
    routes.get("/c2c/maskops/clean_plate")(clean_plate_handler)
    return True


# ══════════════════════════════════════════════════════════════════════
# skipped / refused info
# ══════════════════════════════════════════════════════════════════════
def skipped_info(opts: Dict[str, Any], why_key: str) -> Dict[str, Any]:
    """info.clean_plate for a run where nothing reads the auto plate (section 9 'skipped')."""
    whys = {
        "user plate wired": ("background_plate is wired: a user plate always wins, so no auto plate was built.",
                             "Unwire background_plate to use the auto plate, or set auto_clean_plate = off."),
        "matter is not bgmattingv2": ("v1 builds the plate only for matter = bgmattingv2.",
                                      "Switch the matter to bgmattingv2, or set auto_clean_plate = off."),
        "pipeline onyx (v1.2)": ("ONYX does not pass a plate to its matter yet (L9.577 v1.2).",
                                 "Switch to pipeline = cascade (legacy) and matter = bgmattingv2, or set "
                                 "auto_clean_plate = off."),
        "backend is not native": ("Only the native Mask + Matting backend reads the auto plate.",
                                  "Switch backend to the native one, or set auto_clean_plate = off."),
    }
    why, fix = whys.get(why_key, (why_key, "Set auto_clean_plate = off."))
    return {"mode": opts.get("auto_clean_plate"), "status": "skipped", "skipped": why_key, "used_by": [],
            "why": why, "fix": fix, "experimental": True}


# ══════════════════════════════════════════════════════════════════════
# the estimator
# ══════════════════════════════════════════════════════════════════════
def estimate(img_bhwc: torch.Tensor, matte_bhw: torch.Tensor, *, grade_fn=None, tracking: Optional[dict] = None,
             mode: str = MODES[1], samples: int = 32, margin_px: int = 0, fill: str = FILLS[0],
             device: Any = "cpu", band_rows: Optional[int] = None, torch_median: bool = False,
             normalise: bool = True, segment: Optional[Sequence[int]] = None,
             gate_only: bool = False, colour_src: Optional[torch.Tensor] = None,
             value_range: Tuple[float, float] = (0.0, 1.0)) -> PlateResult:
    """Build the auto clean plate (section 5.2). ``img_bhwc`` [B,H,W,>=3] in SOURCE colours (ungraded),
    ``matte_bhw`` [B,H,W] the coarse matte. ``grade_fn`` is passed through for the backend (plate graded per
    frame there). ``band_rows`` / ``torch_median`` / ``normalise`` are test hooks (band size; the torch sort path on
    the CPU; single-pass exposure; ``gate_only`` stops after the gate pass with its info and no plate). The clip and
    the matte are read only by frame index (``x[t]``, ``x[t, r0:r1]``), so a lazy frame source works too.
    L9.655: ``colour_src`` is the same clip with its HDR values (``img_bhwc`` is the 0..1 copy every measurement reads)
    and ``value_range`` its (lo, hi); only the final median takes its colours from it."""
    cv2 = _cv2()
    t_all = time.perf_counter()
    split: Dict[str, float] = {}
    peak = _Peak()
    B, H, W = int(img_bhwc.shape[0]), int(img_bhwc.shape[1]), int(img_bhwc.shape[2])
    expo = str(mode) == MODES[2]
    synth_fill = str(fill) == FILLS[1]
    info: Dict[str, Any] = {
        "mode": str(mode), "status": "ok", "used_by": ["bgmattingv2"],
        "source": "image (graded like the key per frame)" if grade_fn is not None else "image",
        "frames": B, "segment": list(segment) if segment is not None else [0, B],
    }

    dbg: Dict[str, Any] = {}
    warnings: List[str] = []

    def _refuse(why: str, fix: str) -> PlateResult:
        info.update(status="refused", why=why, fix=fix, holes_filled="none", cached=False)
        if warnings:                                  # round 4: a refusal keeps what the gate could not check
            info["warnings"] = list(warnings)
        if gate_only and dbg:                         # test hook: per-frame gate values
            info.update(dbg)
        info["time_s"] = round(time.perf_counter() - t_all, 3)
        info["time_split_s"] = {k: round(v, 3) for k, v in split.items()}
        info["experimental"] = True
        return PlateResult("refused", info, grade_fn=grade_fn)

    if B < 2:
        return _refuse("a single usable frame has no other frames to see behind the subject",
                       "wire background_plate (a shot clean plate), or use another matter")
    if getattr(matte_bhw, "ndim", None) not in (2, 3) or tuple(matte_bhw.shape[-2:]) != (H, W):
        return _refuse("the coarse matte does not match the image size",
                       "wire background_plate, or set auto_clean_plate = off")
    PH, PW, s = _proxy_dims(H, W, GATE_PROXY)
    short = min(H, W)
    m_base = max(8, int(math.ceil(0.01 * short)))

    # ── P0: matte pre-pass (step 1) ──
    t0 = time.perf_counter()
    area, edge = matte_prepass(matte_bhw, B, PH, PW)
    out_of_range: List[int] = []
    tracked_range = None
    if isinstance(tracking, dict) and "first_frame" in tracking and "last_frame" in tracking:
        lo, hi = int(tracking["first_frame"]), int(tracking["last_frame"])
        tracked_range = [lo, hi]
        out_of_range = [t for t in range(B) if t < lo or t > hi]
    empty = [t for t in range(B) if area[t] < 1e-4 and t not in out_of_range]
    nonempty = area >= 1e-4
    dropout = []
    for t in range(B):
        if t in out_of_range or not nonempty[t]:
            continue
        lo, hi = max(0, t - 5), min(B, t + 6)
        nb = [area[u] for u in range(lo, hi) if nonempty[u] and u != t]
        if nb and area[t] < 0.25 * float(np.median(nb)):
            dropout.append(t)
    invalid = set(out_of_range) | set(empty) | set(dropout)
    valid = [t for t in range(B) if t not in invalid]
    info.update(frames_valid=len(valid), frames_out_of_range=_cap(out_of_range), frames_empty_mask=_cap(empty),
                frames_matte_dropout=_cap(dropout))
    if tracked_range is not None:
        info["tracked_range"] = tracked_range
    split["p0"] = time.perf_counter() - t0
    if not valid:
        return _refuse("the coarse matte is empty: nothing tells where the subject is",
                       "check the segmenter's prompt, or wire background_plate")

    e_full = edge / s                                # full-res px
    _margins = margins_from_edges(e_full, short, margin_px)

    def margin(t: int) -> int:
        return _margins[t]

    def proxy_luma(t: int) -> np.ndarray:
        return _resize_area(_luma(_frame_np(img_bhwc, t)), PH, PW)

    def frame_excl(t: int) -> np.ndarray:
        return _dilate(_proxy_mask(_mask_np(matte_bhw, t), PH, PW), int(math.ceil(margin(t) * s)) + 1)

    # ── R: consensus reference (step 2), robust (L9.577 round 2, R3-2 (a)) ──
    # The masked median of the reference frames is biased where the subject leaves only a few of them uncovered
    # and those few are jittered (review 3: a 45 % subject on a smooth background, static frames read 0.34 px).
    # So: register every reference frame to the reference, find the densest camera position (``ref_cluster``: the
    # frame with the most others within a radius at every corner; tie rule: the earliest frame's position), keep
    # the frames within that radius of the cluster's median position, rebuild the median from those frames only
    # (their own pixels, no resampling), repeat until the set is stable (at most REF_ITERS times).
    # Round 3: the radius shrinks REF_RADII = 1.0 -> 0.5 -> REF_INLIER_PX px. Against the biased plain median even
    # the static frames spread wider than the final radius (MEASURED, wall_J3_q8g: 0.43-0.53 px), so a fixed
    # 0.25 px radius found no majority and the clean-up depended on the jitter draw; a wide first radius finds the
    # plurality position, its rebuilt reference is less biased, and the radius is tightened only while the set at
    # the current radius is the one the reference was built from (a static clip stays at 1 round).
    # A set that would lose its majority is not used (the plain consensus stays, reference_weak reports it).
    t0 = time.perf_counter()
    nv = len(valid)
    ref_idx = sorted({valid[int(i)] for i in np.round(np.linspace(0, nv - 1, min(REF_N, nv))).astype(int)})
    nr = len(ref_idx)
    stack0 = np.empty((nr, PH, PW), np.float32)
    ex_st = np.empty((nr, PH, PW), bool)
    for i, t in enumerate(ref_idx):
        _ic_check()
        stack0[i] = proxy_luma(t)
        ex_st[i] = frame_excl(t)
    first_proxy = stack0[0].copy()
    first_valid = ~ex_st[0]
    sigma_n = block_sigma(first_proxy, first_valid)
    # round 3: the reference frames are gain-normalised to the first one (least squares on the pixels both see)
    # before any median. Without it a clip with an exposure ramp gets a patchwork reference (each pixel's median
    # comes from differently exposed frames, depending on where the subject was), which the affine fit reads as
    # zoom / shear (MEASURED: a static 256 x 144 clip, gain 0.8 -> 1.2, read 0.7-1.2 px on every frame). The
    # measurement itself is gain-invariant (ECC: zero-mean normalised; the refinement fits gain and offset).
    p0sq = first_proxy * first_proxy
    for i in range(1, nr):
        both = first_valid & ~ex_st[i]
        den = float(p0sq[both].sum()) if both.any() else 0.0          # float32 pairwise sums (T11)
        if den > 0:
            gi = float((stack0[i][both] * first_proxy[both]).sum()) / den
            if math.isfinite(gi) and gi > 0:
                stack0[i] *= np.float32(1.0 / gi)
    del p0sq

    def build_ref(sel: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        st = stack0[list(sel)]                        # fancy index: a copy (the median sorts it in place)
        r_, n_ = _masked_median_stack(st, ex_st[list(sel)])
        del st
        ok_ = n_ >= min(3, len(sel))
        r_ = np.where(ok_, r_, float(r_[ok_].mean()) if ok_.any() else 0.0).astype(np.float32)
        return r_, ok_

    inl = list(range(nr))
    minority = False                                 # round 4 (R4-1): the reference is a tight minority position
    ref, ref_valid = build_ref(inl)
    tg = texture_gate(ref, ref_valid, sigma_n)
    model = tg["model"]
    ref_meas: Dict[int, Dict[str, float]] = {}       # ref frame -> its measurement against the final reference
    ref_iters = 0
    ref_rejected: List[int] = []
    if model != "not measurable" and nr >= 3:
        ri = 0                                       # index into REF_RADII: the cluster radius in use
        seen_sets = {(0, tuple(inl))}                # round 5 (R5-1): (radius index, set) already used as a reference
        for _it in range(REF_ITERS):
            _ic_check()
            g_ = _Gate(ref, s, model)
            meas = {}
            for i, t in enumerate(ref_idx):
                _ic_check()
                meas[i] = g_.measure(stack0[i], ref_valid & ~ex_st[i])
            ref_iters += 1
            ok_i = [i for i in range(nr) if meas[i] is not None and meas[i]["cc"] >= cc_cut(
                [m_["cc"] for m_ in meas.values() if m_ is not None])]
            nxt = None
            if len(ok_i) >= 3:
                D = np.stack([meas[i]["corners"] for i in ok_i])           # [n, 4, 2] full-res px
                P = np.linalg.norm(D[:, None] - D[None, :], axis=3).max(axis=2)
                while ri < len(REF_RADII):           # tighten while the set at this radius is the current one
                    c_ = None if minority else ref_cluster(D, P, ok_i, REF_RADII[ri], nr)
                    if c_ is None and ri > 0:
                        # round 4 (R4-1): no majority at this tighter radius. With 1-in-2 jitter most reference
                        # frames are jittered and the static ones are a minority (MEASURED: 6 of 16): the majority
                        # rule kept the 1.0 px set, 6 jittered frames stayed in the median and static frames read
                        # 0.13-0.45 px. A minority (a quarter) wins when it is TIGHT: all its members within the
                        # radius of each other (pairwise), which an off-position jittered group is not.
                        # Round 5 (R5-1): a minority that is not tight loses its edge member(s) (``ref_tighten``)
                        # instead of the whole cluster, and the tighter radii are still tried.
                        c_ = ref_cluster(D, P, ok_i, REF_RADII[ri], nr, ref_min_members(nr, True))
                        if c_ is not None:
                            c_ = ref_tighten(c_, ok_i, P, REF_RADII[ri], ref_min_members(nr, True))
                            if c_ is not None:
                                minority = True
                    if c_ is None:                   # no (tight) cluster at this radius: a smaller one has none
                        ri = len(REF_RADII)
                        break
                    if c_ != inl and (ri, tuple(c_)) not in seen_sets:
                        nxt = c_
                        break
                    # round 5 (R5-1): the set at this radius is the current one, or one already used (the sets
                    # alternate: MEASURED, J2_eagle_df9_s5101 swapped one 1.0 px jittered frame in and out until
                    # REF_ITERS ran out, the 0.5 / 0.25 px radii were never tried, static frames read 0.13 px)
                    ri += 1
            if nxt is None:                          # stable: these measurements are against the final reference
                ref_meas = {ref_idx[i]: meas[i] for i in range(nr)}
                break
            inl = nxt
            seen_sets.add((ri, tuple(inl)))
            ref, ref_valid = build_ref(inl)
        ref_rejected = [ref_idx[i] for i in range(nr) if i not in set(inl)]
        if ref_rejected:
            tg = texture_gate(ref, ref_valid, sigma_n)
            if tg["model"] != model:                  # measured with the other motion model: measure again in A
                ref_meas = {}
            model = tg["model"]
    del stack0, ex_st
    g_ = None                                        # round 3: one gate (and its spline coefficients) alive at a time
    camera_motion = "measured"
    floor_px = None
    if model != "not measurable":
        g0 = _Gate(ref, s, model)
        rng = np.random.default_rng(9)
        noisy = (ref + rng.standard_normal(ref.shape).astype(np.float32) * np.float32(sigma_n)).astype(np.float32)
        fl = g0.measure(noisy, ref_valid)
        del g0, noisy
        floor_px = None if fl is None else round(fl["motion"], 4)
        if fl is None or fl["motion"] > FLOOR_MAX_PX:
            model = "not measurable"
            camera_motion = "not measurable (noise)"
    if model == "not measurable" and camera_motion == "measured":
        camera_motion = "not measurable (the background is too flat)"
    gate_info: Dict[str, Any] = {
        "method": f"consensus reference (masked median of {len(ref_idx) - len(ref_rejected)} of {len(ref_idx)} "
                  f"frames, off-position frames rejected) -> phase correlation "
                  f"{COARSE_PROXY} px (init) -> ECC {max(PH, PW)} px, gauss 5",
        "model": model,
        "rotation_zoom": ("measured" if model == "affine" else
                          "not measured (texture in < 4 quadrants)" if model == "translation" else "not measured"),
        "proxy_scale": round(s, 4), "reference_frames": _cap(ref_idx), "reference_weak": False,
        "reference_rejected": _cap(ref_rejected), "reference_iterations": ref_iters,
        "reference_minority": bool(minority and ref_rejected),
        "texture_blocks": tg["texture_blocks"], "texture_share": tg["texture_share"],
        "texture_quadrants": tg["texture_quadrants"], "aperture_ratio": tg["aperture_ratio"],
        "sigma_n_255": tg["sigma_n_255"], "sigma_floor": tg["sigma_floor_255"],
        "floor_px": floor_px, "tolerance_px": gate_tolerance(H, W), "warn_px": WARN_PX,
    }
    split["reference"] = time.perf_counter() - t0
    peak.tick()

    # ── A: gate pass, every frame (step 3) ──
    t0 = time.perf_counter()
    motion: Dict[int, float] = {}
    skew: Dict[int, float] = {}
    ccs: Dict[int, float] = {}
    scene: List[int] = []
    unmeasurable: List[int] = []
    clipped: List[int] = []                      # round 5 (R5-2): scene candidates cleared as clipping, not a cut
    ungated: List[int] = []
    tex_mask, blk_ok = tg["textured_mask"], tg["block_valid"]
    nby, nbx = tex_mask.shape
    skew_ok_texture = tg["texture_top_third"] >= 4 and tg["texture_bottom_third"] >= 4
    cons: Dict[int, float] = {}                  # consecutive-frame correlation (locates a scene cut)
    cut_pairs: Dict[int, Optional[float]] = {}  # round 3: cut frame -> its aligned cc to the frame before
    if model != "not measurable":
        gate = _Gate(ref, s, model)
        vset = set(valid)
        prev_p = prev_v = prev_t = None
        cons_prev: Dict[int, int] = {}

        def gate_excl(t: int) -> Optional[np.ndarray]:
            """The frame's exclusion at the gate proxy (its matte grown; a frame without a trusted matte: the union
            of its neighbours'), None when it is not gated."""
            if t in vset:
                return frame_excl(t)
            a = next((u for u in range(t - 1, max(-1, t - GAP_MAX - 1), -1) if u in vset), None)
            b = next((u for u in range(t + 1, min(B, t + GAP_MAX + 1)) if u in vset), None)
            if a is None or b is None:
                return None
            emax = max(edge[a], edge[b])
            un = _proxy_mask(_mask_np(matte_bhw, a), PH, PW) | _proxy_mask(_mask_np(matte_bhw, b), PH, PW) | \
                _proxy_mask(_mask_np(matte_bhw, t), PH, PW)
            ex = _dilate(un, int(math.ceil(emax * max(t - a, b - t))) + 2)
            return None if ex.mean() > GAP_CAP else ex

        def tex_left(v: np.ndarray) -> int:
            """Textured blocks of the reference that ``v`` leaves at least half visible."""
            if not (nby and nbx):
                return 0
            cnt = _block_sums(v.astype(np.float32), nby, nbx)
            return int((tex_mask & (cnt >= 0.5 * TEX_BLOCK * TEX_BLOCK)).sum())

        clip_memo: Dict[int, Optional[np.ndarray]] = {}

        def clip_excl(t: int) -> Optional[np.ndarray]:
            """Round 5 (R5-2): the frame's clipped pixels at the gate proxy (a channel within CLIP_EPS of 1.0 or of
            0.0 at full resolution; any clipped pixel marks its proxy pixel; grown by CLIP_GROW), None when nothing
            clips. Computed only for the few frames that fail a correlation (scene candidates)."""
            if t not in clip_memo:
                f = _frame_np(img_bhwc, t)
                c = (np.abs(f.max(axis=-1) - 1.0) <= CLIP_EPS) | (f.min(axis=-1) <= CLIP_EPS)
                clip_memo[t] = _dilate(_proxy_mask(c, PH, PW), CLIP_GROW) if c.any() else None
                del f, c
            return clip_memo[t]

        for t in range(B):
            _ic_check()
            ex = gate_excl(t)
            if ex is None:
                ungated.append(t)
                prev_p = None
                continue
            v = ref_valid & ~ex
            left = tex_left(v)
            if left < TEX_MIN_BLOCKS:
                unmeasurable.append(t)
                prev_p = None
                continue
            p_t = proxy_luma(t)
            if prev_p is not None:
                vv = v & prev_v
                if vv.sum() > 64:
                    a_, b_ = p_t[vv] - p_t[vv].mean(), prev_p[vv] - prev_p[vv].mean()
                    den = float(np.sqrt((a_ * a_).sum() * (b_ * b_).sum()))
                    cons[t] = float((a_ * b_).sum() / den) if den > 0 else 1.0
                    cons_prev[t] = prev_t
            prev_p, prev_v, prev_t = p_t, v, t
            r = ref_meas[t] if t in ref_meas else gate.measure(p_t, v)   # a ref frame: the same call, done in R
            if r is None:
                scene.append(t)
                continue
            motion[t], skew[t], ccs[t] = r["motion"], r["skew"], r["cc"]
        # round 3: the scene-change cut-off is relative to the clip's own aligned correlation (the median over the
        # final reference frames, all of one camera position): on a low-contrast, grainy wall aligned frames score
        # 0.60-0.68 and a fixed 0.5 refused a one-shot clip (MEASURED, wall_J2_q8g: frame 1 at 0.459); a real cut
        # scores near 0 against the reference.
        typ = [ccs[t] for t in ref_idx if t in ccs and t not in set(ref_rejected)]
        cc_thr = cc_cut(typ if len(typ) >= 3 else list(ccs.values()))
        for t in [t for t in motion if ccs[t] < cc_thr]:
            scene.append(t)
            del motion[t], skew[t]
        # round 5 (R5-2): a frame that fails the reference only because it CLIPS is not a scene change. The
        # correlations are already gain-invariant (zero-mean normalised; the refinement fits gain and offset), but a
        # clipped area is flat where the reference has texture (MEASURED, review 4: a 1.5x flash on a bright tile
        # wall clips the whole background, frame 15 refused as a cut; a gain ramp 0.6 -> 1.4 clips the last 5
        # frames, refused at frame 36). Such a frame is measured again without its clipped pixels: it gets that
        # measurement when it re-aligns, it is unmeasurable when too little texture is left (the plate's residual
        # check still sees it), and it stays a scene change otherwise (a real cut does not re-align).
        for t in sorted(set(scene)):
            _ic_check()
            ce = clip_excl(t)
            ex = gate_excl(t) if ce is not None else None
            if ex is None:
                continue
            v = ref_valid & ~ex
            nv_ = int(v.sum())
            if nv_ == 0 or int((v & ce).sum()) < CLIP_MIN_SHARE * nv_:
                continue
            v2 = v & ~ce
            if tex_left(v2) < TEX_MIN_BLOCKS:
                unmeasurable.append(t)
            else:
                r = gate.measure(proxy_luma(t), v2)
                if r is None or r["cc"] < cc_thr:
                    continue
                motion[t], skew[t], ccs[t] = r["motion"], r["skew"], r["cc"]
            scene.remove(t)
            clipped.append(t)
        unmeasurable.sort()
        # round 3: a cut the consensus reference does not show. When the reference is a mix of both shots (the
        # subject uncovers different parts of the background before and after the cut) every frame correlates
        # partly with it (MEASURED: a wall-to-wall cut at frame 30, frames after it 0.53-0.74 against the reference,
        # none below the cut-off). The frame-to-frame correlation still drops at the cut, so the CUT_CANDIDATES
        # lowest consecutive correlations below the clip's own cut-off are registered to their previous frame: a
        # camera step or a jitter re-aligns (high correlation), a cut does not.
        if cons:
            c_thr = cc_cut(list(cons.values()))
            for t in sorted((t for t in cons if cons[t] < c_thr and t not in scene), key=cons.get)[:CUT_CANDIDATES]:
                _ic_check()
                u = cons_prev[t]
                vu = ref_valid & ~frame_excl(u) & ~frame_excl(t)
                # round 5 (R5-2): without the pixels either frame clips (when >= CLIP_MIN_SHARE of the pair's
                # background does); a pair left without texture is no evidence of a cut
                cl = None
                for c_x in (clip_excl(u), clip_excl(t)):
                    if c_x is not None:
                        cl = c_x if cl is None else (cl | c_x)
                if cl is not None and int((vu & cl).sum()) >= CLIP_MIN_SHARE * max(int(vu.sum()), 1):
                    vu = vu & ~cl
                    if tex_left(vu) < TEX_MIN_BLOCKS:
                        continue
                pu = proxy_luma(u)
                gu = _Gate(pu, s, model)
                ru = gu.measure(proxy_luma(t), vu)
                del gu, pu
                if ru is None or ru["cc"] < cc_thr:
                    scene.append(t)
                    motion.pop(t, None)
                    skew.pop(t, None)
                    cut_pairs[t] = None if ru is None else round(ru["cc"], 4)
        scene.sort()
        gate_cc_thr = round(cc_thr, 4)
    else:
        gate_cc_thr = None
    gate = None
    split["pass_a"] = time.perf_counter() - t0
    peak.tick()

    # ── round 4 (R4-2): the texture-free cut check, every valid frame (also when the gate is not measurable) ──
    t0 = time.perf_counter()
    lf_cuts, lf_info = lowfreq_cuts(img_bhwc, matte_bhw, valid, margin, sigma_n, s)
    lf_cuts = [t for t in lf_cuts if t not in cut_pairs]
    split["cut_check"] = time.perf_counter() - t0

    dbg.update(_motion={int(k): float(v) for k, v in motion.items()},
               _skew={int(k): float(v) for k, v in skew.items()})
    warned = sorted(t for t, mv in motion.items() if mv > WARN_PX)
    skewed, skew_thr = skew_flags(skew, motion, model == "affine" and skew_ok_texture)
    misaligned = sorted({t for t, mv in motion.items() if mv > MOTION_LIMIT_PX} | set(skewed))
    gated = len(motion) + len(scene)
    gate_info.update(
        max_px=round(max(motion.values()), 4) if motion else None,
        max_frame=(max(motion, key=motion.get) if motion else None),
        skew_px_max=round(max(skew.values()), 4) if skew else None,
        skew_threshold_px=round(skew_thr, 4),
        skew_rule=("texture in the top and bottom third and above max(0.5 px, median + 4 MAD of unwarned frames)"
                   if skew_ok_texture else "not measured (no texture in the top or the bottom third)"),
        cc_min=round(min(ccs.values()), 4) if ccs else None, cc_scene=gate_cc_thr,
        cut_pairs={int(k): v for k, v in cut_pairs.items()}, cut_check=lf_info, frames_clipped=_cap(clipped))
    ref_warned = [t for t in ref_idx if t in set(warned)]
    if ref_idx and (len(ref_warned) > 0.25 * len(ref_idx) or gate_info["reference_minority"]):
        gate_info["reference_weak"] = True
    # round 4 (R4-2 / R4-4, O12): frames whose misalignment pass A could not check (too little texture uncovered;
    # every frame when the background is not measurable). No refusal without measurable evidence (documented, O12);
    # the cut check above still ran on them.
    n_unchecked = B if model == "not measurable" else len(unmeasurable)
    unchecked_pct = round(100.0 * n_unchecked / B, 1)
    info.update(
        margin_px=margin(valid[0]) if int(margin_px) > 0 else m_base,
        edge_motion_px_max=round(float(e_full.max()), 2),
        camera_motion_px=(round(max(motion.values()), 4) if motion else None) if model != "not measurable" else None,
        camera_motion=camera_motion, motion_limit_px=MOTION_LIMIT_PX, gate=gate_info,
        frames_misaligned=_cap(misaligned), frames_misaligned_warn=_cap([t for t in warned if t not in misaligned]),
        frames_skew=_cap(skewed), frames_scene_change=_cap(scene), frames_unmeasurable=_cap(unmeasurable),
        frames_ungated=_cap(ungated), frames_unmeasurable_pct=unchecked_pct)
    if model == "not measurable":
        _why_nm = camera_motion[len("not measurable"):].strip().strip("()")     # round 2: no "(...)" after ":"
        warnings.append(f"camera motion not measurable: {_why_nm}; the plate is "
                        "used assuming a static camera, and a frame whose background does not fit it gets the "
                        "synthesis (O12, provisional)")
    if gate_info["reference_weak"]:
        warnings.append("no single camera position holds most of the clip")
    if n_unchecked > UNMEASURABLE_WARN * B:
        warnings.append(f"camera misalignment could not be checked on {n_unchecked} of {B} frames "
                        f"({unchecked_pct:g} %): too little background texture is visible there, so the plate "
                        "assumes the camera did not move on those frames (the scene-cut check "
                        f"{'ran' if lf_info.get('ran') else 'could not run either'})")
    # round 4 (R4-3): a confirmed cut is reported as a cut, before "the camera moves" (the reference frames of a
    # two-shot clip do not line up with a consensus that mixes both shots)
    if cut_pairs or lf_cuts:
        if cut_pairs:                                # round 3: confirmed frame-to-frame cut(s)
            cut = min(cut_pairs, key=lambda k: cons.get(k, 1.0))
        else:                                        # round 4: the texture-free check
            cut = lf_cuts[0]
            for t in lf_cuts:
                if t not in scene:
                    scene.append(t)
            scene.sort()
            info["frames_scene_change"] = _cap(scene)
        gate_info["cut_frame"] = int(cut)
        return _refuse(f"the clip is not one shot: frame {cut} does not match the rest (scene changes at frame "
                       f"{cut})", "split the clip at the cut, or wire background_plate")
    # R3-3: a pan makes the consensus reference fail on its own frames -> "the camera moves", not a scene cut
    ref_bad = [t for t in ref_idx if t in set(scene) or t in set(misaligned)]
    mv_max = max(motion.values()) if motion else float("nan")
    if model != "not measurable" and ref_idx and len(ref_bad) > 0.5 * len(ref_idx):
        return _refuse(f"the camera moves: {len(ref_bad)} of {len(ref_idx)} reference frames do not line up with "
                       "the clip's consensus position",
                       "wire background_plate (a shot clean plate), or set auto_clean_plate = off")
    if scene:
        # the cut frame: the lowest correlation with the frame before it (the consensus of a clip cut near its middle
        # is a mix of both shots, so the first frame that fails it need not be the cut)
        cut = min(cons, key=cons.get) if cons and min(cons.values()) < gate_info["cc_scene"] else scene[0]
        gate_info["cut_frame"] = int(cut)
        return _refuse(f"the clip is not one shot: frame {cut} does not match the rest (scene changes at frame "
                       f"{cut})", "split the clip at the cut, or wire background_plate")
    if gated and len(misaligned) > MISALIGNED_MAX * gated:
        return _refuse(f"the camera moves ({mv_max:.2f} px; {len(misaligned)} of {gated} checked frames beyond "
                       f"{MOTION_LIMIT_PX} px)",
                       "wire background_plate (a shot clean plate), or set auto_clean_plate = off")
    if ungated:
        warnings.append(f"camera motion was checked on {round(100.0 * (B - len(ungated)) / B)} % of frames "
                        f"({len(ungated)} frames have no trusted matte nearby)")

    if gate_only:                                    # test hook: the gate's decision, no plate
        if warnings:
            info["warnings"] = warnings
        info["time_s"] = round(time.perf_counter() - t_all, 3)
        info["time_split_s"] = {k: round(v, 3) for k, v in split.items()}
        info["_motion"] = {int(k): float(v) for k, v in motion.items()}
        info["_skew"] = {int(k): float(v) for k, v in skew.items()}
        return PlateResult("ok", info, grade_fn=grade_fn)

    # ── S: samples (step 4) ──
    t0 = time.perf_counter()
    bad = set(misaligned) | set(scene)
    eligible = [t for t in valid if t not in bad]
    if len(eligible) < 2:
        return _refuse("a single usable frame has no other frames to see behind the subject",
                       "wire background_plate (a shot clean plate), or use another matter")
    plan = plan_bands(H, W, min(len(eligible), int(samples)))
    K = plan["K"]
    tk = sorted({eligible[int(i)] for i in np.round(np.linspace(0, len(eligible) - 1, K)).astype(int)})
    K = len(tk)
    margins = [margin(t) for t in tk]
    EH, EW, se = _proxy_dims(H, W, EXPO_PROXY)

    def expo_proxy(t: int) -> np.ndarray:
        return _resize_area(_frame_np(img_bhwc, t), EH, EW).astype(np.float32)

    def expo_excl(t: int, m: int) -> np.ndarray:
        return _dilate(_proxy_mask(_mask_np(matte_bhw, t), EH, EW), int(math.ceil(m * se)) + 1)

    sp = np.empty((K, EH, EW, 3), np.float16)
    sx = np.empty((K, EH, EW), bool)
    for i, t in enumerate(tk):
        _ic_check()
        sp[i] = expo_proxy(t)
        sx[i] = expo_excl(t, margins[i])
    split["samples"] = time.perf_counter() - t0

    # ── E + B: exposure (step 5) ──
    t0 = time.perf_counter()
    gains_k = np.ones((K, 3), np.float32)
    gains_b: Optional[np.ndarray] = None
    frame_ok = np.ones(B, bool)
    for t in misaligned:
        frame_ok[t] = False
    expo_info: Dict[str, Any] = {"applied": bool(expo), "passes": 0}
    unmatched: List[int] = []

    def gains_against(I: np.ndarray, P: np.ndarray, exc: np.ndarray) -> Optional[np.ndarray]:
        g = np.ones(3, np.float32)
        nq_min = 0.01 * exc.size
        okc = True
        for c in range(3):
            q = (~exc) & np.isfinite(P[..., c]) & (P[..., c] > 0.02) & (P[..., c] < 0.98) & (I[..., c] < 0.98)
            if q.sum() < nq_min:
                okc = False
                break
            g[c] = float(np.median(I[..., c][q] / P[..., c][q]))
        if not okc:
            return None
        return np.clip(g, 0.5, 2.0).astype(np.float32)

    def proxy_median(norm: np.ndarray) -> np.ndarray:
        st = (sp.astype(np.float32) / norm[:, None, None, :]).astype(np.float32)
        med, n = _masked_median_stack(st, sx[..., None])
        med = med.astype(np.float32)
        med[np.broadcast_to((n == 0), med.shape)] = np.nan
        return med

    P2 = None
    if expo or model == "not measurable":
        if expo:
            P1 = proxy_median(gains_k)
            for i in range(K):
                g = gains_against(sp[i].astype(np.float32), P1, sx[i])
                if g is None:
                    unmatched.append(tk[i])
                else:
                    gains_k[i] = g
            passes = 1
            if normalise:
                P2 = proxy_median(gains_k)
                for i in range(K):
                    g = gains_against(sp[i].astype(np.float32), P2, sx[i])
                    gains_k[i] = 1.0 if g is None else g
                passes = 2
                anchor = np.exp(np.log(gains_k).mean(axis=0)).astype(np.float32)
                gains_k = (gains_k / anchor).astype(np.float32)
                P2 = proxy_median(gains_k)
            else:                                    # test hook: the rev 1 single pass (unnormalised median,
                gains_k = np.ones((K, 3), np.float32)   # gains fitted afterwards) - seamed under a gain ramp
                P2 = P1
            expo_info["passes"] = passes
            res = []
            for i in range(K):
                I = sp[i].astype(np.float32) / gains_k[i]
                q = (~sx[i])[..., None] & np.isfinite(P2)
                if q.any():
                    res.append(np.abs(I - P2)[q])
            expo_info["seam_px_residual"] = round(float(np.median(np.concatenate(res))), 5) if res else None
        else:
            P2 = proxy_median(gains_k)
        # pass B: every frame at 320 px
        gains_b = np.ones((B, 3), np.float32)
        high, banding = [], []
        for t in range(B):
            _ic_check()
            I = expo_proxy(t)
            exc = expo_excl(t, margin(t))
            if expo:
                g = gains_against(I, P2, exc)
                if g is not None:
                    gains_b[t] = g
                elif t not in unmatched:
                    unmatched.append(t)
            In = I / gains_b[t]
            q = (~exc)[..., None] & np.isfinite(P2) & (P2 > 0.02)
            if not q.any():
                continue
            r = float(np.median(np.abs(In - P2)[q]))
            if r > RESID_WARN:
                high.append(t)
                if model == "not measurable" or t in set(unmeasurable):
                    frame_ok[t] = False                      # O12: the plate does not fit this frame
            ratio = np.where(q, In / np.where(q, P2, 1.0), np.nan).mean(axis=-1)
            rows = np.array_split(np.arange(EH), 16)
            bm = [float(np.nanmean(ratio[rr])) for rr in rows if np.isfinite(ratio[rr]).any()]
            if len(bm) >= 2 and (max(bm) - min(bm)) > BAND_WARN:
                banding.append(t)
        expo_info.update(frames_high_residual=_cap(high), frames_banding=_cap(banding),
                         frames_unmatched=_cap(sorted(set(unmatched))))
        if expo:
            expo_info["gain_min"] = [round(float(v), 4) for v in gains_b.min(axis=0)]
            expo_info["gain_max"] = [round(float(v), 4) for v in gains_b.max(axis=0)]
        else:
            gains_b = None
            expo_info["note"] = "residual check only (static mode, camera motion not measurable)"
    info["exposure"] = expo_info
    del sp, sx
    split["exposure"] = time.perf_counter() - t0
    peak.tick()

    # ── M: bit-packed exclusion masks (step 6) ──
    t0 = time.perf_counter()
    Wp = (W + 7) // 8
    EX = np.empty((K, H, Wp), np.uint8)
    for i, t in enumerate(tk):
        _ic_check()
        m = _mask_np(matte_bhw, t).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * margins[i] + 1, 2 * margins[i] + 1))
        EX[i] = np.packbits(cv2.dilate(m, k).view(bool), axis=-1)
    split["masks"] = time.perf_counter() - t0
    peak.tick()

    # ── C: band-streamed masked median (step 7) ──
    t0 = time.perf_counter()
    plate = np.empty((H, W, 3), np.float32)
    N = np.empty((H, W), np.int16)
    dev = str(device)
    if dev.startswith("cuda"):
        R = int(max(8, CUDA_BAND_BUDGET // (12 * K * W)))
    else:
        R = int(plan["R"])
    if band_rows is not None:
        R = int(band_rows)
    R = max(1, min(R, H))
    band_median(img_bhwc if colour_src is None else colour_src, tk, EX, gains_k if expo else None, R, plate, N, device=dev, torch_path=torch_median,
                on_band=peak.tick)
    del EX
    split["median"] = time.perf_counter() - t0

    # ── coverage + fill (steps 8-9) ──
    t0 = time.perf_counter()
    hole = N == 0
    holes_pct = float(hole.mean()) * 100.0
    low = (N > 0) & (N < max(3, K // 8))
    status = "ok"
    if hole.any() and not synth_fill:
        _telea_fill(plate, hole)
        holes_filled = "telea"
    elif hole.any():
        holes_filled = "synthesised"
    else:
        holes_filled = "none"
    if holes_pct > HOLE_REFUSE * 100.0:
        status = "partial"
        warnings.append(f"the subject barely moves: {holes_pct:.1f} % of the background was never seen")
        info["fix"] = "wire a shot clean plate, or set clean_plate_fill = synthesised"
    if ungated and len(ungated) > UNGATED_PARTIAL * B:
        status = "partial"
    split["fill"] = time.perf_counter() - t0
    peak.tick()
    prev = previews(plate, N, K)
    info.update(
        status=status, samples=K, samples_reduced_from=plan["samples_reduced_from"], sample_frames=_cap(tk),
        margin_px=(int(margin_px) if int(margin_px) > 0 else m_base), margin_px_max=int(max(margins)),
        coverage_pct=round(100.0 - holes_pct, 2), low_conf_pct=round(float(low.mean()) * 100.0, 2),
        holes_pct=round(holes_pct, 2), holes_filled=holes_filled, cached=False,
        band_rows=R, peak_extra_mb=peak.mb(), peak_extra_mb_measure=peak.what,
        peak_extra_mb_predicted=plan["peak_mib"], experimental=True)
    if warnings:
        info["warnings"] = warnings
        if status == "ok":
            pass
    info["time_s"] = round(time.perf_counter() - t_all, 3)
    info["time_split_s"] = {k: round(v, 3) for k, v in split.items()}
    return PlateResult(
        status=status, info=info,
        plate=torch.from_numpy(plate).unsqueeze(0),
        gains=(torch.from_numpy(gains_b) if gains_b is not None and expo else None),
        frame_ok=torch.from_numpy(frame_ok), coverage_n=torch.from_numpy(N), grade_fn=grade_fn, previews=prev,
        value_range=tuple(value_range))
