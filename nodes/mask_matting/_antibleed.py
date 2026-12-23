"""L9.547 S3: anti-bleed stack for MaskOps (OpenCV, CPU, one frame at a time).

Three opt-in knobs, all run on the coarse mask (output 0) and the alpha (output 1) of MaskOpsMEC before the S2
anti-speck stack (``_cleanup``) and before binary_mask / comp_mask are made from them. ORDER (fixed, see
``apply_to_outputs``):

  1. ``chroma_guard`` (FLOAT 0..1): a robust LAB colour model of the subject (median + MAD per channel) is taken
     from the confident core of the alpha (alpha >= 0.9, eroded 2 px; falls back to alpha >= 0.5). Mask pixels whose
     colour is far from it (more than k robust deviations, k = 3 / strength) are multiplied by
     ``1 - strength * outlier`` (outlier ramps 0 -> 1 between k and 2k). The same factor scales the foreground
     (output 18), so the premultiplied foreground stays consistent. It runs on the whole mask, not only on the edge
     band, because a bleed blob (a background object glued to the subject) is often wider than the band. Runs first,
     so edge_snap and the median see the colour-clean matte. No core (empty mask) = frame unchanged.
  2. ``edge_snap`` (FLOAT 0..1): inside the edge band (binary alpha dilated XOR eroded by R px,
     R = max(4, round(min(H, W) / 128))) each pixel is re-estimated by projecting its colour onto the line between
     the local foreground mean F and background mean B (box means of the confident inside / outside pixels):
     ``a = clip((I-B).(F-B) / |F-B|^2, 0, 1)``, then blended ``lerp(alpha, a, strength)``. Pixels where F and B
     are too close to tell apart keep their alpha. So an alpha edge that sits a few pixels off the image edge moves
     onto it. Pixels outside the band are never changed.
  3. ``temporal_median`` (COMBO off / 3_frame / 5_frame): for frame t the k nearest frames of the same shot
     (k = 3 or 5; at the clip ends the window shifts inward) are warped to t with DIS optical flow (gray, at most
     1024 px on the long side, flow upscaled) and the per-pixel median is taken. Scene cuts: a neighbour whose
     downscaled gray differs from frame t by more than ``CUT_MEAN_ABS`` (mean absolute, 0..255) ends the window on
     that side, so the median never mixes two shots. A rolling cache keeps at most k+1 grays. Batch 1 = unchanged.

Then (in ``node._finish_stack``) the S2 anti-speck stack runs on the result. Every per-frame loop calls
``_interrupt_check.check()`` (Stop takes effect at the next frame boundary).

All three at their defaults ("off", 0, 0) = the input tuple itself (bit-identical, no copy). If the image does not
match the mask size, the knob that needs the image leaves the matte unchanged.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

try:
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

NAMES = ("temporal_median", "edge_snap", "chroma_guard")
MEDIAN_MODES = ("off", "3_frame", "5_frame")
CUT_MEAN_ABS = 40.0            # mean |gray_t - gray_s| (0..255) above which s is treated as another shot
FLOW_MAX_SIDE = 1024


def appended_inputs():
    return {
        "temporal_median": (list(MEDIAN_MODES), {
            "default": "off",
            "tooltip": "Anti-bleed: per-pixel median of the mask over the 3 or 5 nearest frames, warped onto each "
                       "frame with optical flow. Removes one-frame pops and flicker; never mixes across a scene "
                       "cut. off = as before.",
        }),
        "edge_snap": ("FLOAT", {
            "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
            "tooltip": "Anti-bleed: pull the alpha edge onto the image edge (colour projection between the local "
                       "subject and background colours, edge band only). 0 = off (as before), 1 = full snap.",
        }),
        "chroma_guard": ("FLOAT", {
            "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
            "tooltip": "Anti-bleed: fade out mask pixels whose colour is far from the subject's own colours "
                       "(background bleeding into the mask). Higher = stricter. 0 = off (as before).",
        }),
    }


def _median_k(mode) -> int:
    return {"3_frame": 3, "5_frame": 5}.get(str(mode or "off"), 0)


def is_off(temporal_median="off", edge_snap=0.0, chroma_guard=0.0) -> bool:
    return _median_k(temporal_median) == 0 and float(edge_snap or 0) <= 0 and float(chroma_guard or 0) <= 0


# ---------------------------------------------------------------------------------------------------------------- #
def _rgb_u8(img_hwc: np.ndarray) -> np.ndarray:
    return (np.clip(img_hwc[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def chroma_factor(alpha_hw: np.ndarray, rgb_u8: np.ndarray, strength: float) -> Optional[np.ndarray]:
    """Per-pixel multiplier (H, W) float32 in [1-strength, 1], or None when there is no subject core."""
    import cv2
    s = float(strength)
    core = (alpha_hw >= 0.9).astype(np.uint8)
    core = cv2.erode(core, np.ones((5, 5), np.uint8))
    if int(core.sum()) < 16:
        core = (alpha_hw >= 0.5).astype(np.uint8)
        if int(core.sum()) < 16:
            return None
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    px = lab[core.astype(bool)]
    med = np.median(px, axis=0)
    mad = np.median(np.abs(px - med), axis=0)
    scale = 1.4826 * mad + 4.0                       # floor: flat synthetic colours have MAD 0
    d = (np.abs(lab - med) / scale).max(axis=-1)
    k = 3.0 / max(s, 1e-6)
    outlier = np.clip((d - k) / k, 0.0, 1.0)
    # L9.547 S12 (P0-8): a second subject colour (shirt vs skin) is an outlier of the median model too. Never
    # lower the confident eroded core, and only lower a pixel that is closer to the LOCAL background colour than
    # to the LOCAL foreground-core colour (a box mean over a wide window; global median where no core is near).
    H, W = alpha_hw.shape
    ks = 2 * max(8, int(round(min(H, W) / 16.0))) + 1
    box = lambda x: cv2.boxFilter(x, -1, (ks, ks), normalize=False, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    fgw = core.astype(np.float32)
    bgw = (alpha_hw < 0.1).astype(np.float32)
    nf, nb = box(fgw), box(bgw)
    F = np.stack([box(lab[..., c] * fgw) for c in range(3)], -1) / np.maximum(nf, 1e-6)[..., None]
    F = np.where((nf > 0.5)[..., None], F, med)
    if not bgw.any():
        return np.ones(alpha_hw.shape, np.float32)  # no background anywhere: nothing can be background-coloured
    Bm = np.stack([box(lab[..., c] * bgw) for c in range(3)], -1) / np.maximum(nb, 1e-6)[..., None]
    Bm = np.where((nb > 0.5)[..., None], Bm, np.median(lab[bgw.astype(bool)], axis=0))
    d_f = np.linalg.norm(lab - F, axis=-1)
    d_b = np.linalg.norm(lab - Bm, axis=-1)
    gate = (d_b < d_f) & ~core.astype(bool)
    outlier = np.where(gate, outlier, 0.0)
    return (1.0 - s * outlier).astype(np.float32)


def _band_radius(H: int, W: int) -> int:
    return max(4, int(round(min(H, W) / 128.0)))


def edge_snap_frame(alpha_hw: np.ndarray, img_hwc: np.ndarray, strength: float, threshold: float = 0.5) -> np.ndarray:
    """Alpha (H, W) float32 with its edge band pulled onto the image edge; outside the band = unchanged."""
    import cv2
    H, W = alpha_hw.shape
    R = _band_radius(H, W)
    binary = (alpha_hw >= threshold).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1))
    dil = cv2.dilate(binary, ker)
    ero = cv2.erode(binary, ker)
    band = (dil > 0) & (ero == 0)
    if not band.any():
        return alpha_hw
    I = np.ascontiguousarray(img_hwc[..., :3], dtype=np.float32)
    fgw = ero.astype(np.float32)                     # confident inside
    bgw = (dil == 0).astype(np.float32)              # confident outside
    ks = (4 * R + 1, 4 * R + 1)
    box = lambda x: cv2.boxFilter(x, -1, ks, normalize=False, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    nf, nb = box(fgw), box(bgw)
    F = np.stack([box(I[..., c] * fgw) for c in range(3)], -1) / np.maximum(nf, 1e-6)[..., None]
    Bm = np.stack([box(I[..., c] * bgw) for c in range(3)], -1) / np.maximum(nb, 1e-6)[..., None]
    fb = F - Bm
    den = (fb * fb).sum(-1)
    a = np.clip(((I - Bm) * fb).sum(-1) / np.maximum(den, 1e-12), 0.0, 1.0)
    ok = band & (nf >= 1.0) & (nb >= 1.0) & (den >= (8.0 / 255.0) ** 2)
    out = alpha_hw.copy()
    s = float(strength)
    out[ok] = alpha_hw[ok] + s * (a[ok] - alpha_hw[ok])
    return out.astype(alpha_hw.dtype, copy=False)


# ---------------------------------------------------------------------------------------------------------------- #
class _GrayCache:
    """Downscaled uint8 grays, computed on demand, at most ``cap`` kept (rolling window, never the whole clip)."""

    def __init__(self, img_bhwc: torch.Tensor, cap: int):
        self.img = img_bhwc
        self.cap = max(2, int(cap))
        H, W = int(img_bhwc.shape[1]), int(img_bhwc.shape[2])
        self.scale = min(1.0, FLOW_MAX_SIDE / float(max(H, W)))
        self.size = (max(1, int(round(W * self.scale))), max(1, int(round(H * self.scale))))
        self.d: Dict[int, np.ndarray] = {}

    def get(self, t: int) -> np.ndarray:
        import cv2
        g = self.d.get(t)
        if g is None:
            fr = self.img[t, ..., :3].float().mean(-1).clamp(0, 1).mul(255).round().byte().cpu().numpy()
            if self.scale < 1.0:
                fr = cv2.resize(fr, self.size, interpolation=cv2.INTER_AREA)
            g = np.ascontiguousarray(fr)
            self.d[t] = g
            while len(self.d) > self.cap:
                self.d.pop(max(self.d, key=lambda k: abs(k - t)))     # drop the farthest frame
        return g


def _window(t: int, B: int, k: int, same_shot) -> List[int]:
    """The k nearest frames of t's shot (t included); the window shifts inward at clip ends and scene cuts."""
    lo = hi = t
    up_ok = down_ok = True
    while hi - lo + 1 < k and (up_ok or down_ok):
        for side in ((1, -1) if (hi - t) <= (t - lo) else (-1, 1)):
            if hi - lo + 1 >= k:
                break
            if side > 0 and up_ok:
                if hi + 1 < B and same_shot(hi, hi + 1):
                    hi += 1
                else:
                    up_ok = False
            elif side < 0 and down_ok:
                if lo - 1 >= 0 and same_shot(lo - 1, lo):
                    lo -= 1
                else:
                    down_ok = False
    # L9.547 carry: a cut / clip edge can leave an even count; a median needs an odd one, so drop the end farthest
    # from t (never t itself) down to the largest odd count
    if (hi - lo + 1) % 2 == 0:
        if (hi - t) >= (t - lo):
            hi -= 1
        else:
            lo += 1
    return list(range(lo, hi + 1))


def temporal_median(mats: Sequence[np.ndarray], img_bhwc: torch.Tensor, k: int) -> List[np.ndarray]:
    """Median over the k nearest same-shot frames of each mat in ``mats`` ([B,H,W] float32 arrays, same flow)."""
    import cv2
    B, H, W = mats[0].shape
    if k <= 1 or B <= 1:
        return list(mats)
    gc = _GrayCache(img_bhwc, k + 1)
    cut_memo: Dict[tuple, bool] = {}

    def same_shot(a: int, b: int) -> bool:          # a, b adjacent frames
        key = (min(a, b), max(a, b))
        if key not in cut_memo:
            cut_memo[key] = float(np.abs(gc.get(a).astype(np.int16) - gc.get(b).astype(np.int16)).mean()) \
                <= CUT_MEAN_ABS
        return cut_memo[key]

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    res = [np.empty_like(m) for m in mats]
    for t in range(B):
        _ic_check()                                  # L9.547: Stop at the next frame boundary
        win = _window(t, B, k, same_shot)
        stacks = [[m[t]] for m in mats]
        gt = gc.get(t)
        for s in win:
            if s == t:
                continue
            f = dis.calc(gt, gc.get(s), None)        # gray_t(x) ~ gray_s(x + f)
            if gc.scale < 1.0:
                f = cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) / gc.scale
            mx, my = xx + f[..., 0], yy + f[..., 1]
            for j, m in enumerate(mats):
                stacks[j].append(cv2.remap(m[s], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        for j in range(len(mats)):
            res[j][t] = np.median(np.stack(stacks[j], 0), axis=0) if len(stacks[j]) > 1 else mats[j][t]
    return res


# ---------------------------------------------------------------------------------------------------------------- #
def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy().copy()


def _back(a: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).to(device=like.device, dtype=like.dtype)


def apply_to_outputs(out: Sequence[Any], image: Optional[torch.Tensor], temporal_median_mode="off",
                     edge_snap=0.0, chroma_guard=0.0, threshold: float = 0.5):
    """S3 on MaskOpsMEC's raw outputs: mask (0) and alpha (1); chroma_guard also scales foreground (18).
    Order: chroma_guard -> edge_snap -> temporal_median. All off (or no image) = ``out`` itself."""
    k = _median_k(temporal_median_mode)
    es, cg = float(edge_snap or 0), float(chroma_guard or 0)
    if is_off(temporal_median_mode, es, cg) or not isinstance(image, torch.Tensor) or image.ndim != 4:
        return out
    idx = [i for i in (0, 1) if i < len(out) and isinstance(out[i], torch.Tensor) and out[i].ndim == 3
           and tuple(out[i].shape[1:]) == tuple(image.shape[1:3])]
    if not idx:
        return out
    out = list(out)
    mats = {i: _np(out[i]) for i in idx}
    B = mats[idx[0]].shape[0]
    Bi = int(image.shape[0])
    a_ref = 1 if 1 in idx else idx[0]
    if cg > 0:
        fg = out[18] if len(out) > 18 else None
        from ._engines import is_placeholder as _is_ph                  # L9.646: unwired foreground stays 0 B
        fg_ok = isinstance(fg, torch.Tensor) and not _is_ph(fg) and fg.ndim == 4 and tuple(fg.shape[:3]) == tuple(out[a_ref].shape)
        fac_all = np.ones((B,) + mats[a_ref].shape[1:], np.float32) if fg_ok else None
        for b in range(B):
            _ic_check()                              # L9.547: Stop at the next frame boundary
            rgb = _rgb_u8(image[min(b, Bi - 1)].detach().float().cpu().numpy())
            fac = chroma_factor(mats[a_ref][b], rgb, cg)
            if fac is None:
                continue
            for i in idx:
                mats[i][b] *= fac
            if fac_all is not None:
                fac_all[b] = fac
        if fac_all is not None:
            out[18] = fg * _back(fac_all, fg)[..., None]
    if es > 0:
        for b in range(B):
            _ic_check()                              # L9.547: Stop at the next frame boundary
            img = image[min(b, Bi - 1)].detach().float().cpu().numpy()
            for i in idx:
                mats[i][b] = edge_snap_frame(mats[i][b], img, es, threshold)
    if k > 0 and B > 1 and Bi == B:
        res = temporal_median([mats[i] for i in idx], image, k)
        for i, r in zip(idx, res):
            mats[i] = r
    for i in idx:
        out[i] = _back(np.clip(mats[i], 0.0, 1.0), out[i])
    return tuple(out)
