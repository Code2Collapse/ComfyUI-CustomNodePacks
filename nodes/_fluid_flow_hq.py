"""Occlusion-safe in-betweens for Fluid Shot Encoder / Decoder (interp_engine "best flow (occlusion-safe)").

Not a node. One frame pair at a time:

1. estimate()  forward and backward flow on an HDR-safe copy. Candidates: RAFT when its weights are already on disk
   (ProPainter's raft-things, else torchvision's RAFT small), OpenCV DIS, DIS after the whole-frame shift found by
   phase correlation (fast pans) and no motion at all (still background stays bit-identical). Each pixel keeps the
   candidate with the smallest photometric error.
2. Pixels with no partner in the other frame (covered, uncovered or out of the picture) get the camera motion, because
   an estimator can only guess there. They are marked, so a visible surface wins where both land on one spot.
3. plan()      the motion of every pixel AT time t (both flows moved to t, visible surface in front), and how much of
   each frame may be used there: a frame counts only where the surface it shows really moves that way. So a hidden
   surface is never mixed in (that mix is the ghost of a plain cross-fade), and picture edges come from the frame that
   still has them.
4. compose()   samples both frames with Catmull-Rom limited to the values around the sample: sharp, no new extremes,
   exact at whole pixels. Values above 1 and below 0 are kept. Nothing is resized, cropped or padded.

plan() reads only the flow and the marks, so a mask or a follower clip gets exactly the plate's warp.
"""
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

LONG_SIDE = 1024          # flow is estimated at most at this size, then scaled to the plate
_WIN = 3                  # photometric error is averaged over 7x7 pixels
_KEEP, _MAR = 0.9, 0.002  # another candidate must be this much better to replace the one before it
_STILL, _TEX = 0.3, 0.04  # "no motion" must be far better, and only where there is detail to compare
_PH = 0.02                # photometric error below which a pixel counts as found again
_TOL = (2.0, 0.1)         # flow mismatch in pixels (plus a share of the motion) at which a surface is another one
_NEAR, _NR = 0.1, 25      # share of camera motion needed within this radius to fill a hidden pixel with it
_SOFT = 1                 # the frame choice is averaged over 3x3, so its border is not a hard step
HIDDEN = 0.05             # importance of a pixel with no partner in the other frame (a visible one has 1)
_ROWS = 512               # rows sampled at once (memory bound for 4K plates)
_TV_RAFT = {}


# ── estimation ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _est_pair(a, b):
    """0..1 RGB copies for the flow estimators. Pictures inside 0..1 are used as they are; brighter ones get one log
    curve for both frames, so highlights keep their texture instead of clipping to flat white."""
    def rgb(x):
        x = x.detach().float().cpu()
        return x[..., :3] if x.shape[-1] >= 3 else x[..., :1].expand(-1, -1, 3)
    a, b = torch.nan_to_num(rgb(a)), torch.nan_to_num(rgb(b))
    top = float(max(a.max(), b.max()))
    a, b = a.clamp_min(0.0), b.clamp_min(0.0)
    if top > 1.0:
        k = 4.0
        scale = 1.0 / float(np.log1p(k * top))
        a, b = torch.log1p(k * a) * scale, torch.log1p(k * b) * scale
    return a.contiguous(), b.contiguous()


def _resize(x, h, w, mode="area"):
    kw = {} if mode == "area" else {"align_corners": False}
    return F.interpolate(x.permute(2, 0, 1)[None], size=(h, w), mode=mode, **kw)[0].permute(1, 2, 0)


def _gray(x):
    return (x * torch.tensor([0.299, 0.587, 0.114])).sum(-1)


def _dis(ga, gb):
    import cv2
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    return torch.from_numpy(dis.calc(ga, gb, None)).float()


def _u8(g):
    return (g.clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)


def _shift_of(ga, gb):
    """Whole-frame shift a -> b in whole pixels (phase correlation), or None when there is none worth trying."""
    import cv2
    h, w = ga.shape
    if min(h, w) < 32:
        return None
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(ga.astype(np.float32), gb.astype(np.float32), win)
    dx, dy = int(round(dx)), int(round(dy))
    if resp < 0.03 or max(abs(dx), abs(dy)) < 3 or abs(dx) > w * 0.6 or abs(dy) > h * 0.6:
        return None
    return dx, dy


def _dis_shifted(ga, gb, dx, dy):
    """DIS a -> b after b is moved back by the whole-frame shift, so DIS only has the rest to find."""
    h, w = ga.shape
    ys, xs = np.clip(np.arange(h) + dy, 0, h - 1), np.clip(np.arange(w) + dx, 0, w - 1)
    return _dis(ga, np.ascontiguousarray(gb[ys][:, xs])) + torch.tensor([float(dx), float(dy)])


def _tv_raft_file():
    name = "raft_small_C_T_V2-01064c6d.pth"
    dirs = []
    try:
        import folder_paths
        dirs.append(os.path.join(folder_paths.models_dir, "optical_flow"))
    except Exception:  # noqa: BLE001 - outside ComfyUI
        pass
    dirs.append(os.path.join(torch.hub.get_dir(), "checkpoints"))
    return next((p for p in (os.path.join(d, name) for d in dirs) if os.path.isfile(p)), None)


@torch.no_grad()
def _tv_raft(a3, b3, dev):
    """torchvision RAFT small (BSD-3) from a file that is already on disk, or None. Never downloads."""
    path = _tv_raft_file()
    if path is None:
        return None
    key = (path, str(dev))
    if key not in _TV_RAFT:
        from torchvision.models.optical_flow import raft_small
        net = raft_small(weights=None, progress=False)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        _TV_RAFT.clear()
        _TV_RAFT[key] = net.to(dev).eval()
    h, w = a3.shape[:2]
    ph, pw = max((-h) % 8, 128 - h), max((-w) % 8, 128 - w)
    pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
    prep = lambda x: F.pad(x.permute(2, 0, 1)[None].to(dev) * 2.0 - 1.0, pad, mode="replicate")
    x, y = prep(a3), prep(b3)
    out = _TV_RAFT[key](torch.cat([x, y]), torch.cat([y, x]), num_flow_updates=20)[-1]
    out = out[..., pad[2]:pad[2] + h, pad[0]:pad[0] + w].permute(0, 2, 3, 1).float().cpu()
    return out[0].contiguous(), out[1].contiguous()


def _learned(a3, b3):
    """(name, fwd, bwd) of the best learned flow whose weights are on disk, or (None, reason, None)."""
    why = ""
    try:
        from .propainter_bridge import get_device, load_raft
        load_raft()
        from .propainter_flow_refine import compute_flow
        fwd, _w, _c, bwd = compute_flow(a3[None], b3[None], return_bwd=True, backend="auto")
        return "raft", fwd[0].float(), bwd[0].float()
    except Exception as exc:  # noqa: BLE001 - not installed / no weights / out of memory: next one
        why = f"{type(exc).__name__}: {exc}"
    try:
        from .propainter_bridge import get_device
        dev = get_device()
    except Exception:  # noqa: BLE001 - loaded by file path
        dev = torch.device("cpu")
    try:
        got = _tv_raft(a3, b3, dev)
        if got is not None:
            return "raft_small", got[0], got[1]
    except Exception as exc:  # noqa: BLE001
        why = f"{type(exc).__name__}: {exc}"
    return None, why, None


def _box(x, r=2):
    return F.avg_pool2d(x[None, None], 2 * r + 1, 1, r, count_include_pad=False)[0, 0]


def _xy(h, w, dev=None):
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32, device=dev),
                            torch.arange(w, dtype=torch.float32, device=dev), indexing="ij")
    return xx, yy


def _bilinear(img, x, y):
    H, W = img.shape[:2]
    g = torch.stack((x * (2.0 / max(W - 1, 1)) - 1.0, y * (2.0 / max(H - 1, 1)) - 1.0), -1)[None]
    return F.grid_sample(img.permute(2, 0, 1)[None], g, mode="bilinear", padding_mode="border",
                         align_corners=True)[0].permute(1, 2, 0)


def _inside(x, y, H, W):
    return (x >= -0.5) & (x <= W - 0.5) & (y >= -0.5) & (y <= H - 0.5)


def _photo_error(a3, b3, flow):
    h, w = a3.shape[:2]
    xx, yy = _xy(h, w)
    x, y = xx + flow[..., 0], yy + flow[..., 1]
    e = (_bilinear(b3, x, y) - a3).abs().mean(-1)
    e = torch.where(_inside(x, y, h, w), e, torch.full_like(e, 0.5))
    return _box(e, _WIN)


def _fuse(a3, b3, cands, still):
    """Per pixel the candidate flow with the smallest photometric error around it, then a 5x5 median so single pixels
    do not jump between candidates. `still` (no motion) wins only where it is clearly better, for example where both
    frames are identical."""
    best = err = None
    for c in cands:
        e = _photo_error(a3, b3, c)
        if best is None:
            best, err = c, e
            continue
        take = e < _KEEP * err - _MAR
        best = torch.where(take[..., None], c, best)
        err = torch.where(take, e, err)
    if best is None:
        return still.clone()
    best = _median(best)
    e0 = _photo_error(a3, b3, still)
    g = _gray(a3)
    busy = (_box(g * g) - _box(g) ** 2).clamp_min(0).sqrt() > _TEX      # a flat wall "matches" at any motion
    same = (_box((a3 - b3).abs().mean(-1), 1) <= 0) & (best.norm(dim=-1) < 0.5)
    return torch.where(((e0 < _STILL * err - _MAR) & busy | same)[..., None], still, best).contiguous()


def _median(flow):
    import cv2
    f = flow.numpy()
    return torch.from_numpy(np.stack([cv2.medianBlur(np.ascontiguousarray(f[..., c]), 5) for c in (0, 1)], -1))


def _camera(flow, ok):
    """Affine motion of the whole frame (RANSAC over pixels that have a partner), as a flow field, or None when no
    single motion explains at least a third of them."""
    import cv2
    h, w = ok.shape
    ys, xs = torch.nonzero(ok, as_tuple=True)
    if ys.numel() < 64:
        return None
    step = max(1, ys.numel() // 3000)
    ys, xs = ys[::step], xs[::step]
    src = torch.stack((xs, ys), -1).float().numpy()
    dst = src + flow[ys, xs].numpy()
    cv2.setRNGSeed(7)                              # same clip, same result
    M, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=500)
    if M is None or inl is None or float(inl.mean()) < 0.33:
        return None
    M = torch.from_numpy(M).float()
    xx, yy = _xy(h, w)
    return torch.stack((M[0, 0] * xx + M[0, 1] * yy + M[0, 2] - xx, M[1, 0] * xx + M[1, 1] * yy + M[1, 2] - yy), -1)


def _partner(fwd, bwd, thr=1.0):
    """True where a pixel's flow is undone by the other flow where it lands, inside the picture."""
    h, w = fwd.shape[:2]
    xx, yy = _xy(h, w)
    x, y = xx + fwd[..., 0], yy + fwd[..., 1]
    d = (fwd + _bilinear(bwd, x, y)).norm(dim=-1)
    return (d < thr + 0.05 * fwd.norm(dim=-1)) & _inside(x, y, h, w)


def _matched(a3, b3, fwd, bwd):
    """_partner(), but a pixel that finds the same picture where it lands counts as matched too (a flat wall or grain
    makes the two flows differ without anything being hidden), and lone specks are removed."""
    import cv2
    h, w = fwd.shape[:2]
    xx, yy = _xy(h, w)
    same = (_photo_error(a3, b3, fwd) < _PH) & _inside(xx + fwd[..., 0], yy + fwd[..., 1], h, w)
    ok = (_partner(fwd, bwd) | same).to(torch.uint8).numpy()
    return torch.from_numpy(cv2.medianBlur(np.ascontiguousarray(ok * 255), 5) > 127)


def _scale_flow(f, H, W):
    h, w = f.shape[:2]
    if (h, w) == (H, W):
        return f.contiguous()
    return (_resize(f, H, W, "bilinear") * torch.tensor([W / float(w), H / float(h)])).contiguous()


def estimate(a, b):
    """(fwd, bwd, seen_a, seen_b, source) at the plate's size for two [H,W,C] frames. fwd: a(x) ~ b(x + fwd);
    seen_*: 1 where the pixel has a partner in the other frame, HIDDEN where not."""
    H, W = int(a.shape[0]), int(a.shape[1])
    a3, b3 = _est_pair(a, b)
    s = min(1.0, LONG_SIDE / float(max(H, W)))
    if s < 1.0:
        h, w = max(16, int(round(H * s))), max(16, int(round(W * s)))
        a3, b3 = _resize(a3, h, w).contiguous(), _resize(b3, h, w).contiguous()
    zero = torch.zeros(*a3.shape[:2], 2)
    names, fc, bc = [], [], []
    if min(a3.shape[:2]) >= 16:
        name, f1, b1 = _learned(a3, b3)
        if name and bool(torch.isfinite(f1).all() and torch.isfinite(b1).all()):
            names.append(name)
            fc.append(f1)
            bc.append(b1)
        ga, gb = _u8(_gray(a3)), _u8(_gray(b3))
        fc.append(_dis(ga, gb))
        bc.append(_dis(gb, ga))
        names.append("dis")
        sh = _shift_of(ga, gb)
        if sh is not None:
            fc.append(_dis_shifted(ga, gb, *sh))
            bc.append(_dis_shifted(gb, ga, -sh[0], -sh[1]))
    fwd, bwd = _fuse(a3, b3, fc, zero), _fuse(b3, a3, bc, zero)
    ok_a, ok_b = _matched(a3, b3, fwd, bwd), _matched(b3, a3, bwd, fwd)
    for flow, ok in ((fwd, ok_a), (bwd, ok_b)):
        if bool((~ok).any()):
            cam = _camera(flow, ok)
            if cam is not None:
                near = _box(((flow - cam).norm(dim=-1) < 1.5).float() * ok.float(), _NR) > _NEAR
                xx, yy = _xy(*ok.shape)
                gone = ~_inside(xx + cam[..., 0], yy + cam[..., 1], *ok.shape)
                use = ~ok & (near | gone)                       # only where the camera's motion is seen close by
                flow[use] = cam[use]
    seen = lambda ok: torch.where(ok, 1.0, HIDDEN)
    za, zb = seen(ok_a), seen(ok_b)
    fwd, bwd = _scale_flow(fwd, H, W), _scale_flow(bwd, H, W)
    if za.shape != (H, W):
        up = lambda z: F.interpolate(z[None, None], size=(H, W), mode="nearest")[0, 0]
        za, zb = up(za), up(zb)
    return fwd, bwd, za, zb, "+".join(names) or "none"


# ── the picture at time t ──────────────────────────────────────────────────────────────────────────────────────────
def _splat(flow, frac, imp):
    """Move `flow` along frac * flow. Returns (motion [H,W,2], importance [H,W], 0 = nothing landed). Where several
    pixels land on one spot the most important surface wins; pixels of that same surface are averaged."""
    H, W = imp.shape
    dev = imp.device
    xx, yy = _xy(H, W, dev)
    x, y = xx + frac * flow[..., 0], yy + frac * flow[..., 1]
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = x - x0, y - y0
    vals = flow.reshape(-1, 2)
    parts = []
    for ox, oy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = (x0 + ox).long(), (y0 + oy).long()
        ok = ((xi >= 0) & (xi < W) & (yi >= 0) & (yi < H) & (wt > 0.05)).reshape(-1)
        parts.append(((yi * W + xi).reshape(-1)[ok], wt.reshape(-1)[ok], ok))
    n = H * W
    score = torch.zeros(n, device=dev)
    for idx, wt, ok in parts:
        score.scatter_reduce_(0, idx, imp.reshape(-1)[ok] + 1e-3 * wt, "amax", include_self=True)
    win = torch.zeros(n, 2, device=dev)
    for idx, wt, ok in parts:
        first = (imp.reshape(-1)[ok] + 1e-3 * wt) >= score[idx]
        win[idx[first]] = vals[ok][first]
    acc, den = torch.zeros(n, 2, device=dev), torch.zeros(n, device=dev)
    for idx, wt, ok in parts:
        v = vals[ok]
        same = (v - win[idx]).norm(dim=-1) < 1.0 + 0.05 * win[idx].norm(dim=-1)
        acc.index_add_(0, idx[same], v[same] * wt[same][:, None])
        den.index_add_(0, idx[same], wt[same])
    got = den > 0
    out = torch.where(got[:, None], acc / den.clamp_min(1e-6)[:, None], win)
    return out.reshape(H, W, 2), torch.where(got, score, torch.zeros_like(score)).reshape(H, W)


def _fill(m, have):
    """Motion for pixels nothing landed on: the average of the nearest ones that have it (image pyramid)."""
    if bool(have.all()):
        return m
    w = have.float()[None, None]
    v = m.permute(2, 0, 1)[None] * w
    levels = [(v, w)]
    while min(levels[-1][1].shape[-2:]) > 1 and float(levels[-1][1].min()) <= 0:
        v, w = levels[-1]
        levels.append((F.avg_pool2d(v, 2, ceil_mode=True), F.avg_pool2d(w, 2, ceil_mode=True)))
    v, w = levels[-1]
    cur = v / w.clamp_min(1e-6)
    for v, w in reversed(levels[:-1]):
        up = F.interpolate(cur, size=v.shape[-2:], mode="nearest")
        cur = torch.where(w > 0, v / w.clamp_min(1e-6), up)
    return cur[0].permute(1, 2, 0)


def plan(fwd, bwd, za, zb, t):
    """(motion [H,W,2] of what is seen at time t in pixels a -> b, share of frame b 0..1 [H,W,1])."""
    H, W = za.shape
    m0, s0 = _splat(fwd, t, za)
    m1, s1 = _splat(bwd, 1.0 - t, zb)
    m1 = -m1
    agree = (m0 - m1).norm(dim=-1) < 1.0 + 0.05 * m0.norm(dim=-1)
    both = (s0 > 0) & (s1 > 0)
    k1 = torch.where(both & agree & ((s0 - s1).abs() < 0.5), torch.full_like(s0, t),
                     (s1 > s0 + (0.01 if t <= 0.5 else -0.01)).float())[..., None]
    m = _fill(m0 * (1.0 - k1) + m1 * k1, (s0 > 0) | (s1 > 0))
    xx, yy = _xy(H, W, za.device)
    ax, ay = xx - t * m[..., 0], yy - t * m[..., 1]
    bx, by = xx + (1.0 - t) * m[..., 0], yy + (1.0 - t) * m[..., 1]
    tol = _TOL[0] + _TOL[1] * m.norm(dim=-1)

    def shows(flow, x, y, sign):
        d = (sign * _bilinear(flow, x, y) - m).norm(dim=-1) / tol
        return torch.exp(-(d * d)), _inside(x, y, H, W).float()
    (sa, ia), (sb, ib) = shows(fwd, ax, ay, 1.0), shows(bwd, bx, by, -1.0)
    sure = torch.maximum(sa * ia, sb * ib)         # neither frame clearly shows it: a plain time-weighted mix
    wa, wb = (1.0 - t) * (sa * sure + 1.0 - sure) * ia + 1e-6, t * (sb * sure + 1.0 - sure) * ib + 1e-6
    kb = wb / (wa + wb)
    only = (ia + ib) < 1.5                         # outside one frame: never softened
    kb = torch.where(only, kb, _box(torch.where(only, torch.full_like(kb, t), kb), _SOFT))
    return m, kb[..., None]


def _cubic(img, x, y):
    """Catmull-Rom sample of [H,W,C] at (x, y), limited to the range of the four nearest pixels' neighbourhood (4x4),
    so an HDR edge does not ring past its own values. Exact at whole pixels."""
    H, W = img.shape[:2]
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]

    def wts(f):
        return (((-0.5 * f + 1.0) * f - 0.5) * f, (1.5 * f - 2.5) * f * f + 1.0, ((-1.5 * f + 2.0) * f + 0.5) * f,
                (0.5 * f - 0.5) * f * f)
    wx, wy = wts(fx), wts(fy)
    x0, y0 = x0.long(), y0.long()
    out = lo = hi = None
    for j in range(4):
        yi = (y0 + j - 1).clamp(0, H - 1)
        row = None
        for i in range(4):
            v = img[yi, (x0 + i - 1).clamp(0, W - 1)]
            row = v * wx[i] if row is None else row + v * wx[i]
            lo = v if lo is None else torch.minimum(lo, v)
            hi = v if hi is None else torch.maximum(hi, v)
        out = row * wy[j] if out is None else out + row * wy[j]
    return torch.minimum(torch.maximum(out, lo), hi)


def compose(a, b, m, kb, t):
    """The [H,W,C] picture at time t. Where a sample equals the other frame's it stays bit-identical."""
    H, W = a.shape[:2]
    out = torch.empty(H, W, a.shape[-1], dtype=torch.float32, device=a.device)
    xs = torch.arange(W, dtype=torch.float32, device=a.device)
    for r in range(0, H, _ROWS):
        e = min(H, r + _ROWS)
        yy, xx = torch.meshgrid(torch.arange(r, e, dtype=torch.float32, device=a.device), xs, indexing="ij")
        mv = m[r:e]
        va = _cubic(a, xx - t * mv[..., 0], yy - t * mv[..., 1])
        vb = _cubic(b, xx + (1.0 - t) * mv[..., 0], yy + (1.0 - t) * mv[..., 1])
        out[r:e] = va + kb[r:e] * (vb - va)
    return out


# ── use from the nodes ─────────────────────────────────────────────────────────────────────────────────────────────
class PairMotion:
    """The motion between two frames, and pictures at any time between them. `apply` works for every clip that moves
    the same way (the plate, its mask, a follower's matte); the last time's plan is kept for that."""

    def __init__(self, fwd, bwd, za, zb, source, device=None):
        self.source, self.device = source, torch.device(device or "cpu")
        self.parts = (fwd, bwd, za, zb)
        self._t, self._plan = None, None

    @classmethod
    def measure(cls, a, b, device=None):
        return cls(*estimate(a, b), device=device)

    @classmethod
    def from_kept(cls, kept, H, W, device=None):
        """From pack(): the leader's motion at this clip's size."""
        _kind, _engine, fwd, bwd, za, zb = kept
        up = lambda z: F.interpolate(z.float()[None, None], size=(H, W), mode="nearest")[0, 0]
        seen = lambda z: torch.where(up(z) > 0.5, 1.0, HIDDEN)
        return cls(_scale_flow(fwd.float(), H, W), _scale_flow(bwd.float(), H, W), seen(za), seen(zb), "followed",
                   device=device)

    def pack(self):
        """Small copy for followers: float16 flow at most LONG_SIDE long, 1-byte marks."""
        fwd, bwd, za, zb = self.parts
        H, W = za.shape
        s = min(1.0, LONG_SIDE / float(max(H, W)))
        h, w = max(1, int(round(H * s))), max(1, int(round(W * s)))
        small = lambda z: (F.interpolate(z[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5).to(torch.uint8)
        return ("hq", "flow_hq", _scale_flow(fwd, h, w).half(), _scale_flow(bwd, h, w).half(), small(za), small(zb))

    def reach(self):
        """Pixels the fast part of the picture moves (99.5th percentile)."""
        mag = self.parts[0].norm(dim=-1).reshape(-1)
        return float(torch.quantile(mag[::max(1, mag.numel() // 100000)], 0.995))

    def _run(self, a, b, t):
        dev = self.device
        if self._t != t:
            self.parts = tuple(p.to(dev) for p in self.parts)
            fwd, bwd, za, zb = self.parts
            self._plan = plan(fwd, bwd, za, zb, t) if t > 0 else plan_before(fwd, za, t)
            self._t = t
        m, kb = self._plan
        return compose(a.detach().float().to(dev), b.detach().float().to(dev), m, kb, t).cpu()

    def apply(self, a, b, t):
        """[H,W,C] picture at time t (0..1 between a and b; below 0 = before a, from a alone)."""
        try:
            return self._run(a, b, t)
        except torch.cuda.OutOfMemoryError:
            logger.warning("Fluid Shot: not enough VRAM for the flow warp; using the CPU for this frame pair.")
            self.device, self._t, self._plan = torch.device("cpu"), None, None
            self.parts = tuple(p.cpu() for p in self.parts)
            return self._run(a, b, t)


def plan_before(fwd, za, t):
    """plan() for a time before frame a: a's own motion run backwards, frame b is not used."""
    m, s = _splat(fwd, t, za)
    m = _fill(m, s > 0)
    return m, torch.zeros_like(za)[..., None]


def exposure(prev, cur, nxt, before, after, width, extra=None, check=None):
    """`cur` exposed for `width` frames centred on its own time: the mean of pictures rendered along the motion, about
    one per pixel of travel, so there are no separate copies and the picture does not move. before / after:
    PairMotion of (prev, cur) / (cur, nxt), or None at the ends of a shot, where the other side's motion is continued.
    extra: ([prev, cur, nxt] of a clip that moves the same way, e.g. the mask). Still pixels stay bit-identical."""
    e = float(width) / 2.0
    reach = max(p.reach() for p in (before, after) if p is not None) * e
    n = int(min(24, max(2, np.ceil(reach))))
    clips = [(prev, cur, nxt)] + ([extra] if extra is not None else [])
    base = [c[1].detach().float().cpu() for c in clips]
    acc = [torch.zeros_like(x) for x in base]
    for side in (-1, 1):
        for q in range(n):
            if check is not None:
                check()
            u = e * (q + 0.5) / n
            for c, x, s in zip(clips, base, acc):
                if side > 0:
                    y = after.apply(c[1], c[2], u) if after is not None else _turned(before, c[1], c[0], u)
                else:
                    y = before.apply(c[0], c[1], 1.0 - u) if before is not None else after.apply(c[1], c[2], -u)
                s += y - x
    return [x + s / (2.0 * n) for x, s in zip(base, acc)]


def _turned(before, cur, prev, u):
    """cur at a time after it when there is no next frame: the pair read backwards (cur is its first frame)."""
    if getattr(before, "_rev", None) is None:
        fwd, bwd, za, zb = before.parts
        before._rev = PairMotion(bwd, fwd, zb, za, before.source, before.device)
    return before._rev.apply(cur, prev, -u)
