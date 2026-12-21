"""L9.550 (owner idea 2026-12-15): colour-model band matte for motion-blurred edges.

A motion-blurred (or out-of-focus) edge pixel is a linear mix of the subject's colour F and the background's colour B:
C = a*F + (1-a)*B. Where both colours are known nearby, the alpha is the projection

    a = (C - B) . (F - B) / |F - B|^2            (clamped to 0..1)

F and B are LOCAL means: the average colour of the confident subject pixels (alpha > FG_CONF, trimap foreground) and of
the confident background pixels (alpha < BG_CONF, trimap background) near each band pixel, taken with a normalised box
filter, so a subject with skin and gold ornaments gets the colour of the part next to each edge pixel. Each band pixel
uses the SMALLEST window (RADII, up to ``radius``) holding MIN_COUNT known pixels of both: measured on synthetic
motion blur with a true alpha, one large window blurred the colours of a mild edge (worse than the matter) and one
small window could not reach across a wide band.

The solve only replaces the matter's alpha inside the trimap's unknown band, and only where F and B differ enough to
be told apart: the weight rises from 0 at |F - B| = MIN_SEP to 1 at 2 * MIN_SEP (RGB distance, 0..1 scale), so in a
low-contrast edge the matter's alpha is kept.

MOTION GATE: on a clip the weight is also scaled by the plate's local motion (DIS optical flow, px per frame): 0 below
MOTION_LO, 1 above MOTION_HI. Measured on the owner shot (2026-12-16): ungated, the solve made a near-static chest
edge (brown beads on brown skin) dotted and jagged - the projection follows texture where nothing is blurred. A single
still has no motion to measure and is solved ungated. Off (the default) = the matter's alpha unchanged.

PARTS (L9.602, owner 2026-12-17): the local subject colours F of the solved band pixels are grouped into at most
MAX_PARTS colour clusters ("parts", e.g. skin / gold ornament). Every run reports them (info: id, label, mean_rgb,
area_frac); ``parts`` (the node's colour_parts JSON) scales the solve weight per part (enabled false = strength 0:
that part's band keeps the matter's alpha) and ``strength`` (colour_band_strength) scales it everywhere. Cluster ids
are ordered by band area (0 = largest) and are deterministic for the same plate, matte and settings. All gains 1 (the
defaults) = the solve exactly as before; any gain 0 = the matter's alpha exactly.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
try:                                                      # L9.547 perf: exact separable / GPU max pool
    from .utils import max_pool2d_exact
except Exception:                                         # standalone import (tests): same values
    def max_pool2d_exact(x, kernel_size, padding=0):
        return F.max_pool2d(x, kernel_size, 1, padding)

try:  # Stop button (no-op outside ComfyUI)
    from .._interrupt_check import check as _ic_check
except Exception:  # noqa: BLE001
    def _ic_check() -> None:
        return None

FG_CONF = 0.98          # alpha above this (in the trimap foreground) = a known subject colour
BG_CONF = 0.02          # alpha below this (in the trimap background) = a known background colour
MIN_SEP = 0.08          # |F - B| (RGB, 0..1) below this: colours too close, the matter's alpha is kept
MIN_COUNT = 4.0         # known pixels needed inside the window to trust a local mean
MOTION_LO = 1.5         # px / frame: below this an edge is treated as still (no solve)
MOTION_HI = 3.0         # px / frame: from this the solve has full weight
MOTION_SPREAD = 4       # px: the moving region is grown by this much (a blurred edge pixel can sit beside the flow)
RADII = (4, 8, 16, 32, 64, 128)   # windows tried per band pixel, smallest first (capped at the radius argument)
MAX_PARTS = 4           # L9.602: colour clusters reported / controllable per run
PART_SEP = 0.12         # L9.602: RGB distance (0..1) under which two cluster centres are merged into one part
PART_SAMPLES = 4096     # L9.602: subject-colour samples taken per object-frame (strided, deterministic)
PART_SAMPLES_TOTAL = 65536   # L9.602: cap over the whole run
PART_ITERS = 8          # L9.602: Lloyd iterations


def _box_sum(x: torch.Tensor, r: int) -> torch.Tensor:
    """Sum over the (2r+1)^2 window around each pixel, zeros outside the frame. x (C,H,W). Integral image (cumulative
    sums in float64): O(1) per pixel whatever r. The avg_pool2d it replaces cost O(r^2) per pixel - the viewer QC at
    r = 80 spent ~83 s of CPU on 17 frames (measured 2026-12-16, py-spy) and ~14 min on the owner's loaded box."""
    k = 2 * r + 1
    c = F.pad(x.double(), (r + 1, r, 0, 0)).cumsum(-1)            # columns
    s = c[..., k:] - c[..., :-k]
    c = F.pad(s, (0, 0, r + 1, r)).cumsum(-2)                     # rows
    return (c[..., k:, :] - c[..., :-k, :]).to(x.dtype)


def _box_mean(x: torch.Tensor, w: torch.Tensor, r: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalised box filter: (sum of x*w, sum of w) over a (2r+1)^2 window. x (C,H,W), w (1,H,W)."""
    return _box_sum(x * w, r), _box_sum(w, r)


def _work_device(t: torch.Tensor) -> torch.device:
    """ComfyUI's GPU for a CPU frame (results go back to the caller's device); the tensor's own device otherwise or
    without CUDA. C2C_COLOUR_BAND_GPU=0 keeps it where it is."""
    import os
    if t.device.type != "cpu" or os.environ.get("C2C_COLOUR_BAND_GPU", "1") == "0" or not torch.cuda.is_available():
        return t.device
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
    except Exception:  # noqa: BLE001 - outside ComfyUI
        dev = torch.device("cuda")
    return dev if getattr(dev, "type", "") == "cuda" else t.device


def motion_weight(mag_hw: torch.Tensor) -> torch.Tensor:
    """0..1 per pixel from the flow magnitude (px / frame), grown by MOTION_SPREAD."""
    k = 2 * MOTION_SPREAD + 1
    m = max_pool2d_exact(mag_hw.float()[None, None], k, MOTION_SPREAD)[0, 0]
    return ((m - MOTION_LO) / (MOTION_HI - MOTION_LO)).clamp(0, 1)


def predict(img_hw3: torch.Tensor, alpha_hw: torch.Tensor, trimap_hw: torch.Tensor, radius: int,
            device: Optional[torch.device] = None, return_fg: bool = False):
    """The colour-model alpha of the band: returns (a_cm, w, unk) - a_cm (H,W) the projection of each pixel onto its
    local subject / background colours, w (H,W) 0..1 how far those colours are apart (0 = not solvable: too close or
    no known pixels in reach), unk (H,W) bool the trimap's unknown band. None when the band is empty. Used by
    solve_frame and by the viewer QC's colour agreement (L9.552). Runs on the GPU when there is one; the results come
    back on alpha_hw's device. L9.565: device (keyword, default None = _work_device(alpha_hw), unchanged) forces the
    working device for this one call - the viewer QC's OOM retry passes the CPU here instead of flipping the
    process-global C2C_COLOUR_BAND_GPU switch (not thread-safe). L9.602: return_fg=True (keyword, default False =
    unchanged) appends Fm (3,H,W), each band pixel's local subject colour (zeros where none was found)."""
    home = alpha_hw.device
    dev = _work_device(alpha_hw) if device is None else torch.device(device)
    C = img_hw3[..., :3].to(dev).permute(2, 0, 1).float()             # (3,H,W)
    a = alpha_hw.to(dev).float()
    trimap_hw = trimap_hw.to(dev)
    unk = (trimap_hw > 0.25) & (trimap_hw < 0.75)
    if not bool(unk.any()):
        return None
    fgk = ((a > FG_CONF) & (trimap_hw >= 0.75)).float()[None]
    bgk = ((a < BG_CONF) & (trimap_hw <= 0.25)).float()[None]
    rmax = max(1, int(radius))
    radii = [r for r in RADII if r < rmax] + [rmax]
    Fm = torch.zeros_like(C)
    Bm = torch.zeros_like(C)
    found = torch.zeros_like(a, dtype=torch.bool)
    for r in radii:                                   # smallest window with enough known pixels of both, per pixel
        _ic_check()
        f_num, f_cnt = _box_mean(C, fgk, r)
        b_num, b_cnt = _box_mean(C, bgk, r)
        ok = (f_cnt[0] >= MIN_COUNT) & (b_cnt[0] >= MIN_COUNT) & ~found & unk
        if bool(ok.any()):
            Fm = torch.where(ok[None], f_num / f_cnt.clamp_min(1e-6), Fm)
            Bm = torch.where(ok[None], b_num / b_cnt.clamp_min(1e-6), Bm)
            found |= ok
        if bool((found | ~unk).all()):
            break
    d = Fm - Bm
    den = (d * d).sum(0)
    sep = den.sqrt()
    w = ((sep - MIN_SEP) / MIN_SEP).clamp(0, 1) * (found & unk).float()
    # the pixel's own colour, unsmoothed: a 3x3 mean helped a noisy 12 px blur but cost 3.6x on sharp edges (measured)
    a_cm = (((C - Bm) * d).sum(0) / den.clamp_min(1e-8)).clamp(0, 1)
    if return_fg:
        return a_cm.to(home), w.to(home), unk.to(home), Fm.to(home)
    return a_cm.to(home), w.to(home), unk.to(home)


def _part_gain_map(fg_3hw: torch.Tensor, centres: torch.Tensor, gains: torch.Tensor) -> torch.Tensor:
    """(H,W) per-pixel gain: each pixel's local subject colour goes to the nearest part centre (K,3)."""
    d = ((fg_3hw.float()[None] - centres.to(fg_3hw.device).float()[:, :, None, None]) ** 2).sum(1)   # (K,H,W)
    return gains.to(fg_3hw.device).float()[d.argmin(0)]


def solve_frame(img_hw3: torch.Tensor, alpha_hw: torch.Tensor, trimap_hw: torch.Tensor, radius: int,
                gate_hw: "torch.Tensor | None" = None, *, strength: float = 1.0,
                part_centres: "torch.Tensor | None" = None, part_gains: "torch.Tensor | None" = None,
                samples: "list | None" = None) -> Tuple[torch.Tensor, Dict[str, float]]:
    """One frame of one object. img (H,W,3) 0..1, alpha (H,W), trimap (H,W) with 0 / 0.5 / 1. Returns the new alpha
    and the share of band pixels that were solved. L9.602 (keywords; defaults = unchanged): ``strength`` scales the
    solve weight everywhere, ``part_centres`` (K,3) + ``part_gains`` (K,) per part; ``samples`` (a list) receives
    (colours (N,3) cpu, pixels represented per sample) of the solved band pixels' subject colours."""
    p = predict(img_hw3, alpha_hw, trimap_hw, radius, return_fg=True)
    if p is None:
        return alpha_hw, {"band_px": 0, "solved_share": 0.0}
    a_cm, w, unk, fg = p
    a = alpha_hw.float()
    if gate_hw is not None:
        w = w * gate_hw.to(w.device)
    if samples is not None:
        idx = torch.nonzero((w > 0).flatten()).flatten()
        if idx.numel():
            step = max(1, -(-int(idx.numel()) // PART_SAMPLES))
            sel = idx[::step]
            samples.append((fg.reshape(3, -1)[:, sel].t().float().cpu(), float(idx.numel()) / float(sel.numel())))
    if part_centres is not None and part_gains is not None and int(part_centres.shape[0]):
        w = w * _part_gain_map(fg, part_centres, part_gains)
    if float(strength) != 1.0:
        w = w * float(strength)
    out = torch.where(w > 0, w * a_cm + (1 - w) * a, a).to(alpha_hw.dtype)
    n_band = int(unk.sum())
    return out, {"band_px": n_band, "solved_share": float((w > 0).sum()) / max(n_band, 1)}


def _is_skin(rgb) -> bool:
    """The pack's model-free skin rule (_classic.skin_mask: YCrCb Cr 133..173, Cb 77..127, OpenCV's 8-bit
    conversion) on one 0..1 RGB colour. Colour, not anatomy: wood or sand can pass."""
    r, g, b = (float(x) * 255.0 for x in rgb)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128.0
    cb = (b - y) * 0.564 + 128.0
    return 133.0 <= cr <= 173.0 and 77.0 <= cb <= 127.0


def cluster_parts(samples) -> Tuple[torch.Tensor, list]:
    """Group the sampled subject colours into at most MAX_PARTS parts. ``samples``: [(colours (N,3), weight)].
    Returns (centres (K,3) float32, rows) - rows [{id, label, mean_rgb, area_frac}], id 0 = the largest band area.
    Deterministic: farthest-point seeds from the median colour, PART_ITERS Lloyd steps, centres closer than PART_SEP
    merged."""
    if not samples:
        return torch.zeros(0, 3), []
    X = torch.cat([c for c, _ in samples]).float()
    wts = torch.cat([torch.full((int(c.shape[0]),), float(wt)) for c, wt in samples])
    if int(X.shape[0]) > PART_SAMPLES_TOTAL:
        step = -(-int(X.shape[0]) // PART_SAMPLES_TOTAL)
        X, wts = X[::step], wts[::step] * step
    cents = [X.median(0).values]
    while len(cents) < MAX_PARTS:
        d = torch.cdist(X, torch.stack(cents)).min(1).values
        j = int(d.argmax())
        if float(d[j]) <= PART_SEP:
            break
        cents.append(X[j])
    C = torch.stack(cents)
    for _ in range(PART_ITERS + MAX_PARTS):
        lab = torch.cdist(X, C).argmin(1)
        newc = []
        for k in range(int(C.shape[0])):
            m = lab == k
            if bool(m.any()):
                ww = wts[m][:, None]
                newc.append((X[m] * ww).sum(0) / ww.sum())
        C = torch.stack(newc)
        if int(C.shape[0]) > 1:                     # merge the closest pair while closer than PART_SEP
            dc = torch.cdist(C, C) + torch.eye(int(C.shape[0])) * 1e9
            j = int(dc.argmin())
            a_, b_ = divmod(j, int(C.shape[0]))
            if float(dc[a_, b_]) < PART_SEP:
                C = torch.cat([C[[k for k in range(int(C.shape[0])) if k != b_]]])
                continue
    lab = torch.cdist(X, C).argmin(1)
    area = torch.stack([wts[lab == k].sum() for k in range(int(C.shape[0]))])
    order = sorted(range(int(C.shape[0])), key=lambda k: (-float(area[k]), [float(v) for v in C[k]]))
    C = C[order].contiguous()
    area = area[order]
    tot = float(area.sum()) or 1.0
    rows, n_skin = [], 0
    for k in range(int(C.shape[0])):
        rgb = [round(float(v), 4) for v in C[k].clamp(0, 1)]
        if _is_skin(rgb):
            n_skin += 1
            label = "skin" if n_skin == 1 else f"skin {n_skin}"
        else:
            label = f"part {k}"
        rows.append({"id": k, "label": label, "mean_rgb": rgb, "area_frac": round(float(area[k]) / tot, 4)})
    return C, rows


def parse_parts(text: Any, name: str = "colour_parts") -> Optional[Dict[int, float]]:
    """The node's colour_parts JSON -> {part id: gain 0..1} (enabled false = 0, else strength, default 1). ""
    / None / no rows = None (every part at full strength). Accepts {"parts": [...]} or the bare list. Raises
    ValueError naming the input and the fix."""
    if text is None or (isinstance(text, str) and not text.strip()):
        return None
    fix = (f' Expected e.g. {{"parts": [{{"id": 0, "enabled": true, "strength": 1.0}}]}} with ids from '
           f'info.onyx.colour_band_matte.parts, or empty for every part at full strength.')
    if isinstance(text, str):
        import json
        try:
            data = json.loads(text)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{name}: not valid JSON ({exc}).{fix}") from None
    else:
        data = text
    rows = data.get("parts") if isinstance(data, dict) else data
    if isinstance(data, dict) and "parts" not in data:
        raise ValueError(f"{name}: the object has no \"parts\" list.{fix}")
    if not isinstance(rows, list):
        raise ValueError(f"{name}: \"parts\" must be a list.{fix}")
    out: Dict[int, float] = {}
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or isinstance(r.get("id"), bool) or not isinstance(r.get("id"), int):
            raise ValueError(f"{name}: entry {i} needs an integer \"id\".{fix}")
        pid = int(r["id"])
        if pid in out:
            raise ValueError(f"{name}: part id {pid} is listed twice.{fix}")
        en = r.get("enabled", True)
        if not isinstance(en, bool):
            raise ValueError(f"{name}: part {pid} \"enabled\" must be true or false.{fix}")
        st = r.get("strength", 1.0)
        if isinstance(st, bool) or not isinstance(st, (int, float)) or not (0.0 <= float(st) <= 1.0):
            raise ValueError(f"{name}: part {pid} \"strength\" must be a number from 0 to 1 (got {st!r}).{fix}")
        out[pid] = float(st) if en else 0.0
    return out or None


def colour_band_matte(img_bhwc: torch.Tensor, alpha_o: torch.Tensor, trimaps: torch.Tensor, radius: int,
                      motion=None, *, parts: Optional[Dict[int, float]] = None,
                      strength: float = 1.0) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Per object (O,B,H,W) and frame: solve the band alpha from local subject / background colours (see the module
    doc). Returns the new alpha (same shape and dtype) and a small report for info. L9.602: ``parts`` ({id: gain},
    parse_parts) and ``strength`` (keywords; None / 1.0 = unchanged). The report lists the parts found."""
    O, B = int(alpha_o.shape[0]), int(alpha_o.shape[1])
    strength = float(strength)
    gains = {int(k): float(v) for k, v in (parts or {}).items()}
    per_part = any(v != 1.0 for v in gains.values())
    gates = [motion_weight(torch.as_tensor(m)) for m in motion] if motion is not None else None

    def _run(centres=None, gvec=None, samples=None):
        out = alpha_o.clone()
        shares = []
        for o in range(O):
            for t in range(B):
                _ic_check()
                img = img_bhwc[t].to(alpha_o.device)
                out[o, t], st = solve_frame(img, alpha_o[o, t], trimaps[o, t].to(alpha_o.device), radius,
                                            gates[t] if gates is not None else None, strength=strength,
                                            part_centres=centres, part_gains=gvec, samples=samples)
                shares.append(st["solved_share"])
        return out, shares

    samples: list = []
    out, shares = _run(samples=samples)            # the run as before (+ strength), sampling the subject colours
    centres, rows = cluster_parts(samples)
    unknown = sorted(k for k in gains if not (0 <= k < len(rows)))
    if per_part and rows and any(gains.get(r["id"], 1.0) != 1.0 for r in rows):
        gvec = torch.tensor([gains.get(r["id"], 1.0) for r in rows], dtype=torch.float32)
        out, shares = _run(centres, gvec)          # second pass with the per-part gains
    for r in rows:
        g = gains.get(r["id"], 1.0)
        r["enabled"] = g > 0.0
        r["strength"] = round(g, 4)
    rep = {"radius_px": int(radius), "min_separation": MIN_SEP,
           "motion_gate": ({"lo_px": MOTION_LO, "hi_px": MOTION_HI} if motion is not None else
                           "off (single frame: no motion to measure)"),
           "solved_share_mean": round(sum(shares) / max(len(shares), 1), 4),
           "band_strength": round(strength, 4),
           "parts": rows}
    if unknown:
        rep["parts_unknown_ids"] = unknown
        rep["parts_note"] = (f"colour_parts names part id(s) {unknown} that this run did not find (ids 0.."
                             f"{len(rows) - 1}); they were ignored. Re-pick the chips after this run.")
    return out, rep


# L9.602: the last run's colour parts per MaskOps node, for GET /c2c/maskops/colour_parts (the chips)
import threading as _threading                    # noqa: E402

_LOCK = _threading.Lock()
_LAST: Dict[str, Dict[str, Any]] = {}
_MAX = 64


def remember(node_id: Any, report: Optional[Dict[str, Any]]) -> None:
    if node_id is None or not isinstance(report, dict):
        return
    keep = {k: report[k] for k in ("parts", "band_strength", "parts_unknown_ids", "parts_note") if k in report}
    with _LOCK:
        _LAST.pop(str(node_id), None)
        _LAST[str(node_id)] = keep
        while len(_LAST) > _MAX:
            _LAST.pop(next(iter(_LAST)))


def last(node_id: Any) -> Optional[Dict[str, Any]]:
    with _LOCK:
        return _LAST.get(str(node_id))


async def colour_parts_handler(request):  # noqa: ANN001
    """GET /c2c/maskops/colour_parts?id=<node id>: the parts of that node's last colour-band run. Local UI only;
    reads a small in-memory record (no model, no tensor work)."""
    from aiohttp import web
    try:
        from .._local_ui_guard import refuse_remote
    except Exception:  # noqa: BLE001
        refuse_remote = None
    if refuse_remote is None:
        return web.json_response({"error": "LOCAL_UI_ONLY", "message": "local guard unavailable"}, status=403)
    deny = refuse_remote(request, "The colour parts route")
    if deny is not None:
        return deny
    nid = request.rel_url.query.get("id", "")
    rec = last(nid)
    if rec is None:
        return web.json_response({"id": nid, "error": "no colour band run recorded for this node yet",
                                  "fix": "Turn colour_band_matte on (pipeline onyx) and queue once; the chips fill "
                                         "after the run."}, status=404)
    return web.json_response({"id": nid, **rec})


def register_routes() -> bool:
    try:
        from server import PromptServer
    except Exception:  # noqa: BLE001
        return False
    inst = getattr(PromptServer, "instance", None)
    routes = getattr(inst, "routes", None) if inst else None
    if routes is None or not hasattr(routes, "get"):
        return False
    routes.get("/c2c/maskops/colour_parts")(colour_parts_handler)
    return True
