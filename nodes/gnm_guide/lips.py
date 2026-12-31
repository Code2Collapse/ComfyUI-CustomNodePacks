"""Lips: how far they are open on the plate and on the mesh, and making the mesh agree frame by frame.

`CONTACT_ROW` PORTED FROM: ComfyUI-MFM gnm_face_torch.py `_LIP_EDGE_LOOPS` (https://github.com/alisson-anjos/ComfyUI-MFM,
commit 342f8514b977938a80e21ffb2bbe223c2c9d0759, Apache-2.0), from google-gnm sticky_lips.py (Apache-2.0); only the
row used here. The rest is new code.

Opening = signed distance between the lips' inner contact line, across the mouth-corner axis, in input pixels.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np
import torch

from .fitter import Pose, _jacobian, _solve, project
from .head import HeadModel, Subset

# Vertex ids round the mouth, 58 columns: 0..28 upper lip (subject's right to left), 29..57 lower lip back again, so
# column c faces column 57 - c. This is row 4 of the loops: where closed lips touch.
CONTACT_ROW = (10695, 10692, 10737, 10741, 10743, 10747, 10749, 10768, 10764, 10761, 10759, 10753, 10754, 10707,
               12275, 4579, 4626, 4625, 4631, 4633, 4636, 4640, 4621, 4619, 4615, 4613, 4609, 4564, 4567, 4608, 4607,
               4611, 4614, 4617, 4620, 4623, 4641, 4638, 4635, 4632, 4628, 4629, 4578, 12281, 10706, 10757, 10756,
               10760, 10763, 10766, 10769, 10751, 10748, 10745, 10742, 10739, 10735, 10736)
PAIRS = tuple((u, 57 - u) for u in (5, 8, 11, 14, 17, 20, 23))      # columns whose both ends are GLR landmarks
CORNERS = (1, 27)
GAP_WEIGHT = 50.0
PRIOR_STEP = 2.0


class LipIndex(NamedTuple):
    upper: np.ndarray           # positions in the landmark list
    lower: np.ndarray
    corners: np.ndarray
    lips: np.ndarray            # every landmark on the red lips
    lower_side: np.ndarray      # (len(lips),) 1 = lower lip, 0 = upper
    lip_u: np.ndarray           # (len(lips),) nearest pair, for scaling the opening along the mouth
    rim: np.ndarray             # (len(lips),) 1 = moves with the opening, 0 = on the outer outline of the lips


def lip_index(model: HeadModel, landmark_vertices: np.ndarray) -> LipIndex:
    pos = {int(v): i for i, v in enumerate(landmark_vertices)}
    up = np.array([pos[CONTACT_ROW[u]] for u, _ in PAIRS])
    lo = np.array([pos[CONTACT_ROW[d]] for _, d in PAIRS])
    is_up, is_lo = model.group("upper_lip")[landmark_vertices], model.group("lower_lip")[landmark_vertices]
    lips = np.flatnonzero(is_up | is_lo)
    x = model.template.numpy()[landmark_vertices, 0]
    near = np.abs(x[lips][:, None] - 0.5 * (x[up] + x[lo])[None]).argmin(1)
    tp = model.template.numpy()[landmark_vertices]
    mid = 0.5 * (tp[up, 1] + tp[lo, 1])[near]
    rim = (np.abs(tp[lips, 1] - mid) < 0.0015).astype(np.float32)          # the outer outline lies 3 to 10 mm away
    return LipIndex(up, lo, np.array([pos[CONTACT_ROW[c]] for c in CORNERS]), lips, is_lo[lips].astype(np.float32), near, rim)


def across(points, ix: LipIndex):
    """Unit normal of the mouth-corner axis pointing from the upper to the lower lip: (T, 2). numpy or torch."""
    ax = points[:, ix.corners[1]] - points[:, ix.corners[0]]
    lib = torch if isinstance(points, torch.Tensor) else np
    n = lib.stack([-ax[:, 1], ax[:, 0]], -1)
    n = n / (n ** 2).sum(-1)[:, None] ** 0.5
    down = points[:, ix.lips[ix.lower_side > 0]].mean(1) - points[:, ix.lips[ix.lower_side == 0]].mean(1)
    side = lib.sign((n * down).sum(-1))
    side = lib.where(side == 0, lib.ones_like(side), side)
    return n * side[:, None]


def gaps(points, ix: LipIndex, n):
    """Signed opening at each column pair (T, pairs), px."""
    return ((points[:, ix.lower] - points[:, ix.upper]) * n[:, None]).sum(-1)


def opening(g):
    """One number per frame: the mean of the five middle pairs."""
    return g[:, 1:-1].mean(1)


def _step(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


SEAL_END = 1.5              # x the seal: from here on an opening is surely open
SEAL_FLOOR = 0.45           # % of the face: below this the points cannot tell open from closed lips
INSIDE = (0.0, 0.5)         # lip_picture's `inside`: closed at the first, open at the second (closed lips measured -1.2..0.1)


def openness(g: torch.Tensor, b: Optional[torch.Tensor], inside: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(T,) 0 = closed lips, 1 = open. The landmark model reports a small opening on closed lips (about 2 px at a 520 px
    face), so an opening up to b px counts as closed, unless the picture shows the inside of the mouth between the lips."""
    if b is None:
        return torch.ones(len(g), device=g.device)
    m = opening(g)
    k = _step((m - b) / ((SEAL_END - 1) * b).clamp_min(1e-6))
    if inside is not None:
        k = torch.maximum(k, _step((inside.nan_to_num(-9.0) - INSIDE[0]) / (INSIDE[1] - INSIDE[0])))
    return torch.where(b <= 0, torch.ones_like(k), k)


def sealed(g: torch.Tensor, b: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """The opening to draw: g where open, slightly pressed lips where closed. g (T, pairs), b and k (T,)."""
    press = 0.6 * b[:, None]
    return torch.where(k[:, None] >= 1, g, k[:, None] * g + (1 - k[:, None]) * torch.minimum(g, -press))


def lower_face_columns(model: HeadModel, device) -> torch.Tensor:
    c = [i for i, n in enumerate(model.expression_names) if n.startswith("lower_face")]
    return torch.tensor(c or list(range(len(model.expression_names))), device=device)


def solve_lips(sub: Subset, bind, pose: Pose, focal: float, centre, target: torch.Tensor, weight: torch.Tensor,
               unit: torch.Tensor, ix: LipIndex, *, lip_weight: float, lam_e: float, iters: int = 5, chunk: int = 48,
               check=lambda: None) -> Pose:
    """Lip refinement: head pose fixed, expression only, lip landmarks count lip_weight times."""
    out = pose.clone()
    w = weight.clone()
    w[:, ix.lips] = w[:, ix.lips] * float(lip_weight)
    centre = torch.as_tensor(centre, dtype=torch.float32, device=sub.device)
    for a in range(0, len(pose.trans), chunk):
        i = slice(a, a + chunk)
        e, R, t = out.expression[i], out.rot[i], out.trans[i]
        for _ in range(iters):
            check()
            p = sub.pose(bind, e, R, t)
            r = (project(p.verts, focal, centre) - target[i]) / unit[i][:, None, None]
            size = r.norm(dim=-1)
            rob = torch.where(size > 6.0, 6.0 / size.clamp_min(1e-6), torch.ones_like(size))
            rob[:, ix.lips] = 1.0
            s = (w[i] * rob).sqrt()[..., None]
            T, n = r.shape[:2]
            J = _jacobian(sub, p, focal, None, False).reshape(T, n, 2, -1) * (s / unit[i][:, None, None])[..., None]
            J = J.reshape(T, 2 * n, -1)
            A = J.transpose(1, 2) @ J + lam_e * torch.eye(J.shape[-1], device=J.device)
            b = -(J.transpose(1, 2) @ (r * s).reshape(T, -1, 1)) - lam_e * e[..., None]
            e = e + _solve(A, b)[..., 0]
        out.expression[i] = e
    return out


def shifted(points: torch.Tensor, ix: LipIndex, n: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """The lip points with the inner rim of the upper / lower lip moved by up / down (T, pairs) px along n."""
    side, rim = (torch.as_tensor(a, device=points.device) for a in (ix.lower_side, ix.rim))
    near = torch.as_tensor(ix.lip_u, device=points.device)
    out = points.clone()
    out[:, ix.lips] += ((up[:, near] * (1 - side) + down[:, near] * side) * rim)[..., None] * n[:, None]
    return out


def correct_opening(sub: Subset, bind, pose: Pose, focal: float, centre, target: torch.Tensor, unit: torch.Tensor,
                    ix: LipIndex, *, scale: float = 1.0, want=None, iters: int = 4, chunk: int = 48, check=lambda: None) -> Pose:
    """The smallest expression change that gives the mesh the opening `want` (T, pairs) px (None: that of the points
    `target`), times `scale` where it is open."""
    out = pose.clone()
    centre = torch.as_tensor(centre, dtype=torch.float32, device=sub.device)
    cols = lower_face_columns(sub.model, sub.device)
    for a in range(0, len(pose.trans), chunk):
        i = slice(a, a + chunk)
        e, R, t, u = out.expression[i].clone(), out.rot[i], out.trans[i], unit[i][:, None]
        tg = target[i]
        n = across(tg, ix)
        g0 = gaps(tg, ix, n)
        goal = g0 if want is None else want[i]
        goal = goal + (float(scale) - 1.0) * goal.clamp_min(0)         # closed lips stay closed whatever the scale
        lip_t = shifted(tg, ix, n, torch.zeros_like(g0), goal - g0)[:, ix.lips]
        for _ in range(iters):
            check()
            p = sub.pose(bind, e, R, t)
            uv = project(p.verts, focal, centre)
            J = _jacobian(sub, p, focal, cols, False).reshape(*uv.shape, -1)            # (T, L, 2, C)
            Jg = torch.einsum("tpac,ta->tpc", J[:, ix.lower] - J[:, ix.upper], n) / u[..., None]
            rg = (goal - gaps(uv, ix, n)) / u
            Jl = (J[:, ix.lips] / u[..., None, None]).reshape(len(e), -1, len(cols))
            rl = ((lip_t - uv[:, ix.lips]) / u[..., None]).reshape(len(e), -1)
            A = GAP_WEIGHT * Jg.transpose(1, 2) @ Jg + Jl.transpose(1, 2) @ Jl \
                + PRIOR_STEP * torch.eye(len(cols), device=e.device)
            b = GAP_WEIGHT * torch.einsum("tpc,tp->tc", Jg, rg) + torch.einsum("tlc,tl->tc", Jl, rl)
            e[:, cols] = e[:, cols] + _solve(A, b[..., None])[..., 0]
        out.expression[i] = e
    return out
