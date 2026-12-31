"""Fit the GNM head to 2D landmarks: PnP start, one shared identity + focal, then every frame on its own.

PORTED FROM: ComfyUI-MFM gnm_face_torch.py `_pnp_one` / `solve_pnp_sequence` and the balance of its priors
(https://github.com/alisson-anjos/ComfyUI-MFM, commit 342f8514b977938a80e21ffb2bbe223c2c9d0759, Apache-2.0).
Changes: the Adam optimiser and its velocity / acceleration terms are replaced by a damped Gauss-Newton solve with an
analytic Jacobian. A frame depends on no other frame, so there is no time lag and no chunk seam; the shared identity is
solved jointly over key frames with the per-frame unknowns eliminated (Schur complement).

Camera: OpenCV (x right, y down, z forward), one focal, principal point at the image centre, pixels of the input clip.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np
import torch

from .head import Posed, Subset, so3_exp, so3_log

FACE_UNIT = 750.0               # residuals are measured in "face diagonal / 750", so priors do not depend on the size
PRIOR_EXPR = 4.3                # MFM's balance of expression prior against landmark pixels (temporal stage)
PRIOR_EXPR_CAL = 85.0           # calibration: identity, not expression, explains the neutral face
PRIOR_ID = 200.0                # MFM's balance is 4.2: on the test plate that bent the identity to 3 sigma for no gain in error
PRIOR_ID_TEETH = 600.0
PRIOR_JOINT = 1000.0            # per rad^2: head against neck, eyes
PRIOR_FOCAL = 100.0             # on log(focal / its start)
FOCAL_STARTS = (1.0, 2.0, 4.0)  # x longer side; one clip shows the focal only weakly, so the cheapest start wins
HUBER = 6.0
KEYFRAMES = 24
CHUNK = 48


def _nothing(*_a):
    return None


@dataclass
class Pose:
    """Per-frame unknowns (T frames)."""
    expression: torch.Tensor    # (T, E)
    rot: torch.Tensor           # (T, J, 3, 3) local joint rotations; joint 0 = root
    trans: torch.Tensor         # (T, 3)

    def __getitem__(self, i) -> "Pose":
        return Pose(self.expression[i], self.rot[i], self.trans[i])

    def clone(self) -> "Pose":
        return Pose(self.expression.clone(), self.rot.clone(), self.trans.clone())

    def put(self, i, other: "Pose") -> None:
        self.expression[i], self.rot[i], self.trans[i] = other.expression, other.rot, other.trans


def project(x: torch.Tensor, focal, centre: torch.Tensor) -> torch.Tensor:
    return focal * x[..., :2] / x[..., 2:].clamp_min(1e-4) + centre


def _pnp_one(lm_2d, w, lm_3d, K, reproj):
    ok = w > 0
    if np.count_nonzero(ok) < 6:
        return None
    try:
        good, rvec, tvec, _ = cv2.solvePnPRansac(lm_3d[ok].astype(np.float64), lm_2d[ok].astype(np.float64).copy(),
                                                 K, np.zeros((4, 1)), iterationsCount=100, reprojectionError=reproj,
                                                 confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return None
    if not good or not np.isfinite(tvec).all() or float(tvec.reshape(3)[2]) <= 0:
        return None
    return cv2.Rodrigues(rvec)[0], tvec.reshape(3)


def pnp_start(sub: Subset, target: np.ndarray, weight: np.ndarray, focal: float, centre, unit: np.ndarray,
              rigid: np.ndarray) -> Pose:
    """Root rotation + translation of every frame from the neutral head; a failed frame takes its nearest neighbour's."""
    m = sub.model
    cv2.setRNGSeed(0)                                       # RANSAC draws from OpenCV's shared generator
    pts = sub.template.cpu().numpy().astype(np.float64)
    j0 = m.joint_template[0].numpy().astype(np.float64)
    K = np.array([[focal, 0, centre[0]], [0, focal, centre[1]], [0, 0, 1]], np.float64)
    T = len(target)
    got = [_pnp_one(target[t], weight[t] * rigid, pts, K, 8.0 * float(unit[t])) for t in range(T)]
    good = np.array([i for i, g in enumerate(got) if g is not None])
    if not len(good):
        raise ValueError("Face Guide GNM: no head pose could be found from the face points. Try a larger face, or wire "
                         "a face_mask.")
    J, E = m.num_joints, m.expr_basis.shape[0]
    rot = np.tile(np.eye(3, dtype=np.float32), (T, J, 1, 1))
    tr = np.zeros((T, 3), np.float32)
    for t in range(T):
        R, tv = got[good[np.abs(good - t).argmin()]]
        rot[t, 0] = R
        tr[t] = R @ j0 - j0 + tv                            # the model turns about the root joint, not about 0
    d = sub.device
    return Pose(torch.zeros(T, E, device=d), torch.from_numpy(rot).to(d), torch.from_numpy(tr).to(d))


def _dproj(x: torch.Tensor, focal) -> torch.Tensor:
    """d(pixel)/d(point): (T, n, 2, 3)."""
    z = x[..., 2].clamp_min(1e-4)
    o = torch.zeros_like(z)
    a = focal / z
    return torch.stack([a, o, -a * x[..., 0] / z, o, a, -a * x[..., 1] / z], -1).reshape(*x.shape[:-1], 2, 3)


def _jacobian(sub: Subset, p: Posed, focal, expr_cols: Optional[torch.Tensor], rigid: bool) -> torch.Tensor:
    """(T, 2n, P): columns = expression (or the chosen ones), then (rigid) 3 per joint, then translation."""
    T, n = p.verts.shape[:2]
    D = _dproj(p.verts, focal)
    basis = sub.expr_basis if expr_cols is None else sub.expr_basis[expr_cols]
    Je = torch.einsum("tnab,enb->tnae", D @ p.skin_rot, basis)
    if not rigid:
        return Je.reshape(T, 2 * n, -1)
    cols = [Je]
    for j in range(sub.model.num_joints):
        r = (p.verts - p.joint_pos[:, j, None]) * sub.follow[j][None, :, None]
        x, y, z = r.unbind(-1)
        o = torch.zeros_like(x)
        cross = torch.stack([o, z, -y, -z, o, x, y, -x, o], -1).reshape(T, n, 3, 3)      # omega x r = cross @ omega
        cols.append(D @ cross)
    cols.append(D)
    return torch.cat(cols, -1).reshape(T, 2 * n, -1)


def _rotate(sub: Subset, rot: torch.Tensor, joint_rot: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Turn every joint by a world-space axis-angle omega (T, J, 3); returns new local rotations."""
    out = rot.clone()
    for j, p in enumerate(sub.model.parents):
        d = so3_exp(omega[:, j])
        out[:, j] = d @ rot[:, j] if p < 0 else joint_rot[:, p].transpose(-1, -2) @ d @ joint_rot[:, p] @ rot[:, j]
    return out


def _solve(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched symmetric positive definite solve in float64."""
    A, b = A.double(), b.double()
    L, info = torch.linalg.cholesky_ex(A)
    if bool((info > 0).any()):
        A = A + 1e-6 * A.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(A.shape[-1], device=A.device,
                                                                                           dtype=A.dtype)
        return torch.linalg.solve(A, b).float()
    return torch.cholesky_solve(b, L).float()


class Problem:
    """Landmark targets of T frames on a device, and the shared parts of the solves."""

    def __init__(self, sub: Subset, target: torch.Tensor, weight: torch.Tensor, unit: torch.Tensor, centre):
        self.sub, self.target, self.w, self.unit = sub, target, weight, unit
        self.centre = torch.as_tensor(centre, dtype=torch.float32, device=sub.device)
        m = sub.model
        self.joint_free = [j for j, p in enumerate(m.parents) if p >= 0]        # every joint but the root has a prior

    def residual(self, x: torch.Tensor, focal, i):
        """(residual in face units (T, n, 2), robust weight (T, n))."""
        r = (project(x, focal, self.centre) - self.target[i]) / self.unit[i][:, None, None]
        n = r.norm(dim=-1)
        rob = torch.where(n > HUBER, HUBER / n.clamp_min(1e-6), torch.ones_like(n))
        return r, self.w[i] * rob

    def cost(self, x, focal, i, pose: Pose, lam_e: float) -> torch.Tensor:
        r = (project(x, focal, self.centre) - self.target[i]) / self.unit[i][:, None, None]
        n = r.norm(dim=-1)
        rho = torch.where(n > HUBER, 2 * HUBER * n - HUBER ** 2, n * n)
        c = (self.w[i] * rho).sum(-1) + lam_e * (pose.expression ** 2).sum(-1)
        for j in self.joint_free:
            c = c + PRIOR_JOINT * (so3_log(pose.rot[:, j]) ** 2).sum(-1)
        return c

    def normal(self, bind, pose: Pose, focal, i, lam_e: float):
        """Normal equations of the per-frame unknowns: A (T, P, P), b (T, P, 1), J, sqrt-weighted residual, posed."""
        sub = self.sub
        p = sub.pose(bind, pose.expression, pose.rot, pose.trans)
        r, w = self.residual(p.verts, focal, i)
        s = w.sqrt()[..., None]
        T, n = r.shape[:2]
        J = _jacobian(sub, p, focal, None, True).reshape(T, n, 2, -1) * (s / self.unit[i][:, None, None])[..., None]
        J = J.reshape(T, 2 * n, -1)
        rs = (r * s).reshape(T, 2 * n, 1)
        A = J.transpose(1, 2) @ J
        b = -(J.transpose(1, 2) @ rs)
        E = pose.expression.shape[1]
        d = torch.zeros(A.shape[-1], device=A.device)
        d[:E] = lam_e
        b[:, :E, 0] -= lam_e * pose.expression
        for j in self.joint_free:
            c = E + 3 * j
            d[c:c + 3] = PRIOR_JOINT
            R = p.joint_rot[:, sub.model.parents[j]]
            b[:, c:c + 3, 0] -= PRIOR_JOINT * torch.einsum("tab,tb->ta", R, so3_log(pose.rot[:, j]))
        A = A + torch.diag(d)
        return A, b, J, rs, p

    def step(self, pose: Pose, p: Posed, dx: torch.Tensor) -> Pose:
        E, J = pose.expression.shape[1], self.sub.model.num_joints
        om = dx[:, E:E + 3 * J].reshape(-1, J, 3).clamp(-0.5, 0.5)
        return Pose(pose.expression + dx[:, :E], _rotate(self.sub, pose.rot, p.joint_rot, om),
                    pose.trans + dx[:, E + 3 * J:])


def calibrate(pb: Problem, pose: Pose, focal0: float, frames: torch.Tensor, iters: int = 14, check=_nothing,
              tick: Callable = _nothing):
    """Shared identity (I,), focal and the cost reached, from the key frames. Updates `pose` at those frames."""
    sub = pb.sub
    m = sub.model
    dev = sub.device
    nI = m.id_basis.shape[0]
    lam = torch.tensor([PRIOR_ID_TEETH if "teeth" in n.lower() else PRIOR_ID for n in m.identity_names], device=dev)
    ident, logf = torch.zeros(nI, device=dev), 0.0
    cur = pose[frames].clone()

    def total(idt, lf, ps):
        x = sub.pose(sub.bind(idt), ps.expression, ps.rot, ps.trans).verts
        return float(pb.cost(x, focal0 * np.exp(lf), frames, ps, PRIOR_EXPR_CAL).sum() + (lam * idt * idt).sum()
                     + PRIOR_FOCAL * lf * lf)

    best = total(ident, logf, cur)
    damp = 1e-2
    for it in range(iters):
        check()
        focal = focal0 * float(np.exp(logf))
        A, b, J, rs, p = pb.normal(sub.bind(ident), cur, focal, frames, PRIOR_EXPR_CAL)
        T, n = p.verts.shape[:2]
        _, w = pb.residual(p.verts, focal, frames)
        s = (w.sqrt() / pb.unit[frames][:, None])[..., None, None]
        D = _dproj(p.verts, focal)
        Js = torch.cat([torch.einsum("tnab,inb->tnai", D @ p.skin_rot, sub.id_basis),
                        (D[..., :2] @ p.verts[..., :2, None])], -1) * s         # d pixel / d log focal = f x / z
        Js = Js.reshape(T, 2 * n, nI + 1)
        Ass = (Js.transpose(1, 2) @ Js).double().sum(0)
        bs = -(Js.transpose(1, 2) @ rs).double().sum(0)
        reg = torch.cat([lam, torch.tensor([PRIOR_FOCAL], device=dev)]).double()
        Ass = Ass + torch.diag(reg)
        bs[:, 0] -= reg * torch.cat([ident, torch.tensor([logf], device=dev)]).double()
        Afs = J.transpose(1, 2) @ Js                                            # (T, P, S)
        for _try in range(4):
            Aff = A + torch.diag_embed(damp * A.diagonal(dim1=1, dim2=2))
            X = _solve(Aff, torch.cat([b, Afs], -1)).double()                   # Aff^-1 [bf, Afs]
            S = Ass * (1 + damp * torch.eye(nI + 1, device=dev, dtype=torch.float64)) \
                - (Afs.double().transpose(1, 2) @ X[..., 1:]).sum(0)
            rhs = bs - (Afs.double().transpose(1, 2) @ X[..., :1]).sum(0)
            ds = _solve(S[None], rhs[None])[0]
            df = (X[..., :1] - X[..., 1:] @ ds.double()).float()[..., 0]
            nid, nlf = ident + ds[:nI, 0], logf + float(ds[nI, 0].clamp(-0.3, 0.3))
            cand = pb.step(cur, p, df)
            c = total(nid, nlf, cand)
            if np.isfinite(c) and c < best:
                gain = (best - c) / max(best, 1e-9)
                ident, logf, cur, best, damp = nid, nlf, cand, c, max(damp / 5, 1e-5)
                break
            damp *= 8
        else:
            break
        tick((it + 1) / iters)
        if gain < 1e-4:
            break
    pose.put(frames, cur)
    return ident, focal0 * float(np.exp(logf)), best


def fit_frames(pb: Problem, bind, focal: float, pose: Pose, lam_e: float = PRIOR_EXPR, iters: int = 10, chunk: int = CHUNK,
               check=_nothing, tick: Callable = _nothing) -> Pose:
    """Every frame on its own (chunk = how many are solved at once; it cannot change the result beyond rounding)."""
    out = pose.clone()
    T = pose.trans.shape[0]
    for a in range(0, T, chunk):
        i = torch.arange(a, min(T, a + chunk), device=pb.sub.device)
        cur = out[i]
        x = pb.sub.pose(bind, cur.expression, cur.rot, cur.trans).verts
        cost = pb.cost(x, focal, i, cur, lam_e)
        damp = torch.full_like(cost, 1e-3)
        for _ in range(iters):
            check()
            A, b, _J, _r, p = pb.normal(bind, cur, focal, i, lam_e)
            dx = _solve(A + torch.diag_embed(damp[:, None] * A.diagonal(dim1=1, dim2=2)), b)[..., 0]
            cand = pb.step(cur, p, dx)
            c = pb.cost(pb.sub.pose(bind, cand.expression, cand.rot, cand.trans).verts, focal, i, cand, lam_e)
            ok = torch.isfinite(c) & (c < cost)
            gain = torch.where(ok, (cost - c) / cost.clamp_min(1e-9), torch.zeros_like(c))
            cur = Pose(torch.where(ok[:, None], cand.expression, cur.expression),
                       torch.where(ok[:, None, None, None], cand.rot, cur.rot),
                       torch.where(ok[:, None], cand.trans, cur.trans))
            cost = torch.where(ok, c, cost)
            damp = torch.where(ok, (damp / 5).clamp_min(1e-6), damp * 8)
            if float(gain.max()) < 1e-4 and bool(ok.all()):
                break
        out.put(i, cur)
        tick(min(T, a + chunk) / T)
    return out
