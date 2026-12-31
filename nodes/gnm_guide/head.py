"""GNM v4 head model in PyTorch: template + identity + expression, 4 joints, pose correctives, skinning.

PORTED FROM: ComfyUI-MFM gnm_face_torch.py `GNMHeadTorch`
(https://github.com/alisson-anjos/ComfyUI-MFM, commit 342f8514b977938a80e21ffb2bbe223c2c9d0759, Apache-2.0), which
follows Google's google-gnm (Apache-2.0).
Changes: evaluates any subset of the vertices (the fit needs ~730 of 17,821), returns what an analytic Jacobian needs,
rotations are matrices, tensors stay on the CPU until used, the .npz is read without pickle.
"""
from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional

import numpy as np
import torch


class Posed(NamedTuple):
    verts: torch.Tensor         # (T, n, 3) camera space
    skin_rot: torch.Tensor      # (T, n, 3, 3) blended rotation of each vertex
    joint_rot: torch.Tensor     # (T, J, 3, 3) world rotation of each joint
    joint_pos: torch.Tensor     # (T, J, 3) world position of each joint


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """Axis-angle (..., 3) -> rotation matrices (Rodrigues, exact at 0)."""
    x, y, z = w.unbind(-1)
    t2 = (w * w).sum(-1)
    small = t2 < 1e-8
    s2 = torch.where(small, torch.ones_like(t2), t2)
    t = torch.sqrt(s2)
    a = torch.where(small, 1 - t2 / 6, torch.sin(t) / t)
    b = torch.where(small, 0.5 - t2 / 24, (1 - torch.cos(t)) / s2)
    o = torch.zeros_like(x)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*w.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=w.dtype, device=w.device)
    return eye + a[..., None, None] * K + b[..., None, None] * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrices -> axis-angle; for the small joint angles of the priors (not near 180 degrees)."""
    c = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    t = torch.acos(c)
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = torch.sin(t)
    k = torch.where(s < 1e-5, torch.full_like(t, 0.5), t / (2 * s.clamp_min(1e-12)))
    return v * k[..., None]


class HeadModel:
    """The arrays of gnm_head.npz (or a dict of the same keys, for tests)."""

    def __init__(self, source):
        d = np.load(source, allow_pickle=False) if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__") \
            else source
        f32 = lambda k: torch.from_numpy(np.array(d[k], dtype=np.float32))    # noqa: E731
        self.template = f32("template_vertex_positions")                      # (V, 3)
        self.id_basis = f32("vertex_identity_basis")                          # (I, V, 3)
        self.expr_basis = f32("expression_basis")                             # (E, V, 3)
        self.joint_template = f32("template_joint_positions")                 # (J, 3)
        self.joint_id_basis = f32("joint_identity_basis")                     # (I, J, 3)
        self.skin = f32("skinning_weights")                                   # (J, V)
        self.parents = [int(p) for p in d["joint_parent_indices"]]
        pcr = np.asarray(d["pose_correctives_regressor"]) if "pose_correctives_regressor" in d else np.zeros(0)
        V = self.template.shape[0]
        self.correctives: Optional[torch.Tensor] = (
            torch.from_numpy(np.array(pcr, dtype=np.float32)).reshape(-1, V, 3) if pcr.size else None)   # (J*9, V, 3)
        self.triangles = torch.from_numpy(np.array(d["triangles"], dtype=np.int64))
        self.quads = np.array(d["quads"], dtype=np.int64) if "quads" in d else None
        self.expression_names = [str(x) for x in d["expression_names"]]
        self.identity_names = [str(x) for x in d["identity_names"]]
        self.joint_names = [str(x) for x in d["joint_names"]]
        self.group_names = [str(x) for x in d["vertex_group_names"]]
        g = np.asarray(d["vertex_groups"]) > 0.5
        self.groups: Dict[str, np.ndarray] = {n: g[i] for i, n in enumerate(self.group_names)}
        J = len(self.parents)
        self.descends = torch.zeros(J, J)                                     # [j, k] = 1: joint k moves with joint j
        for k in range(J):
            j = k
            while j >= 0:
                self.descends[j, k] = 1
                j = self.parents[j]

    @property
    def num_vertices(self) -> int:
        return int(self.template.shape[0])

    @property
    def num_joints(self) -> int:
        return len(self.parents)

    def group(self, *names: str) -> np.ndarray:
        """Union of vertex groups (a name the model does not have counts as empty)."""
        m = np.zeros(self.num_vertices, bool)
        for n in names:
            if n in self.groups:
                m |= self.groups[n]
        return m

    def subset(self, idx, device) -> "Subset":
        return Subset(self, idx, device)


class Subset:
    """Some (or all: idx=None) vertices of the head on a device."""

    def __init__(self, m: HeadModel, idx, device):
        dev = torch.device(device)
        pick = (lambda t, dim: t) if idx is None else (
            lambda t, dim: t.index_select(dim, torch.as_tensor(np.asarray(idx), dtype=torch.int64)))
        self.model, self.device = m, dev
        self.template = pick(m.template, 0).to(dev)
        self.id_basis = pick(m.id_basis, 1).to(dev)
        self.expr_basis = pick(m.expr_basis, 1).to(dev)
        self.skin = pick(m.skin, 1).to(dev)
        self.correctives = None if m.correctives is None else pick(m.correctives, 1).to(dev)
        self.joint_template, self.joint_id_basis = m.joint_template.to(dev), m.joint_id_basis.to(dev)
        # how much of joint j's turn each vertex follows (its own weight + its children's)
        self.follow = m.descends.to(dev) @ self.skin                          # (J, n)

    def bind(self, identity: torch.Tensor):
        """(neutral vertices (n, 3), joints (J, 3)) of one identity (I,)."""
        return (self.template + torch.einsum("i,inc->nc", identity, self.id_basis),
                self.joint_template + torch.einsum("i,ijc->jc", identity, self.joint_id_basis))

    def pose(self, bind, expression: torch.Tensor, rot: torch.Tensor, trans: torch.Tensor) -> Posed:
        """expression (T, E), rot (T, J, 3, 3) local, trans (T, 3)."""
        base, joints = bind
        T = expression.shape[0]
        v = base + torch.einsum("te,enc->tnc", expression, self.expr_basis)
        if self.correctives is not None:
            feats = (rot - torch.eye(3, device=self.device)).reshape(T, -1)
            v = v + torch.einsum("tk,knc->tnc", feats, self.correctives)
        Rw: List[torch.Tensor] = []
        pw: List[torch.Tensor] = []
        for j, p in enumerate(self.model.parents):
            if p < 0:
                Rw.append(rot[:, j])
                pw.append(joints[j] + trans)
            else:
                Rw.append(Rw[p] @ rot[:, j])
                pw.append(pw[p] + torch.einsum("tmn,n->tm", Rw[p], joints[j] - joints[p]))
        R, P = torch.stack(Rw, 1), torch.stack(pw, 1)
        off = P - torch.einsum("tjmn,jn->tjm", R, joints)
        Rv = torch.einsum("jn,tjab->tnab", self.skin, R)
        x = torch.einsum("tnab,tnb->tna", Rv, v) + torch.einsum("jn,tja->tna", self.skin, off)
        return Posed(x, Rv, R, P)
