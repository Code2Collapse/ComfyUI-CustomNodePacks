"""Draw one part of the head over a frame: z-buffer in PyTorch, looks, soft edge, blend.

`_rasterize` / `_barycentric` PORTED FROM: ComfyUI-MFM mfm_render.py (https://github.com/alisson-anjos/ComfyUI-MFM,
commit 342f8514b977938a80e21ffb2bbe223c2c9d0759, Apache-2.0).
Changes: works in a window of the picture (crop + row tiles) instead of a batch of whole frames, box filter so tiled and
untiled are the same bits, order-independent vertex normals, part coverage, new shading, edge and blend code. No shadows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import parts as PT
from .head import HeadModel
from .lips import CONTACT_ROW, PAIRS

_EMPTY = torch.iinfo(torch.int64).max
MIN_ROWS = 32
MOUTH_SHADE = (0.22, 0.006)            # studio look: light left inside barely parted lips; opening (m) that is fully lit
KEY = (-0.40, -0.55, -0.73)             # towards the light, camera space (up-left, in front)


@dataclass(frozen=True)
class Style:
    part: str = PT.MOUTH
    custom: str = ""
    look: str = "studio"
    opacity: float = 1.0
    edge: float = 1.0                   # soft edge, % of the face size
    grow: float = 0.0                   # % of the face size, negative shrinks
    under: str = "plate"                # "plate" | "blurred plate" | "flat colour"
    under_rgb: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    supersample: int = 3
    teeth: bool = True                  # False: no teeth, gums and tongue, only the dark inside of the mouth
    light: Optional[np.ndarray] = field(default=None, compare=False)    # (3, 4) from estimate_light, linear RGB


class Drawn(NamedTuple):
    y0: int
    x0: int
    rgb: torch.Tensor                   # (h, w, 3) mesh colour, sRGB
    alpha: torch.Tensor                 # (h, w) mesh blend
    fill: Optional[torch.Tensor]        # (h, w, 3) what lies under the part, or None (plate)
    fill_alpha: Optional[torch.Tensor]
    mask: torch.Tensor                  # (h, w) 1 - (1 - fill_alpha)(1 - alpha): exactly what was changed


def _rasterize(xy, z, tris, x_lo, y_lo, w, h, budget, behind=None):
    """Nearest triangle of each pixel of the window [x_lo, x_lo + w) x [y_lo, y_lo + h): (h * w,) int64 keys, high half
    the depth bits, low half the triangle number; _EMPTY where nothing was hit. Coordinates stay those of the picture.
    behind: an earlier answer; only what lies behind it is looked at."""
    dev = xy.device
    buf = torch.full((h * w,), _EMPTY, dtype=torch.int64, device=dev)
    p, d = xy[tris], z[tris]
    a0 = torch.ceil(p[..., 0].amin(1) - 0.5).clamp(x_lo, x_lo + w)
    a1 = torch.floor(p[..., 0].amax(1) - 0.5).clamp(x_lo - 1, x_lo + w - 1)
    b0 = torch.ceil(p[..., 1].amin(1) - 0.5).clamp(y_lo, y_lo + h)
    b1 = torch.floor(p[..., 1].amax(1) - 0.5).clamp(y_lo - 1, y_lo + h - 1)
    ok = (d > 1e-3).all(1) & torch.isfinite(p).all(2).all(1)
    nx, ny = (a1 - a0 + 1).nan_to_num(0).clamp(min=0).long(), (b1 - b0 + 1).nan_to_num(0).clamp(min=0).long()
    count = torch.where(ok, nx * ny, torch.zeros_like(nx))
    live = torch.nonzero(count > 0).squeeze(1)
    if not live.numel():
        return buf
    cum = torch.cumsum(count[live], 0)
    total = int(cum[-1])
    cuts = [0]
    if total > budget:
        cuts += sorted(set(torch.searchsorted(cum, torch.arange(budget, total, budget, device=dev)).tolist()) - {0})
    cuts.append(live.numel())
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b <= a:
            continue
        ids = live[a:b]
        cnt = count[ids]
        k = torch.repeat_interleave(torch.arange(ids.numel(), device=dev), cnt)
        off = torch.arange(k.numel(), device=dev) - (torch.cumsum(cnt, 0) - cnt)[k]
        g = ids[k]
        px, py = a0[g].long() + off % nx[g], b0[g].long() + off // nx[g]
        e = _edges(p[g], px.to(p.dtype) + 0.5, py.to(p.dtype) + 0.5)
        area = e[:, 0] + e[:, 1] + e[:, 2]
        inside = ((e >= 0).all(1) | (e <= 0).all(1)) & (area.abs() > 1e-12)
        g, px, py, e, area = g[inside], px[inside], py[inside], e[inside], area[inside]
        dd = d[g]
        depth = (area / (e[:, 0] / dd[:, 0] + e[:, 1] / dd[:, 1] + e[:, 2] / dd[:, 2])).float()
        key = (depth.view(torch.int32).to(torch.int64) << 32) | g
        if behind is not None:
            far = key > behind[(py - y_lo) * w + (px - x_lo)]
            py, px, key = py[far], px[far], key[far]
        buf.scatter_reduce_(0, (py - y_lo) * w + (px - x_lo), key, reduce="amin")
    return buf


def _edges(q, cx, cy):
    e0 = (q[:, 2, 0] - q[:, 1, 0]) * (cy - q[:, 1, 1]) - (q[:, 2, 1] - q[:, 1, 1]) * (cx - q[:, 1, 0])
    e1 = (q[:, 0, 0] - q[:, 2, 0]) * (cy - q[:, 2, 1]) - (q[:, 0, 1] - q[:, 2, 1]) * (cx - q[:, 2, 0])
    e2 = (q[:, 1, 0] - q[:, 0, 0]) * (cy - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (cx - q[:, 0, 0])
    return torch.stack([e0, e1, e2], -1)


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]     # not matmul: same bits for any batch


def _unit(a):
    return a / _dot(a, a).sqrt().clamp_min(1e-9)[..., None]


def srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


def linear(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


class Scene:
    """The head's fixed data for one style on one device."""

    def __init__(self, m: HeadModel, style: Style, device, max_samples: int = 1 << 22):
        dev = torch.device(device)
        self.style, self.device = style, dev
        solid = PT.solid_triangles(m)
        if not style.teeth:
            solid = solid[~m.group("teeth", "gums", "tongue", "upper_teeth_and_gums", "lower_teeth_and_gums")[
                m.triangles.numpy()[solid]].any(1)]
        tri = m.triangles.numpy()[solid]
        self.set_part(PT.part_field(m, style.part, style.custom), tri)
        self.tris = torch.from_numpy(tri).to(dev)
        self.colour = torch.from_numpy(PT.vertex_colours(m, style.look)).to(dev)
        self.skin = torch.tensor(PT.PALETTES.get(style.look, PT.GREY)[0], device=dev)
        self.wire = torch.from_numpy(PT.wire_edges(m)[solid]).to(dev) if style.look == "wireframe" else None
        # faces round each vertex as a padded table: a sum in fixed order, the same bits on every run (index_add is not)
        flat = tri.reshape(-1)
        order = np.argsort(flat, kind="stable")
        cnt = np.bincount(flat, minlength=m.num_vertices)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        table = np.full((m.num_vertices, max(1, int(cnt.max()))), len(tri), np.int64)
        for k in range(table.shape[1]):
            has = cnt > k
            table[has, k] = order[start[has] + k] // 3
        self.fan = torch.from_numpy(table).to(dev)
        self.inner = torch.from_numpy(m.group("teeth", "gums", "tongue")).to(dev) if style.look == "studio" else None
        self.lip_pairs = torch.tensor([[CONTACT_ROW[u], CONTACT_ROW[d]] for u, d in PAIRS], device=dev)
        self.max_samples = int(max_samples)
        self.budget = 1 << 21

    def set_part(self, inside: np.ndarray, tri: np.ndarray) -> None:
        """inside (V,): > 0 (interpolated) is drawn."""
        hit = (inside[tri] > 0).any(1)
        if not hit.any():
            raise ValueError("Face Guide GNM: the chosen part has no surface to draw.")
        self.inside = torch.from_numpy(np.asarray(inside, np.float32)).to(self.device)
        self.part_verts = torch.from_numpy(np.unique(tri[hit])).to(self.device)

    def normals(self, v):
        a, b, c = v[self.tris[:, 0]], v[self.tris[:, 1]], v[self.tris[:, 2]]
        n = torch.linalg.cross(b - a, c - a)
        n = torch.cat([n, n.new_zeros(1, 3)])
        total = n[self.fan[:, 0]]
        for k in range(1, self.fan.shape[1]):
            total = total + n[self.fan[:, k]]
        return _unit(total)

    def colours(self, v):
        """Vertex colours of this frame. Lips hardly parted keep the light out: without that, a gap of a few pixels is a
        bright line of teeth, which reads as a wider open mouth than the filmed one."""
        if self.inner is None:
            return self.colour
        low, full = MOUTH_SHADE
        gap = (v[self.lip_pairs[:, 1]] - v[self.lip_pairs[:, 0]])[1:-1].norm(dim=-1).mean()
        t = (gap / full).clamp(0, 1)
        return torch.where(self.inner[:, None], self.colour * (low + (1 - low) * t * t * (3 - 2 * t)), self.colour)

    def _shade(self, v, vn, xy, key, x_lo, y_lo, w, near, wire_px, colour):
        """(pixel index, linear-light or sRGB colour as sRGB, part flag) of the hit samples of a window."""
        pix = torch.nonzero(key != _EMPTY).squeeze(1)
        g = key[pix] & 0xFFFFFFFF
        tri = self.tris[g]
        q = xy[tri]
        cx, cy = (pix % w + x_lo).to(q.dtype) + 0.5, (pix // w + y_lo).to(q.dtype) + 0.5
        e = _edges(q, cx, cy)
        area = e[:, 0] + e[:, 1] + e[:, 2]
        area = torch.where(area.abs() < 1e-12, torch.full_like(area, 1e-12), area)
        vt = v[tri]
        b = e / area[:, None] / vt[..., 2]
        b = b / (b[:, 0] + b[:, 1] + b[:, 2])[:, None]
        mix = lambda t: b[:, 0:1] * t[:, 0] + b[:, 1:2] * t[:, 1] + b[:, 2:3] * t[:, 2]      # noqa: E731
        P, N = mix(vt), _unit(mix(vn[tri]))
        view = _unit(-P)
        N = torch.where((_dot(N, view) < 0)[:, None], -N, N)
        look = self.style.look
        if look == "normals":
            rgb = torch.stack([0.5 + 0.5 * N[:, 0], 0.5 - 0.5 * N[:, 1], 0.5 - 0.5 * N[:, 2]], -1)
        elif look == "depth":
            rgb = (1.0 - (P[:, 2] - near) / 0.20).clamp(0.02, 1)[:, None].expand(-1, 3)
        else:
            base = mix(colour[tri])
            if self.style.light is not None and look in ("studio", "clay", "grey"):
                L = torch.as_tensor(self.style.light, dtype=torch.float32, device=v.device)
                lit = torch.stack([L[c, 0] + _dot(N, L[c, 1:].expand_as(N)) for c in range(3)], -1).clamp_min(1e-4)
                rgb = srgb(base / self.skin * lit)
            else:
                key_dir = torch.tensor(KEY, device=v.device)
                key_dir = (key_dir / key_dir.norm()).expand_as(N)
                nl = ((_dot(N, key_dir) + 0.3) / 1.3).clamp_min(0)
                if look in ("region colours", "wireframe"):
                    shade = 0.55 + 0.45 * nl
                else:
                    shade = 0.95 * nl + 0.16 * _dot(N, view) + 0.05
                spec = 0.0 if look != "studio" else (_dot(N, _unit(key_dir + view)).clamp_min(0) ** 40 * 0.05)[:, None]
                rgb = srgb(base * shade[:, None] + spec)
            if self.wire is not None:
                side = torch.stack([(q[:, 2] - q[:, 1]).norm(dim=-1), (q[:, 0] - q[:, 2]).norm(dim=-1),
                                    (q[:, 1] - q[:, 0]).norm(dim=-1)], -1).clamp_min(1e-6)
                dist = torch.where(self.wire[g], e.abs() / side, torch.full_like(e, 1e6)).amin(1)
                line = (wire_px + 0.5 - dist).clamp(0, 1)[:, None]
                full = (base * 1.0).amax(-1, keepdim=True)
                tint = torch.where(full < 0.02, torch.full_like(rgb, 0.45), torch.full_like(rgb, 0.92))
                rgb = rgb * (1 - line) + tint * line
        f = self.inside[tri]
        return pix, rgb, (b[:, 0] * f[:, 0] + b[:, 1] * f[:, 1] + b[:, 2] * f[:, 2]) > 0

    def raster(self, v, focal, centre, box, ss, near=0.0, wire_px=0.7, check=None):
        """Colour x coverage (h, w, 3), head coverage (h, w), part coverage (h, w) of the window box = x0, y0, x1, y1."""
        x0, y0, x1, y1 = box
        h, w = y1 - y0, x1 - x0
        z = v[:, 2]
        xy = torch.stack([focal * v[:, 0] / z + centre[0], focal * v[:, 1] / z + centre[1]], -1) * ss
        vn = self.normals(v)
        colour = self.colours(v)
        out = v.new_zeros(h, w, 5)
        rows = max(MIN_ROWS, min(h, self.max_samples // max(1, w * ss * ss)))
        for a in range(0, h, rows):
            if check is not None:
                check()
            n = min(rows, h - a)
            W = w * ss
            key = _rasterize(xy, z, self.tris, x0 * ss, (y0 + a) * ss, W, n * ss, self.budget)
            pix, rgb, part = self._shade(v, vn, xy, key, x0 * ss, (y0 + a) * ss, W, near, wire_px * ss, colour)
            buf = v.new_zeros(n * ss * W, 5)
            buf[pix] = torch.cat([rgb, torch.ones_like(rgb[:, :1]), part[:, None].to(rgb.dtype)], -1)
            buf = buf.view(n, ss, w, ss, 5)
            s = v.new_zeros(n, w, 5)
            for i in range(ss):
                for j in range(ss):
                    s = s + buf[:, i, :, j]
            out[a:a + n] = s / (ss * ss)
        return out[..., :3], out[..., 3], out[..., 4]

    def window(self, v, focal, centre, size, margin: int):
        """The part's bounding box in the picture, grown by margin and cut to it; None when it is outside."""
        p = v[self.part_verts]
        p = p[p[:, 2] > 1e-3]
        if not len(p):
            return None
        u = focal * p[:, :2] / p[:, 2:]
        lo, hi = u.amin(0).tolist(), u.amax(0).tolist()
        W, H = size
        x0, y0 = max(0, int(np.floor(lo[0] + centre[0])) - margin), max(0, int(np.floor(lo[1] + centre[1])) - margin)
        x1, y1 = min(W, int(np.ceil(hi[0] + centre[0])) + margin), min(H, int(np.ceil(hi[1] + centre[1])) + margin)
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None

    def draw(self, frame, v, focal, centre, face_px: float, near: float = 0.0, check=None) -> Optional[Drawn]:
        """frame (H, W, 3) CPU or device sRGB; v (V, 3) camera space. None: the part is outside the picture."""
        st = self.style
        H, W = int(frame.shape[0]), int(frame.shape[1])
        edge, grow = st.edge / 100 * face_px, st.grow / 100 * face_px
        filled = st.under != "plate"
        # beside the mesh lips the filmed lips could show; round larger parts a filled rim would only be a dark line
        under = 0.02 * face_px if filled and st.part in (PT.MOUTH, PT.LIPS) else 0.0
        reach = max(0.0, grow) + under + edge + 2
        box = self.window(v, focal, centre, (W, H), int(np.ceil(reach + (0.12 * face_px if st.under == "blurred plate"
                                                                           else 0))) + 1)
        if box is None:
            return None
        rgb, cover, part = self.raster(v, focal, centre, box, max(1, int(st.supersample)), near,
                                       max(0.5, 0.0009 * face_px), check)
        if st.part == PT.MOUTH:
            part = one_piece(part)
        rgb = rgb / cover.clamp_min(1e-6)[..., None]
        soft = lambda extra: soften(part, grow + extra, edge)                               # noqa: E731
        alpha = torch.minimum(soft(0.0), cover) * float(st.opacity)
        alpha = torch.where(alpha < 1 / 1024, torch.zeros_like(alpha), alpha)
        fill = fa = None
        mask = alpha
        if filled:
            fa = soft(under)
            fa = torch.where(fa < 1 / 1024, torch.zeros_like(fa), fa)
            if st.under == "flat colour":
                fill = torch.tensor(st.under_rgb, dtype=torch.float32, device=v.device).expand(*fa.shape, 3)
            else:
                x0, y0, x1, y1 = box
                fill = fill_from_around(frame[y0:y1, x0:x1, :3].to(v.device, torch.float32), fa)
            mask = 1 - (1 - fa) * (1 - alpha)
        return Drawn(box[1], box[0], rgb, alpha, fill, fa, mask)


def one_piece(part: torch.Tensor) -> torch.Tensor:
    """The mouth without loose pieces. In a wide or twisted expression the inside of the mouth can come through the skin
    beside the lips; that dark patch is not mouth. Coverage in one piece comes back as the same tensor."""
    n, label, stat, _ = cv2.connectedComponentsWithStats((part > 0).cpu().numpy().astype(np.uint8), connectivity=8)
    if n <= 2:
        return part
    keep = torch.from_numpy(label == 1 + int(stat[1:, cv2.CC_STAT_AREA].argmax())).to(part.device)
    return torch.where(keep, part, torch.zeros_like(part))


def soften(cover: torch.Tensor, grow: float, edge: float) -> torch.Tensor:
    """Coverage grown by `grow` px with an edge `edge` px wide (centred on the outline). 0 / 0 = unchanged."""
    if abs(grow) < 1e-3 and edge < 1.0:
        return cover
    c = cover.detach().cpu().numpy()
    a = (c >= 0.5).astype(np.uint8)
    if not a.any():
        return torch.zeros_like(cover)
    outside = cv2.distanceTransform(1 - a, cv2.DIST_L2, 5)
    inside = cv2.distanceTransform(a, cv2.DIST_L2, 5) if not a.all() else np.full(a.shape, 1e6, np.float32)
    sd = np.where(a > 0, 0.5 - inside, outside - 0.5)               # signed distance to the outline, + outside
    sd = cv2.GaussianBlur(sd.astype(np.float32), (0, 0), 0.8)       # the outline of whole pixels has steps
    t = np.clip(0.5 + (grow - sd) / max(edge, 1.0), 0, 1)
    return torch.from_numpy((t * t * (3 - 2 * t)).astype(np.float32)).to(cover.device)


def fill_from_around(img: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    """The picture with the hole (> 0) filled smoothly from what surrounds it: mask-weighted pyramid down, then up."""
    keep = (hole <= 0).float()[None, None]
    x = img.permute(2, 0, 1)[None] * keep
    levels = [(x, keep)]
    while min(x.shape[-2:]) > 2:
        pad = (0, x.shape[-1] % 2, 0, x.shape[-2] % 2)
        x, keep = F.avg_pool2d(F.pad(x, pad), 2), F.avg_pool2d(F.pad(keep, pad), 2)
        levels.append((x, keep))
    x, k = levels[-1]
    cur = torch.where(k > 0, x / k.clamp_min(1e-6), img.mean((0, 1))[None, :, None, None])
    for x, k in reversed(levels[:-1]):
        up = F.interpolate(cur, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cur = x + up * (1 - k)
    return cur[0].permute(1, 2, 0)


def blend(plate: torch.Tensor, d: Drawn) -> torch.Tensor:
    """plate crop (h, w, 3) with the part drawn; pixels with mask 0 come back as the very same numbers."""
    x = plate
    if d.fill is not None:
        x = x * (1 - d.fill_alpha[..., None]) + d.fill * d.fill_alpha[..., None]
    x = x * (1 - d.alpha[..., None]) + d.rgb * d.alpha[..., None]
    return torch.where(d.mask[..., None] > 0, x, plate)


def estimate_light(m: HeadModel, device, frames, focal, centre) -> Optional[np.ndarray]:
    """Light on the plate as colour = c0 + c1 . normal per channel (linear light), over the bare upper face. `frames` =
    iterable of (frame (H, W, 3), v (V, 3), face_px). One answer for the clip, so it cannot flicker."""
    v0 = m.template.numpy()
    skin = m.group("hockey_mask") & (v0[:, 1] > 0.262) & ~m.group("eye_sockets", "eyes", *PT.BROW_GROUPS)
    sc = Scene(m, Style(part=PT.NECK, look="normals", supersample=1), device)
    sc.set_part(np.where(skin, 0.01, -0.01).astype(np.float32), sc.tris.cpu().numpy())
    A = torch.zeros(4, 4, dtype=torch.float64)
    b = torch.zeros(4, 3, dtype=torch.float64)
    seen = 0
    for frame, v, _px in frames:
        box = sc.window(v, focal, centre, (frame.shape[1], frame.shape[0]), 2)
        if box is None:
            continue
        rgb, _c, part = sc.raster(v, focal, centre, box, 1)
        on = part > 0.99
        n = rgb[on] * 2 - 1
        X = torch.stack([torch.ones_like(n[:, 0]), n[:, 0], -n[:, 1], -n[:, 2]], -1).double().cpu()
        y = linear(frame[box[1]:box[3], box[0]:box[2], :3].to(sc.device, torch.float32))[on].double().cpu()
        A += X.T @ X
        b += X.T @ y
        seen += len(X)
    if seen < 200:
        return None
    A += torch.diag(torch.tensor([1e-6, 0.02, 0.02, 0.02], dtype=torch.float64)) * seen
    return torch.linalg.solve(A, b).T.float().numpy()
