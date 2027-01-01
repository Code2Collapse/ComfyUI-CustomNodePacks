"""Draw a creature over the plate: its skin picture with its own outline, and the inside of its mouth (L9.692).

New code; the z-buffer and the blend are those of draw.py. The human mouth lining is never drawn: the opening between the
creature's lips is filled as one area, so nothing can poke through the skin. H3 copies what is drawn there, so it is one
real looking picture (teeth, tongue, soft shade) and never drawn shapes; without a picture it is plain dark.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import creature as CR
from .draw import _EMPTY, Drawn, Scene, Style, _edges, _rasterize

FADE = 14.0                 # reference px: soft edge where the mesh itself ends
OUTLINE, PART, SHAPE = "creature skin, own outline", "creature skin, chosen part", "shape only (part and look)"
JAW_CLOSED, JAW_MODEL = "closed", "model"           # run(jaw=): rows of teeth always touching / as the head model opens them
EXPOSURE = (-0.24, -0.12, 0.0, 0.12, 0.24)          # moments of a fast frame, in frames


@dataclass
class Moment:
    """What one drawing needs; two of them can be mixed."""
    v: np.ndarray
    axis: np.ndarray
    down: np.ndarray
    ends: np.ndarray        # (2,) the ends of the opening along `axis`
    px: float
    opening: float
    light: float            # 0 = a dark mouth on the plate, 1 = teeth seen
    jaw: float              # reference px between the rows of teeth, -1 = touching

    def mix(self, o: "Moment", w: float) -> "Moment":
        return Moment(**{k: a * (1 - w) + getattr(o, k) * w for k, a in vars(self).items()})


def moment(s: CR.Shape, light: float, jaw: float) -> Moment:
    on = np.flatnonzero(s.want > 0)
    ends = s.along[[max(on[0] - 1, 0), min(on[-1] + 1, CR.COLUMNS - 1)]] if len(on) else s.along[[0, -1]]
    return Moment(s.v, s.axis, s.down, ends, s.px, s.opening, float(light), float(jaw))


def _fit(picture: np.ndarray, ratio: float) -> np.ndarray:
    """The picture made smaller when it is finer than the samples that read it (ratio > 1), so it cannot shimmer."""
    if ratio <= 1.25:
        return picture
    h, w = picture.shape[:2]
    p = picture.copy()
    p[..., :3] *= p[..., 3:]
    p = cv2.resize(p, (max(2, round(w / ratio)), max(2, round(h / ratio))), interpolation=cv2.INTER_AREA)
    p[..., :3] /= np.maximum(p[..., 3:], 1e-4)
    return p


def _nose_mask(b: CR.Bound, w: int, h: int) -> np.ndarray:
    """(h, w) on the skin picture: 1 on the nose and right under it, 0 from a little above the upper lip on."""
    size = np.float32((w, h))
    nose, lip = b.uv[b.nose] * size, b.uv[b.up] * size
    wide = float(np.ptp(lip[:, 0]))
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(nose.round().astype(np.int32)), 1)
    k = max(3, int(.1 * wide)) | 1
    m = cv2.distanceTransform(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), cv2.DIST_L2, 5)
    order = np.argsort(lip[:, 0])
    line = np.interp(np.arange(w), lip[order, 0], lip[order, 1])[None] - np.arange(h)[:, None]
    return (CR._step(m / (.05 * wide)) * CR._step((line - .045 * wide) / (.065 * wide))).astype(np.float32)


class Painter:
    def __init__(self, b: CR.Bound, device, supersample: int = 2, teeth: bool = True):
        self.b, self.device, self.ss = b, torch.device(device), max(1, int(supersample))
        c = b.creature
        self.with_teeth = bool(teeth) and c.mouth is not None
        to = self._to
        self.tri, self.uv, self.near = to(b.draw_tri), to(b.draw_uv), to(np.flatnonzero(b.near))
        self.lips = to(np.r_[b.up, b.lo])
        h, w = c.skin.shape[:2]
        near = cv2.dilate((c.skin[..., 3] > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
        xy = np.clip((b.draw_uv * (w, h)).astype(int), 0, (w - 1, h - 1))
        seen = near[xy[:, 1], xy[:, 0]] > 0
        self.seen = np.unique(b.draw_tri[seen[b.draw_tri].any(1)])                # vertices that can show
        if not len(self.seen):
            raise CR.CreatureError("bad_file", "the outline of this creature is empty.")
        self._made: Dict[str, Tuple[float, torch.Tensor]] = {}
        self.still = None if b.deep or len(b.nose) <= 3 else self._to(_nose_mask(b, w, h))[None, None]
        self.budget = 1 << 21

    def _to(self, a, kind=None):
        t = torch.from_numpy(np.ascontiguousarray(a)).to(self.device)
        return t if kind is None else t.to(kind)

    def _picture(self, name: str, ratio: float) -> torch.Tensor:
        """(1, 4, h, w), kept while the scale stays the same within 10 %."""
        have = self._made.get(name)
        if have is None or not 0.9 < ratio / have[0] < 1.1:
            pic = _fit(getattr(self.b.creature, name), ratio)
            have = self._made[name] = (ratio, self._to(pic).permute(2, 0, 1)[None])
        return have[1]

    @staticmethod
    def _sample(pic, xy, mode):
        """pic (1, C, h, w) at xy (n, 2) 0..1 -> (n, C)."""
        o = F.grid_sample(pic, (xy * 2 - 1)[None, None], mode=mode, padding_mode="border", align_corners=False)
        return o[0, :, 0].T.clamp(0, 1)

    def window(self, m: List[Moment], cam: CR.Camera, size) -> Optional[Tuple[int, int, int, int]]:
        p = np.concatenate([cam.project(x.v[self.seen]) for x in m])
        lo, hi = np.floor(p.min(0)).astype(int) - 2, np.ceil(p.max(0)).astype(int) + 3
        x0, y0, x1, y1 = max(0, lo[0]), max(0, lo[1]), min(size[0], hi[0]), min(size[1], hi[1])
        return (int(x0), int(y0), int(x1), int(y1)) if x1 > x0 and y1 > y0 else None

    def _once(self, m: Moment, cam: CR.Camera, box):
        """(colour x alpha (h, w, 3), alpha (h, w)) of one moment."""
        ss, b, dev = self.ss, self.b, self.device
        x0, y0, x1, y1 = box
        h, w = (y1 - y0) * ss, (x1 - x0) * ss
        q = cam.project(m.v)
        v, xy = self._to(m.v), self._to(q) * ss
        z, tri = v[:, 2], self.tri
        d1, d2 = xy[tri[:, 1]] - xy[tri[:, 0]], xy[tri[:, 2]] - xy[tri[:, 0]]
        area = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        front = area * torch.sign(area[self.near].sum()) > 0
        keep = tri[front & (z[tri].amin(1) < z[self.lips].mean() + b.depth * b.eye)]     # not the far side of the head
        key = _rasterize(xy, z, keep, x0 * ss, y0 * ss, w, h, self.budget)
        pix = torch.nonzero(key != _EMPTY).squeeze(1)
        t = keep[key[pix] & 0xFFFFFFFF]
        e = _edges(xy[t], pix % w + x0 * ss + .5, torch.div(pix, w, rounding_mode="floor") + y0 * ss + .5)
        e = e / e.sum(1, keepdim=True)
        sh, sw = b.creature.skin.shape[:2]
        ratio = self._texel(q, sw, sh) / ss
        skin = self._picture("skin", ratio)
        out = torch.zeros(h * w, 4, device=dev)
        out[pix] = self._sample(skin, (self.uv[t] * e[..., None]).sum(1), "bicubic")
        if self.still is not None:      # a picture's nose stays one picture: the actor's nose tip would cut a line into the lip
            A = np.linalg.lstsq(np.c_[q[b.nose], np.ones(len(b.nose))], b.uv[b.nose], rcond=None)[0]
            at = torch.stack([(pix % w + .5) / ss + x0, torch.div(pix, w, rounding_mode="floor").add(.5) / ss + y0,
                              torch.ones_like(pix, dtype=torch.float32)], 1).float() @ self._to(A.astype(np.float32))
            part = self._sample(self.still, at, "bilinear")[:, 0]
            part = part * ((at > 0) & (at < 1)).all(1)
            i = torch.nonzero(part > 0).squeeze(1)
            if len(i):
                new, k = self._sample(skin, at[i], "bicubic"), part[i, None]
                out[pix[i]] = torch.cat([torch.lerp(out[pix[i], :3], new[:, :3], k), out[pix[i], 3:]], 1)
        last = key
        for _ in range(3 if b.deep else 0):     # hair and ears have soft ends: what lies behind them is seen through
            thin = pix[out[pix, 3] < .99]
            if not len(thin):
                break
            last = _rasterize(xy, z, keep, x0 * ss, y0 * ss, w, h, self.budget, last)
            under = last[thin]
            thin, under = thin[under != _EMPTY], under[under != _EMPTY]
            if not len(thin):
                break
            t = keep[under & 0xFFFFFFFF]
            e = _edges(xy[t], thin % w + x0 * ss + .5, torch.div(thin, w, rounding_mode="floor") + y0 * ss + .5)
            new = self._sample(skin, (self.uv[t] * (e / e.sum(1, keepdim=True))[..., None]).sum(1), "bicubic")
            a, c = out[thin, 3:], new[:, 3:] * (1 - out[thin, 3:])
            out[thin] = torch.cat([(out[thin, :3] * a + new[:, :3] * c) / (a + c).clamp_min(1e-6), a + c], 1)
        cover = torch.zeros(h * w, dtype=torch.bool, device=dev)
        cover[pix] = True
        flat = cover.view(h, w).to(torch.uint8).cpu().numpy()
        hole = np.zeros((h, w), np.uint8)
        fixed = lambda p: (((p - (x0, y0)) * ss - .5) * 16).round().astype(np.int32)               # noqa: E731
        if m.opening > .6 * m.px:
            cv2.fillPoly(hole, [fixed(np.r_[q[b.up], q[b.lo][::-1]])], 1, shift=4)
            if b.deep and hole.any():           # cheeks and neck behind a long snout are not seen through its open mouth
                i = np.flatnonzero((hole > 0) & (flat > 0))
                at = np.c_[(i % w + .5) / ss + x0, (i // w + .5) / ss + y0] @ m.axis
                line = (q[b.up] + q[b.lo]) @ m.axis / 2
                order = np.argsort(line)
                lips = np.interp(at, line[order], np.maximum(m.v[b.up, 2], m.v[b.lo, 2])[order])
                seen = m.v[keep.cpu().numpy()[(key.view(-1)[self._to(i)] & 0xFFFFFFFF).cpu().numpy()], 2].mean(1)
                flat.reshape(-1)[i[seen > lips + .10 * b.eye]] = 0
            hole &= 1 - flat
        # the nostrils: their inside faces away, the picture shows them; it moves there with the nose
        full = flat | hole
        lines, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid = cv2.drawContours(np.zeros_like(full), lines, -1, 1, -1)
        gap = np.flatnonzero((solid > 0) & (full == 0))
        if len(gap) and len(b.nose) > 3:
            A = np.linalg.lstsq(np.c_[q[b.nose], np.ones(len(b.nose))], b.uv[b.nose], rcond=None)[0]
            at = np.c_[(gap % w + .5) / ss + x0, (gap // w + .5) / ss + y0, np.ones(len(gap))] @ A
            out[self._to(gap)] = self._sample(skin, self._to(at.astype(np.float32)), "bicubic")
        i = np.flatnonzero(hole)
        if len(i):
            out[self._to(i)] = torch.cat([self._mouth(m, q, i, w, box, hole), torch.ones(len(i), 1, device=dev)], 1)
        out = torch.cat([out[:, :3] * out[:, 3:], out[:, 3:]], 1)
        small = F.avg_pool2d(out.T.reshape(1, 4, h, w), ss)[0]
        full[np.unravel_index(gap, full.shape)] = 0 if len(b.nose) <= 3 else 1
        inner = cv2.resize(full.astype(np.float32), (w // ss, h // ss), interpolation=cv2.INTER_AREA) > .99
        inner = cv2.erode(inner.astype(np.uint8), np.ones((3, 3), np.uint8))
        fade = CR._step(cv2.distanceTransform(inner, cv2.DIST_L2, 5) / max(FADE * m.px, 1.0)) if not inner.all() \
            else np.ones_like(inner, np.float32)
        small = small * self._to(fade.astype(np.float32))
        return small[:3].permute(1, 2, 0), small[3]

    def _texel(self, q, sw, sh) -> float:
        """Skin picture px per clip px, round the mouth."""
        i = np.r_[self.b.up, self.b.lo, self.b.nose]
        a, c = self.b.uv[i] * (sw, sh), q[i]
        return float(np.linalg.norm(a - a.mean(0)) / max(np.linalg.norm(c - c.mean(0)), 1e-6))

    def _mouth(self, m: Moment, q, i, w, box, hole) -> torch.Tensor:
        """Colour (n, 3) of the samples i of the opening: the mouth picture, its upper part at the same depth below the upper
        lip as on the picture, its lower part at the same height above the lower lip, so the jaw follows the plate."""
        b, ss, I = self.b, self.ss, self.b.creature.meta["inside"]
        dark = np.float32(I["dark"])
        if not self.with_teeth:
            return self._to(np.tile(dark, (len(i), 1)))
        x0, y0 = box[:2]
        p = np.c_[(i % w + .5) / ss + x0, (i // w + .5) / ss + y0]
        along, depth = p @ m.axis, p @ m.down
        up, low = q[b.up], q[b.lo]
        a = np.maximum(depth - np.interp(along, up @ m.axis, up @ m.down), 0) / m.px        # below the upper lip
        c = np.maximum(np.interp(along, low @ m.axis, low @ m.down) - depth, 0) / m.px      # above the lower lip
        g = np.maximum(a + c, 1e-3)
        place = (along - m.ends[0]) / max(float(m.ends[1] - m.ends[0]), 1e-6)
        k, eu, el = I["scale"], I["upper_edge"], I["lower_edge"]
        x = eu[0][0] + np.clip(place, 0, 1) * (eu[0][-1] - eu[0][0])
        yu = np.interp(x, *eu)
        G = np.maximum(np.interp(x, *el) - yu, 1e-3) / k                                    # the opening on the picture
        ru, rl = I["rows"]
        fit = np.minimum(1, G / (ru + rl))
        hu, hl = ru * fit, rl * fit
        t0, t1, t2, t3 = I["touch"]
        middle = CR._step((place - t0) / (t1 - t0)) * CR._step((t3 - place) / (t3 - t2))
        touching = 1 - float(CR._step((m.jaw + 1) / 9))
        grow = 1 + touching * middle * (np.clip(g / np.maximum(hu + hl, 1e-3), 1, 1.4) - 1)
        tu, tl = hu * grow, hl * grow
        between = hu + np.maximum(G - hu - hl, 0) * np.clip((a - tu) / np.maximum(g - tu - tl, 1e-3), 0, 1)
        d = np.where(a <= tu, a / grow, np.where(c <= tl, G - c / grow, between))
        d = np.minimum(np.maximum(d, 1.5), np.maximum(G - 1.5, .5))                         # not the lip on the picture
        ph, pw = b.creature.mouth.shape[:2]
        at = np.c_[x / pw, (yu + d * k) / ph].astype(np.float32)
        seen = self._sample(self._picture("mouth", k / (m.px * ss)), self._to(at), "bicubic").cpu().numpy()
        seen = dark + (seen[:, :3] - dark) * seen[:, 3:]
        seam = np.where(g < tu + tl + 6, 1 - .5 * (1 - np.clip(np.abs(tu - a) / 2.2, 0, 1)) * middle, 1)
        colour = dark + (seen * seam[:, None] - dark) * (I["dim"] + (1 - I["dim"]) * m.light)
        # the upper lip keeps the light out
        y, x = np.unravel_index(i, hole.shape)
        l, r, t, e = x.min(), x.max() + 1, y.min(), y.max() + 1
        pic = np.ones((e - t, r - l), np.uint8)
        cv2.polylines(pic, [(((up - (x0, y0)) * ss - .5 - (l, t)) * 16).round().astype(np.int32)], False, 0, 1, cv2.LINE_8, 4)
        near = cv2.distanceTransform(pic, cv2.DIST_L2, 3)[y - t, x - l] / ss / m.px
        return self._to((colour * (.60 + .40 * np.clip(near / 7, 0, 1))[:, None]).astype(np.float32))

    def draw(self, moments: List[Moment], cam: CR.Camera, size) -> Optional[Drawn]:
        """The mean of the moments (a short exposure). size (W, H). None: outside the picture."""
        box = self.window(moments, cam, size)
        if box is None:
            return None
        rgb = alpha = 0.0
        for m in moments:
            c, a = self._once(m, cam, box)
            rgb, alpha = rgb + c / len(moments), alpha + a / len(moments)
        alpha = torch.where(alpha < 1 / 512, torch.zeros_like(alpha), alpha).clamp(0, 1)
        rgb = (rgb / alpha.clamp_min(1e-4)[..., None]).clamp(0, 1)
        return Drawn(box[1], box[0], rgb, alpha, None, None, alpha)


@dataclass
class Result:
    """Per frame numbers of a creature run, for the report and the panel."""
    want: np.ndarray                            # (T, 29) px, nan = not drawn
    got: np.ndarray
    miss: np.ndarray                            # (T,) px, largest error at the creature's own lip columns
    folds: np.ndarray                           # (T, 2) triangles turned over by the lips, by the creature's shape alone
    pucker: np.ndarray
    plan: CR.Plan = None
    shut: np.ndarray = field(default=None)
    blank: set = field(default_factory=set)     # frames on which nothing of the creature can be seen

    def peaks(self) -> Dict[str, Optional[int]]:
        """Three frames worth a look: widest, shut, and the narrowest open mouth."""
        on = np.flatnonzero(np.isfinite(self.want[:, 0]))
        o = np.nan_to_num(self.want).max(1)
        shut = [int(t) for t in on if self.shut[t]]
        open_ = [t for t in on if not self.shut[t] and o[t] > .25 * o.max()]
        return {"widest": int(on[o[on].argmax()]) if len(on) and o.max() > 0 else None, "shut": shut[0] if shut else None,
                "narrowest": int(max(open_, key=lambda t: self.pucker[t])) if open_ else None}

    def lines(self) -> List[str]:
        on = np.isfinite(self.want[:, 0])
        if not on.any():
            return ["Creature: not drawn on any frame."]
        blank = sorted(self.blank)
        many = lambda x: ", ".join(map(str, x[:40])) + (f" and {len(x) - 40} more" if len(x) > 40 else "")      # noqa: E731
        w, g = self.want[on], self.got[on]
        mid = slice(8, 21)
        a, b = w[:, mid].mean(1), g[:, mid].mean(1)
        r = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 1e-3 and b.std() > 1e-3 else None
        shut = on & self.shut
        fold = np.flatnonzero(np.nan_to_num(self.folds[:, 0]) > 0)
        out = [f"WARNING: nothing of the creature can be seen on {len(blank)} of {int(on.sum())} frames ({many(blank)}): there the "
               "guide is the plain clip. The face is outside the picture, or the shape in the creature file is not usable."] if blank else []
        out += [f"Creature lips: largest error at its 29 lip columns {np.nanmax(self.miss):.2f} px; between them, near the "
               f"corners, up to {np.abs(w - g).max():.1f} px"
               + (f", correlation {r:.4f}" if r is not None else "") + ". The opening is carried, not how far the lips are "
               "pushed forward."]
        if shut.any():
            out.append(f"Closed frames: {int(shut.sum())}, largest opening drawn there {np.abs(self.got[shut]).max():.2f} px.")
        if self.plan.off:
            out.append("CHECK, creature_keys: the ends lie beside the mouth and were not used: frames " + many(self.plan.off)
                       + '. Written on a smaller or larger version of this clip? Add "width": its width in pixels.')
        if self.plan.narrow:
            out.append("CHECK, narrow mouth or right beside one, without a hand correction (may be drawn too wide): frames "
                       + many(self.plan.narrow))
        if self.plan.unsure:
            out.append(f"CHECK, teeth are seen but not whether they touch (drawn touching): frames {many(self.plan.unsure)}")
        if len(fold):
            out.append(f"Turned-over triangles near the mouth: up to {int(self.folds[fold, 0].max())} by the lip movement (frame "
                       f"{int(fold[self.folds[fold, 0].argmax()])} is the worst of {len(fold)}), up to "
                       f"{int(np.nanmax(self.folds[:, 1]))} by the creature's own shape. They are not drawn.")
        return out


def _whole(b: CR.Bound, inner, v: torch.Tensor, s: CR.Shape, R: np.ndarray) -> torch.Tensor:
    """The whole head model with the creature's shape: the skin of `s`, the inside of the mouth carried along with the lips."""
    out = v.clone()
    lips = np.r_[b.up, b.lo]
    move = torch.from_numpy((b.offset[lips].mean(0) @ R.T).astype(np.float32)).to(v.device)
    out[inner] = out[inner] + move
    out[b.ids_t.to(v.device)] = torch.from_numpy(s.v[:len(b.ids)].astype(np.float32)).to(v.device)
    return out


def _over(d: Drawn, p: Drawn) -> Drawn:
    """The creature `d` only where the part `p` is (with p's soft edge, opacity and what lies under it)."""
    h, w = p.alpha.shape
    rgb, a = p.rgb.new_zeros(h, w, 3), p.alpha.new_zeros(h, w)
    y0, x0 = max(d.y0, p.y0), max(d.x0, p.x0)
    y1, x1 = min(d.y0 + d.alpha.shape[0], p.y0 + h), min(d.x0 + d.alpha.shape[1], p.x0 + w)
    if y1 > y0 and x1 > x0:
        to, fr = (slice(y0 - p.y0, y1 - p.y0), slice(x0 - p.x0, x1 - p.x0)), (slice(y0 - d.y0, y1 - d.y0), slice(x0 - d.x0, x1 - d.x0))
        rgb[to], a[to] = d.rgb[fr], d.alpha[fr]
    a = a * p.alpha
    return p._replace(rgb=rgb, alpha=a, mask=a if p.fill_alpha is None else 1 - (1 - p.fill_alpha) * (1 - a))


def _teeth_gap(head, v: np.ndarray, cam: CR.Camera, s: float) -> float:
    """Reference px between the rows of teeth of the head model in front, -1 = touching."""
    up, lo = (np.flatnonzero(head.group(g) & (np.abs(head.template.numpy()[:, 0]) < .012)) for g in
              ("upper_teeth_and_gums", "lower_teeth_and_gums"))
    if not len(up) or not len(lo):
        return -1.0
    n = CR._down((cam.project(v[CR.UPPER]) + cam.project(v[CR.LOWER])) / 2)
    gap = float(np.percentile(cam.project(v[lo]) @ n, 1) - np.percentile(cam.project(v[up]) @ n, 99)) / s
    return gap if gap > 1 else -1.0


def run(fit, head, mo, creature: CR.Creature, device, frame_at: Callable[[int], np.ndarray], *, keys: str = "",
        strength: float = 1.0, adjust: Optional[Dict[str, float]] = None, teeth: bool = True, jaw: Optional[str] = None,
        mode: str = OUTLINE, style: Optional[Style] = None, near: float = 0.0, closed_teeth: bool = False, opacity: float = 1.0,
        late=None, late_mo=None, supersample: int = 2, camera: Optional[CR.Camera] = None, size=None,
        check=lambda: None) -> Tuple[Result, Callable[..., Iterator[Tuple[int, Optional[Drawn]]]]]:
    """(numbers, drawings). drawings(todo=None) yields (frame number, Drawn or None) one frame at a time, all drawn frames or
    those in `todo` (to go on after a full GPU); blend them with draw.blend. The numbers are filled in while drawing.

    mode: OUTLINE, or with `style` PART (the creature only where that part is) or SHAPE (the part in the look of the style on
    the creature's shape). late, late_mo: from engine.late_frames / late_mouth, a mouth that comes a little later.
    frame_at(t) -> (H, W, 3) float 0..1. camera / size: only when the pictures are not those the fit was made on (a crop)."""
    from .engine import head_vertices

    W, H = size or fit.size
    cam = camera or CR.Camera(fit.focal, fit.focal, W / 2, H / 2)
    b = CR.Bound(creature, head, fit.identity, strength, adjust)
    b.ids_t = torch.from_numpy(b.ids)
    T, rot = fit.frames, mo.pose.rot.cpu().numpy()
    hand = CR.parse_keys(keys, T, W)
    is_open = np.nan_to_num(mo.openness, nan=0.0) >= .5
    lost = mo.estimated & ~fit.seen
    if lost.any():                              # a frame drawn from its neighbours: open when its mesh is open
        is_open = is_open | (lost & (_estimated_open(fit, head, mo, cam, lost) > 0))
    shape = lambda t, v, k: b.shape(v.cpu().numpy(), rot[t], cam, bool(is_open[t]), k.get(t))      # noqa: E731
    opening, pucker, px = (np.full(T, np.nan) for _ in range(3))
    inside: List[Optional[CR.Inside]] = [None] * T
    nose = np.flatnonzero(head.group("nose_region"))
    gap, off = np.full(T, -1.0), []
    for t, v in head_vertices(fit, head, mo, device):
        check()
        if is_open[t] and "ends" in hand.get(t, ()) and not CR.ends_on_mouth(v.cpu().numpy(), cam, hand[t]["ends"]):
            hand[t] = {k: x for k, x in hand[t].items() if k != "ends"}
            off.append(t)
        s = shape(t, v, hand)
        opening[t], pucker[t], px[t] = s.opening, s.pucker, s.px
        if jaw == JAW_MODEL and is_open[t]:
            gap[t] = _teeth_gap(head, v.cpu().numpy(), cam, s.px)
        if fit.seen[t]:
            inside[t] = CR.look_inside(np.asarray(frame_at(t))[..., :3], v.cpu().numpy(), cam, s.px, bool(is_open[t]), nose)
    p = CR.plan(is_open, mo.drawn, opening, np.nan_to_num(pucker), px, inside, hand, fit.info.get("cuts", ()))
    p.off = off
    if jaw is not None:                         # the clip is not asked; a hand correction still counts
        by_hand = [t for t, k in p.keys.items() if "jaw" in k]
        p.jaw[~np.isin(np.arange(T), by_hand)] = -1.0
        if jaw == JAW_MODEL:
            p.jaw = np.where(np.isin(np.arange(T), by_hand), p.jaw, gap)
    if jaw is not None or not teeth or mode == SHAPE:
        p.unsure = []
    res = Result(np.full((T, 29), np.nan), np.full((T, 29), np.nan), np.full(T, np.nan), np.full((T, 2), np.nan), pucker, p, mo.drawn & ~is_open)
    mouths: List[Optional[CR.Mouth]] = [None] * T
    light, rows, blur, first = p.light, p.jaw, p.blur, mo
    if late is not None:                        # everything read on the clip moves to the frame that shows it
        plate = [None] * T
        for t, v in head_vertices(fit, head, mo, device):
            check()
            s = b.shape(v.cpu().numpy(), rot[t], cam, bool(is_open[t]), p.keys.get(t), rounds=0)
            plate[t] = CR.Mouth(s.rel, s.want / s.px, s.pucker)
        light, rows, blur = (np.array(a) for a in (light, rows, blur))
        shut, shot = np.zeros(T, bool), CR.shots(T, fit.info.get("cuts", ()))
        for t in np.flatnonzero(mo.drawn):
            mouths[t] = CR.mix_mouths([(w, plate[s]) for s, w in late[t]])
            w = {s: max(x, 0) * float(plate[s].want.max()) for s, x in late[t]}
            total = sum(w.values())
            if total > 0:
                light[t], rows[t] = (sum(x * a[s] for s, x in w.items()) / total for a in (p.light, p.jaw))
            blur[t] = p.blur[max(late[t], key=lambda q: q[1])[0]] and 0 < t < T - 1 and mo.drawn[t - 1:t + 2].all() \
                and shot[t - 1] == shot[t + 1]
            shut[t] = mouths[t].want.max() <= 0
        res.shut, first = shut, late_mo
        res.pucker = np.array([np.nan if m is None else m.pucker for m in mouths])

    def drawings(todo=None, device=device):
        painter = Painter(b, device, supersample, teeth) if mode != SHAPE else None
        scene = Scene(head, style, device) if mode != OUTLINE else None
        inner = torch.from_numpy(np.flatnonzero(head.group("mouth_sock", "teeth", "gums", "tongue"))).to(device)
        whole: Dict[int, torch.Tensor] = {}
        kept: Dict[int, Moment] = {}
        mine = mo.drawn if todo is None else mo.drawn & np.isin(np.arange(T), list(todo))
        need = mine.copy()
        slow = blur & (mode != SHAPE)
        for t in np.flatnonzero(mine & slow):
            need[t - 1:t + 2] = True

        def paint(t):
            d = creature_at(t) if painter is not None else None
            if painter is not None and (d is None or float(d.mask.max()) < .02):
                res.blank.add(int(t))
            if painter is not None and d is None:
                whole.pop(t, None)
                return None
            if scene is not None:
                q = scene.draw(torch.from_numpy(np.asarray(frame_at(t))), whole.pop(t), cam.fx, (cam.cx, cam.cy),
                               float(fit.face_px[t]), near, check)
                if d is None and style.opacity > 0 and (q is None or float(q.alpha.max()) < .02 * style.opacity):
                    res.blank.add(int(t))
                return q if d is None or q is None else _over(d, q)
            if d is None or opacity >= 1:
                return d
            return d._replace(alpha=d.alpha * opacity, mask=d.mask * opacity)

        def creature_at(t):
            m = kept[t]
            if not slow[t]:
                return painter.draw([m], cam, (W, H))
            near = [m if w == 0 else m.mix(kept[t - 1 if w < 0 else t + 1], abs(w)) for w in EXPOSURE]
            return painter.draw(near, cam, (W, H))
        wait = None
        for t, v in head_vertices(fit, head, replace(first, drawn=need), device, closed_teeth=closed_teeth):
            check()
            s = shape(t, v, p.keys) if late is None else b.shape(v.cpu().numpy(), rot[t], cam, True, given=mouths[t])
            if scene is not None and mine[t]:
                whole[t] = _whole(b, inner, v, s, b.head_rotation(rot[t]))
            res.want[t], res.got[t], res.miss[t], res.folds[t] = s.want, s.got, s.miss, (s.folds, s.own_folds)
            kept[t] = moment(s, light[t], rows[t])
            if wait is not None:
                yield wait, paint(wait)
                wait = None
            if mine[t]:
                if slow[t]:
                    wait = t
                else:
                    yield t, paint(t)
            for old in [k for k in kept if k < t - 1]:
                del kept[old]
    return res, drawings


def _estimated_open(fit, head, mo, cam, which) -> np.ndarray:
    """(T,) px opening of the mesh in the middle of the mouth on the frames `which`, less what counts as closed."""
    from .engine import head_vertices
    from .lips import SEAL_FLOOR

    out = np.zeros(len(which))
    for t, v in head_vertices(fit, head, replace(mo, drawn=which), "cpu"):
        x = v.numpy()
        a, b = cam.project(x[CR.UPPER]), cam.project(x[CR.LOWER])
        out[t] = ((b - a) * CR._down((a + b) / 2)).sum(1)[8:21].mean() - fit.face_px[t] * SEAL_FLOOR / 100
    return out
