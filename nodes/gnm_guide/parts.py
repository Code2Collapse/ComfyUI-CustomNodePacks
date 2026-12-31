"""Which vertices of the GNM head make up each part the node can draw, and the colours of each look.

Colour tables PORTED FROM: ComfyUI-MFM mfm_render.py `REGION_COLORS`, and the neck and jaw cuts of `select_triangle_ids`
(https://github.com/alisson-anjos/ComfyUI-MFM, commit 342f8514b977938a80e21ffb2bbe223c2c9d0759, Apache-2.0).
Changes: studio / clay / grey palettes are new; the parts and their smooth outlines are new.
"""
from __future__ import annotations

import re

import numpy as np

from .head import HeadModel

MOUTH = "mouth (lips, teeth, tongue)"
LIPS = "lips only"
LOWER = "lower face (nose tip to chin)"
JAW = "jaw + chin"
NOSE = "nose"
EYES = "eyes"
BROWS = "brows"
UPPER = "upper face"
FACE = "whole face"
HEAD = "full head"
NECK = "head + neck"
CUSTOM = "custom (vertex groups)"
PARTS = (MOUTH, LIPS, LOWER, JAW, NOSE, EYES, BROWS, UPPER, FACE, HEAD, NECK, CUSTOM)

LOOKS = ("studio", "clay", "grey", "normals", "depth", "region colours", "wireframe")

INNER_MOUTH = ("mouth_sock", "teeth", "gums", "tongue")
BROW_GROUPS = ("left_brow_region", "middle_brow_region", "right_brow_region")


def _neck_cut(v: np.ndarray) -> np.ndarray:
    """Metres above a plane that leaves the neck out (MFM's "head" cut); > 0 = kept."""
    return v[:, 1] - (0.176 + 0.28 * np.maximum(0.0, 0.015 - v[:, 2]))


def _jaw_line(v: np.ndarray) -> np.ndarray:
    """Metres above the jaw line (MFM's "jaw" cut)."""
    return v[:, 1] - (0.180 + 0.6 * np.clip(0.10 - v[:, 2], 0.0, 0.08))


def spread(m: HeadModel, x: np.ndarray, rounds: int) -> np.ndarray:
    """x (V,) or (V, k) averaged with its neighbours on the mesh, `rounds` times."""
    f = m.quads if m.quads is not None and len(m.quads) else m.triangles.numpy()        # quads: no diagonals, no bias
    a, b = f.reshape(-1), np.roll(f, -1, axis=1).reshape(-1)
    n = 1.0 + 2 * np.bincount(a, minlength=m.num_vertices)
    x = np.asarray(x, np.float64)
    for _ in range(rounds):
        s = x.copy()
        np.add.at(s, a, x[b])
        np.add.at(s, b, x[a])
        x = s / (n if x.ndim == 1 else n[:, None])
    return x


def _soft_min(*f) -> np.ndarray:
    """Minimum with corners rounded at about 4 mm."""
    f = np.stack(f)
    k = 0.004
    lo = f.min(0)
    return lo - k * np.log(np.exp(-(f - lo) / k).sum(0)) + k * np.log(len(f)) * (lo > 10 * k)


def part_field(m: HeadModel, part: str, custom: str = "") -> np.ndarray:
    """(V,) float32, interpolated over the triangles: > 0 inside the part. The outline is therefore a smooth line across
    the triangles, not a saw-tooth of whole ones. The clear outer eye shells are never drawn (solid_triangles)."""
    v = m.template.numpy().astype(np.float64)
    y, z = v[:, 1], v[:, 2]
    outer = m.group("skin_exterior") & ~m.group("eye_sockets")
    inner = m.group(*INNER_MOUTH)
    eyes = m.group("eye_interiors", "scleras", "irises", "pupils", "eye_sockets")

    def area(mask, rounds=2):                   # vertex groups -> metres-like field, 0 on the outline
        return (spread(m, mask.astype(np.float64), rounds) - 0.5) * 0.01

    def add(f, *solid):                         # parts inside the head: all or nothing
        for s in solid:
            f = np.where(s, 0.005, f)
        return f
    lips = area(m.group("upper_lip", "lower_lip", *INNER_MOUTH), 4)
    front = np.where(outer, _soft_min(_jaw_line(v), z - 0.045), -0.01)
    if part == MOUTH:
        f = add(lips, inner)
    elif part == LIPS:
        f = np.where(inner, -0.005, lips)
    elif part == LOWER:
        f = add(np.where(outer, _soft_min(front, 0.265 - y), -0.01), inner)
    elif part == JAW:
        f = np.where(outer, _soft_min(front, 0.221 - y), -0.01)
    elif part == NOSE:
        f = area(m.group("nose_region"))
    elif part == EYES:
        f = add(area(m.group("left_orbital_region", "right_orbital_region") | eyes), eyes)
    elif part == BROWS:
        f = area(m.group(*BROW_GROUPS))
    elif part == UPPER:
        f = add(np.where(outer, np.minimum(area(m.group("hockey_mask") | eyes), y - 0.285), -0.01), eyes)
    elif part == FACE:
        f = add(area(m.group("hockey_mask", "upper_lip", "lower_lip") | inner | eyes), inner, eyes)
    elif part == HEAD:
        f = _neck_cut(v)
    elif part == NECK:
        f = np.full(len(v), 0.01)
    elif part == CUSTOM:
        names = [n.strip() for n in re.split(r"[,;\n]+", custom or "") if n.strip()]
        bad = [n for n in names if n not in m.groups]
        if bad or not names:
            raise ValueError(("Face Guide GNM: unknown vertex group " + ", ".join(repr(b) for b in bad)
                              if bad else "Face Guide GNM: part is 'custom' but custom_groups is empty")
                             + ". Valid names: " + ", ".join(sorted(m.group_names)))
        f = area(m.group(*names), 1)
    else:
        raise ValueError(f"Face Guide GNM: unknown part {part!r}")
    return f.astype(np.float32)


def solid_triangles(m: HeadModel) -> np.ndarray:
    """Triangle ids that can hide others: all but the clear outer eye shells."""
    shell = m.group("eye_exteriors")
    return np.flatnonzero(~shell[m.triangles.numpy()].any(1))


# Linear RGB. Studio: neutral skin with lips, teeth and mouth cavity clearly apart, so a video model can read them.
STUDIO = ((0.44, 0.30, 0.24), (
    ("left_brow_region", (0.26, 0.17, 0.13)), ("right_brow_region", (0.26, 0.17, 0.13)),
    ("upper_lip", (0.42, 0.13, 0.12)), ("lower_lip", (0.42, 0.13, 0.12)),
    ("scleras", (0.80, 0.80, 0.78)), ("irises", (0.10, 0.07, 0.05)), ("pupils", (0.005, 0.005, 0.005)),
    ("mouth_sock", (0.045, 0.012, 0.012)), ("gums", (0.30, 0.09, 0.09)), ("tongue", (0.40, 0.13, 0.13)),
    ("teeth", (0.66, 0.63, 0.55))))
CLAY = ((0.50, 0.24, 0.14), ())
GREY = ((0.45, 0.45, 0.45), ())
WIRE = ((0.05, 0.06, 0.07), (("mouth_sock", (0.0, 0.0, 0.0)),))
REGIONS = ((0.45, 0.45, 0.50), (
    ("forehead_region", (0.55, 0.45, 0.80)), ("nose_region", (0.85, 0.55, 0.25)),
    ("left_cheek_region", (0.30, 0.70, 0.45)), ("right_cheek_region", (0.20, 0.55, 0.70)),
    ("chin_region", (0.75, 0.70, 0.30)), ("upper_lip_region", (0.80, 0.35, 0.40)),
    ("lower_lip_region", (0.70, 0.25, 0.35)), ("left_orbital_region", (0.35, 0.45, 0.85)),
    ("right_orbital_region", (0.25, 0.65, 0.85)), ("left_brow_region", (0.15, 0.20, 0.45)),
    ("right_brow_region", (0.15, 0.20, 0.45)), ("ears", (0.65, 0.50, 0.60)),
    ("upper_lip", (0.90, 0.10, 0.15)), ("lower_lip", (0.65, 0.05, 0.40)), ("scleras", (0.92, 0.94, 0.98)),
    ("irises", (0.10, 0.35, 0.20)), ("pupils", (0.005, 0.005, 0.005)), ("mouth_sock", (0.05, 0.03, 0.04)),
    ("gums", (0.60, 0.25, 0.30)), ("tongue", (0.80, 0.30, 0.35)), ("teeth", (0.90, 0.90, 0.88))))
PALETTES = {"studio": STUDIO, "clay": CLAY, "grey": GREY, "region colours": REGIONS, "wireframe": WIRE}


def vertex_colours(m: HeadModel, look: str) -> np.ndarray:
    base, table = PALETTES.get(look, GREY)
    col = np.tile(np.array(base, np.float32), (m.num_vertices, 1))
    for name, rgb in table:
        col[m.group(name)] = rgb
    if look == "studio":                        # brows fade into the skin instead of ending in hard blocks
        skin = m.group("skin_exterior") & ~m.group("upper_lip", "lower_lip", "eye_sockets")
        col[skin] = spread(m, np.where(skin[:, None], col, np.array(base)), 8)[skin].astype(np.float32)
    return col


def wire_edges(m: HeadModel) -> np.ndarray:
    """(F, 3) bool: edge opposite corner k is a real mesh line (a quad's diagonal is not)."""
    tri = m.triangles.numpy()
    if m.quads is None or not len(m.quads):
        return np.ones((len(tri), 3), bool)
    V = m.num_vertices
    key = lambda a, b: np.minimum(a, b) * V + np.maximum(a, b)      # noqa: E731
    q = m.quads
    real = np.unique(np.concatenate([key(q[:, i], q[:, (i + 1) % 4]) for i in range(4)]))
    return np.stack([np.isin(key(tri[:, (k + 1) % 3], tri[:, (k + 2) % 3]), real) for k in range(3)], 1)
