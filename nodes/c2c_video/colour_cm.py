"""Colour management for Load / Save Video (C2C) - L9.53 (owner 2026-10-25 / 26).

What colour space a file is in (Nuke / OCIO methods, the most reliable source first) and the transform Load applies
while decoding, recorded in ``video_info`` so Save can reverse exactly that. The owner's rules:

- the working default is sRGB display; a source that is already Rec.709 / sRGB stays as it is;
- scene-referred sources (log, linear, wide gamut) go through the config's tone-mapped VIEW (ACES 2.0 SDR in the
  built-in config - what Nuke's viewer shows), so the frames stay in 0-1 for the models;
- an EXR with no colour metadata is the config's scene_linear role (Nuke's working space and default Write);
- a movie / integer image with no colour tags is display (no conversion, and the record says so).

Detection order: sidecar > EXR ``acesImageContainer`` / ``colorInteropID`` (ASWF Color Interop Forum) > EXR
chromaticities > DPX transfer / image header > movie colour tags > the type default above. OCIO file rules are only a
suggestion. Camera vendor keys are not read yet (UNVERIFIED which keys PyAV exposes). Design:
docs/LOAD_SAVE_VIDEO_CM_DESIGN.md. Kill switch: C2C_VIDEO_CM=off.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

import numpy as np

from . import save_ocio as SO

KILL_SWITCH = "C2C_VIDEO_CM"
CS_OFF = "off (as before)"          # the Python default: saved workflows and API prompts without the input keep it
CS_AUTO = "auto (detect)"
WORK_DEFAULT = "sRGB display (keep Rec.709 / sRGB)"
WORK_PRESERVE = "preserve source"
INFO_KEY = "c2c_colour"
FILE_TAGS_KEY = "c2c_file_tags"      # L9.680: what a movie says it is, kept when Load's colour management is off
SRGB_DISPLAY = "sRGB - Display"

# Rec.709 / sRGB encodings the owner keeps as they are ("if its already rec709 or srgb, leave it be")
_KEEP_IDS = frozenset({"srgb_rec709_display", "g24_rec709_display", "g22_rec709_display", "srgb_rec709_scene",
                       "g22_rec709_scene", "ocio:g24_rec709_scene", "ocio:itu709_rec709_scene"})

# movie colour tags (probe names) -> ASWF interop ID; partial / unspecified tags are handled in _from_tags
_TAG_IDS = {
    ("bt709", "bt709"): "g24_rec709_display", ("bt709", "smpte170m"): "g24_rec709_display",
    ("bt709", "srgb"): "srgb_rec709_display", ("bt709", "gamma22"): "g22_rec709_display",
    ("bt709", "linear"): "lin_rec709_scene",
    ("bt2020", "pq"): "pq_rec2020_display", ("bt2020", "hlg"): "hlg_rec2020_display",
    ("bt2020", "linear"): "lin_rec2020_scene",
    ("smpte432", "srgb"): "srgb_p3d65_display", ("smpte432", "pq"): "pq_p3d65_display",
    ("smpte432", "linear"): "lin_p3d65_scene",
}
_SD_PRIMARIES = ("smpte170m", "bt470bg", "bt470m")

# EXR chromaticities (Rx Ry Gx Gy Bx By Wx Wy) of linear spaces -> interop ID (OpenEXR: linear by definition)
_CHROMA_IDS = (
    ((0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.077, 0.32168, 0.33767), "lin_ap0_scene"),
    ((0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767), "lin_ap1_scene"),
    ((0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290), "lin_rec709_scene"),
    ((0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3127, 0.3290), "lin_p3d65_scene"),
    ((0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290), "lin_rec2020_scene"),
)

_FLOAT_EXT = (".exr", ".hdr")


def disabled() -> bool:
    return os.environ.get(KILL_SWITCH, "").strip().lower() in ("0", "off", "false", "no")


def config():
    """The active OCIO config (``$OCIO``, else the built-in studio config), or None without PyOpenColorIO."""
    return SO._CFG if SO._load_ocio() else None


def config_source() -> str:
    SO._load_ocio()
    return SO._CFG_SOURCE or "built-in"


def display_view(cfg, display: str) -> tuple[str, str | None]:
    """(view, note) for a display: the C2C setting's view when this config has it there, else the config's default."""
    want = SO._setting(SO.SETTING_VIEW, "")
    try:
        views = list(cfg.getViews(display))
    except Exception:  # noqa: BLE001
        views = []
    if want and want in views:
        return want, None
    default = cfg.getDefaultView(display)
    return default, (f"the view {want!r} (C2C setting) is not in this config for {display}: using {default!r}"
                     if want else None)


TARGET_OCIO = (2, 6)


def ocio_version_note() -> str | None:
    """L9.58: a one-line note on an OpenColorIO older than the version C2C targets (2.6) - it keeps working."""
    try:
        import PyOpenColorIO as ocio  # type: ignore[import-not-found]
        v = tuple(int(x) for x in str(ocio.__version__).split(".")[:2])
    except Exception:  # noqa: BLE001
        return None
    if v >= TARGET_OCIO:
        return None
    return (f"OpenColorIO {ocio.__version__} works; C2C targets 2.6 (built-in ACES 2.1 config) - "
            "pip install -U opencolorio")


def colorspace_in_choices() -> list[str]:
    return [CS_OFF, CS_AUTO] + SO.colorspace_choices()


def working_choices() -> list[str]:
    return [WORK_DEFAULT, WORK_PRESERVE] + SO.colorspace_choices()


# L9.177 (owner 2026-11-10: "a Rec.709 MOV from Nuke is not detected"): only the OCIO 2.5 v4 built-in configs carry
# ASWF interop IDs. Every other config - our own "studio / cg ACES 1.3" built-in choices, the OCIO 2.1-2.4 built-ins,
# Nuke's nuke-default, ACES 1.x studio configs - found NONE of the movie-tag spaces, so auto said "unknown" for every
# file (measured: docs/evidence/L9.177). The same spaces under the names / aliases those configs use, most specific
# first (each checked against the built-in configs of OCIO 2.5.2; the bare Nuke names are nuke-default's).
_ID_NAMES: dict[str, tuple[str, ...]] = {
    "g24_rec709_display": ("Rec.1886 Rec.709 - Display", "rec1886_rec709_display", "Gamma 2.4 Encoded Rec.709",
                           "Gamma 2.4 Rec.709 - Texture", "g24_rec709", "rec709_display", "Utility - Rec.709 - Display",
                           "Gamma2.4", "BT1886", "rec709"),
    "g24_rec709_scene": ("Gamma 2.4 Encoded Rec.709", "Gamma 2.4 Rec.709 - Texture", "g24_rec709", "rec709_display",
                         "Utility - Rec.709 - Display", "Gamma2.4"),
    "itu709_rec709_scene": ("Camera Rec.709", "camera_rec709", "Utility - Rec.709 - Camera", "rec709"),
    "srgb_rec709_display": ("sRGB - Display", "srgb_display", "sRGB Encoded Rec.709 (sRGB)", "sRGB - Texture",
                            "srgb_texture", "Utility - sRGB - Texture", "sRGB", "srgb"),
    "srgb_rec709_scene": ("sRGB Encoded Rec.709 (sRGB)", "srgb_encoded_rec709_srgb", "sRGB - Texture", "srgb_texture",
                          "Utility - sRGB - Texture", "sRGB", "srgb"),
    "g22_rec709_display": ("Gamma 2.2 Rec.709 - Display", "Gamma 2.2 Encoded Rec.709", "Gamma 2.2 Rec.709 - Texture",
                           "g22_rec709", "Gamma2.2"),
    "g22_rec709_scene": ("Gamma 2.2 Encoded Rec.709", "Gamma 2.2 Rec.709 - Texture", "g22_rec709", "Gamma2.2"),
    "lin_rec709_scene": ("Linear Rec.709 (sRGB)", "lin_rec709", "lin_srgb", "Utility - Linear - Rec.709",
                         "Utility - Linear - sRGB", "linear"),
    "lin_rec2020_scene": ("Linear Rec.2020", "lin_rec2020", "Utility - Linear - Rec.2020"),
    "lin_p3d65_scene": ("Linear P3-D65", "lin_p3d65", "Utility - Linear - P3-D65"),
    "lin_ap1_scene": ("ACEScg", "lin_ap1", "ACES - ACEScg"),
    "lin_ap0_scene": ("ACES2065-1", "aces2065_1", "lin_ap0", "ACES - ACES2065-1"),
    "pq_rec2020_display": ("Rec.2100-PQ - Display", "rec2100_pq_display"),
    "hlg_rec2020_display": ("Rec.2100-HLG - Display", "rec2100_hlg_display"),
    "srgb_p3d65_display": ("Display P3 - Display", "displayp3_display", "sRGB Encoded P3-D65", "srgb_p3d65",
                           "sRGB Encoded P3-D65 - Texture"),
    "pq_p3d65_display": ("ST2084-P3-D65 - Display", "st2084_p3d65_display"),
}
_RESOLVED: dict = {}                 # (id(cfg), cache id, key) -> name or None: lookups run on every load
_REFERENCE = []                      # [the latest built-in config] for OCIO's numeric identification


def _direct(cfg, s: str) -> str | None:
    tries = [s]
    if ":" in s:
        tries.append(s.split(":", 1)[1])
    else:
        tries.append("ocio:" + s)
    for t in tries:
        cs = cfg.getColorSpace(t)
        if cs is not None:
            return cs.getName()
    return None


def _identify(cfg, iid: str) -> str | None:
    """OCIO's own numeric match (Config.IdentifyBuiltinColorSpace, OCIO 2.3+): the space of ``cfg`` whose transform
    equals the built-in config's space for ``iid``. Needs the interchange roles every ACES / ASWF config has; a config
    without them (nuke-default) raises, and the name table above is all there is."""
    try:
        import PyOpenColorIO as ocio  # type: ignore[import-not-found]
        if not _REFERENCE:
            _REFERENCE.append(ocio.Config.CreateFromFile("ocio://studio-config-latest"))
        ref = _REFERENCE[0]
        if ref is cfg:
            return None
        ref_name = _direct(ref, iid) or next((n for n in (_direct(ref, c) for c in _ID_NAMES.get(iid, ())) if n),
                                             None)
        if not ref_name:
            return None
        found = ocio.Config.IdentifyBuiltinColorSpace(cfg, ref, ref_name)
        return found or None
    except Exception:  # noqa: BLE001 - no interchange roles / an old OCIO: not identifiable numerically
        return None


def resolve(cfg, name_or_id: str | None) -> str | None:
    """A colour-space name, alias or interop ID -> the config's name. ASWF rule: the full ID, then without its
    leftmost namespace; the built-in config namespaces its own IDs ("ocio:arrilogc3_awg3_scene"). A config without
    interop IDs (L9.177): the names that space has in the ASWF / ACES 1.x / Nuke configs, then OCIO's numeric match."""
    if cfg is None or not name_or_id:
        return None
    s = str(name_or_id).strip()
    found = _direct(cfg, s)
    if found:
        return found
    iid = s.split(":", 1)[1] if ":" in s else s
    if iid not in _ID_NAMES:
        return None
    try:
        cache_id = cfg.getCacheID()          # a reloaded config may reuse a freed object's id()
    except Exception:  # noqa: BLE001
        cache_id = ""
    key = (id(cfg), cache_id, iid)
    if key not in _RESOLVED:
        hit = next((n for n in (_direct(cfg, c) for c in _ID_NAMES[iid]) if n), None)
        _RESOLVED[key] = hit or _identify(cfg, iid)
    return _RESOLVED[key]


def interop_id(cfg, name: str | None) -> str | None:
    """The space's ASWF Color Interop ID (OCIO 2.5+), or None - never a guessed one."""
    if cfg is None or not name:
        return None
    cs = cfg.getColorSpace(name)
    try:
        return (cs.getInteropID() or None) if cs is not None else None
    except AttributeError:                       # OCIO < 2.5
        return None


def is_display_referred(cfg, name: str) -> bool:
    import PyOpenColorIO as ocio  # type: ignore[import-not-found]
    cs = cfg.getColorSpace(name)
    return cs is not None and cs.getReferenceSpaceType() == ocio.REFERENCE_SPACE_DISPLAY


def is_data(cfg, name: str | None) -> bool:
    cs = cfg.getColorSpace(name) if (cfg is not None and name) else None
    return bool(cs is not None and cs.isData())


def keeps(cfg, name: str | None) -> bool:
    """Already Rec.709 / sRGB: the owner's working default leaves it as it is. By interop ID, or (a config without
    IDs, L9.177) by being the space one of those IDs resolves to in this config."""
    if not name:
        return False
    if (interop_id(cfg, name) or "") in _KEEP_IDS:
        return True
    return any(resolve(cfg, k) == name for k in _KEEP_IDS)


# ---- detection ---------------------------------------------------------------------------------------------------

@dataclass
class Detection:
    space: str | None
    source: str                      # what said so, in words
    confidence: str | None           # "high" | "medium" | "assumed" | "manual" | None (unknown)
    notes: list[str] = field(default_factory=list)
    suggestion: str | None = None    # OCIO file rule: shown, never applied


def _first_path(raw) -> str:
    return raw.source.path if raw.source.kind == "file" else raw.source.files[0]


def sidecar_paths(first: str, is_file: bool) -> list[str]:
    """`<file>.colorspace` (its first line is the space) or `<file>.c2c.json` ({"colorspace": ...}); a sequence also
    `<stem>.colorspace` / `<stem>.c2c.json` next to its frames (shot.1001.exr -> shot.colorspace)."""
    out = [first + ".colorspace", first + ".c2c.json"]
    if not is_file:
        d, name = os.path.split(first)
        stem = re.sub(r"[._]?\d+$", "", os.path.splitext(name)[0])
        if stem:
            out += [os.path.join(d, stem + ".colorspace"), os.path.join(d, stem + ".c2c.json")]
    return out


def _sidecar_paths(raw) -> list[str]:
    return sidecar_paths(_first_path(raw), raw.source.kind == "file")


def sidecar_token(first: str, is_file: bool) -> str:
    """Part of Load's IS_CHANGED: a sidecar added / edited next to the file re-runs the node."""
    paths = sidecar_paths(first, is_file)
    parts = []
    for p in paths:
        try:
            st = os.stat(p)
            parts.append(f"{os.path.basename(p)}:{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            continue
    return "cm:" + ",".join(parts)


def _from_sidecar(raw, cfg) -> Detection | None:
    for p in _sidecar_paths(raw):
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as fh:
                text = fh.read()
            name = json.loads(text).get("colorspace") if p.endswith(".json") else text.strip().splitlines()[0]
        except (OSError, ValueError, AttributeError, IndexError):
            return Detection(None, f"sidecar {os.path.basename(p)}", None, [f"{os.path.basename(p)} is unreadable"])
        found = resolve(cfg, name)
        if found:
            return Detection(found, f"sidecar {os.path.basename(p)}", "high")
        return Detection(None, f"sidecar {os.path.basename(p)}", None,
                         [f"{os.path.basename(p)} names {name!r}, which this OCIO config does not have"])
    return None


def _header_attrs(path: str) -> dict[str, Any]:
    try:
        import OpenImageIO as oiio  # type: ignore[import-not-found]
    except ImportError:
        return {}
    inp = oiio.ImageInput.open(path)
    if inp is None:
        return {}
    try:
        spec = inp.spec()
        return {a.name: a.value for a in spec.extra_attribs}
    finally:
        inp.close()


def _match_chromaticities(vals) -> str | None:
    try:
        v = [float(x) for x in vals]
    except (TypeError, ValueError):
        return None
    if len(v) != 8:
        return None
    for ref, iid in _CHROMA_IDS:
        if max(abs(a - b) for a, b in zip(v, ref)) <= 0.002:
            return iid
    return None


def _from_exr(path: str, cfg) -> Detection:
    attrs = _header_attrs(path)
    if attrs.get("acesImageContainer") is not None:
        return Detection(resolve(cfg, "lin_ap0_scene"), "EXR acesImageContainer (ACES2065-1)", "high")
    iid = attrs.get("colorInteropID")
    if iid is not None and str(iid).strip().lower() not in ("", "unknown"):
        if str(iid).strip().lower() == "data":
            return Detection(resolve(cfg, "data") or "Raw", "EXR colorInteropID 'data'", "high")
        found = resolve(cfg, iid)
        if found:
            return Detection(found, f"EXR colorInteropID {iid!r}", "high")
        notes = [f"the EXR says colorInteropID {iid!r}, which this OCIO config does not have"]
    else:
        notes = []
    chroma = attrs.get("chromaticities")
    if chroma is not None:
        cid = _match_chromaticities(chroma)
        if cid and resolve(cfg, cid):
            return Detection(resolve(cfg, cid), f"EXR chromaticities ({cid})", "medium", notes)
        notes.append("the EXR chromaticities match no linear space this config knows")
    role = cfg.getRoleColorSpace("scene_linear") if cfg is not None else None
    if role:
        return Detection(role, "no colour metadata: the config's scene_linear role (Nuke's working space)",
                         "assumed", notes)
    return Detection(None, "no colour metadata, and the config has no scene_linear role", None, notes)


_DPX_DISPLAY = ("itu-r 709-4", "smpte 274m", "unspecified video")


def _from_image_header(path: str, ext: str, cfg) -> Detection:
    attrs = _header_attrs(path)
    if ext == ".dpx":
        tr = str(attrs.get("dpx:Transfer") or "").strip()
        low = tr.lower()
        if low in ("logarithmic", "printing density"):
            cineon = [n for n in SO.colorspace_choices() if "cineon" in n.lower()]
            if cineon:
                return Detection(cineon[0], f"DPX transfer {tr!r}", "medium")
            return Detection(None, f"DPX transfer {tr!r}", None,
                             [f"the DPX says {tr!r} (Cineon log) and this OCIO config has no Cineon space"])
        if low == "linear":
            return Detection(resolve(cfg, "lin_rec709_scene"), "DPX transfer 'Linear'", "medium")
        if low in _DPX_DISPLAY:
            return Detection(resolve(cfg, "g24_rec709_display"), f"DPX transfer {tr!r}", "medium")
    named = attrs.get("oiio:ColorSpace")
    if named:
        found = resolve(cfg, named)
        if found:
            return Detection(found, f"image header ({named})", "medium")
    return Detection(resolve(cfg, "srgb_rec709_display") or SRGB_DISPLAY,
                     "no colour tags: read as sRGB display (not converted)", "assumed")


def _from_tags(raw, cfg) -> Detection:
    t = raw.colour
    prim, trc = (t.primaries if t else None), (t.transfer if t else None)
    if prim is None and trc is None:
        return Detection(resolve(cfg, "g24_rec709_display"), "no colour tags: read as Rec.709 display (not converted)",
                         "assumed")
    p = "bt709" if prim in _SD_PRIMARIES else prim
    tr = "bt709" if trc in ("smpte170m", "bt470bg") else trc
    iid = _TAG_IDS.get((p or "bt709", tr or "bt709"))
    label = f"colour tags {prim or 'unspecified'} / {trc or 'unspecified'}"
    notes = ["SD primaries read as Rec.709"] if prim in _SD_PRIMARIES else []
    if prim is None or trc is None:
        notes.append("the colour tags are incomplete: the missing one read as BT.709")
    found = resolve(cfg, iid) if iid else None
    if found:
        return Detection(found, label, "medium", notes)
    return Detection(None, label, None, notes + [f"no colour space in this OCIO config matches {label}"])


def detect(raw, cfg) -> Detection:
    """What the file is, with what said so and how sure that is."""
    side = _from_sidecar(raw, cfg)
    if side is not None and side.space:
        return side
    path = _first_path(raw)
    ext = os.path.splitext(path)[1].lower()
    if raw.source.kind != "file":
        det = _from_exr(path, cfg) if ext == ".exr" else (
            _from_exr(path, cfg) if ext in _FLOAT_EXT else _from_image_header(path, ext, cfg))
    else:
        det = _from_tags(raw, cfg)
    if side is not None:
        det.notes = side.notes + det.notes
    if det.space is None:
        try:
            rule = cfg.getColorSpaceFromFilepath(path)
            if rule and not cfg.filepathOnlyMatchesDefaultRule(path):
                det.suggestion = rule
        except Exception:  # noqa: BLE001 - a config without file rules
            pass
    return det


# ---- the transform ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Transform:
    kind: str                    # "view" (tone-mapped display / view) | "colorspace" (plain conversion)
    src: str
    dst: str                     # the display for "view", the colour space for "colorspace"
    view: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "src": self.src, "dst": self.dst, "view": self.view}

    @staticmethod
    def from_dict(d: dict | None) -> "Transform | None":
        if not isinstance(d, dict) or not d.get("src") or not d.get("dst"):
            return None
        return Transform(str(d.get("kind") or "colorspace"), str(d["src"]), str(d["dst"]), d.get("view"))

    def describe(self) -> str:
        if self.kind == "view":
            return f"{self.src} -> {self.dst} through the view '{self.view}'"
        return f"{self.src} -> {self.dst}"


# ---- processors ----------------------------------------------------------------------------------------------------
# Always OCIO's exact CPU processor, on threads (applyRGB releases the GIL), in bands of 64k pixels. The tone-mapped
# ACES 2.0 view costs ~620 ms per megapixel on one thread and ~54 ms on 16 (OCIO 2.5.2 and 2.6.0 alike; measured
# 2026-10-26, docs/evidence/L9.53). A baked 3D LUT was 3-5x faster but missed the exact result by up to 18 % on
# saturated colours (ACES 2.0's gamut compressor), so it is not used. Rec.709 / sRGB sources cost nothing.
_PROCS: dict = {}
_METHODS: dict = {}                                   # transform key -> who ran it last (L9.63)
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max(1, min(16, os.cpu_count() or 4)), thread_name_prefix="c2c_cm")
    return _POOL


def _run(proc, rgb: np.ndarray) -> None:
    """applyRGB on a C-contiguous float32 [..., 3] array, in place, in parallel bands."""
    rows = rgb.reshape(-1, 3)
    step = 1 << 16
    if rows.shape[0] <= step:
        proc.applyRGB(rows)
        return
    list(_pool().map(lambda i: proc.applyRGB(rows[i:i + step]), range(0, rows.shape[0], step)))


def _key(cfg, t: Transform, inverse: bool):
    try:
        cid = cfg.getCacheID()                           # content-based: stable across reloads of the same config
    except Exception:  # noqa: BLE001
        cid = id(cfg)
    return (cid, t, bool(inverse))


def processor_obj(cfg, t: Transform, inverse: bool = False):
    """OCIO's Processor for the transform (cached) - the CPU and the GPU paths are made from the same one."""
    key = ("proc",) + _key(cfg, t, inverse)
    p = _PROCS.get(key)
    if p is None:
        import PyOpenColorIO as ocio  # type: ignore[import-not-found]
        if t.kind == "view":
            direction = ocio.TRANSFORM_DIR_INVERSE if inverse else ocio.TRANSFORM_DIR_FORWARD
            p = cfg.getProcessor(ocio.DisplayViewTransform(src=t.src, display=t.dst, view=t.view or "",
                                                           direction=direction))
        else:
            p = cfg.getProcessor(t.dst, t.src) if inverse else cfg.getProcessor(t.src, t.dst)
        _PROCS[key] = p
    return p


def processor(cfg, t: Transform, inverse: bool = False):
    """OCIO's exact CPU processor for the transform (cached)."""
    key = ("cpu",) + _key(cfg, t, inverse)
    proc = _PROCS.get(key)
    if proc is None:
        proc = _PROCS[key] = processor_obj(cfg, t, inverse).getDefaultCPUProcessor()
    return proc


def processing_mode() -> str:
    """L9.63 setting: Auto (default) / Exact CPU / OCIO GPU."""
    from . import colour_gpu as G
    m = SO._setting(SO.SETTING_PROCESSING, "Auto")
    return m if m in G.MODES else "Auto"


def _encodings(cfg, t: Transform, inverse: bool) -> tuple[str, str, bool]:
    """(input encoding, output encoding, output is display-referred) of the transform in this direction."""
    def enc(name):
        cs = cfg.getColorSpace(name) if name else None
        return (cs.getEncoding() or "") if cs is not None else ""
    a, b = (t.dst, t.src) if inverse else (t.src, t.dst)
    if t.kind == "view":
        disp_out = not inverse
        return (enc(a) or ("sdr-video" if inverse else "")), (enc(b) or ("sdr-video" if not inverse else "")), disp_out
    return enc(a), enc(b), is_display_referred(cfg, b)


def gpu_domain(cfg, t: Transform, inverse: bool) -> tuple:
    """The input values the GPU path is validated for (L9.63): a log space gets the code values of the same
    scene-linear range as linear inputs, through the config's scene_linear role. Cached."""
    from . import colour_gpu as G
    key = ("domain",) + _key(cfg, t, inverse)
    dom = _PROCS.get(key)
    if dom is None:
        in_enc = _encodings(cfg, t, inverse)[0]
        name = t.dst if inverse else t.src
        to_input = None
        if in_enc not in ("scene-linear", "sdr-video", "hdr-video") and name and cfg.getColorSpace(name) is not None:
            try:
                role = cfg.getRoleColorSpace("scene_linear")
                if role:
                    to_input = cfg.getProcessor(role, name).getDefaultCPUProcessor()
            except Exception:  # noqa: BLE001 - the generic code range
                to_input = None
        dom = _PROCS[key] = G.input_domain(in_enc, to_input)
    return dom


def gpu_decision(cfg, t: Transform, inverse: bool, sample: np.ndarray | None = None) -> dict:
    """Whether this transform runs on the GPU here (L9.63) - decided once per frame size, from a measured accuracy
    gate (validation set + the first frame) and, in Auto, a measured end-to-end speed-up."""
    from . import colour_gpu as G
    cpu = processor(cfg, t, inverse)
    _, out_enc, disp = _encodings(cfg, t, inverse)
    return G.decide(_key(cfg, t, inverse), processor_obj(cfg, t, inverse), lambda a: _run(cpu, a),
                    mode=processing_mode(), domain=gpu_domain(cfg, t, inverse), out_encoding=out_enc,
                    display_out=disp, sample=sample)


def method_text(d: dict) -> str:
    """The colour record's "method": the GPU line, or the exact CPU and why the GPU did not run."""
    return d["method"] if d["use"] else f"exact OCIO CPU processor ({_pool()._max_workers} threads) - {d['method']}"


def last_method(cfg, t: Transform, inverse: bool) -> str | None:
    return _METHODS.get(_key(cfg, t, inverse))


def apply(chunk: np.ndarray, t: Transform, inverse: bool = False, cfg=None) -> np.ndarray:
    """Transform the RGB of a float32 [N,H,W,C] chunk in place (alpha untouched); returns the chunk."""
    cfg = cfg if cfg is not None else config()
    proc = processor(cfg, t, inverse)
    out = chunk if (chunk.dtype == np.float32 and chunk.flags.writeable) else chunk.astype(np.float32)
    if out.shape[0]:
        d = gpu_decision(cfg, t, inverse, sample=out[0])
        _METHODS[_key(cfg, t, inverse)] = method_text(d)
        if d["use"]:                                     # L9.63: OCIO's own GPU processor, validated here
            from . import colour_gpu as G
            G.apply_chunk(_key(cfg, t, inverse), processor_obj(cfg, t, inverse), out, lambda a: _run(proc, a),
                          gpu_domain(cfg, t, inverse))
            return out
    if out.shape[-1] == 3 and out.flags.c_contiguous:
        _run(proc, out)
        return out
    rgb = np.ascontiguousarray(out[..., :3])
    _run(proc, rgb)
    out[..., :3] = rgb
    return out


def pixel_class(chunk: np.ndarray) -> str:
    """Warn-only sanity check of the first frames: 'scene-linear' (values above 1 / below 0), 'log-like' (lifted
    blacks and nothing near white) or 'display-like'."""
    x = np.asarray(chunk[..., :3][:, ::4, ::4], dtype=np.float32)
    if x.size == 0:
        return "unknown"
    if float((x > 1.002).mean()) > 5e-4 or float((x < -0.002).mean()) > 5e-4:
        return "scene-linear"
    lo, hi = np.percentile(x.mean(axis=-1), [0.5, 99.5])
    if lo >= 0.06 and hi <= 0.93:
        return "log-like"
    return "display-like"


def nonfinite_count(chunk) -> dict[str, int] | None:
    """L9.579 (Load): NaN / Inf in the same ::4 sample pixel_class reads (RGB and alpha); None when there are none."""
    x = np.asarray(chunk[:, ::4, ::4], dtype=np.float32)
    if x.size == 0 or bool(np.isfinite(x).all()):
        return None
    return {"nan": int(np.isnan(x).sum()), "inf": int(np.isinf(x).sum())}


# ---- L9.579 Linear / sRGB sanity guard (Save Video) ------------------------------------------------------------------
# Sampled checks on the frames Save Video is about to write: never full-frame statistics, never a change to a pixel.
# C1 NaN / Inf (every frame), C2 values outside 0-1 after the colour conversion going into an integer file (the
# highlights clip), C3 values above half float's 65504 going into EXR half (they become Inf), C4 data that does not
# look like its label (a heuristic: warns only). Design: L9.579 (owner 2026-12-03).
SANITY_MODES = ("warn", "off", "error")
SANITY_BUDGET = 65536                 # sampled pixels per frame at most (4K: stride 12, ~1.4 ms per frame, measured)
HALF_MAX = 65504.0
_RUNS_MAX = 20


def sample_grid(h: int, w: int, budget: int = SANITY_BUDGET) -> int:
    """The stride s of the sample grid: at most `budget` pixels of an h x w frame (s = 1: every pixel)."""
    import math
    return max(1, int(math.ceil(math.sqrt(max(1, int(h) * int(w)) / float(max(1, budget))))))


def grid_offset(k: int, s: int) -> tuple[int, int]:
    """The grid's offset for chunk k: it walks across the frame over a clip, the same way on every run."""
    return (k * 7) % s, (k * 13) % s


@dataclass
class SanityStats:
    """Running counts over the sampled pixels of a clip (O(1) memory apart from the capped list of bad runs)."""
    frames: int = 0
    pixels: int = 0                   # sampled pixels (per frame x frames)
    stride: int = 0
    nan: int = 0
    posinf: int = 0
    neginf: int = 0
    alpha_nonfinite: int = 0
    bad_frames: int = 0
    first_bad: int | None = None
    runs: list = field(default_factory=list)          # [[first, last], ...] of frames with non-finite samples
    runs_capped: bool = False
    # the same, RGB only (what a format without alpha writes)
    rgb_bad_frames: int = 0
    rgb_first_bad: int | None = None
    rgb_runs: list = field(default_factory=list)
    rgb_runs_capped: bool = False
    # raw (pre-conversion) finite RGB values
    values: int = 0
    above: int = 0                    # > 1.002 (pixel_class's threshold)
    below: int = 0                    # < -0.002
    above_15: int = 0                 # > 1.5
    below_005: int = 0                # < -0.05
    peak: float = float("-inf")
    low: float = float("inf")
    px_finite: int = 0                # pixels whose RGB are all finite (for the log-like test)
    mean_lo: int = 0                  # of those, per-pixel mean < 0.06
    mean_hi: int = 0                  # per-pixel mean > 0.93
    # post-conversion finite RGB values (what the encoder quantizes / writes)
    post_values: int = 0
    post_above: int = 0
    post_below: int = 0
    post_over_half: int = 0
    post_peak: float = float("-inf")
    post_low: float = float("inf")
    post_skipped: str | None = None

    def pixel_class(self) -> str:
        """pixel_class()'s rule over every sampled frame, NaN left out: percentiles become counted shares."""
        if not self.values:
            return "unknown"
        if self.above / self.values > 5e-4 or self.below / self.values > 5e-4:
            return "scene-linear"
        if self.px_finite and self.mean_lo / self.px_finite <= 0.005 and self.mean_hi / self.px_finite <= 0.005:
            return "log-like"
        return "display-like"

    def report(self) -> dict[str, Any]:
        def num(v):
            return None if not np.isfinite(v) else round(float(v), 6)
        return {"frames": self.frames, "sampled_pixels": self.pixels, "stride": self.stride,
                "nan": self.nan, "posinf": self.posinf, "neginf": self.neginf, "alpha_nonfinite": self.alpha_nonfinite,
                "bad_frames": self.bad_frames, "first_bad_frame": self.first_bad,
                "bad_runs": [list(r) for r in self.runs], "bad_runs_capped": self.runs_capped,
                "peak": num(self.peak), "low": num(self.low), "class": self.pixel_class(),
                "post": None if not self.post_values else {
                    "share_above_1": round(self.post_above / self.post_values, 6),
                    "share_below_0": round(self.post_below / self.post_values, 6),
                    "over_half_max": self.post_over_half, "peak": num(self.post_peak), "low": num(self.post_low)},
                "post_skipped": self.post_skipped}


def sample_frames(chunk, k: int, stride: int):
    """The sample of a [N, H, W, C] chunk (torch tensor or numpy array) as a new float32 numpy array: the strided
    grid is taken where the tensor lives (GPU included) and only the sample is copied."""
    oy, ox = grid_offset(k, stride)
    part = chunk[:, oy::stride, ox::stride]
    if hasattr(part, "detach"):                        # torch
        return part.detach().float().cpu().numpy().copy()
    return np.array(part, dtype=np.float32, copy=True)


def _add_run(runs: list, f: int) -> bool:
    """Extend or open a [first, last] run of bad frames; True when the capped list had to drop it."""
    if runs and runs[-1][1] == f - 1:
        runs[-1][1] = f
    elif len(runs) < _RUNS_MAX:
        runs.append([f, f])
    else:
        return True
    return False


def observe(stats: SanityStats, sample: np.ndarray, first_index: int) -> None:
    """Count one chunk's sample (frames first_index ...). Pure: the sample is only read."""
    n = int(sample.shape[0])
    if n == 0:
        return
    stats.frames += n
    stats.pixels += int(sample.shape[1] * sample.shape[2]) * n
    rgb = sample[..., :3]
    fin = np.isfinite(rgb)
    if not bool(fin.all()):
        stats.nan += int(np.isnan(rgb).sum())
        stats.posinf += int(np.isposinf(rgb).sum())
        stats.neginf += int(np.isneginf(rgb).sum())
    bad_f = ~fin.reshape(n, -1).all(axis=1)
    bad_rgb = bad_f.copy()
    if sample.shape[-1] >= 4:
        afin = np.isfinite(sample[..., 3:4])
        if not bool(afin.all()):
            stats.alpha_nonfinite += int((~afin).sum())
            bad_f |= ~afin.reshape(n, -1).all(axis=1)
    for i in np.flatnonzero(bad_f):
        f = first_index + int(i)
        stats.bad_frames += 1
        if stats.first_bad is None:
            stats.first_bad = f
        stats.runs_capped |= _add_run(stats.runs, f)
    for i in np.flatnonzero(bad_rgb):
        f = first_index + int(i)
        stats.rgb_bad_frames += 1
        if stats.rgb_first_bad is None:
            stats.rgb_first_bad = f
        stats.rgb_runs_capped |= _add_run(stats.rgb_runs, f)
    v = rgb[fin]
    if v.size:
        stats.values += int(v.size)
        stats.above += int((v > 1.002).sum())
        stats.below += int((v < -0.002).sum())
        stats.above_15 += int((v > 1.5).sum())
        stats.below_005 += int((v < -0.05).sum())
        stats.peak = max(stats.peak, float(v.max()))
        stats.low = min(stats.low, float(v.min()))
    px_ok = fin.all(axis=-1)
    if bool(px_ok.any()):
        m = rgb[px_ok].mean(axis=-1)
        stats.px_finite += int(m.size)
        stats.mean_lo += int((m < 0.06).sum())
        stats.mean_hi += int((m > 0.93).sum())


def convert_sample(sample: np.ndarray, cs_in: str, cs_out: str, cm=None) -> np.ndarray:
    """The sample's RGB as the encoder will write it, on the CPU, without side effects: the plan's exact CPU
    processor (never apply(): that runs the GPU decision and changes the colour report's 'processing' line), or the
    widgets' own conversion. A copy is converted; the sample is not written to."""
    rgb = np.array(sample[..., :3], dtype=np.float32, copy=True, order="C")
    if cm is not None:
        cfg = config()
        _run(processor(cfg, cm[0], cm[1]), rgb)
        return rgb
    out = cs_in if cs_out in ("same as input", "same", "") else cs_out
    return SO.transform_chunk(rgb, cs_in, out)[..., :3]


def observe_post(stats: SanityStats, post: np.ndarray) -> None:
    v = post[np.isfinite(post)]
    if not v.size:
        return
    stats.post_values += int(v.size)
    stats.post_above += int((v > 1.002).sum())
    stats.post_below += int((v < -0.002).sum())
    stats.post_over_half += int((np.abs(v) > HALF_MAX).sum())
    stats.post_peak = max(stats.post_peak, float(v.max()))
    stats.post_low = min(stats.post_low, float(v.min()))


def label_kind(cfg, name: str | None) -> str | None:
    """'display' / 'scene-linear' / 'log' / 'data' for a colour space name, or None when it cannot be told (C4 then
    never guesses). OCIO's encoding first, then the name rules save_ocio's fallback uses."""
    if not name:
        return None
    if cfg is not None and cfg.getColorSpace(name) is not None:
        if is_data(cfg, name):
            return "data"
        enc = cfg.getColorSpace(name).getEncoding() or ""
        if enc == "scene-linear":
            return "scene-linear"
        if enc == "log":
            return "log"
        if enc in ("sdr-video", "hdr-video") or is_display_referred(cfg, name):
            return "display"
        if enc:
            return None
    s = name.lower()
    if any(k in s for k in ("linear", "acescg", "scene_linear")):
        return "scene-linear"
    if any(k in s for k in ("srgb", "display")):
        return "display"
    return None


def _runs_text(runs: list, capped: bool) -> str:
    parts = [f"{a}" if a == b else f"{a}-{b}" for a, b in runs]
    return ", ".join(parts) + (" ..." if capped else "")


def sanity_findings(stats: SanityStats, *, cs_in: str, cs_out: str, integer_out: bool, half_out: bool,
                    format_label: str, cfg=None, alpha_written: bool = True) -> list[tuple[str, str, str]]:
    """[(check, level, plain-English text)]; level 'error' = what sanity_guard=error refuses to write, 'warn' =
    a warning in every mode (C4 is a guess and never blocks). alpha_written=False (the format, or channels=RGB,
    drops alpha): NaN / Inf in alpha alone is not C1, only a one-line note."""
    out: list[tuple[str, str, str]] = []
    out_name = cs_in if cs_out in ("same as input", "same", "") else cs_out
    alpha_bad = stats.alpha_nonfinite if alpha_written else 0
    if alpha_written:
        bad, first, runs_txt = stats.bad_frames, stats.first_bad, _runs_text(stats.runs, stats.runs_capped)
    else:
        bad, first = stats.rgb_bad_frames, stats.rgb_first_bad
        runs_txt = _runs_text(stats.rgb_runs, stats.rgb_runs_capped)
    if bad or alpha_bad:
        kinds = ", ".join(f"{v} {k}" for k, v in (("NaN", stats.nan), ("+Inf", stats.posinf),
                                                  ("-Inf", stats.neginf), ("alpha NaN/Inf", alpha_bad))
                          if v)
        where = ("they become black (NaN, -Inf) or white (+Inf) in this " + format_label if integer_out else
                 "they stay NaN / Inf in this " + format_label + " and break comps")
        out.append(("C1", "error",
                    f"frames {runs_txt} ({bad} of {stats.frames}, counting from 0) hold NaN / "
                    f"infinite values in the sampled pixels (first: frame {first}; {kinds}): {where}. Fix "
                    "the source (decode the VAE in fp32 or tiled, or fix the node that divides) - the guard does not "
                    "repair pixels."))
    if not alpha_written and stats.alpha_nonfinite:
        out.append(("C1", "warn", f"note: alpha holds {stats.alpha_nonfinite} NaN / infinite sampled values; "
                                  f"{format_label} does not write alpha here, so they do not reach the file."))
    cfg_data = cfg is not None and (is_data(cfg, cs_in) or is_data(cfg, out_name))
    if cfg_data:
        return out                                     # data spaces: only C1
    lab = label_kind(cfg, cs_in)
    cls = stats.pixel_class()
    c2_linear_hint = False
    if integer_out and stats.post_values:
        for share, edge, word, tip in ((stats.post_above / stats.post_values, stats.post_peak > 1.05, "above 1",
                                        f"peak {stats.post_peak:.4g}"),
                                       (stats.post_below / stats.post_values, stats.post_low < -0.05, "below 0",
                                        f"low {stats.post_low:.4g}")):
            if share > 5e-4 and edge:
                hint = ""
                if cls == "scene-linear" and lab == "display":
                    c2_linear_hint = True
                    hint = (f" The frames look scene-linear but are labelled {cs_in}: set colorspace_in to their "
                            "linear space and colorspace_out to a display, or save EXR.")
                elif label_kind(cfg, out_name) == "display":
                    hint = (f" colorspace_out is already a display space ({out_name}) and the converted values still "
                            "leave 0-1: the source is likely brighter than the display range or mislabelled. "
                            "Tone-map or lower the exposure first, or save EXR to keep them.")
                else:
                    hint = " Convert to a display space (colorspace_out) or save EXR to keep them."
                out.append(("C2", "error" if share >= 0.01 else "warn",
                            f"{share * 100:.3g} % of the sampled pixel values go {word} after the colour conversion "
                            f"({tip}) and {format_label} stores 0-1: they will be clipped "
                            f"({'highlights to white' if word == 'above 1' else 'shadows to black'}).{hint}"))
    if half_out and stats.post_over_half:
        out.append(("C3", "error",
                    f"values up to {max(abs(stats.post_peak), abs(stats.post_low)):.3g} exceed EXR half float (max "
                    f"65504) in {stats.post_over_half} sampled values and will be written as infinity. Use EXR float, "
                    "or scale them down."))
    # C4's scene-linear verdict needs the same gate as C2: small overshoot (sharpening / bicubic ringing, x1.03) on a
    # display frame is not scene-linear, and colorspace_in=ACEScg would convert it wrongly
    linear_range = bool(stats.values) and (
        (stats.above / stats.values > 5e-4 and stats.peak > 1.05)
        or (stats.below / stats.values > 5e-4 and stats.low < -0.05))
    if lab == "display" and cls == "scene-linear" and linear_range and not c2_linear_hint:
        out.append(("C4", "warn", f"frames labelled {cs_in} go above 1 / below 0: they look scene-linear. Set "
                                  "colorspace_in to the linear space they were rendered in (e.g. ACEScg)."))
    elif lab == "scene-linear" and cls == "log-like":
        out.append(("C4", "warn", f"frames labelled {cs_in} (linear) have lifted blacks and nothing near white: they "
                                  "look like camera log. Set colorspace_in to the camera space (e.g. ARRI LogC3 "
                                  "(EI800))."))
    elif lab == "log" and stats.values and ((stats.above_15 + stats.below_005) / stats.values > 5e-4):
        out.append(("C4", "warn", f"frames labelled {cs_in} (log) hold values a log encoding does not produce (peak "
                                  f"{stats.peak:.4g}, low {stats.low:.4g}): they look scene-linear."))
    return out


@dataclass
class Colour:
    """Load's colour plan: the record that goes into video_info, and the transform applied on decode."""
    record: dict[str, Any]
    transform: Transform | None
    cfg: Any = None

    def chunks(self, chunks: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        first = True
        for chunk in chunks:
            if first:
                first = False
                self._check_pixels(chunk)
                if self.transform is not None:
                    d = gpu_decision(self.cfg, self.transform, False, sample=np.asarray(chunk[0], np.float32))
                    self.record["method"] = method_text(d)
                    if d.get("gate"):
                        g = {k: d["gate"][k] for k in ("samples", "max_abs", "max_abs_in_range", "max_rel", "ok",
                                                       "tolerance")}
                        if d.get("frame_gate"):
                            g["first_frame"] = {k: d["frame_gate"][k] for k in ("max_abs", "ok", "routed_to_cpu")}
                        if d.get("speed"):
                            g["speed"] = d["speed"]
                        g["domain"] = d.get("domain")
                        self.record["gpu_gate"] = g
            yield apply(chunk, self.transform, cfg=self.cfg) if self.transform is not None else chunk

    def _check_pixels(self, chunk: np.ndarray) -> None:
        if self.record.get("pixel") is not None:         # the exact-reader fallback decodes again
            return
        cls = pixel_class(chunk)
        self.record["pixel"] = cls
        bad = nonfinite_count(chunk)                     # L9.579: pixel_class cannot see NaN (a NaN frame = display)
        if bad:
            self.record["nonfinite"] = bad
            self.record["notes"].append(
                f"the first frames hold {bad['nan']} NaN and {bad['inf']} infinite values in the checked pixels: "
                "they turn black or white in 8/10-bit files and break comps - fix the render or the decode "
                "(nothing is repaired)")
        src = self.record.get("source")
        if not src or self.cfg is None:
            return
        display = is_display_referred(self.cfg, src)
        if cls == "log-like" and display:
            self.record["notes"].append(
                f"the picture looks like camera log (lifted blacks, nothing near white) but reads as {src}: if it is "
                "log, set colorspace_in to the camera's space (e.g. ARRI LogC3 (EI800))")
        elif cls == "scene-linear" and display:
            self.record["notes"].append(f"the pixels go above 1 / below 0, which {src} (a display space) cannot hold")


def _working(cfg, src: str, working_space: str) -> tuple[str, Transform | None, str | None]:
    """(working space, transform or None, note) for a known source."""
    if is_data(cfg, src):
        return src, None, "data (no colour): not converted"
    if working_space == WORK_PRESERVE:
        return src, None, None
    if working_space in (WORK_DEFAULT, "", None):
        if keeps(cfg, src):
            return src, None, None                                 # owner: Rec.709 / sRGB stay as they are
        target = SRGB_DISPLAY if SRGB_DISPLAY in list(cfg.getDisplays()) else cfg.getDefaultDisplay()
    else:
        target = resolve(cfg, working_space)
        if target is None:
            return src, None, f"the working space {working_space!r} is not in this OCIO config: not converted"
    if target == src:
        return src, None, None
    if not is_display_referred(cfg, src) and target in list(cfg.getDisplays()):
        view, vnote = display_view(cfg, target)
        return target, Transform("view", src, target, view), vnote          # owner: the tone-mapped view
    return target, Transform("colorspace", src, target), None


def plan(raw, colorspace_in: str | None, working_space: str | None) -> Colour | None:
    """None = colour management off (saved workflows, API prompts without the input, the kill switch)."""
    cs = str(colorspace_in or "").strip()
    if disabled() or not cs or cs == CS_OFF:
        return None
    cfg = config()
    record: dict[str, Any] = {"mode": "auto" if cs == CS_AUTO else "manual", "source": None, "detected_from": None,
                              "confidence": None, "working": None, "transform": None, "notes": [],
                              "suggestion": None, "pixel": None, "config": None, "config_source": None}
    if cfg is None:
        record["notes"].append("PyOpenColorIO is not available: no colour management (pip install opencolorio)")
        return Colour(record, None)
    record["config"], record["config_source"] = cfg.getName(), config_source()
    if SO._CFG_WARN:
        record["notes"].append(SO._CFG_WARN)
    note = ocio_version_note()
    if note:
        record["notes"].append(note)
    if cs == CS_AUTO:
        det = detect(raw, cfg)
    else:
        name = resolve(cfg, cs)
        det = Detection(name, "colorspace_in", "manual" if name else None,
                        [] if name else [f"{cs!r} is not in this OCIO config: not converted"])
    record.update(source=det.space, detected_from=det.source, confidence=det.confidence, suggestion=det.suggestion)
    record["notes"].extend(det.notes)
    if det.space is None:
        record["notes"].append("Pick the colour space this file was rendered in (colorspace_in): not converted"
                               + (f" - the config's file rules suggest {det.suggestion!r}" if det.suggestion else ""))
        return Colour(record, None, cfg)
    working, t, note = _working(cfg, det.space, str(working_space or WORK_DEFAULT))
    if note:
        record["notes"].append(note)
    record["working"] = working
    record["source_interop_id"] = interop_id(cfg, det.space)
    record["working_interop_id"] = interop_id(cfg, working)
    if t is not None:
        record["transform"] = t.to_dict()
        record["transform_text"] = t.describe()
    return Colour(record, t, cfg)


def file_tags(raw) -> dict[str, str] | None:
    """The movie's own primaries / transfer tags (None for image sequences and untagged files)."""
    t = raw.colour if raw.source.kind == "file" else None
    return {"primaries": t.primaries, "transfer": t.transfer} if t and t.primaries and t.transfer else None


# ---- Save Video: back to the file's space ---------------------------------------------------------------------------
FROM_LOAD = "auto (from Load)"


def between(cfg, a: str, b: str) -> tuple[Transform, bool]:
    """(transform, inverse) from space a to space b: scene -> display through the display's view, display -> scene
    through its inverse (the same rule Load uses, so the two always meet), anything else a plain conversion."""
    displays = list(cfg.getDisplays())
    a_disp, b_disp = is_display_referred(cfg, a), is_display_referred(cfg, b)
    if a_disp and not b_disp and a in displays:
        return Transform("view", b, a, display_view(cfg, a)[0]), True
    if b_disp and not a_disp and b in displays:
        return Transform("view", a, b, display_view(cfg, b)[0]), False
    return Transform("colorspace", a, b), False


@dataclass
class SavePlan:
    cs_in: str
    cs_out: str
    cm: tuple[Transform, bool] | None                # None: no conversion (or the widgets' own, see save_video)
    notes: list[str]
    reverses_load: bool = False

    def report(self) -> dict[str, Any]:
        t = self.cm[0] if self.cm else None
        return {"in": self.cs_in, "out": self.cs_out, "reverses_load": self.reverses_load,
                "transform": None if t is None else dict(t.to_dict(), inverse=self.cm[1]),
                "transform_text": None if t is None else ("inverse of " if self.cm[1] else "") + t.describe(),
                "processing": None if t is None else last_method(config(), t, self.cm[1]),
                "notes": list(self.notes)}


def save_plan(record: dict | None, colorspace_in: str | None, colorspace_out: str | None,
              default_in: str, file_tags: dict | None = None) -> SavePlan:
    """Save Video with colorspace_in / colorspace_out on 'auto (from Load)': in = the space Load converted the frames
    to, out = the file's own space (owner: Save reverses Load); exactly Load's transform, inverted, when both are auto."""
    cfg = config()
    auto_in, auto_out = colorspace_in == FROM_LOAD, colorspace_out == FROM_LOAD
    rec = record if isinstance(record, dict) and record.get("source") else None
    notes: list[str] = []
    if rec is None:
        notes.append("no colour record from a Load Video (C2C) upstream" + (
            ": the frames are taken as " + default_in if auto_in else ""))
    if rec is None and auto_in and auto_out and file_tags:
        # L9.680: Load's colour was off, so the frames are the file's own. A Rec.709 movie was still labelled sRGB
        # here (same pixels, but colour-managed players show the two differently): keep the file's label.
        pair = (file_tags.get("primaries"), file_tags.get("transfer"))
        own = _TAG_IDS.get(pair)
        name = resolve(cfg, own) if cfg is not None and own == "g24_rec709_display" else None
        if name:
            return SavePlan(name, name, None, ["Load Video's colour was off: the file's own Rec.709 label is kept"])
        if own not in (None, "srgb_rec709_display", "g24_rec709_display"):
            notes.append(f"the loaded file is tagged {pair[0]} / {pair[1]} but Load Video's colour was off: set "
                         "colorspace_in on Load Video to auto, or color_transfer here, to label this file the same")
    if cfg is None:
        cs_in = default_in if auto_in else str(colorspace_in or default_in)
        notes.append("PyOpenColorIO is not available: written without a colour conversion")
        return SavePlan(cs_in, cs_in, None, notes)
    src, work = (rec.get("source"), rec.get("working") or rec.get("source")) if rec else (None, None)
    # audit (c2c_backend_audit colour_cm.py:775-778): the Load Video record names its spaces as ITS config spelled
    # them; under a custom $OCIO config those names were looked up literally, missed, and the save was written with
    # no conversion. They are resolved into the current config (name, alias, interop ID, then a numeric match).
    src = (resolve(cfg, src) or src) if src else src
    work = (resolve(cfg, work) or work) if work else work
    cs_in = (work or default_in) if auto_in else (resolve(cfg, colorspace_in) or str(colorspace_in or default_in))
    if auto_out:
        cs_out = src or cs_in
    elif str(colorspace_out or "") in ("same as input", "same", ""):
        cs_out = cs_in
    else:
        cs_out = resolve(cfg, colorspace_out) or str(colorspace_out)
    for name in (cs_in, cs_out):
        if cfg.getColorSpace(name) is None:
            notes.append(f"{name!r} is not in this OCIO config: written without a colour conversion")
            return SavePlan(cs_in, cs_in, None, notes)
    if cs_in == cs_out:
        return SavePlan(cs_in, cs_out, None, notes)
    t = Transform.from_dict(rec.get("transform")) if rec else None
    if t is not None and t.dst == cs_in and t.src == cs_out:
        notes.append("reverses Load Video: " + t.describe())
        return SavePlan(cs_in, cs_out, (t, True), notes, reverses_load=True)
    return SavePlan(cs_in, cs_out, between(cfg, cs_in, cs_out), notes)
