# PORTED FROM: https://github.com/ausboss/ComfyUI-AusBoss @ d16aec5 (MIT, (c) 2026 ausboss): nodes/_compare_helpers.py
# clean_strokes, erase_mask, mix_pictures, clean_save_name, tidy_save_name, remember_pair; nodes/_brush_helpers.py
# brush_core, brush_sigma, core_cover, stroke_cover. Changed (L9.589 U3): the mix is built from the full-precision
# frames of the run instead of the 8-bit previews, for any frame, with a float brush edge, and saved as 8-bit PNG,
# 16-bit PNG or 32-bit EXR.
"""Video Comparer: Erase (rub one picture away over the other, save the mix) and Align, and their two routes.

The browser keeps the brush strokes and sends them back with a key; it never names a file to read. A stroke is
``{"o": 1 rub away | 0 bring back, "d": width px, "s": softness 0-100, "p": [x0, y0, x1, y1, ...]}`` in A's pixels.
"""
from __future__ import annotations

import math
import os
import re
import secrets
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SIZE_RANGE, MAX_STROKES, MAX_STROKE_POINTS, MAX_POINTS, OUTSIDE = (2, 2000), 400, 600, 40000, 4096
SAVE_NAME, SAVE_NAME_MAX, PAIRS_KEPT, SOFT_FROM = "compare", 80, 64, 0.25
FORMATS = ("png8", "png16", "exr")
_NAME_RULE = re.compile(r"[\w][\w .\-]*")
_NOT_IN_A_NAME = re.compile(r"[^\w .\-]+")
_IMAGE_EXT = re.compile(r"\.(png|jpe?g|webp|exr|tiff?|psd|bmp|gif|hdr|mp4|mov|mkv|webm)$", re.I)
_RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.I)          # Windows device names
NAME_HELP = (f"Video Comparer: a file name takes letters, digits, spaces, dots, dashes and underscores, up to "
             f"{SAVE_NAME_MAX} of them. It goes into the output folder; a folder cannot be part of it.")
GONE = "The two pictures are no longer in memory. Run the workflow again."

_pairs: "OrderedDict[str, dict]" = OrderedDict()
_pairs_lock = threading.Lock()
_save_lock = threading.Lock()


class CompareError(ValueError):
    """Something that cannot be done, in words for the person at the panel."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ── brush ────────────────────────────────────────────────────────────────
def brush_core(size: float, soft: float) -> float:
    return (size / 2.0) * (1.0 - soft / 2.0)


def brush_sigma(size: float, soft: float) -> float:
    return soft * size / 8.0


def core_cover(points, core: float, left: int, top: int, right: int, bottom: int) -> np.ndarray:
    """How much of each pixel the brush's solid middle covers along a path (a pixel counts by its centre)."""
    cover = np.zeros((bottom - top, right - left), dtype=np.float32)
    reach, last = core + 1.0, len(points) - 1
    for index in range(max(1, last)):
        x0, y0 = points[index]
        x1, y1 = points[min(index + 1, last)]
        bl, br = max(left, math.floor(min(x0, x1) - reach)), min(right, math.ceil(max(x0, x1) + reach))
        bt, bb = max(top, math.floor(min(y0, y1) - reach)), min(bottom, math.ceil(max(y0, y1) + reach))
        if br <= bl or bb <= bt:
            continue
        xs = np.arange(bl, br, dtype=np.float32) + 0.5 - x0
        ys = (np.arange(bt, bb, dtype=np.float32) + 0.5 - y0)[:, None]
        dx, dy = x1 - x0, y1 - y0
        span = dx * dx + dy * dy
        if span > 0:
            along = np.clip((xs * dx + ys * dy) / span, 0.0, 1.0)
            distance = np.hypot(xs - along * dx, ys - along * dy)
        else:
            distance = np.hypot(xs, ys)
        part = cover[bt - top:bb - top, bl - left:br - left]
        np.maximum(part, np.clip(core - distance + 0.5, 0.0, 1.0), out=part)
    return cover


def _soften(cover: np.ndarray, sigma: float) -> np.ndarray:
    """A true float Gaussian (separable), edges repeated."""
    r = max(1, math.ceil(4 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
    k = k / k.sum()
    x = torch.from_numpy(cover)[None, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return x[0, 0].numpy()


def stroke_cover(points, size: float, soft: float, width: int, height: int):
    """(left, top, cover) of one stroke cut to the picture, or None when it misses the picture."""
    core, sigma = brush_core(size, soft), brush_sigma(size, soft)
    blur = sigma >= SOFT_FROM
    margin = math.ceil(4 * sigma) + 2 if blur else 0
    reach = core + margin + 1
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    left, right = max(-margin, math.floor(min(xs) - reach)), min(width + margin, math.ceil(max(xs) + reach))
    top, bottom = max(-margin, math.floor(min(ys) - reach)), min(height + margin, math.ceil(max(ys) + reach))
    if right <= left or bottom <= top:
        return None
    cover = core_cover(points, core, left, top, right, bottom)
    if blur:
        cover = _soften(cover, sigma)
    il, ir, it, ib = max(left, 0), min(right, width), max(top, 0), min(bottom, height)
    if ir <= il or ib <= it:
        return None
    return il, it, cover[it - top:ib - top, il - left:ir - left]


# ── strokes, mask, mix ───────────────────────────────────────────────────
def _number(value, low: float, high: float, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CompareError(f"Video Comparer: {what} must be a number.")
    return min(high, max(low, float(value)))


def clean_strokes(raw: Any, width: int, height: int) -> List[dict]:
    """A wrong shape is refused; a number out of range is pulled back into it."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CompareError("Video Comparer: the strokes must be a list.")
    if len(raw) > MAX_STROKES:
        raise CompareError(f"Video Comparer: at most {MAX_STROKES} strokes in one mix.")
    strokes, total = [], 0
    for item in raw:
        if not isinstance(item, dict):
            raise CompareError("Video Comparer: a stroke must be an object.")
        path = item.get("p")
        if not isinstance(path, list) or len(path) < 2 or len(path) % 2:
            raise CompareError("Video Comparer: a stroke needs a path of x, y pairs.")
        if len(path) // 2 > MAX_STROKE_POINTS:
            raise CompareError(f"Video Comparer: at most {MAX_STROKE_POINTS} points in one stroke.")
        total += len(path) // 2
        if total > MAX_POINTS:
            raise CompareError(f"Video Comparer: at most {MAX_POINTS} points in one mix.")
        strokes.append({
            "erase": bool(_number(item.get("o", 1), 0, 1, "a stroke's kind")),
            "size": _number(item.get("d"), *SIZE_RANGE, "a stroke's size"),
            "soft": _number(item.get("s", 0), 0, 100, "a stroke's softness") / 100.0,
            "points": [(_number(path[i], -OUTSIDE, width + OUTSIDE, "a stroke's x"),
                        _number(path[i + 1], -OUTSIDE, height + OUTSIDE, "a stroke's y"))
                       for i in range(0, len(path), 2)],
        })
    return strokes


def erase_mask(strokes: List[dict], width: int, height: int) -> np.ndarray:
    """How much of the top picture is rubbed away: H x W float32, 0 (all there) to 1 (gone). Strokes land in order."""
    gone = np.zeros((height, width), dtype=np.float32)
    for s in strokes:
        got = stroke_cover(s["points"], s["size"], s["soft"], width, height)
        if got is None:
            continue
        left, top, cover = got
        part = gone[top:top + cover.shape[0], left:left + cover.shape[1]]
        if s["erase"]:
            part += cover * (1.0 - part)
        else:
            part *= 1.0 - cover
    return np.clip(gone, 0.0, 1.0, out=gone)


def with_alpha(x: np.ndarray) -> np.ndarray:
    return x if x.shape[2] == 4 else np.concatenate([x, np.ones(x.shape[:2] + (1,), x.dtype)], axis=-1)


def mix_pictures(top: np.ndarray, under: np.ndarray, gone: np.ndarray) -> np.ndarray:
    """The top picture over the one under it with ``gone`` rubbed out of the top. Float in, float out, never clamped."""
    w = gone[:, :, None]
    if top.shape[2] == 3 and under.shape[2] == 3:
        return top * (1.0 - w) + under * w
    top, under = with_alpha(top), with_alpha(under)
    upper = top[..., 3:] * (1.0 - w)
    lower = under[..., 3:] * (1.0 - upper)
    alpha = upper + lower
    rgb = (top[..., :3] * upper + under[..., :3] * lower) / np.maximum(alpha, 1e-6)
    return np.concatenate([rgb, alpha], axis=-1).astype(np.float32)


# ── names and pairs ──────────────────────────────────────────────────────
def clean_save_name(name: Any) -> str:
    """The name in a Save request: anything that is not a plain name is refused, never repaired into one."""
    if name is None or name == "":
        return SAVE_NAME
    if not isinstance(name, str):
        raise CompareError(NAME_HELP)
    typed = name.strip()
    if not typed:
        return SAVE_NAME
    text = _IMAGE_EXT.sub("", typed).strip(" .")
    if (not text or len(text) > SAVE_NAME_MAX or not _NAME_RULE.fullmatch(text) or ".." in text
            or _RESERVED.fullmatch(text)):
        raise CompareError(NAME_HELP)
    return text


def tidy_save_name(name: Any) -> str:
    """The node's save_name made into a plain file name (a wired path keeps its last part). A run never stops for it."""
    if not isinstance(name, str):
        return ""
    last = name.replace("\\", "/").rsplit("/", 1)[-1]
    text = _NOT_IN_A_NAME.sub("_", _IMAGE_EXT.sub("", last.strip())).replace("..", "_").strip(" ._")
    return text[:SAVE_NAME_MAX].strip(" ._")


def remember_pair(token_a: str, token_b: str, offset: int = 0, name: str = "") -> str:
    """A random key for one run's A and B (pixel tokens). A frame i belongs to B frame i - offset."""
    key = secrets.token_urlsafe(16)
    with _pairs_lock:
        _pairs[key] = {"a": token_a, "b": token_b, "offset": int(offset), "name": str(name or "")}
        while len(_pairs) > PAIRS_KEPT:
            _pairs.popitem(last=False)
    return key


def _pair_frames(key: Any, frame: Any) -> Tuple[dict, np.ndarray, np.ndarray, int]:
    from ._pixel_refs import _pixel_frame
    with _pairs_lock:
        pair = _pairs.get(key) if isinstance(key, str) else None
    if pair is None:
        raise CompareError(GONE, 410)
    if isinstance(frame, bool) or not isinstance(frame, int):
        raise CompareError("Video Comparer: frame must be a whole number.")
    got = []
    for side, index in (("a", frame), ("b", frame - pair["offset"])):
        status, value = _pixel_frame(pair[side], index)
        if status == 410:
            raise CompareError(GONE, 410)
        if status != 200:
            raise CompareError(f"Video Comparer: {side.upper()} has no picture for frame {frame}.", status)
        x = value.numpy()
        if x.shape[2] == 1:
            x = np.repeat(x, 3, axis=2)
        elif x.shape[2] not in (3, 4):
            x = x[..., :3] if x.shape[2] > 4 else np.repeat(x[..., :1], 3, axis=2)
        got.append(x)
    return pair, got[0], got[1], frame


# ── save ─────────────────────────────────────────────────────────────────
def _png_bytes(x: np.ndarray, bits: int) -> bytes:
    import cv2
    top = (1 << bits) - 1
    y = np.floor(np.clip(np.nan_to_num(x), 0.0, 1.0).astype(np.float64) * top + 0.5)
    y = y.astype(np.uint16 if bits == 16 else np.uint8)
    if y.ndim == 3:
        y = cv2.cvtColor(y, cv2.COLOR_RGBA2BGRA if y.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", y)
    if not ok:
        raise CompareError("Video Comparer: the PNG could not be written.", 500)
    return buf.tobytes()


def _write_exr(path: str, rgb: np.ndarray, extra: Dict[str, np.ndarray]) -> None:
    from .exr_io import _try_oiio_save, _try_openexr_save
    try:
        _try_oiio_save(path, rgb, False, "zip", extra or None)
        return
    except ImportError:
        if extra:
            raise CompareError("Video Comparer: an EXR with layers or transparency needs OpenImageIO. Save without "
                               "layers, or as PNG.") from None
    try:
        _try_openexr_save(path, rgb, False)
    except ImportError:
        raise CompareError("Video Comparer: saving EXR needs OpenImageIO or OpenEXR. Save as PNG instead.") from None


def _u8(x: np.ndarray) -> np.ndarray:
    return np.floor(np.clip(np.nan_to_num(x), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _next_stem(folder: str, name: str, endings: List[str]) -> str:
    rule = re.compile(re.escape(name) + r"_(\d+)", re.I)
    used = [int(m.group(1)) for m in (rule.match(e) for e in os.listdir(folder)) if m]
    n = max(used, default=0) + 1
    while any(os.path.lexists(os.path.join(folder, f"{name}_{n:05d}{e}")) for e in endings):
        n += 1
    return f"{name}_{n:05d}"


def save_mix(body: dict, output_dir: str) -> dict:
    from .video_comparer import _resize_to
    top, fmt, layers = body.get("top", "A"), body.get("format", "png16"), bool(body.get("layers", False))
    if top not in ("A", "B"):
        raise CompareError("Video Comparer: the top picture is A or B.")
    if fmt not in FORMATS:
        raise CompareError(f"Video Comparer: format must be one of {', '.join(FORMATS)}.")
    pair, a, b, _frame = _pair_frames(body.get("pair"), body.get("frame", 0))
    name = clean_save_name(body.get("name") or pair["name"])
    h, w = a.shape[:2]
    b = _resize_to(b, h, w)
    gone = erase_mask(clean_strokes(body.get("strokes"), w, h), w, h)
    upper, under = (a, b) if top == "A" else (b, a)
    mixed = mix_pictures(upper, under, gone)
    main = ".exr" if fmt == "exr" else ".png"
    endings = [main] + ([".psd", "_mask.png"] if layers and fmt != "exr" else [])
    os.makedirs(output_dir, exist_ok=True)
    with _save_lock:
        stem = _next_stem(output_dir, name, endings)
        paths = [os.path.join(output_dir, stem + e) for e in endings]
        for p in paths:                                       # a plain name in a real folder: checked again anyway
            if os.path.dirname(os.path.realpath(p)) != os.path.realpath(output_dir):
                raise CompareError("Video Comparer: the file would be outside the output folder.")
        done = []
        try:
            if fmt == "exr":
                extra = {"A": mixed[..., 3]} if mixed.shape[2] == 4 else {}
                if layers:
                    for layer, x in (("plateA", a), ("plateB", b)):
                        for i, c in enumerate("RGBA"[:x.shape[2]]):
                            extra[f"{layer}.{c}"] = x[..., i]
                    extra["erase.Y"] = gone
                done.append(paths[0])
                _write_exr(paths[0], np.ascontiguousarray(mixed[..., :3]), extra)
            else:
                blobs = [_png_bytes(mixed, 16 if fmt == "png16" else 8)]
                done.append(paths[0])
                with open(paths[0], "xb") as fh:
                    fh.write(blobs[0])
                if layers:
                    from ._psd_writer import write_psd
                    names = ("B", "A") if top == "A" else ("A", "B")

                    def layer(n, x):
                        return {"name": n, "rgb": _u8(x[..., :3]), "alpha": _u8(x[..., 3]) if x.shape[2] == 4 else None}
                    done.append(paths[1])
                    write_psd(paths[1], [layer(names[0], under), {**layer(names[1], upper), "mask": _u8(1.0 - gone)}],
                              _u8(mixed[..., :3]), alpha=_u8(mixed[..., 3]) if mixed.shape[2] == 4 else None)
                    done.append(paths[2])
                    with open(paths[2], "xb") as fh:
                        fh.write(_png_bytes(gone, 8))
        except BaseException:
            for p in done:                                    # never leave half a set behind
                try:
                    os.unlink(p)
                except OSError:
                    pass
            raise
    return {"files": [{"filename": os.path.basename(p), "subfolder": "", "type": "output"} for p in paths],
            "width": w, "height": h}


# ── align from the panel ─────────────────────────────────────────────────
def align_pair(body: dict) -> dict:
    from ._compare_align import MODES, align_frame
    from ._pixel_refs import _pixel_register
    from ._video_comparer_io import save_preview_png
    mode = body.get("mode", "zoom + shift")
    if mode not in MODES[1:]:
        raise CompareError(f"Video Comparer: mode must be one of {', '.join(MODES[1:])}.")
    pair, a, b, frame = _pair_frames(body.get("pair"), body.get("frame", 0))
    out, m = align_frame(a, b, mode)
    if not m["reliable"]:
        return {"aligned": False, "measure": m,
                "message": "The pictures could not be lined up: too different, or too little detail to measure."}
    if not m["moved"]:
        return {"aligned": False, "measure": m, "message": "B already lines up with A."}
    aligned = torch.from_numpy(np.ascontiguousarray(out)).unsqueeze(0)
    prev = save_preview_png(out[..., :3], "B_ALIGNED")
    token = _pixel_register(aligned)
    from ._pixel_refs import _KEEP
    if token not in _KEEP:                                    # larger than the readout budget: it would be gone at once
        raise CompareError("Video Comparer: this frame is too large to keep for Align. Raise 'pixel readout memory' "
                           "in the C2C settings, or use align_b on the node.", 413)
    # the aligned picture is one frame: A frame `frame` belongs to its frame 0
    return {"aligned": True, "measure": m, "pair": remember_pair(pair["a"], token, frame, pair["name"]),
            "frame": frame, "b": {**prev, "width": int(out.shape[1]), "height": int(out.shape[0])},
            "message": f"B now lines up with A. It was off by up to {m['worst_corner_px']:.1f} px."}


def register_routes(server) -> None:
    """POST /c2c/compare/erase_save and /c2c/compare/align."""
    import asyncio

    from aiohttp import web

    def route(work):
        async def handler(request):
            try:
                body = await request.json()
            except Exception:  # noqa: BLE001 - not JSON
                return web.json_response({"error": "the request is not JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "the request must be an object"}, status=400)
            try:
                return web.json_response(await asyncio.get_running_loop().run_in_executor(None, work, body))
            except CompareError as exc:
                return web.json_response({"error": str(exc)}, status=exc.status)
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=400)
            except Exception as exc:  # noqa: BLE001
                import logging
                logging.getLogger("C2C.VideoComparer").exception("compare route failed")
                return web.json_response({"error": f"Video Comparer: {type(exc).__name__}; see the console."},
                                         status=500)
        return handler

    def save(body):
        import folder_paths
        return save_mix(body, folder_paths.get_output_directory())

    server.routes.post("/c2c/compare/erase_save")(route(save))
    server.routes.post("/c2c/compare/align")(route(align_pair))


__all__ = ["CompareError", "align_pair", "clean_save_name", "clean_strokes", "erase_mask", "mix_pictures",
           "register_routes", "remember_pair", "save_mix", "tidy_save_name"]
