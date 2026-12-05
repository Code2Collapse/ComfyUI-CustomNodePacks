"""Pixel aspect ratio (PAR) for Load Video (C2C) / Save Video (C2C) (L7.116).

Conventions mirror ComfyUI-LTX-Enhanced ltx_enhanced/formats.py (square_size): a PAR is an exact fraction; PAR above 1
WIDENS the width (w * par), below 1 HEIGHTENS the height (h / par), so no dimension ever shrinks and no detail is thrown
away; round half up. PAR 1 changes nothing.

The source PAR is the container / codec sample aspect ratio (PyAV 17: ``stream.sample_aspect_ratio``, read by
source_meta) or an image sequence's PixelAspectRatio header. It describes the CODED frame: a stream turned upright by 90
or 270 degrees has the inverse PAR.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np

from . import source_meta as SMETA

MODES: tuple[str, ...] = ("keep", "to_square")
INFO_KEY = "c2c_par"
MODE_TIP = ("Pixel aspect of anamorphic / non-square-pixel sources (read from the file: container SAR, or the "
            "sequence's PixelAspectRatio). keep: the frames exactly as coded (as before) - the PAR is reported in info, "
            "metadata and video_info so Save Video writes it back. to_square: resample to square pixels in float (no "
            "8-bit step): PAR above 1 widens, below 1 heightens; the size controls (custom size, resolution, "
            "divisible_by, VAE multiple) then apply to the square-pixel picture. Square sources load unchanged. The "
            "video handle output stays at the coded geometry.")


def parse_par(value: Any) -> Fraction:
    """A pixel aspect ratio as an exact fraction: 2, 1.5, "1.09", "4/3", "4:3", [4, 3], Fraction(4, 3)."""
    if isinstance(value, Fraction):
        par = value
    elif isinstance(value, bool):
        raise ValueError(f"a pixel aspect ratio must be a number, got {value!r}")
    elif isinstance(value, int):
        par = Fraction(value)
    elif isinstance(value, float):
        par = Fraction(repr(value)).limit_denominator(10000)
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        par = Fraction(int(value[0]), int(value[1]))
    else:
        text = str(value).strip().replace(":", "/")
        try:
            par = Fraction(text).limit_denominator(10000)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"{value!r} is not a pixel aspect ratio - write it as 2, 1.5 or 4/3") from exc
    if par <= 0:
        raise ValueError(f"a pixel aspect ratio must be above 0, got {value!r}")
    return par


def _half_up(x: Fraction) -> int:
    return math.floor(x + Fraction(1, 2))


def square_size(w: int, h: int, par: Any = 1) -> tuple[int, int]:
    """The square-pixel raster that shows a ``w`` x ``h`` raster of pixel aspect ``par`` at the same geometry."""
    par = parse_par(par)
    if par > 1:
        return max(1, _half_up(int(w) * par)), int(h)
    if par < 1:
        return int(w), max(1, _half_up(int(h) / par))
    return int(w), int(h)


def coded_size(w: int, h: int, par: Any) -> tuple[int, int]:
    """The inverse of square_size: the coded raster of pixel aspect ``par`` for a square-pixel ``w`` x ``h``."""
    par = parse_par(par)
    if par > 1:
        return max(1, _half_up(int(w) / par)), int(h)
    if par < 1:
        return int(w), max(1, _half_up(int(h) * par))
    return int(w), int(h)


def as_pair(par: Any) -> list[int] | None:
    """[num, den], or None for PAR 1 (the convention of video_info["c2c_source"]["pixel_aspect"])."""
    if par is None:
        return None
    f = parse_par(par)
    return None if f == 1 else [f.numerator, f.denominator]


def source_par(raw: Any) -> Fraction:
    """The upright PAR of a probed source handle; 1 when the file says nothing or cannot be read."""
    try:
        if raw.source.kind == "file":
            meta = SMETA._file_meta(raw.source.path, int(raw.stream_index))
        else:
            meta = SMETA._sequence_meta(raw.source.files[0])
        pa = meta.get("pixel_aspect")
        par = parse_par(pa) if pa else Fraction(1)
    except Exception:  # noqa: BLE001 - PAR is metadata: a file it cannot be read from is treated as square
        return Fraction(1)
    if int(getattr(raw, "rotation", 0) or 0) in (90, 270):
        par = 1 / par
    return par


def resample_chunk(chunk: np.ndarray, width: int, height: int) -> np.ndarray:
    """[N, H, W, C] float -> [N, height, width, C] float32, resampled in float: area when the pixel count shrinks,
    else bicubic clamped to the chunk's own range (no ringing past the input, HDR / negative values kept - the
    PAR Desqueeze convention, nodes/pixel_aspect.py _resize)."""
    import torch
    import torch.nn.functional as F

    n, h0, w0, _c = chunk.shape
    if (w0, h0) == (int(width), int(height)):
        return chunk.astype(np.float32, copy=False)
    x = torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.float32)).permute(0, 3, 1, 2)
    if int(width) * int(height) < w0 * h0:
        out = F.interpolate(x, size=(int(height), int(width)), mode="area")
    else:
        out = F.interpolate(x, size=(int(height), int(width)), mode="bicubic", align_corners=False)
        out = out.clamp(float(x.amin()), float(x.amax()))
    return out.permute(0, 2, 3, 1).contiguous().numpy()


def resample_image(image: Any, width: int, height: int) -> Any:
    """An IMAGE tensor [B, H, W, C] resampled the same way (Save Video's resqueeze), frame batches of 16."""
    import torch

    if tuple(image.shape[1:3]) == (int(height), int(width)):
        return image
    outs = [torch.from_numpy(resample_chunk(image[i:i + 16].detach().cpu().float().numpy(), width, height))
            for i in range(0, int(image.shape[0]), 16)]
    return torch.cat(outs, dim=0)


def record(par: Fraction, mode: str, native: tuple[int, int], out: tuple[int, int], applied: bool) -> dict[str, Any]:
    """video_info["c2c_par"]: the source PAR, what Load did, the coded size before and the size after."""
    return {"source": [par.numerator, par.denominator], "mode": str(mode), "applied": bool(applied),
            "from": [int(native[0]), int(native[1])], "to": [int(out[0]), int(out[1])],
            "display_aspect": round(float(Fraction(int(native[0])) * par / max(1, int(native[1]))), 6)}
