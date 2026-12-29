# PORTED FROM: https://github.com/ausboss/ComfyUI-AusBoss nodes/_grain_match_helpers.py @ d16aec5 (MIT, (c) 2026
# ausboss): grain_profile, same_viewing_size, build_match_table, match_grain; nodes/_grain_helpers.py: measure_noise,
# auto_grain. Changed: values are in Film Grain (MEC)'s own units, the stored table measures this pack's own grain,
# and scene-linear pictures are read in stops (L9.589 U2).
"""Film Grain's auto modes: fit the grain to the picture, or copy the grain of another picture.

How a picture's grain is read: only the plainest fifth of the mid-tone blocks is measured (a Laplacian filter), on the
picture and on copies shrunk up to 12 times. How the strength falls from one size to the next tells the grain's size;
two colour-difference channels tell its colour. What the target already has is taken off first. The stored table
(_grain_match_table.py) holds the same measures of our own grain. Rebuild it after any change of the grain constants:

    python -m nodes.frequency_grain._grain_match --build-table        (from the pack's folder)
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from . import _ops
from ._grain_seed import STOPS_PER_DISPLAY

AUTO_MODES = ("off", "fit to picture", "match grain_from")
SCALES = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
LUMA = (0.2126, 0.7152, 0.0722)
OPPONENT = (LUMA, (0.7071067811865476, -0.7071067811865476, 0.0),
            (0.4082482904638631, 0.4082482904638631, -0.8164965809277261))
LAPLACIAN = ((1.0, -2.0, 1.0), (-2.0, 4.0, -2.0), (1.0, -2.0, 1.0))
LAPLACIAN_MEAN = 6.0 * math.sqrt(2.0 / math.pi)
BLOCK, PLAINEST, MIN_BLOCKS, MID_TONES, MIN_SIDE = 16, 0.2, 8, (0.15, 0.85), 32
NO_GRAIN, SIZE_PULL, COLOR_ROUNDS, AMOUNT_ROUNDS = 1e-4, 0.01, 2, 2
TABLE_ROUGHNESS, TABLE_SIDE, TABLE_SEED, TABLE_AMOUNT = 50.0, 640, 1234, 50.0
TABLE_SIZES = tuple(round(i * 100.0 / 24.0, 4) for i in range(25))
TABLE_COLORS = tuple(float(i * 10) for i in range(11))
# fit to picture (AusBoss units: amount 0-1, grain size in pixels)
FULL_STRENGTH, AUTO_AMOUNT, OWN_GRAIN_FLOOR = 0.15, 0.25, 0.0015
AUTO_AMOUNT_RANGE, AUTO_SIZE_RANGE = (0.05, 1.0), (0.5, 16.0)
MEASURED_FRAMES, NOISE_BINS, NOISE_TOP, NOISE_GAIN, HALF_NORMAL_MEDIAN = 4, 4096, 0.25, 6.0, 0.6744897501960817


def is_linear(frame: torch.Tensor) -> bool:
    rgb = frame[..., :3]
    return bool(rgb.min() < 0.0) or bool(rgb.max() > 1.0)


def _read(frame: torch.Tensor, linear: bool) -> torch.Tensor:
    """H x W x 3 in display units: SDR as it is; scene-linear in stops, scaled so 18 % grey behaves as on screen."""
    x = frame.detach().float()
    x = x[..., :3] if x.shape[-1] >= 3 else x[..., :1].expand(-1, -1, 3)
    if not linear:
        return x.clamp(0.0, 1.0)
    return torch.log2(x.clamp_min(1e-6) / 0.18) / STOPS_PER_DISPLAY + 0.4614


def _luma(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb * rgb.new_tensor(LUMA)).sum(-1)


def measure_noise(image: torch.Tensor, linear: bool = False) -> float:
    """Fine noise in the flat areas as a spread in display units (Immerkaer 1996, with a median)."""
    count = int(image.shape[0])
    picks = sorted({round(i * (count - 1) / (MEASURED_FRAMES - 1)) for i in range(min(count, MEASURED_FRAMES))})
    sigmas = sorted(_frame_noise(image[i], linear) for i in picks)
    return sigmas[len(sigmas) // 2]


def _frame_noise(frame: torch.Tensor, linear: bool) -> float:
    if min(int(frame.shape[0]), int(frame.shape[1])) < 3:
        return 0.0
    luma = _luma(_read(frame, linear))
    kernel = luma.new_tensor(LAPLACIAN).view(1, 1, 3, 3)
    detail = F.conv2d(luma[None, None], kernel).abs().flatten().clamp(max=NOISE_TOP * (1.0 - 1e-6))
    bins = torch.bincount((detail / NOISE_TOP * NOISE_BINS).long(), minlength=NOISE_BINS).cpu()
    middle = int(torch.searchsorted(torch.cumsum(bins, 0), torch.tensor([detail.numel() / 2.0])).item())
    return (min(middle, NOISE_BINS - 1) + 0.5) / NOISE_BINS * NOISE_TOP / (NOISE_GAIN * HALF_NORMAL_MEDIAN)


def auto_grain(height: int, width: int, noise: float) -> Tuple[float, float]:
    """AusBoss's picks: (amount 0-1, grain size in pixels = square root of the megapixels)."""
    size = max(height * width / 1e6, 1e-6) ** 0.5
    amount = AUTO_AMOUNT + max(0.0, noise - OWN_GRAIN_FLOOR) / FULL_STRENGTH
    return (min(max(amount, AUTO_AMOUNT_RANGE[0]), AUTO_AMOUNT_RANGE[1]),
            min(max(size, AUTO_SIZE_RANGE[0]), AUTO_SIZE_RANGE[1]))


def to_amount(a: float) -> float:
    return a * FULL_STRENGTH / _ops._GRAIN_MAX_AMOUNT * 100.0


def to_size(pixels: float) -> float:
    return min(max((pixels - 1.0) / _ops._GRAIN_SIZE_SCALE_MAX * 100.0, 0.0), 100.0)


def fit_values(image: torch.Tensor, amount_times: float, size_times: float, linear: bool) -> Dict[str, float]:
    noise = measure_noise(image, linear)
    a, px = auto_grain(int(image.shape[1]), int(image.shape[2]), noise)
    amount = min(max(a * float(amount_times), 0.0), 1.0)
    pixels = min(max(px * float(size_times), AUTO_SIZE_RANGE[0]), AUTO_SIZE_RANGE[1])
    return {"amount": to_amount(amount), "size": to_size(pixels), "base_amount": to_amount(a), "base_size": to_size(px),
            "noise": noise, "pixels": pixels}


def _blocks(channel: torch.Tensor, luma: torch.Tensor, side: int):
    kernel = channel.new_tensor(LAPLACIAN).view(1, 1, 3, 3)
    detail = F.conv2d(channel[None, None], kernel).abs() / LAPLACIAN_MEAN
    return (F.avg_pool2d(detail, side)[0, 0].flatten(),
            F.avg_pool2d(luma[None, None, 1:-1, 1:-1], side)[0, 0].flatten())


def grain_profile(rgb: torch.Tensor) -> Dict[float, Tuple[float, float]]:
    """{scale: (brightness grain, colour grain)} of one H x W x 3 picture in display units."""
    opponent = torch.einsum("hwc,kc->khw", rgb, rgb.new_tensor(OPPONENT))
    height, width = int(opponent.shape[1]), int(opponent.shape[2])
    out: Dict[float, Tuple[float, float]] = {}
    for scale in SCALES:
        rows, cols = round(height / scale), round(width / scale)
        if min(rows, cols) < MIN_SIDE:
            continue
        shrunk = opponent if scale == 1.0 else F.interpolate(opponent[None], size=(rows, cols), mode="area")[0]
        side = min(BLOCK, max(4, (min(rows, cols) - 2) // 4))
        bright, tone = _blocks(shrunk[0], shrunk[0], side)
        mid = (tone > MID_TONES[0]) & (tone < MID_TONES[1])
        keep = mid if int(mid.sum()) >= MIN_BLOCKS else torch.ones_like(mid)
        # kthvalue-free quantile: torch.quantile refuses more than 16 M values
        ordered = bright[keep].sort().values
        cut = ordered[min(int(PLAINEST * (ordered.numel() - 1) + 0.999), ordered.numel() - 1)]
        chosen = keep & (bright <= cut)
        rg, _ = _blocks(shrunk[1], shrunk[0], side)
        yb, _ = _blocks(shrunk[2], shrunk[0], side)
        out[scale] = (float(bright[chosen].mean()), float(((rg[chosen] ** 2 + yb[chosen] ** 2) / 2.0).sqrt().mean()))
    return out


def same_viewing_size(rgb: torch.Tensor, height: int, width: int, linear: bool) -> torch.Tensor:
    """The reference (H x W x 3) scaled to the megapixels of a height x width picture, its shape kept."""
    rh, rw = int(rgb.shape[0]), int(rgb.shape[1])
    factor = math.sqrt(height * width / max(rh * rw, 1))
    rows, cols = max(1, round(rh * factor)), max(1, round(rw * factor))
    if (rows, cols) == (rh, rw):
        return rgb
    res = F.interpolate(rgb.movedim(-1, 0)[None], size=(rows, cols), mode="bicubic", antialias=True,
                        align_corners=False)[0].movedim(0, -1)
    return res if linear else res.clamp(0.0, 1.0)


def table_cell(size: float, color: float) -> Tuple[list, list]:
    grey = torch.full((1, TABLE_SIDE, TABLE_SIDE, 3), 0.5)
    img, _ = _ops.film_grain(grey, TABLE_AMOUNT, size, TABLE_ROUGHNESS, color, TABLE_SEED, False,
                             response=("flat", 1.0))
    prof = grain_profile(img[0])
    unit = TABLE_AMOUNT / 100.0
    return ([round(prof[s][0] / unit, 6) for s in SCALES], [round(prof[s][1] / unit, 6) for s in SCALES])


def build_match_table() -> dict:
    """Our own grain, measured: brightness and colour grain at every scale per amount 100."""
    luma, chroma = [], []
    for size in TABLE_SIZES:
        cells = [table_cell(size, color) for color in TABLE_COLORS]
        luma.append([c[0] for c in cells])
        chroma.append([c[1] for c in cells])
    return {"sizes": list(TABLE_SIZES), "colors": list(TABLE_COLORS), "scales": list(SCALES),
            "luma": luma, "chroma": chroma}


def _ratio(weights, top, bottom) -> float:
    return sum(w * t for w, t in zip(weights, top)) / max(sum(w * b for w, b in zip(weights, bottom)), 1e-12)


def match_grain(reference: torch.Tensor, image: torch.Tensor, roughness: float, seed: int,
                log_space: bool = False) -> dict:
    """Amount, size and color (node units) that give `image` grain like `reference`'s. "found" is False when the
    reference has no grain `image` does not already have. Both are read from their first frame."""
    height, width = int(image.shape[1]), int(image.shape[2])
    if min(height, width) < MIN_SIDE * 2:
        raise ValueError(f"Film Grain: the picture is too small to match grain to ({width}x{height}); it needs at "
                         f"least {MIN_SIDE * 2} pixels a side.")
    first = image[:1].detach().float().cpu()
    ref = reference[0].detach().float().cpu()
    linear, ref_linear = log_space or is_linear(first), log_space or is_linear(ref)
    wanted = grain_profile(same_viewing_size(_read(ref, ref_linear), height, width, ref_linear))
    own = grain_profile(_read(first[0], linear))
    from ._grain_match_table import TABLE as table
    columns = [table["scales"].index(s) for s in SCALES if s in wanted and s in own]
    scales = [table["scales"][i] for i in columns]
    if len(scales) < 2:
        raise ValueError(f"Film Grain: the picture on grain_from is too narrow to read; it needs about "
                         f"{MIN_SIDE * 2} pixels a side.")
    bright = [math.sqrt(max(wanted[s][0] ** 2 - own[s][0] ** 2, 0.0)) for s in scales]
    colour = [math.sqrt(max(wanted[s][1] ** 2 - own[s][1] ** 2, 0.0)) for s in scales]
    if max(bright) < NO_GRAIN:
        return {"amount": 0.0, "size": 0.0, "color": 0.0, "found": False}
    weights = [b * b / max(wanted[s][0] ** 2, 1e-12) for b, s in zip(bright, scales)]
    total = max(sum(weights), 1e-12)
    sizes, colors = table["sizes"], table["colors"]

    def fit(color_at: int):
        best = None
        for size_at, size in enumerate(sizes):
            row = [table["luma"][size_at][color_at][i] for i in columns]
            logs = [math.log(max(b, 1e-6) / max(x, 1e-9)) for b, x in zip(bright, row)]
            level = sum(w * v for w, v in zip(weights, logs)) / total
            pixels = 1.0 + size / 100.0 * _ops._GRAIN_SIZE_SCALE_MAX
            error = (sum(w * (v - level) ** 2 for w, v in zip(weights, logs))
                     + SIZE_PULL * total * math.log(pixels) ** 2)
            if best is None or error < best[0]:
                best = (error, math.exp(level), size_at)
        return best[1], best[2]

    color_at = colors.index(50.0)
    for _ in range(COLOR_ROUNDS):
        _, size_at = fit(color_at)
        share = _ratio(weights, colour, bright)
        color_at = min(range(len(colors)), key=lambda k: abs(share - _ratio(
            weights, [table["chroma"][size_at][k][i] for i in columns],
            [table["luma"][size_at][k][i] for i in columns])))
    level, size_at = fit(color_at)
    size, color = float(sizes[size_at]), float(colors[color_at])
    amount = min(level * 100.0, 100.0)
    want = sum(w * v for w, v in zip(weights, bright)) / total
    for _ in range(AMOUNT_ROUNDS):                            # check on the picture itself, its tones included
        if amount <= 0.0:
            break
        got_img, _ = _ops.film_grain(first, amount, size, roughness, color, seed, False, per_frame_seed=True,
                                     log_space=log_space)
        trial = grain_profile(_read(got_img[0], linear))
        got = sum(w * math.sqrt(max(trial[s][0] ** 2 - own[s][0] ** 2, 1e-12))
                  for w, s in zip(weights, scales)) / total
        amount = min(max(amount * want / max(got, 1e-9), 0.0), 100.0)
    return {"amount": amount, "size": size, "color": color, "found": True}


def match_values(reference, image, roughness, seed, amount_times, size_times, color_times, log_space=False) -> dict:
    found = match_grain(reference, image, roughness, seed, log_space)
    pixels = (1.0 + found["size"] / 100.0 * _ops._GRAIN_SIZE_SCALE_MAX) * float(size_times)
    return {"amount": min(max(found["amount"] * float(amount_times), 0.0), 100.0), "size": to_size(pixels),
            "color": min(max(found["color"] * float(color_times), 0.0), 100.0), "base_amount": found["amount"],
            "base_size": found["size"], "base_color": found["color"], "found": found["found"]}


def _write_table() -> None:
    import json
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_grain_match_table.py")
    table = build_match_table()
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# GENERATED by: python -m nodes.frequency_grain._grain_match --build-table (do not edit)\n"
                 "# Film Grain (MEC)'s own grain at every size and colour, measured by grain_profile.\nTABLE = {\n")
        for key in ("sizes", "colors", "scales"):
            fh.write(f'    "{key}": {json.dumps(table[key])},\n')
        for key in ("luma", "chroma"):
            fh.write(f'    "{key}": [\n')
            for row in table[key]:
                fh.write("        [" + ",\n         ".join(json.dumps(cell) for cell in row) + "],\n")
            fh.write("    ],\n")
        fh.write("}\n")
    print("wrote", path)


if __name__ == "__main__":
    import sys
    if "--build-table" in sys.argv[1:]:
        _write_table()
    else:
        print(__doc__)
