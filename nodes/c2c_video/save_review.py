"""Save Video review copy + burn-in (L9.57, owner 2026-10-25: "review copy is only for preview right? if yes, then 1st
option" = '<master>_review.mp4', H.264, OCIO display / view, half resolution, off by default; burn-in "Name + version,
Frame + timecode, Colour spaces, Custom template").

The review is written from the same frames as the master, chunk by chunk through Save's own encoder (no second decode,
no full-size copy in memory): each chunk is converted to the config's display (sRGB - Display) when the frames are in
another space, halved, and burnt in. The master never gets a burn-in. A streamed save (latent + vae) reads its frames
once, so it gets no review copy (said in the result).

Template: four corners "top-left | top-right | bottom-left | bottom-right" with {shot} {version} {frame} {tc} {date}
{artist} {colour}.
"""

from __future__ import annotations

import datetime
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

REVIEW_SUFFIX = "_review"
BURN_MODES = ("standard", "custom", "off")
STANDARD_TEMPLATE = "{shot} {version}|{frame}  {tc}|{colour}|{date}"
REVIEW_DISPLAY = "sRGB - Display"


def review_path(master_path: str) -> str:
    """'<name>_review.mp4' next to the file - next to a sequence's folder, never inside it."""
    p = os.path.normpath(master_path)
    if os.path.isdir(p):
        return p + REVIEW_SUFFIX + ".mp4"
    return os.path.splitext(p)[0] + REVIEW_SUFFIX + ".mp4"


def corners(template: str) -> list[str]:
    parts = [s.strip() for s in str(template or "").split("|")]
    return (parts + ["", "", "", ""])[:4]


class _Safe(dict):
    def __missing__(self, key):                       # an unknown {token} stays as it is
        return "{" + key + "}"


def corner_texts(template: str, ctx: dict[str, Any]) -> list[str]:
    return [c.format_map(_Safe(ctx)) if c else "" for c in corners(template)]


def _font(px: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=max(8, int(px)))      # Pillow >= 10.1: scalable built-in font
    except TypeError:
        return ImageFont.load_default()


def burn(frame_u8: np.ndarray, texts: list[str]) -> np.ndarray:
    """Draw the four corner texts on an RGB uint8 frame (white on a dark box, readable on any picture)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame_u8)
    d = ImageDraw.Draw(im)
    h, w = frame_u8.shape[:2]
    size = max(9, h // 28)
    font, pad = _font(size), max(2, size // 4)
    for k, text in enumerate(texts):
        if not text:
            continue
        x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font)
        tw, th = x1 - x0, y1 - y0
        x = pad if k in (0, 2) else w - tw - 2 * pad
        y = pad if k in (0, 1) else h - th - 3 * pad
        d.rectangle([x - pad, y - pad, x + tw + pad, y + th + 2 * pad], fill=(0, 0, 0))
        d.text((x - x0, y - y0 + pad // 2), text, font=font, fill=(235, 235, 235))
    return np.asarray(im)


SLATE_BG = (16, 16, 16)
SLATE_FG = (235, 235, 235)
SLATE_DIM = (150, 150, 150)


def _fit(d, text: str, font, width: int) -> str:
    """`text` cut with an ellipsis so it is at most `width` px wide (measured with the font)."""
    if width <= 0:
        return ""
    if d.textlength(text, font=font) <= width:
        return text
    lo, hi = 0, len(text)
    while lo < hi:                                      # longest prefix + '...' that fits
        mid = (lo + hi + 1) // 2
        if d.textlength(text[:mid].rstrip() + "...", font=font) <= width:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo].rstrip() + "...") if lo > 0 else ""


def _num(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def slate_lines(info: dict[str, Any]) -> list[tuple[str, str]]:
    """(style, text) rows of the review slate (L9.580); style is title / body / head / gen / foot. Missing values
    print '-'. Only what `info` holds is written (names, numbers, the artist text, model file names)."""
    def g(k, dash="-"):
        v = info.get(k)
        return dash if v is None or v == "" else _num(v)
    rows: list[tuple[str, str]] = [("title", f"{g('shot')}  {g('version', '')}".rstrip())]
    rows.append(("body", f"Date {g('date')}     Artist {g('artist')}"))
    rows.append(("body", f"Frames {g('first')}-{g('last')} ({g('frames')} frames)     TC {g('tc_in')} - {g('tc_out')}"))
    rows.append(("body", f"Size {g('width')}x{g('height')} @ {g('fps')} fps   (review {g('review_width')}x"
                         f"{g('review_height')})   Master {g('format')}"))
    rows.append(("body", f"Colour {g('colour')}"))
    gen = info.get("generation") or {}
    if not gen.get("available"):
        rows.append(("head", f"Generation: not available ({gen.get('why') or 'no graph'})"))
    else:
        where = "upstream of this Save" if gen.get("scope") == "upstream" else "in the whole graph"
        rows.append(("head", f"Generation (from the graph, {gen.get('scope')})"))
        samplers, models = list(gen.get("samplers") or []), list(gen.get("models") or [])
        if not samplers and not models:
            rows.append(("gen", f"none found {where}"))
        for sm in samplers:
            parts = [f"Seed {_num(sm['seed'])}" if "seed" in sm else "Seed -", f"{sm.get('class_type')} #{sm.get('id')}"]
            tail = []
            if "sampler_name" in sm or "scheduler" in sm:
                tail.append(" / ".join(_num(sm[k]) for k in ("sampler_name", "scheduler") if k in sm))
            for k in ("steps", "cfg", "denoise"):
                if k in sm:
                    tail.append(f"{k} {_num(sm[k])}")
            rows.append(("gen", "  ".join(parts) + ("  |  " + "  ".join(tail) if tail else "")))
        if gen.get("more_samplers"):
            rows.append(("gen", f"+{int(gen['more_samplers'])} more sampler(s)"))
        for m in models:
            rows.append(("gen", f"{m.get('kind')}: {m.get('name')}" + (f" @ {_num(m['strength'])}"
                                                                         if "strength" in m else "")))
        if gen.get("more_models"):
            rows.append(("gen", f"+{int(gen['more_models'])} more model(s)"))
    n = int(info.get("slate_frames") or 0)
    rows.append(("foot", f"Review copy - slate {n} frame(s), not part of the shot"))
    return rows


def render_slate(h: int, w: int, rows: list[tuple[str, str]]) -> np.ndarray:
    """The slate card (h, w, 3) uint8: the burn-in's text stack (`_font`, PIL ImageDraw, same colours) on a dark field.
    Too-wide rows are cut with an ellipsis; too many rows shrink the body font to 8 px, then the last generation rows
    become one '+k more' row. Below ~40 px tall only the title is drawn. Never raises for a small frame."""
    from PIL import Image, ImageDraw
    h, w = max(1, int(h)), max(1, int(w))
    im = Image.new("RGB", (w, h), SLATE_BG)
    d = ImageDraw.Draw(im)
    pad = max(2, min(h, w) // 30)
    avail_w = w - 2 * pad
    rows = [(st, str(t)) for st, t in rows]
    if h < 40:
        rows = [r for r in rows if r[0] == "title"][:1]
    title_px = max(9, h // 14)
    body_px = max(9, h // 28)

    def heights_of(rs, bpx):
        tf, bf = _font(title_px), _font(bpx)
        out = []
        for st, _t in rs:
            f = tf if st == "title" else bf
            x0, y0, x1, y1 = d.textbbox((0, 0), "Ag", font=f)
            out.append((y1 - y0) + max(2, (y1 - y0) // 2))
        return out, tf, bf

    def heights(bpx):
        return heights_of(rows, bpx)

    hs, tf, bf = heights(body_px)
    while sum(hs) + 2 * pad > h and body_px > 8:
        body_px -= 1
        hs, tf, bf = heights(body_px)
    if sum(hs) + 2 * pad > h:                           # still too tall: the last generation rows -> '+k more'
        gen_idx = [i for i, (st, _t) in enumerate(rows) if st == "gen"]
        for keep in range(len(gen_idx) - 1, -1, -1):
            cut = gen_idx[keep]
            dropped = len(gen_idx) - keep
            trial = [r for i, r in enumerate(rows) if i not in set(gen_idx[keep:])]
            trial.insert(cut, ("gen", f"+{dropped} more"))
            th, _tf, _bf = heights_of(trial, body_px)
            if sum(th) + 2 * pad <= h or keep == 0:
                rows = trial                            # keep == 0 and still too tall: the bottom rows fall off
                break
        hs, tf, bf = heights(body_px)
    y = pad
    for (st, text), rh in zip(rows, hs):
        if y + rh > h + 1:
            break
        f = tf if st == "title" else bf
        fill = SLATE_DIM if st in ("foot",) else SLATE_FG
        t = _fit(d, text, f, avail_w)
        if t:
            x0, y0, _x1, _y1 = d.textbbox((0, 0), t, font=f)
            d.text((pad - x0, y - y0), t, font=f, fill=fill)
        y += rh
    return np.asarray(im, dtype=np.uint8).copy()


class ReviewFrames:
    """The review frames of `images`, made on read: display transform, half size (even), burn-in. Sliced by Save's
    encoders exactly like an IMAGE batch. L9.580: `slate_frames` copies of the slate card come first (shape[0] grows
    by that many); burn-in frame numbers / timecode keep counting the picture frames only."""

    def __init__(self, images, *, transform=None, cfg=None, burn_mode: str = "standard", template: str = "",
                 ctx: dict[str, Any] | None = None, numbers: list[int] | None = None, timecode: str | None = None,
                 tc_step: int = 1, fps: float = 24.0, slate_rows: list[tuple[str, str]] | None = None,
                 slate_frames: int = 0):
        n, h, w, _c = images.shape
        self._src = images
        self._t = transform
        self._cfg = cfg
        self._burn = burn_mode if burn_mode in BURN_MODES else "standard"
        self._template = STANDARD_TEMPLATE if self._burn == "standard" else str(template or "")
        self._ctx = dict(ctx or {})
        self._numbers = numbers
        self._tc, self._tc_step, self._fps = timecode, int(tc_step or 1), float(fps or 24)
        h2, w2 = max(2, (h // 2) // 2 * 2), max(2, (w // 2) // 2 * 2)        # half size, even for 4:2:0
        self._n = int(n)
        self._slate_n = max(0, int(slate_frames or 0)) if slate_rows is not None else 0
        self._slate = None
        if self._slate_n:                                  # drawn once, at the review size (L9.580)
            self._slate = torch.from_numpy(render_slate(h2, w2, slate_rows).astype(np.float32) / 255.0)
        self.shape = (int(n) + self._slate_n, int(h2), int(w2), 3)
        self.ndim = 4
        self.dtype = torch.float32

    def _frame_ctx(self, i: int) -> dict[str, Any]:
        from .source_meta import frames_to_tc, tc_add
        num = self._numbers[i] if self._numbers and i < len(self._numbers) else i + 1
        tc = tc_add(self._tc, i * self._tc_step, self._fps) if self._tc else frames_to_tc(i, self._fps)
        return dict(self._ctx, frame=num, tc=tc)

    def __getitem__(self, key):
        if isinstance(key, int):
            key = slice(key, key + 1)
            one = True
        else:
            one = False
        a = 0 if key.start is None else int(key.start)
        b = self.shape[0] if key.stop is None else min(int(key.stop), self.shape[0])
        if self._slate_n:                                  # L9.580: slate part, then the picture shifted by N
            N = self._slate_n
            parts = []
            if a < N:
                parts.append(self._slate.unsqueeze(0).expand(max(0, min(b, N) - a), -1, -1, -1).clone())
            if b > N:
                parts.append(self._picture(max(a, N) - N, b - N))
            x = torch.cat(parts, 0) if len(parts) > 1 else (parts[0] if parts else self._picture(0, 0))
            return x[0] if one else x
        x = self._picture(a, b)
        return x[0] if one else x

    def _picture(self, a: int, b: int):
        """Picture frames a..b (source indices): display transform, half size, burn-in."""
        x = self._src[a:b]
        x = (x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x)))[..., :3].float()
        if self._t is not None:
            from .colour_cm import apply
            x = torch.from_numpy(apply(x.cpu().numpy().copy(), self._t[0], inverse=self._t[1], cfg=self._cfg))
        x = torch.nn.functional.interpolate(x.permute(0, 3, 1, 2), size=self.shape[1:3], mode="area")
        x = x.permute(0, 2, 3, 1).clamp(0, 1)
        if self._burn != "off" and self._template:
            u8 = (x.numpy() * 255.0 + 0.5).astype(np.uint8)
            out = np.stack([burn(u8[k], corner_texts(self._template, self._frame_ctx(a + k))) for k in range(len(u8))])
            x = torch.from_numpy(out.astype(np.float32) / 255.0)
        return x

    def cpu(self):
        return self


def write_review(images, *, master_path: str, out_root: str, folder_type: str, fps: float, audio=None,
                 cs_in: str | None, burn_mode: str, template: str, ctx: dict[str, Any], carry: dict | None,
                 quality: int = 70, slate_info: dict[str, Any] | None = None, slate_frames: int = 0) -> dict[str, Any]:
    """Encode '<master>_review.mp4' -> {filename, subfolder, type, path, width, height, frames}."""
    from . import colour_cm as CM
    from . import save_matrix as SM
    from .save_encode import encode_video
    cfg = CM.config()
    transform = None
    if cfg is not None and cs_in and cfg.getColorSpace(cs_in) is not None and cs_in != REVIEW_DISPLAY \
            and REVIEW_DISPLAY in list(cfg.getDisplays()):
        transform = CM.between(cfg, cs_in, REVIEW_DISPLAY)
    n_slate = max(0, int(slate_frames or 0)) if slate_info is not None else 0
    slate_rows = None
    if n_slate:
        slate_rows = slate_lines(dict(slate_info, slate_frames=n_slate,
                                      colour=slate_info.get("colour") or (f"{cs_in} -> {REVIEW_DISPLAY}" if transform
                                                                          else (cs_in or None))))
        audio = shift_audio(audio, n_slate, fps)           # the sound starts with the picture, after the slate
    frames = ReviewFrames(images, transform=transform, cfg=cfg, burn_mode=burn_mode, template=template,
                          ctx=dict(ctx, colour=(f"{cs_in} -> {REVIEW_DISPLAY}" if transform else (cs_in or ""))),
                          numbers=(carry or {}).get("numbers"), timecode=(carry or {}).get("timecode"),
                          tc_step=int((carry or {}).get("step") or 1), fps=fps,
                          slate_rows=slate_rows, slate_frames=n_slate)
    spec = SM.build_spec(SM.Choice("MP4", "H.264", "High", "8", "4:2:0"))
    path = review_path(master_path)
    rel = os.path.relpath(path, out_root).replace("\\", "/") if out_root else os.path.basename(path)
    res = encode_video(frames, spec, path_info=(path, os.path.splitext(os.path.basename(path))[0], rel, folder_type),
                       fps=fps, quality=int(quality), colorspace_in=REVIEW_DISPLAY, colorspace_out=REVIEW_DISPLAY,
                       audio=audio, pad_note=None)
    out = {"filename": res["filename"], "subfolder": res["subfolder"], "type": res["type"], "path": path,
           "width": frames.shape[2], "height": frames.shape[1], "frames": frames.shape[0],
           "burn_in": burn_mode, "display": REVIEW_DISPLAY, "converted_from": cs_in if transform else None}
    if n_slate:
        gen = slate_info.get("generation") or {}
        out["slate_frames"] = n_slate
        out["slate"] = {"scope": gen.get("scope"), "samplers": gen.get("samplers") or [],
                        "models": gen.get("models") or []}
    return out


def shift_audio(audio, n_frames: int, fps: float):
    """A new AUDIO dict with n_frames / fps seconds of silence at the head (the input is left untouched).

    Any Mapping is accepted, not only a dict: Load Video (C2C) hands over a LazyAudio and VHS a LazyAudioMap, both
    Mappings; passing them through unshifted would put the sound n_frames ahead of the picture."""
    if not isinstance(audio, Mapping) or int(n_frames) <= 0:
        return audio
    w = audio.get("waveform")
    if w is None:
        return audio
    sr = int(audio["sample_rate"])
    k = int(round(int(n_frames) / float(fps) * sr))
    if k <= 0:
        return audio
    if not torch.is_tensor(w):
        w = torch.as_tensor(np.asarray(w))
    z = torch.zeros(tuple(w.shape[:-1]) + (k,), dtype=w.dtype, device=w.device)
    base = dict(audio) if isinstance(audio, dict) else {"sample_rate": sr}
    base["waveform"] = torch.cat([z, w], dim=-1)
    return base


def standard_ctx(*, shot: str, version: str | None, artist: str = "") -> dict[str, Any]:
    return {"shot": shot, "version": version or "", "artist": artist,
            "date": datetime.date.today().isoformat()}
