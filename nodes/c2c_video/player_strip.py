"""What the player's timeline shows of a whole clip (L9.698): a strip of small pictures and a sound waveform.

Both cover the SOURCE clip from its first to its last frame, whatever the node's selection is, so moving In / Out never
asks for them again. Results are cached on disk next to the previews.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os

import numpy as np

STRIP_VERSION = 1
MAX_TILES, MAX_POINTS = 120, 4000


def _cached(cache_dir: str, kind: str, blob: str, make):
    key = hashlib.sha1(f"{kind}{STRIP_VERSION}|{blob}".encode("utf-8")).hexdigest()
    path = os.path.join(cache_dir, f"{kind}_{key}.json")
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        pass
    data = make()
    tmp = f"{path}.{os.getpid()}.{id(data)}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)
    return data


def strip_picks(n: int, count: int) -> list[int]:
    """`count` frames, each from the middle of its equal share of the clip (so tile k sits over the frames it covers)."""
    count = max(1, min(int(count), MAX_TILES, n))
    return [min(n - 1, int((k + 0.5) * n / count)) for k in range(count)]


def filmstrip(raw, *, size: tuple[int, int], count: int, to_rgb, fmt: str, cache_dir: str) -> dict:
    """{image (JPEG data address, tiles side by side), columns, tile_w, tile_h, frames, total_frames}."""
    from . import read

    n = int(raw.frame_count)
    picks = strip_picks(n, count)

    def make():
        from PIL import Image

        small = raw.scaled(*size)
        tiles = to_rgb(read(small, picks, fmt=fmt))
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(np.concatenate(list(tiles), axis=1))).save(buf, "JPEG", quality=82)
        return {"image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
                "columns": len(picks), "tile_w": int(tiles.shape[2]), "tile_h": int(tiles.shape[1]),
                "frames": picks, "total_frames": n}
    return _cached(cache_dir, "strip", f"{raw.fingerprint()}|{size}|{len(picks)}|{raw.colour.transfer}", make)


def _bins(path: str, stream_index: int, t0: float, duration: float, points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """min / max / rms per equal time slice, over all channels. One pass, about one second of sound in memory."""
    import av

    lo, hi = np.full(points, np.inf), np.full(points, -np.inf)
    sq, cnt = np.zeros(points), np.zeros(points)

    def flush(t, parts, rate):
        pcm = np.concatenate(parts, axis=1)
        b = np.floor((t - t0 + np.arange(pcm.shape[1]) / rate) * points / duration).astype(np.int64)
        keep = (b >= 0) & (b < points)
        if not keep.any():
            return
        b, pcm = b[keep], pcm[:, keep]
        cut = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
        at = b[cut]
        lo[at] = np.minimum(lo[at], np.minimum.reduceat(pcm.min(0), cut))
        hi[at] = np.maximum(hi[at], np.maximum.reduceat(pcm.max(0), cut))
        sq[at] += np.add.reduceat((pcm.astype(np.float64) ** 2).mean(0), cut)
        cnt[at] += np.diff(np.r_[cut, b.size])

    with av.open(path) as c:
        st = next((s for s in c.streams.audio if s.index == stream_index), None) or c.streams.audio[0]
        res = av.AudioResampler(format="fltp", layout=st.layout.name)
        parts, have, start, rate = [], 0, 0.0, 1
        for frame in c.decode(st):
            t = float(frame.pts * st.time_base) if frame.pts is not None else start + have / rate
            rate = int(frame.sample_rate)
            if parts and abs(t - (start + have / rate)) > 0.005:            # a gap in the sound: do not close it
                flush(start, parts, rate)
                parts, have = [], 0
            for f in res.resample(frame):
                if not parts:
                    start = t
                a = f.to_ndarray()
                parts.append(a)
                have += a.shape[1]
            if have >= rate:
                flush(start, parts, rate)
                parts, have = [], 0
            if t > t0 + duration:
                break
        if parts:
            flush(start, parts, rate)
    quiet = cnt == 0
    lo[quiet] = hi[quiet] = 0.0
    return lo, hi, np.sqrt(sq / np.maximum(cnt, 1))


def waveform(raw, *, points: int, cache_dir: str) -> dict:
    """{has_audio, peaks: [[min, max], ...], rms, channels, sample_rate, duration}; `peaks` is empty for a clip without sound."""
    fps = float(raw.fps) or 24.0
    duration = int(raw.frame_count) / fps
    if raw.source.kind != "file" or raw.audio is None or duration <= 0:
        return {"has_audio": False, "peaks": [], "rms": [], "channels": 0, "sample_rate": 0, "duration": duration}
    points = max(16, min(MAX_POINTS, int(points)))

    def make():
        from .probe import get_index_table

        tbl = get_index_table(raw.source.stat_key, stream_index=raw.stream_index)
        lo, hi, rms = _bins(raw.source.path, raw.audio.stream_index, float(tbl.pts_of(0) * tbl.time_base), duration, points)
        return {"has_audio": True, "peaks": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(lo, hi)],
                "rms": [round(float(x), 4) for x in rms], "channels": int(raw.audio.channels),
                "sample_rate": int(raw.audio.sample_rate), "duration": duration}
    return _cached(cache_dir, "wave", f"{raw.fingerprint()}|{points}", make)
