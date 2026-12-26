"""Universal media I/O for VideoComparerMEC.

Decodes:
  - Still images: .png .jpg .jpeg .bmp .webp .tif .tiff (via imageio / cv2)
  - HDR images:   .exr .hdr (via cv2 IMREAD_UNCHANGED, or imageio FreeImage)
  - Video:        .mp4 .mov .avi .mkv .webm .gif (via imageio_ffmpeg)
  - Audio:        .wav .mp3 .flac .ogg .aac .m4a (via soundfile / librosa)

Returns a normalised dict:
    {
      "frames":      torch.Tensor (B, H, W, 3) float32 in [0,1]  (None if pure audio)
      "fps":         float                                       (1.0 if still)
      "frame_count": int
      "audio":       torch.Tensor (channels, samples) float32    (None if no audio)
      "audio_sr":    int                                         (0 if no audio)
      "source_bits": int   # detected source bit depth (8/16/32)
      "source_path": str
      "kind":        "image" | "video" | "audio" | "audio+video"
    }

No stub paths. Each codec branch is fully wired and returns real tensors.
"""

from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import os
from typing import Optional

import numpy as np
import torch


_IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
_HDR_EXTS = {".exr", ".hdr"}
_VID_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".gif", ".m4v"}
_AUD_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".aac", ".m4a", ".opus"}


def _to_float01(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Return (float32 [0,1] HWC RGB, detected source bit depth)."""
    src_bits = 8
    if arr.dtype == np.uint8:
        out = arr.astype(np.float32) / 255.0
        src_bits = 8
    elif arr.dtype == np.uint16:
        out = arr.astype(np.float32) / 65535.0
        src_bits = 16
    elif arr.dtype in (np.float16, np.float32, np.float64):
        out = arr.astype(np.float32)
        src_bits = 32
    else:
        # fall back: rescale to [0,1] using dtype range
        info = np.iinfo(arr.dtype) if np.issubdtype(arr.dtype, np.integer) else None
        if info is not None:
            out = (arr.astype(np.float32) - info.min) / max(1, info.max - info.min)
            src_bits = int(np.dtype(arr.dtype).itemsize * 8)
        else:
            out = arr.astype(np.float32)
            src_bits = 32

    if out.ndim == 2:
        out = np.stack([out, out, out], axis=-1)
    elif out.ndim == 3:
        if out.shape[2] == 4:
            out = out[..., :3]
        elif out.shape[2] == 1:
            out = np.repeat(out, 3, axis=2)
        elif out.shape[2] == 2:
            # GA -> grey
            g = out[..., 0:1]
            out = np.concatenate([g, g, g], axis=2)
        elif out.shape[2] > 4:
            out = out[..., :3]
    else:
        raise ValueError(f"Unsupported image array shape: {out.shape}")
    return out, src_bits


def _load_image_any(path: str) -> tuple[np.ndarray, int]:
    """Decode a single image (any common format incl. EXR/HDR)."""
    ext = os.path.splitext(path)[1].lower()
    # HDR/EXR: OpenImageIO first (agy review / c2c_backend_audit: pip OpenCV builds have EXR switched off, so the
    # cv2 path returned None on Windows and EXR fell through to readers that cannot open it). Full float, unclamped.
    if ext in _HDR_EXTS:
        try:
            import OpenImageIO as oiio  # type: ignore
            inp = oiio.ImageInput.open(path)
            if inp is not None:
                try:
                    data = inp.read_image(oiio.FLOAT)          # positional: the format= keyword is ignored
                finally:
                    inp.close()
                if data is not None:
                    return _to_float01(np.asarray(data, dtype=np.float32))
        except Exception:
            pass
        try:
            import cv2  # type: ignore
            arr = cv2.imread(path, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
            if arr is not None:
                # cv2 returns BGR
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    arr = arr[..., ::-1]
                return _to_float01(arr)
        except Exception:
            pass
        # fall through to imageio
    # Try imageio v3
    try:
        import imageio.v3 as iio  # type: ignore
        arr = np.asarray(iio.imread(path))
        return _to_float01(arr)
    except Exception:
        pass
    # Last resort: PIL
    from PIL import Image
    img = Image.open(path)
    img.load()
    return _to_float01(np.asarray(img))


def _load_video_frames(path: str, max_frames: int = 0) -> tuple[np.ndarray, float, int]:
    """Decode a video as (frames HxWx3 float32 [0,1] stack, fps, src_bits)."""
    import imageio.v3 as iio  # type: ignore
    try:
        meta = iio.immeta(path, plugin="pyav")
        fps = float(meta.get("fps", 24.0) or 24.0)
    except Exception:
        fps = 24.0
    frames: list[np.ndarray] = []
    src_bits = 8
    # Use pyav-backed reader (handles mp4/mov/mkv reliably). imiter() returns a
    # generator wrapping a PyAV container; on `break` (max_frames) or a mid-loop
    # exception the generator is abandoned, and PyAV's C-level __dealloc__ is NOT
    # a reliable close (GC timing / circular refs / libav build differ across
    # platforms — worse on Linux), leaking the open container. Explicitly
    # gen.close() in finally raises GeneratorExit at the suspension point so the
    # container is released deterministically on every exit path.
    try:
        _gen = iio.imiter(path, plugin="pyav")
        try:
            for i, fr in enumerate(_gen):
                f01, sb = _to_float01(np.asarray(fr))
                src_bits = max(src_bits, sb)
                frames.append(f01)
                if max_frames and len(frames) >= max_frames:
                    break
        finally:
            try:
                _gen.close()
            except Exception:
                pass
    except Exception:
        # fallback: imageio v2 + ffmpeg. This path spawns an ffmpeg SUBPROCESS;
        # it MUST be closed even if decoding raises mid-loop, or the ffmpeg child
        # is orphaned and keeps consuming CPU (a leaked process under ComfyUI).
        # try/finally guarantees rd.close() reaps it on every exit path.
        import imageio as iio2  # type: ignore
        rd = iio2.get_reader(path)
        try:
            try:
                md = rd.get_meta_data()
                fps = float(md.get("fps", fps) or fps)
            except Exception:
                pass
            for i, fr in enumerate(rd):
                f01, sb = _to_float01(np.asarray(fr))
                src_bits = max(src_bits, sb)
                frames.append(f01)
                if max_frames and len(frames) >= max_frames:
                    break
        finally:
            rd.close()
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return np.stack(frames, axis=0), fps, src_bits


def _load_audio(path: str) -> tuple[np.ndarray, int]:
    """Decode audio. Returns (channels, samples) float32, sample_rate."""
    try:
        import soundfile as sf  # type: ignore
        data, sr = sf.read(path, always_2d=True, dtype="float32")
        # sf returns (samples, channels)
        return data.T.astype(np.float32), int(sr)
    except Exception:
        pass
    # librosa fallback (handles mp3/m4a/aac via audioread)
    import librosa  # type: ignore
    y, sr = librosa.load(path, sr=None, mono=False)
    if y.ndim == 1:
        y = y[None, :]
    return y.astype(np.float32), int(sr)


def _try_extract_audio_from_video(path: str) -> tuple[Optional[np.ndarray], int]:
    """Best-effort audio extraction from a video container via pyav."""
    try:
        import av  # type: ignore
        container = av.open(path)
        astream = next((s for s in container.streams if s.type == "audio"), None)
        if astream is None:
            container.close()
            return None, 0
        sr = int(astream.rate or 48000)
        chunks: list[np.ndarray] = []
        try:  # L9.525: a Stop inside the decode loop still closes the container
            for frame in container.decode(audio=0):
                _ic_check()  # L9.525: Stop button
                a = frame.to_ndarray()
                if a.ndim == 1:
                    a = a[None, :]
                n_ch = len(frame.layout.channels) if getattr(frame, "layout", None) is not None else a.shape[0]
                if getattr(frame.format, "is_packed", False) and a.shape[0] == 1 and n_ch > 1:
                    a = a.reshape(-1, n_ch).T                       # interleaved L R L R ... -> [channels, samples]
                # audit (c2c_backend_audit _video_comparer_io.py:198-206): the chunks were cast to float32 BEFORE the
                # integer check, so 16-bit PCM stayed at +-32767 (about +90 dB). Scale each chunk by its own int range.
                if np.issubdtype(a.dtype, np.integer):
                    a = a.astype(np.float32) / float(np.iinfo(a.dtype).max)
                chunks.append(a.astype(np.float32))
        finally:
            container.close()
        if not chunks:
            return None, sr
        return np.concatenate(chunks, axis=-1).astype(np.float32), sr
    except Exception:
        return None, 0


def decode_media(path: str, max_frames: int = 0) -> dict:
    """Universal entry point.  See module docstring for return schema."""
    if not path:
        raise ValueError("decode_media: empty path")
    if not os.path.isabs(path):
        # resolve against ComfyUI input dir
        try:
            import folder_paths  # type: ignore
            cand = os.path.join(folder_paths.get_input_directory(), path)
            if os.path.isfile(cand):
                path = cand
        except Exception:
            pass
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    ext = os.path.splitext(path)[1].lower()
    if ext in _AUD_EXTS:
        audio, sr = _load_audio(path)
        return {
            "frames": None,
            "fps": 1.0,
            "frame_count": 0,
            "audio": torch.from_numpy(audio),
            "audio_sr": sr,
            "source_bits": 32,
            "source_path": path,
            "kind": "audio",
        }

    if ext in _VID_EXTS:
        frames_np, fps, sb = _load_video_frames(path, max_frames=max_frames)
        audio_np, asr = _try_extract_audio_from_video(path)
        return {
            "frames": torch.from_numpy(frames_np),
            "fps": fps,
            "frame_count": int(frames_np.shape[0]),
            "audio": torch.from_numpy(audio_np) if audio_np is not None else None,
            "audio_sr": asr,
            "source_bits": sb,
            "source_path": path,
            "kind": "audio+video" if audio_np is not None else "video",
        }

    # default: still image (covers _IMG_EXTS + _HDR_EXTS + unknowns)
    img_np, sb = _load_image_any(path)
    arr = img_np[None, ...]  # (1,H,W,3)
    return {
        "frames": torch.from_numpy(arr),
        "fps": 1.0,
        "frame_count": 1,
        "audio": None,
        "audio_sr": 0,
        "source_bits": sb,
        "source_path": path,
        "kind": "image",
    }


# L9.196 (A25 audit P2): INPUT_TYPES runs on every /object_info, and this walked the WHOLE input folder each time (an
# input folder with EXR sequences = tens of thousands of entries per refresh; folder walks in request paths froze the
# server for 20-60 s before, memory ui-perf-audit). Now: cached for a few seconds per (root, subfolders), at most
# MAX_DEPTH folders deep and MAX_ENTRIES files, hidden folders skipped.
LIST_TTL_S = 15.0
MAX_DEPTH = 3
MAX_ENTRIES = 5000
_LIST_CACHE: dict = {}


def list_input_media(subfolders: bool = True) -> list[str]:
    """Enumerate what in ComfyUI's input dir we can decode (bounded and briefly cached - see above)."""
    try:
        import folder_paths  # type: ignore
        root = folder_paths.get_input_directory()
    except Exception:
        return []
    if not os.path.isdir(root):
        return []
    import time
    key = (os.path.abspath(root), bool(subfolders))
    hit = _LIST_CACHE.get(key)
    if hit is not None and time.monotonic() - hit[0] < LIST_TTL_S:
        return list(hit[1])
    out: list[str] = []
    all_exts = _IMG_EXTS | _HDR_EXTS | _VID_EXTS | _AUD_EXTS
    base_depth = os.path.abspath(root).rstrip(os.sep).count(os.sep)
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if not d.startswith(".")]
        if os.path.abspath(dp).rstrip(os.sep).count(os.sep) - base_depth >= MAX_DEPTH:
            dn[:] = []
        for n in fn:
            if os.path.splitext(n)[1].lower() in all_exts:
                out.append(os.path.relpath(os.path.join(dp, n), root).replace("\\", "/"))
                if len(out) >= MAX_ENTRIES:
                    break
        if not subfolders or len(out) >= MAX_ENTRIES:
            break
    out.sort()
    _LIST_CACHE[key] = (time.monotonic(), out)
    return list(out)


# ── previews of tensor inputs for the in-browser comparer (A9, L2.26) ─────────────────────────────────
# The widget compares A and B LIVE in the browser, but it could only load files from the input folder: with
# image_a / image_b wired from upstream nodes (the usual case) it had nothing to show, and the node returned no
# `ui` payload either, so even a Queue left it empty. After each run the node now writes browser-playable
# previews of its tensor inputs here and hands them to the widget.

PREVIEW_MAX_LONG = 1280      # long edge of the browser preview; the server-side modes keep full precision
PREVIEW_MAX_FRAMES = 600


def _preview_dir() -> tuple[str, str]:
    """(absolute dir, subfolder) inside ComfyUI's temp folder (cleared by ComfyUI at start-up)."""
    import folder_paths  # type: ignore
    sub = "c2c_compare"
    path = os.path.join(folder_paths.get_temp_directory(), sub)
    os.makedirs(path, exist_ok=True)
    return path, sub


def _even_scale(w: int, h: int, max_long: int) -> tuple[int, int]:
    s = min(1.0, float(max_long) / float(max(w, h)))
    return max(2, int(round(w * s)) // 2 * 2), max(2, int(round(h * s)) // 2 * 2)


def _to_uint8_frames(images: torch.Tensor, max_frames: int, max_long: int) -> np.ndarray:
    """[N,H,W,3] float 0-1 -> uint8, capped and downscaled with area filtering.

    L9.282: through the shared chunked encoder (nodes/_c2c_preview_encode.py): a few frames at a time, downscaled on
    the tensor's device before anything is copied (the whole-slice clamp copy cost +4.1 GB for 120 x 1080p)."""
    try:
        from ._c2c_preview_encode import preview_frames
    except ImportError:  # loaded top-level (tests)
        from _c2c_preview_encode import preview_frames
    n = min(int(images.shape[0]), int(max_frames))
    h, w = int(images.shape[1]), int(images.shape[2])
    nw, nh = _even_scale(w, h, max_long)
    out = np.empty((n, nh, nw, 3), np.uint8)                  # filled a few frames at a time: one copy, not two
    for s0 in range(0, n, 8):
        _ic_check()  # L9.525: Stop button
        frames, why = preview_frames(images[s0:min(n, s0 + 8), ..., :3], size=(nw, nh))
        if frames is None:
            raise RuntimeError(why)
        for k, f in enumerate(frames):
            out[s0 + k] = f
    return out


# L9.404 (2026-12-22): previews of frames WITH alpha. The browser plays VP9 yuva420p in WebM with transparency
# (libvpx writes the alpha as BlockAdditional + alpha_mode=1), so Save Video's preview / A-B source of RGBA frames is
# written that way instead of an opaque H.264 MP4 (black covered the player's checkerboard). Same encoder, pixel format
# and settings as Load Video's alpha proxy (c2c_video/routes.py _encode_alpha_preview). When this PyAV/FFmpeg build
# cannot write it (routes._alpha_encoder_available) the opaque H.264 preview of today is written and the caller says so.
ALPHA_FALLBACK_NOTE = ("alpha preview: this PyAV/FFmpeg build has no VP9 encoder for yuva420p (libvpx-vp9), so the "
                       "preview is shown opaque (H.264); the written file keeps its alpha.")


def alpha_preview_available() -> bool:
    """True when VP9 yuva420p WebM can be written (the same check Load Video's alpha proxy uses)."""
    try:
        from .c2c_video.routes import _alpha_encoder_available
    except ImportError:  # loaded top-level (tests)
        try:
            from c2c_video.routes import _alpha_encoder_available  # type: ignore
        except ImportError:
            return False
    try:
        return bool(_alpha_encoder_available())
    except Exception:  # noqa: BLE001
        return False


def encode_alpha_webm(path: str, rows, width: int, height: int, fps: float, check=None) -> int:
    """Encode RGBA uint8 frames (an iterable of HxWx4 arrays at width x height) as VP9 yuva420p WebM at ``path``.
    BT.709 limited, tagged, as every C2C proxy. Returns the number of frames written; raises on any failure (the
    caller removes the partial file). ``check`` is called before each frame (the Stop button)."""
    from fractions import Fraction

    import av  # type: ignore

    from .c2c_video.routes import _ALPHA_CODEC, _ALPHA_PIX, _PREVIEW_GOP
    from .c2c_video.testmedia import _rgb_to_yuv, _tag_bt709

    container = av.open(path, mode="w", format="webm")
    k = 0
    try:
        stream = container.add_stream(_ALPHA_CODEC, rate=Fraction(float(fps or 24.0)).limit_denominator(1_000_000))
        stream.width, stream.height, stream.pix_fmt = int(width), int(height), _ALPHA_PIX
        _tag_bt709(stream)
        stream.codec_context.gop_size = _PREVIEW_GOP
        stream.options = {"crf": "32", "b": "0", "deadline": "realtime", "cpu-used": "8",
                          "g": str(_PREVIEW_GOP), "auto-alt-ref": "0"}
        for row in rows:
            if check is not None:
                check()
            row = np.ascontiguousarray(row)
            if row.shape[-1] < 4:                              # an opaque frame in an alpha clip
                row = np.dstack([row[..., :3], np.full(row.shape[:2], 255, np.uint8)])
            vf = _rgb_to_yuv(row, _ALPHA_PIX)
            vf.pts = k
            k += 1
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    finally:
        container.close()
    return k


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _save_alpha_preview_media(images: torch.Tensor, tag: str, fps: float) -> tuple[Optional[dict], str]:
    """The RGBA preview of save_preview_media: one frame -> RGBA PNG, a batch -> VP9 yuva420p WebM.
    -> (result, "") or (None, why) when the opaque preview has to be written instead."""
    import hashlib
    import time as _time

    from PIL import Image

    try:
        from ._c2c_preview_encode import iter_preview_frames, preview_frames
        from ._temp_retire import prefixed, retire
    except ImportError:  # loaded top-level (tests)
        from _c2c_preview_encode import iter_preview_frames, preview_frames
        from _temp_retire import prefixed, retire
    n = min(int(images.shape[0]), int(PREVIEW_MAX_FRAMES))
    if n > 1 and not alpha_preview_available():
        return None, ALPHA_FALLBACK_NOTE
    out_dir, sub = _preview_dir()
    nw, nh = _even_scale(int(images.shape[2]), int(images.shape[1]), PREVIEW_MAX_LONG)
    rgba = images[:n, ..., :4]                                  # a view: no copy
    prefix = prefixed(tag)
    stem = f"{prefix}{hashlib.sha1(f'{_time.time_ns()}|{tag}|{(n, nh, nw, 4)}'.encode()).hexdigest()[:12]}"
    meta = {"subfolder": sub, "type": "temp", "frames": n, "fps": float(fps or 24.0), "alpha": True}
    if n == 1:
        frames, why = preview_frames(rgba[:1], size=(nw, nh))
        if frames is None:
            return None, f"alpha preview: {why}"
        name = f"{stem}.png"
        Image.fromarray(np.ascontiguousarray(frames[0]), "RGBA").save(os.path.join(out_dir, name), compress_level=1)
        retire(out_dir, prefix)
        return {**meta, "filename": name, "kind": "image", "frames": 1}, ""
    name = f"{stem}.webm"
    path = os.path.join(out_dir, name)
    try:
        encode_alpha_webm(path, (row for _i, row in iter_preview_frames(rgba, chunk=8, size=(nw, nh))),
                          nw, nh, meta["fps"])
    except BaseException as exc:  # noqa: BLE001 - the opaque preview is written instead, and the node says why
        _remove_quietly(path)                       # L9.525: a stopped / failed write leaves no partial preview
        if not isinstance(exc, Exception):
            raise                                   # Stop button / KeyboardInterrupt keep their meaning
        return None, f"alpha preview failed ({type(exc).__name__}: {exc})"[:240] + " - shown opaque."
    retire(out_dir, prefix)
    return {**meta, "filename": name, "kind": "video"}, ""


def write_alpha_proxy(images, fps: float, tag: str) -> tuple[Optional[dict], str]:
    """L9.404: Save Video's preview-first / A-B source proxy of RGBA frames as VP9 yuva420p WebM - the alpha twin of
    c2c_video.save_encode.write_proxy (same folder, size cap, frame cap, per-node names and Stop check).
    -> (proxy dict with "alpha": True, "") or (None, why) when the caller should write the opaque proxy instead."""
    import uuid

    from .c2c_video import save_encode as SE

    n = int(images.shape[0])
    if n == 0 or n > SE.PROXY_MAX_FRAMES:
        return None, ""
    if not alpha_preview_available():
        return None, ALPHA_FALLBACK_NOTE
    fp = SE._import_folder_paths()
    sub = "c2c_save_video"
    out_dir = os.path.join(fp.get_temp_directory(), sub)
    os.makedirs(out_dir, exist_ok=True)
    try:
        from ._temp_retire import prefixed, retire
    except ImportError:  # loaded top-level (tests)
        from _temp_retire import prefixed, retire
    prefix = prefixed(tag)
    name = f"{prefix}{uuid.uuid4().hex[:12]}.webm"
    _, h, w, _ = images.shape
    scale = min(1.0, SE.PROXY_MAX_LONG / float(max(h, w)))
    nw, nh = max(2, int(round(w * scale / 2)) * 2), max(2, int(round(h * scale / 2)) * 2)
    path = os.path.join(out_dir, name)

    def rows():
        for a in range(0, n, 32):
            _ic_check()  # L9.525: Stop button
            x = images[a:min(n, a + 32)]
            x = x.detach().float().cpu() if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float32)
            x = torch.nan_to_num(x[..., :4], nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
            if x.shape[-1] < 4:
                x = torch.cat([x[..., :3], torch.ones_like(x[..., :1])], dim=-1)
            if (nh, nw) != tuple(x.shape[1:3]):
                x = torch.nn.functional.interpolate(x.permute(0, 3, 1, 2), size=(nh, nw), mode="area"
                                                    ).permute(0, 2, 3, 1)
            yield from (x * 255.0 + 0.5).to(torch.uint8).numpy()

    try:
        encode_alpha_webm(path, rows(), nw, nh, fps, check=SE._ic_check)
    except BaseException as exc:
        _remove_quietly(path)                       # L9.584: a stopped / failed write leaves no partial proxy
        if not isinstance(exc, Exception):
            raise                                   # Stop button / KeyboardInterrupt keep their meaning
        try:
            from comfy.model_management import InterruptProcessingException  # type: ignore
            if isinstance(exc, InterruptProcessingException):
                raise
        except ImportError:
            pass
        return None, f"alpha preview failed ({type(exc).__name__}: {exc})"[:240] + " - shown opaque."
    retire(out_dir, prefix)
    return {"filename": name, "subfolder": sub, "type": "temp", "frames": n, "width": nw, "height": nh,
            "alpha": True}, ""


def save_preview_media(images: Optional[torch.Tensor], tag: str, fps: float = 24.0,
                       alpha: bool = False) -> Optional[dict]:
    """Write a preview of an IMAGE batch the browser can show: one frame -> PNG, a batch -> H.264 MP4 (WebM when
    no H.264 encoder exists, PNG of the first frame as the last resort). Returns ComfyUI's {filename, subfolder,
    type} plus {kind, frames, fps}, or None when there is nothing to show.
    L9.404: alpha=True with RGBA frames writes VP9 yuva420p WebM (one frame: RGBA PNG) and adds "alpha": True; when
    that cannot be written the opaque preview below comes back with "alpha": False and the reason in "alpha_note".
    alpha=False (the default) is exactly the previous behaviour: same file, same fields."""
    lazy = bool(getattr(images, "opaque_alpha_view", False))    # L9.657: save_encode._OpaqueAlphaView, read in chunks
    if images is None or not (isinstance(images, torch.Tensor) or lazy) or images.ndim != 4 or images.shape[0] == 0:
        return None
    if alpha and int(images.shape[-1]) >= 4:
        res, why = _save_alpha_preview_media(images, tag, fps)
        if res is not None:
            return res
        out = save_preview_media(images, tag, fps)
        return None if out is None else {**out, "alpha": False, "alpha_note": why}
    import hashlib
    import time as _time

    from PIL import Image

    out_dir, sub = _preview_dir()
    # L9.169: stream - each chunk of small frames goes straight into the encoder (the whole preview batch used to sit
    # in RAM as one uint8 array first: 600 x 1280x720 = 1.6 GB at the cap).
    try:
        from ._c2c_preview_encode import iter_preview_frames
    except ImportError:  # loaded top-level (tests)
        from _c2c_preview_encode import iter_preview_frames
    n = min(int(images.shape[0]), int(PREVIEW_MAX_FRAMES))
    nw, nh = _even_scale(int(images.shape[2]), int(images.shape[1]), PREVIEW_MAX_LONG)
    rgb = images[:n, ..., :3]                                   # a view: no copy
    try:
        from ._temp_retire import prefixed, retire           # L9.282 P2.4: per-node names, older ones retired
    except ImportError:  # loaded top-level (tests)
        from _temp_retire import prefixed, retire
    prefix = prefixed(tag)
    stem = f"{prefix}{hashlib.sha1(f'{_time.time_ns()}|{tag}|{(n, nh, nw, 3)}'.encode()).hexdigest()[:12]}"
    meta = {"subfolder": sub, "type": "temp", "frames": n, "fps": float(fps or 24.0)}
    if n > 1:
        name = None
        try:
            from fractions import Fraction

            import av  # type: ignore
            try:
                from .c2c_video.routes import _pick_encoder
                codec, ext = _pick_encoder()
            except Exception:
                codec, ext = "libx264", "mp4"
            name = f"{stem}.{ext}"
            container = av.open(os.path.join(out_dir, name), mode="w", format=ext,
                                options={"movflags": "+faststart"} if ext == "mp4" else {})
            try:
                stream = container.add_stream(codec, rate=Fraction(meta["fps"]).limit_denominator(1_000_000))
                stream.height, stream.width = int(nh), int(nw)
                stream.pix_fmt = "yuv420p"
                from .c2c_video.testmedia import _rgb_to_yuv, _tag_bt709
                _tag_bt709(stream)                      # L9.67: BT.709 limited, said in the file
                if codec == "libx264":
                    stream.options = {"crf": "18", "preset": "veryfast"}
                for i, row in iter_preview_frames(rgb, chunk=8, size=(nw, nh)):
                    _ic_check()  # L9.525: Stop button
                    vf = _rgb_to_yuv(np.ascontiguousarray(row), "yuv420p")
                    vf.pts = i
                    for packet in stream.encode(vf):
                        container.mux(packet)
                for packet in stream.encode(None):
                    container.mux(packet)
            finally:
                container.close()
            retire(out_dir, prefix)
            return {**meta, "filename": name, "kind": "video"}
        except BaseException as exc:  # noqa: BLE001 - no encoder: still show the first frame
            if name:
                try:
                    os.remove(os.path.join(out_dir, name))     # a half-written file must not linger
                except OSError:
                    pass
            if not isinstance(exc, Exception):
                raise                                       # L9.525: Stop button / KeyboardInterrupt keep their meaning
    first = _to_uint8_frames(rgb[:1], 1, PREVIEW_MAX_LONG)[0]
    name = f"{stem}.png"
    Image.fromarray(first).save(os.path.join(out_dir, name), compress_level=1)
    retire(out_dir, prefix)
    return {**meta, "filename": name, "kind": "image", "frames": 1}


def save_preview_png(rgb01: np.ndarray, tag: str) -> Optional[dict]:
    """A server-rendered panel (scope, audio plot, diff) as PNG for the widget."""
    if rgb01 is None:
        return None
    from PIL import Image

    out_dir, sub = _preview_dir()
    arr = (np.clip(rgb01[..., :3].astype(np.float32), 0, 1) * 255.0 + 0.5).astype(np.uint8)
    import hashlib
    import time as _time
    try:
        from ._temp_retire import prefixed, retire           # L9.282 P2.4: per-node names, older ones retired
    except ImportError:  # loaded top-level (tests)
        from _temp_retire import prefixed, retire
    prefix = prefixed(tag)
    name = f"{prefix}{hashlib.sha1(f'{_time.time_ns()}|{tag}'.encode()).hexdigest()[:12]}.png"
    Image.fromarray(arr).save(os.path.join(out_dir, name), compress_level=1)
    retire(out_dir, prefix)
    return {"filename": name, "subfolder": sub, "type": "temp", "kind": "image"}
