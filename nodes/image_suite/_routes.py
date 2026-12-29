"""HTTP routes & fast temp preview helpers for the C2C Image & Fast-Mask Suite.

Routes:
- GET  /c2c/image_suite/output_folders?path=...   Safe subfolder navigator inside ComfyUI/output
- POST /c2c/image_suite/output_folders            Create a subfolder inside ComfyUI/output
- GET  /c2c/image_suite/input_gallery?q=...       Searchable visual gallery listing of ComfyUI/input images
- POST /c2c/image_suite/touch_preview             Live SAM 3 click/box matte preview for MaskByTouchC2C
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from ._common import IMAGE_EXTENSIONS, get_input_dir, get_output_dir

LOG = logging.getLogger("C2C.ImageSuite")
_REGISTERED = False
_EXPAND_MAX = 64          # L9.607 X4: the MaskByTouchC2C widget ranges (wave4_fast_mask.py expand_px / feather_px)
_FEATHER_MAX = 64.0


def _refuse_remote(request, what: str):
    """L9.607 X3: 403 unless the request comes from the ComfyUI page on this machine (nodes/_local_ui_guard.py)."""
    try:
        from .._local_ui_guard import refuse_remote
    except ImportError:
        from _local_ui_guard import refuse_remote                  # loaded by file path (tests / tools)
    return refuse_remote(request, what)


def _list_output_folder(target: str) -> Tuple[List[Dict[str, Any]], int]:
    """One os.scandir pass per folder (entry types are cached); runs in a worker thread, never on the event loop."""
    folders: List[Dict[str, Any]] = []
    files_count = 0
    if not os.path.isdir(target):
        return folders, files_count
    with os.scandir(target) as it:
        entries = sorted(it, key=lambda e: e.name)
    for e in entries:
        if e.name.startswith("."):
            continue
        try:
            if e.is_dir():
                try:
                    with os.scandir(e.path) as sub:
                        n_sub = sum(1 for x in sub if not x.name.startswith("."))
                except OSError:
                    n_sub = 0
                folders.append({"name": e.name, "items": n_sub})
            elif e.is_file():
                files_count += 1
        except OSError:
            pass
    return folders, files_count


def _list_input_gallery(in_dir: str, q: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not os.path.isdir(in_dir):
        return items
    with os.scandir(in_dir) as it:
        for e in it:
            low = e.name.lower()
            if not low.endswith(IMAGE_EXTENSIONS):
                continue
            if q and q not in low:
                continue
            try:
                if not e.is_file():
                    continue
                st = e.stat()
                items.append({
                    "filename": e.name,
                    "ext": os.path.splitext(low)[1].lstrip(".").upper(),
                    "size_kb": round(st.st_size / 1024.0, 1),
                    "mtime": st.st_mtime,
                })
            except OSError:
                pass
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items


def get_temp_dir() -> str:
    try:
        import folder_paths
        d = folder_paths.get_temp_directory()
        os.makedirs(d, exist_ok=True)
        return d
    except Exception:
        import tempfile
        d = os.path.join(tempfile.gettempdir(), "c2c_image_suite_tmp")
        os.makedirs(d, exist_ok=True)
        return d


def save_temp_preview(
    img_hwc: torch.Tensor | np.ndarray,
    prefix: str = "c2c_is",
    max_edge: int = 1024,
    ext: str = "jpg",
) -> Optional[Dict[str, Any]]:
    """Write a fast SDR preview thumbnail to ComfyUI temp/ for interactive canvas widgets."""
    try:
        if isinstance(img_hwc, torch.Tensor):
            arr = img_hwc.detach().float().cpu().numpy()
        else:
            arr = np.asarray(img_hwc, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        rgb = np.round(np.clip(arr[:, :, :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        pil = Image.fromarray(rgb, mode="RGB")
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            pil = pil.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
        fname = f"{prefix}_{uuid.uuid4().hex[:12]}.{ext}"
        dst = os.path.join(get_temp_dir(), fname)
        if ext == "png":
            pil.save(dst, format="PNG", compress_level=1)
        else:
            pil.save(dst, format="JPEG", quality=88)
        return {"filename": fname, "subfolder": "", "type": "temp", "width": w, "height": h}
    except Exception as exc:  # noqa: BLE001
        LOG.debug("[image_suite] preview write skipped: %s", exc)
        return None


def save_mask_overlay_preview(
    img_hwc: torch.Tensor | np.ndarray,
    mask_hw: torch.Tensor | np.ndarray,
    prefix: str = "c2c_mask_ov",
    max_edge: int = 1024,
) -> Optional[Dict[str, Any]]:
    """Write a Lone-Wolf violet tinted matte overlay preview to temp/."""
    try:
        if isinstance(img_hwc, torch.Tensor):
            arr = img_hwc.detach().float().cpu().numpy()
        else:
            arr = np.asarray(img_hwc, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[0]
        if isinstance(mask_hw, torch.Tensor):
            m = mask_hw.detach().float().cpu().numpy()
        else:
            m = np.asarray(mask_hw, dtype=np.float32)
        if m.ndim == 3:
            m = m[0]
        rgb = np.clip(arr[:, :, :3], 0.0, 1.0)
        a = np.clip(m, 0.0, 1.0)[:, :, None]
        # Lone-wolf violet tint (#a855f7) over masked area + dimmed background
        tint = np.array([0.66, 0.33, 0.97], dtype=np.float32)[None, None, :]
        comp = rgb * (0.45 + 0.55 * a) * (1.0 - 0.38 * a) + tint * (0.38 * a)
        return save_temp_preview(comp, prefix=prefix, max_edge=max_edge, ext="jpg")
    except Exception as exc:  # noqa: BLE001
        LOG.debug("[image_suite] mask overlay preview skipped: %s", exc)
        return None


def _safe_subdir(root: str, rel: str) -> Tuple[str, str]:
    clean = str(rel or "").replace("\\", "/").strip().strip("/")
    real_root = os.path.realpath(root)
    target = os.path.realpath(os.path.join(real_root, clean)) if clean else real_root
    if os.path.commonpath([real_root, target]) != real_root:
        raise ValueError("Path escapes ComfyUI output directory.")
    norm_rel = "" if target == real_root else os.path.relpath(target, real_root).replace("\\", "/")
    return target, norm_rel


def _resolve_ref_path(ref: Dict[str, Any]) -> str:
    fname = os.path.basename(str(ref.get("filename") or ""))
    sub = str(ref.get("subfolder") or "").replace("\\", "/").strip("/")
    ftype = str(ref.get("type") or "temp").strip().lower()
    if not fname:
        raise ValueError("Missing preview filename.")
    if ftype == "input":
        base = get_input_dir()
    elif ftype == "output":
        base = get_output_dir()
    else:
        base = get_temp_dir()
    real_base = os.path.realpath(base)
    target = os.path.realpath(os.path.join(real_base, sub, fname) if sub else os.path.join(real_base, fname))
    if os.path.commonpath([real_base, target]) != real_base or not os.path.isfile(target):
        raise FileNotFoundError(f"Preview image not found: {fname}")
    return target


def _run_touch_preview_sync(payload: Dict[str, Any]) -> Tuple[bytes, Dict[str, str]]:
    from .wave4_fast_mask import _postprocess_mask, _touch_core

    t0 = time.perf_counter()
    stand_in = ""
    ref = payload.get("image_ref") or {}
    path = _resolve_ref_path(ref)
    pil = Image.open(path).convert("RGB")
    w, h = pil.size
    u8 = np.asarray(pil, dtype=np.uint8)

    pos: List[Tuple[float, float]] = []
    neg: List[Tuple[float, float]] = []
    for p in (payload.get("points") or []):
        if not isinstance(p, dict):
            continue
        x = float(p.get("x", 0.0))
        y = float(p.get("y", 0.0))
        lbl = int(p.get("label", 1))
        px = x * w if 0.0 <= x <= 1.0 else x
        py = y * h if 0.0 <= y <= 1.0 else y
        px = min(max(px, 0.0), float(max(0, w - 1)))          # X4: points stay on the image
        py = min(max(py, 0.0), float(max(0, h - 1)))
        (pos if lbl > 0 else neg).append((px, py))

    bbox = None
    boxes = payload.get("boxes") or []
    if isinstance(boxes, list) and boxes:
        b0 = boxes[0]
        if isinstance(b0, (list, tuple)) and len(b0) == 4:
            x1, y1, x2, y2 = [float(v) for v in b0]
            if max(x1, y1, x2, y2) <= 1.0:
                x1, x2 = x1 * w, x2 * w
                y1, y2 = y1 * h, y2 * h
            x1, x2 = min(max(x1, 0.0), float(w)), min(max(x2, 0.0), float(w))   # X4: box stays on the image
            y1, y2 = min(max(y1, 0.0), float(h)), min(max(y2, 0.0), float(h))
            bbox = (int(round(min(x1, x2))), int(round(min(y1, y2))), int(round(max(x1, x2))), int(round(max(y1, y2))))

    # X4: clamp to the node's widget ranges - an unclamped expand_px built a (2*expand+1)^2 kernel (100000 -> ~40 GB)
    expand_px = max(-_EXPAND_MAX, min(_EXPAND_MAX, int(payload.get("expand_px", 0) or 0)))
    feather_px = max(0.0, min(_FEATHER_MAX, float(payload.get("feather_px", 0.0) or 0.0)))
    fill_holes = bool(payload.get("fill_holes", False))
    invert = bool(payload.get("invert", False))
    view = str(payload.get("view") or "overlay").lower()

    if not pos and not neg and bbox is None:
        m = np.zeros((h, w), dtype=np.float32)
        if invert:
            m = 1.0 - m
    else:
        core, stand_in = _touch_core(bool(pos or bbox))
        raw_m, _score = core.segment_union(u8, pos=pos, neg=neg, bbox=bbox, neg_bbox=None, text="")
        m = _postprocess_mask(
            np.asarray(raw_m, dtype=np.float32),
            expand_px=expand_px, feather_px=feather_px, fill_holes=fill_holes, invert=invert,
        )

    cov = float((m >= 0.5).mean() * 100.0) if m.size else 0.0
    rgb = u8.astype(np.float32) / 255.0
    a = np.clip(m, 0.0, 1.0)[:, :, None]

    if view == "mask":
        out = np.repeat(a, 3, axis=2)
    elif view == "cutout":
        # Dark obsidian checkerboard behind cutout
        yy, xx = np.indices((h, w))
        chk = (((yy // 12) + (xx // 12)) & 1).astype(np.float32)[:, :, None]
        bg = 0.07 + 0.06 * chk
        out = rgb * a + bg * (1.0 - a)
    else:
        # Violet matte overlay + crisp neon edge contour
        tint = np.array([0.66, 0.33, 0.97], dtype=np.float32)[None, None, :]
        out = rgb * (0.50 + 0.50 * a) * (1.0 - 0.42 * a) + tint * (0.42 * a)
        try:
            import cv2
            bw = (m >= 0.5).astype(np.uint8)
            edge = cv2.morphologyEx(bw, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            out[edge] = np.array([0.85, 0.62, 1.0], dtype=np.float32)
        except Exception:
            pass

    out_u8 = np.round(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out_u8, mode="RGB").save(buf, format="PNG", compress_level=1)
    ms = (time.perf_counter() - t0) * 1000.0
    headers = {
        "X-C2C-Coverage": f"{cov:.2f}",
        "X-C2C-Render-Ms": f"{ms:.1f}",
        "X-C2C-Width": str(w),
        "X-C2C-Height": str(h),
    }
    if stand_in:                            # L7.89: no SAM 3 here, the mask is the approximate model-free one
        headers["X-C2C-Stand-In"] = stand_in
    return buf.getvalue(), headers


def register_routes() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    try:
        from aiohttp import web
        from server import PromptServer
        routes = PromptServer.instance.routes
    except Exception:
        return

    touch_gate = asyncio.Semaphore(1)        # X4: one SAM 3 preview at a time

    @routes.get("/c2c/image_suite/output_folders")
    async def list_output_folders(request: web.Request) -> web.Response:
        rel = request.query.get("path", "")
        try:
            target, norm = _safe_subdir(get_output_dir(), rel)
            loop = asyncio.get_running_loop()
            folders, files_count = await loop.run_in_executor(None, _list_output_folder, target)   # X5
            return web.json_response({"ok": True, "path": norm, "folders": folders, "files": files_count})
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @routes.post("/c2c/image_suite/output_folders")
    async def create_output_folder(request: web.Request) -> web.Response:
        refused = _refuse_remote(request, "Creating an output folder")
        if refused is not None:
            return refused
        try:
            data = await request.json()
            parent = str(data.get("path") or "")
            name = str(data.get("name") or "").strip().replace("\\", "/").strip("/")
            if not name or "/" in name or name in (".", ".."):
                return web.json_response({"ok": False, "error": "Invalid folder name."}, status=400)
            rel = f"{parent.strip('/')}/{name}" if parent.strip("/") else name
            target, norm = _safe_subdir(get_output_dir(), rel)
            os.makedirs(target, exist_ok=True)
            return web.json_response({"ok": True, "path": norm})
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @routes.get("/c2c/image_suite/input_gallery")
    async def input_gallery(request: web.Request) -> web.Response:
        q = str(request.query.get("q") or "").strip().lower()
        try:
            limit = max(1, min(200, int(request.query.get("limit") or 80)))
        except ValueError:
            limit = 80
        loop = asyncio.get_running_loop()
        items = await loop.run_in_executor(None, _list_input_gallery, get_input_dir(), q)       # X5
        return web.json_response({"ok": True, "total": len(items), "items": items[:limit]})

    @routes.post("/c2c/image_suite/touch_preview")
    async def touch_preview(request: web.Request) -> web.Response:
        refused = _refuse_remote(request, "The touch preview")
        if refused is not None:
            return refused
        try:
            payload = await request.json()
            loop = asyncio.get_running_loop()
            async with touch_gate:
                png_bytes, headers = await loop.run_in_executor(None, _run_touch_preview_sync, payload)
            return web.Response(body=png_bytes, content_type="image/png", headers=headers)
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    _REGISTERED = True
    LOG.info("[image_suite] registered /c2c/image_suite/* routes")
