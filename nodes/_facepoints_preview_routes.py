"""Face Landmarks live preview route (L9.529) for the face-mesh inspector window.

  POST /c2c/facepoints/preview
    {"image": {"filename", "subfolder", "type"} (ComfyUI /view params) | {"png_base64"},  (png_base64 also top level)
     "frame": int (frame of a multi-frame file, default 0),
     render_expression_control parameters (nodes/facepoints_expression.py), all optional:
       "mode": str (CONTROL_RENDER_MODES), "line_w": int 1..16, "micro_strength": float 0..2,
       "micro_scale": str (MICRO_TEXTURE_SCALES), "include_jaw": bool, "include_mouth": bool,
     Face Landmarks inputs, optional: "face_finder", "max_faces", "passes", "landmark_set", "point_size",
       "finder_confidence", and any control widget by its node name (e.g. "expression_control_render");
     "output": "landmark_image" (default) | "overlay" | "face_mask"}
       face_mask (L9.575, appended): the node's face_mask output as a grey PNG (white = mask). mask_part,
       mask_parts_custom and creature_* change face_mask; landmark_image / overlay change only with
       creature_deform_landmarks = true, or overlay with mask_preview = "tint overlay" | "outline on overlay".
    -> 200 image/png, headers X-C2C-Render-Ms (float ms), X-C2C-Faces (int), X-C2C-Width, X-C2C-Height
    -> 4xx/5xx JSON {"ok": false, "code", "error", "fix": {"widget", "action": "focus"|"set_widget", "label", "value"}}

Runs the real node (FacepointsLandmarksC2C.run) on one frame, so the preview is what Run outputs. Never downloads
weights (allow_download is forced off). Input cap 4096 px on the long side. Local only. Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

import base64
import binascii
import io
import os
import time
from typing import Optional, Tuple

import numpy as np

MAX_SIDE = 4096
MAX_B64 = 96 * 1024 * 1024
BUSY_WAIT_S = 30.0          # L9.583: how long a preview waits for a queued run that holds the detector
_REGISTERED = False

# render_expression_control name -> Face Landmarks control name
RENDER_ALIASES = {
    "mode": "expression_control_render",
    "micro_strength": "expression_micro_texture_strength",
    "micro_scale": "expression_micro_texture_scale",
    "include_jaw": "expression_include_jaw",
    "include_mouth": "expression_include_mouth",
}
CORE = ("face_finder", "max_faces", "passes", "landmark_set", "point_size", "finder_confidence", "confident_pct")
OUTPUTS = ("landmark_image", "overlay", "face_mask")      # face_mask appended L9.575


class PreviewError(ValueError):
    def __init__(self, status: int, code: str, text: str, widget: str = "", action: str = "focus",
                 label: str = "", value=None):
        super().__init__(text)
        self.status, self.code = status, code
        self.fix = {"widget": widget, "action": action, "label": label or "Check the input", "value": value}

    def payload(self) -> dict:
        return {"ok": False, "code": self.code, "error": str(self), "fix": self.fix}


def _decode_png(b64: str) -> np.ndarray:
    if not isinstance(b64, str) or not b64:
        raise PreviewError(400, "bad_request", "png_base64 must be a non-empty string.", "image", label="Send an image")
    if len(b64) > MAX_B64:
        raise PreviewError(413, "too_large", "The image is too large.", "image", label="Use a smaller image")
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[-1]
    try:
        raw = base64.b64decode(b64, validate=False)
    except (binascii.Error, ValueError):
        raise PreviewError(400, "bad_image", "png_base64 is not valid base64.", "image", label="Send a PNG")
    return _open(io.BytesIO(raw), 0)


def _open(src, frame: int) -> np.ndarray:
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        im = Image.open(src)
    except (UnidentifiedImageError, OSError):
        raise PreviewError(400, "bad_image", "The image could not be read.", "image", label="Send a PNG or JPEG")
    w, h = im.size
    if max(w, h) > MAX_SIDE:
        raise PreviewError(413, "too_large", f"The image is {w}x{h}; the preview takes at most {MAX_SIDE} px a side.",
                           "image", label=f"Use an image of {MAX_SIDE} px or less")
    n = int(getattr(im, "n_frames", 1) or 1)
    if not 0 <= frame < n:
        raise PreviewError(400, "bad_frame", f"frame {frame} is outside 0..{n - 1}.", "frame", "set_widget",
                           "Use frame 0", 0)
    if frame:
        im.seek(frame)
    else:
        im = ImageOps.exif_transpose(im)
    return np.asarray(im.convert("RGB"), np.uint8)


def _view_path(ref: dict) -> str:
    name = ref.get("filename")
    if not isinstance(name, str) or not name or os.path.basename(name) != name or name in (".", ".."):
        raise PreviewError(400, "bad_request", "image.filename must be a plain file name.", "image",
                           label="Pick the image again")
    sub = ref.get("subfolder") or ""
    kind = ref.get("type") or "input"
    if not isinstance(sub, str) or kind not in ("input", "output", "temp"):
        raise PreviewError(400, "bad_request", "image.type must be input, output or temp.", "image",
                           label="Pick the image again")
    import folder_paths
    base = folder_paths.get_directory_by_type(kind)
    if not base:
        raise PreviewError(400, "bad_request", f"No {kind} folder.", "image", label="Pick the image again")
    root = os.path.abspath(base)
    path = os.path.abspath(os.path.join(root, sub, name))
    if os.path.commonpath([root, path]) != root:
        raise PreviewError(403, "outside", "The image must be inside ComfyUI's folder.", "image",
                           label="Pick the image again")
    if not os.path.isfile(path):
        raise PreviewError(404, "not_found", f"{name} is not in the {kind} folder.", "image",
                           label="Pick the image again")
    return path


def load_image(body: dict) -> np.ndarray:
    frame = body.get("frame", 0)
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise PreviewError(400, "bad_frame", "frame must be an integer >= 0.", "frame", "set_widget", "Use frame 0", 0)
    ref = body.get("image")
    if isinstance(ref, dict) and ref.get("png_base64"):
        return _decode_png(ref["png_base64"]) if frame == 0 else _bad_b64_frame()
    if body.get("png_base64"):
        return _decode_png(body["png_base64"]) if frame == 0 else _bad_b64_frame()
    if isinstance(ref, dict) and ref.get("filename"):
        with open(_view_path(ref), "rb") as fh:
            return _open(io.BytesIO(fh.read()), frame)
    raise PreviewError(400, "bad_request", "Send image {filename, subfolder, type} or {png_base64}.", "image",
                       label="Send an image")


def _bad_b64_frame():
    raise PreviewError(400, "bad_frame", "png_base64 holds one frame; frame must be 0.", "frame", "set_widget",
                       "Use frame 0", 0)


def node_kwargs(body: dict) -> Tuple[dict, str]:
    from .facepoints_landmarks import control_defaults
    controls = control_defaults()
    kw: dict = {}
    for k, v in body.items():
        if k in ("image", "frame", "png_base64", "output", "line_w"):
            continue
        name = RENDER_ALIASES.get(k, k)
        if name in CORE or name in controls:
            kw[name] = v
        else:
            raise PreviewError(400, "unknown_input", f"Unknown parameter {k!r}.", k, label=f"Remove {k}")
    if "line_w" in body:                                   # render_expression_control's line width
        lw = body["line_w"]
        if isinstance(lw, bool) or not isinstance(lw, int) or not 1 <= lw <= 16:
            raise PreviewError(400, "bad_value", "line_w must be an integer 1..16.", "appearance_line_width",
                               "set_widget", "Use 1", 1)
        kw["appearance_line_width"] = lw
    output = body.get("output", OUTPUTS[0])
    if output not in OUTPUTS:
        raise PreviewError(400, "bad_value", "output must be landmark_image, overlay or face_mask.", "output",
                           "set_widget", "Show landmark_image", OUTPUTS[0])
    kw["allow_download"] = False
    kw["track_video"] = False
    return kw, output


def render_preview(body: dict) -> Tuple[bytes, float, dict]:
    """(png bytes, render ms, meta) or PreviewError."""
    import cv2
    import torch

    from .facepoints_landmarks import DetectorBusy, FacepointsLandmarksC2C, detector_session, preview_mode
    if not isinstance(body, dict):
        raise PreviewError(400, "bad_request", "Send a JSON object.", "image", label="Send an image")
    kw, output = node_kwargs(body)
    rgb = load_image(body)
    t0 = time.perf_counter()
    image = torch.from_numpy(rgb.astype(np.float32) / 255.0)[None]
    # L9.583: the detector lock (shared with queued runs of the node, re-entrant for the run() inside), not a route
    # lock: the preview's load / offload / weight re-normalisation never overlaps a queued run's forward.
    try:
        with detector_session(timeout=BUSY_WAIT_S):
            try:
                with torch.no_grad(), preview_mode():  # L9.575 no_grad; L9.583 never consume a queued run's Cancel
                    res = FacepointsLandmarksC2C().run(image, **kw)
            except (TypeError, ValueError) as exc:
                raise PreviewError(400, "bad_value", str(exc), "", label="Check the settings")
            except FileNotFoundError as exc:
                raise PreviewError(409, "no_weights", str(exc), "allow_download", "set_widget",
                                   "Allow the download on the node", True)
            except RuntimeError as exc:
                text = str(exc)
                if "weights" in text.lower() or "allow_download" in text:
                    raise PreviewError(409, "no_weights", text, "allow_download", "set_widget",
                                       "Allow the download on the node", True)
                raise PreviewError(500, "failed", text, "", label="See ComfyUI's log")
    except DetectorBusy:
        raise PreviewError(409, "busy", "A queued Face Landmarks run is using the model.", "",
                           label="Try again when the queued run finishes")
    out = {"landmark_image": res[1], "overlay": res[2], "face_mask": res[3]}[output]
    arr = np.clip(out[0].float().cpu().numpy() * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if arr.ndim == 2:                                       # face_mask (H, W) -> grey RGB
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    ok, png = cv2.imencode(".png", np.ascontiguousarray(arr[:, :, ::-1]))
    if not ok:
        raise PreviewError(500, "failed", "PNG encode failed.", "", label="See ComfyUI's log")
    ms = (time.perf_counter() - t0) * 1000.0
    faces = 0
    try:
        import json
        faces = len(json.loads(res[4])["frames"][0]["faces"])
    except Exception:  # noqa: BLE001 - the count is a header only
        pass
    return png.tobytes(), ms, {"faces": faces, "width": int(arr.shape[1]), "height": int(arr.shape[0])}


def register_routes(server=None) -> bool:
    global _REGISTERED
    if _REGISTERED:
        return True
    try:
        import asyncio

        from aiohttp import web
        if server is None:
            import server as _srv
            server = getattr(_srv.PromptServer, "instance", None)
        routes = getattr(server, "routes", None)
        if routes is None:
            return False
    except Exception:  # noqa: BLE001 - outside ComfyUI
        return False
    from ._local_ui_guard import refuse_remote

    @routes.post("/c2c/facepoints/preview")
    async def _preview(request):
        if refuse_remote(request, "The face-mesh preview") is not None:
            e = PreviewError(403, "local_only", "The face-mesh preview works only from ComfyUI on this machine.",
                             label="Open ComfyUI on this machine")
            return web.json_response(e.payload(), status=403)
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            body = None
        try:
            png, ms, meta = await asyncio.get_running_loop().run_in_executor(None, render_preview, body)
        except PreviewError as e:
            return web.json_response(e.payload(), status=e.status, headers={"Cache-Control": "no-store"})
        except Exception as exc:  # noqa: BLE001
            e = PreviewError(500, "failed", f"{type(exc).__name__}: {exc}", label="See ComfyUI's log")
            return web.json_response(e.payload(), status=500)
        return web.Response(body=png, content_type="image/png", headers={
            "X-C2C-Render-Ms": f"{ms:.1f}", "X-C2C-Faces": str(meta["faces"]), "X-C2C-Width": str(meta["width"]),
            "X-C2C-Height": str(meta["height"]), "Cache-Control": "no-store",
            "Access-Control-Expose-Headers": "X-C2C-Render-Ms, X-C2C-Faces, X-C2C-Width, X-C2C-Height"})

    _REGISTERED = True
    return True
