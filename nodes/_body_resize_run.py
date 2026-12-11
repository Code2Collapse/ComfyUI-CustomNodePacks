"""Body resize: from node tensors to result, and the files the editor window shows (L9.513; helper, not a node).

PREVIEW FILES, written by a {"probe":1} run into <temp>/c2c_body_resize/<key>/ and read by the browser through the
core /view route (type=temp, subfolder=c2c_body_resize/<key>):
  meta.json     {v, key, n, w, h, pw, ph, smoothing, has_image, has_mask, has_occluder, grow,
                 joints [n][18][2]|null, feet [n][2]|null, box [n][4]|null, spine {pts, r, unsure}|null, notes [...]}
                 coordinates in pixels of the w x h frame; pw x ph = size of the pictures below
  p00000.jpg    the plate                                   (only with an image)
  b00000.jpg    the plate with the body taken out (only with an image and a mask); where the
                occluder covers the body: soft body colours instead
  m00000.png    R = body mask with the part hidden by the occluder, G = occluder mask, B = 255 where the background was never filmed (inside the body)
The node answers the window with ui {"body_resize": [{key, subfolder, n, w, h}]}.

ROUTE  POST /c2c/body_resize/track {key, frame, to, pts [[x,y],...], r}  (frame pixels)
  -> {"ok": true, "pts": {"<frame>": [[x,y],...]}, "lost": frame|null}   follows a drawn line through the plate.

Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

import json
import logging
import os
import re
import uuid
from typing import Callable, List, Optional

import cv2
import numpy as np

from . import _body_resize as B

log = logging.getLogger("C2C.BodyResize")
FOLDER = "c2c_body_resize"
KEY_RE = re.compile(r"^[0-9a-f]{32}$")
KEEP = 6                                                # preview folders kept per session


def proxy_size(W: int, H: int):
    pw = min(B.PROXY_W, W)
    return pw, max(2, int(round(H * pw / W)))


def fit(m: Optional[np.ndarray], w: int, h: int) -> Optional[np.ndarray]:
    """[n,H,W] masks at another size (area when smaller)."""
    if m is None or m.shape[1:] == (h, w):
        return m
    how = cv2.INTER_AREA if m.shape[2] > w else cv2.INTER_LINEAR
    return np.stack([cv2.resize(x.astype(np.float32), (w, h), interpolation=how) for x in m])


def progress(total: int) -> Callable[[], None]:
    """tick() that moves ComfyUI's progress bar and lets Cancel through; a no-op outside ComfyUI."""
    try:
        import comfy.model_management as mm
        from comfy.utils import ProgressBar
        bar = ProgressBar(max(1, total))
    except Exception:  # noqa: BLE001 - tests and tools run without ComfyUI
        return lambda: None

    def tick():
        mm.throw_exception_if_processing_interrupted()
        bar.update(1)
    return tick


def auto_lines(W: int, H: int, masks: Optional[np.ndarray], joints: Optional[np.ndarray],
               feet: Optional[np.ndarray], smoothing: int, want_spine: bool, tick=None) -> dict:
    """Everything that is found without the artist, in W x H pixels. masks = [n,ph,pw] at proxy size."""
    raw = box = None
    if masks is not None:
        k = W / masks.shape[2]
        box = B.box_track(masks, None, smoothing)
        box = None if box is None else box * k
        if want_spine:
            raw = B.spine_raw(masks, tick)
            if raw is not None:
                raw = {"pts": raw["pts"] * k, "r": raw["r"] * k, "unsure": raw["unsure"]}
    if box is None:
        box = B.box_track(None, joints, smoothing)
    return {"w": W, "h": H, "joints": joints, "feet": feet, "box": box, "raw": raw, "smoothing": int(smoothing)}


def with_flips(autos: dict, state: dict) -> dict:
    spine = B.spine_finish(autos.get("raw"), autos["smoothing"], state.get("flips") or ())
    return {**autos, "spine": spine, "centre": B.centre_track(spine, autos.get("box"))}


def line_of(autos: dict, t: int, w: int) -> Optional[tuple]:
    """(points, half widths) of the automatic line on frame t in w-wide pixels."""
    sp = autos.get("spine")
    return None if sp is None else (sp["pts"][t] * (w / autos["w"]), sp["r"][t] * (w / autos["w"]))


def needs_spine(state: dict) -> bool:
    return any((p.get("src") or {}).get("type") == "spine" or (p.get("src") or {}).get("rel") for p in state.get("parts") or [])


class Bodies:
    """build_body per frame, remembered (paint that follows the body asks for other frames)."""

    def __init__(self, state, autos):
        self.state, self.autos, self.seen = state, autos, {}

    def __call__(self, f: int) -> dict:
        if f not in self.seen:
            self.seen[f] = B.build_body(self.state, self.autos, f)
        return self.seen[f]


def render(state: dict, autos: dict, masks: np.ndarray, occ: Optional[np.ndarray], images: Optional[np.ndarray],
           mask_dilate: int, skip: Optional[List[bool]] = None) -> dict:
    """The whole clip. masks [n,H,W], occ the same or None, images [n,H,W,3] or None, skip[t] = leave frame t alone.
    -> scaled, regen, hole, unfilmed [n,H,W], guide [n,H,W,3] or None, info dict."""
    n, H, W = masks.shape
    U = autos["w"]                                      # state/auto units are autos w x h
    bodies = Bodies(state, autos)
    grow = B.grow_px(W)
    tick = progress(n)
    layers = [B.paint_layer(state, autos, t, "cutout", W, H, bodies) for t in range(n)] if state.get("paint") else None
    cut = masks if layers is None or not any(x is not None for x in layers) else \
        np.stack([B.apply_paint(np.clip(masks[t], 0, 1), layers[t]) for t in range(n)]).astype(np.float32)
    scaled, regen, hole, unfilmed = (np.zeros((n, H, W), np.float32) for _ in range(4))
    guide = cam = None
    info = {"camera_moves": 0, "camera_not_found": 0, "hole_px": 0, "unfilmed_px": 0}
    block = cut
    if images is not None:
        guide = np.empty((n, H, W, 3), np.float32)
        block = cut if occ is None else np.maximum(cut, occ)
    ix, iy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    for t in range(n):
        tick()
        M = np.clip(cut[t], 0, 1).astype(np.float32)
        O = np.zeros((H, W), np.float32) if occ is None else np.clip(occ[t], 0, 1).astype(np.float32)
        still = bool(skip and skip[t])
        cov = guess = None
        touched = np.zeros((H, W), np.float32)
        if still:
            mx, my, A = ix, iy, M
        else:
            mx, my, miss = B.dense_map(B.node_map(state, autos, t, bodies(t)), W, H, U, autos["h"])
            valid = 1 - B.smoothstep(B.VALID_LO, B.VALID_HI, miss)

            def pull(a):
                a = cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                return np.clip(a * valid, 0, 1).astype(np.float32)
            whole = M if occ is None else B.behind(masks[t], O, line_of(autos, t, W))
            if occ is not None and layers is not None:
                whole = B.apply_paint(np.clip(whole, 0, 1), layers[t]).astype(np.float32)
            A = pull(whole)
            if occ is not None:                         # the hand moves nothing: its cut in the body must not travel
                cov = B.covered(M, whole, O)
                guess = pull(cov)
                M = whole
            pl = B.paint_layer(state, autos, t, "result", W, H, bodies)
            if pl is not None:
                A, touched = B.apply_paint(A, pl).astype(np.float32), pl[1]
        moved = np.maximum(B.smoothstep(B.MOVED_LO, B.MOVED_HI, np.hypot(mx - ix, my - iy)), touched)
        away = (B.dilate(M, grow) * moved).astype(np.float32)       # where the old body must disappear
        hole[t] = away * (1 - A) * (1 - O)
        scaled[t] = A * (1 - O)
        u = np.maximum(M, A)
        regen[t] = np.clip(B.dilate(u, int(mask_dilate)) * (1 - O), 0, 1)
        if guess is not None:
            guess = np.minimum(guess, scaled[t]) * (moved > 0)
        if images is None:
            unfilmed[t] = hole[t] if guess is None else np.maximum(hole[t], guess)
            continue
        out = np.array(images[t][..., :3], np.float32)
        need = hole[t] > 0.004
        if need.any():
            if cam is None:
                cam, moves = B.camera_moves(images, block)
                info.update(moves)
            fill, filmed, (x0, y0, x1, y1) = B.reveal(images, block, t, need, cam, grow)
            a = (away * (need | (A > 0)))[y0:y1, x0:x1, None]
            out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + fill * a
            unfilmed[t, y0:y1, x0:x1] = hole[t, y0:y1, x0:x1] * (1 - filmed)
        if not still:
            plate = images[t][..., :3]
            if guess is not None:
                unfilmed[t] = np.maximum(unfilmed[t], guess)
                plate = B.skin_under(plate, np.clip(cut[t], 0, 1), O, cov)
            fg, (x0, y0, x1, y1) = B.warp_rgb(plate, mx, my, (A > 0) & (moved > 0))
            if fg.size:
                a = (A * (moved > 0))[y0:y1, x0:x1, None]
                out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + fg * a
        if occ is not None:
            out = out * (1 - O[..., None]) + images[t][..., :3] * O[..., None]
        guide[t] = out
    info["hole_px"] = int((hole > 0.5).sum())
    info["unfilmed_px"] = int((unfilmed > 0.5).sum())
    info["parts_missing"] = sorted({m for f in range(n) for m in bodies(f)["missing"]}) if state.get("parts") else []
    return {"scaled": scaled, "regen": regen, "hole": hole, "unfilmed": unfilmed, "guide": guide, "info": info}


# ── preview files ─────────────────────────────────────────────────────────────────────────────────────────────
def _root() -> str:
    import folder_paths
    return os.path.join(folder_paths.get_temp_directory(), FOLDER)


def _tidy(root: str) -> None:
    """Keep the newest KEEP preview folders; only files this module wrote are removed."""
    try:
        old = sorted((e for e in os.scandir(root) if e.is_dir() and KEY_RE.match(e.name)), key=lambda e: e.stat().st_mtime)
        for e in old[:max(0, len(old) - KEEP)]:
            for f in os.scandir(e.path):
                if re.match(r"^(meta\.json|[pbm]\d{5}\.(jpg|png))$", f.name):
                    os.remove(f.path)
            os.rmdir(e.path)
    except OSError as exc:
        log.debug("preview folder tidy: %s", exc)


def _num(a, nd: int = 2):
    if a is None:
        return None
    r = np.round(np.asarray(a, np.float64), nd)
    return json.loads(json.dumps(r.tolist()).replace("NaN", "null"))


def write_preview(autos: dict, masks: Optional[np.ndarray], occ: Optional[np.ndarray], images: Optional[np.ndarray],
                  n: int, notes: List[str], root: Optional[str] = None) -> dict:
    """masks / occ at proxy size, images at full size. Returns the ui entry."""
    root = root or _root()
    os.makedirs(root, exist_ok=True)
    _tidy(root)
    key = uuid.uuid4().hex
    out = os.path.join(root, key)
    os.makedirs(out)
    W, H = autos["w"], autos["h"]
    pw, ph = proxy_size(W, H)
    small = None
    if images is not None:
        small = np.stack([np.clip(cv2.resize(np.asarray(im[..., :3], np.float32), (pw, ph),
                                             interpolation=cv2.INTER_AREA), 0, 1) for im in images])
    cam = None
    lines = {"w": W, "spine": B.spine_finish(autos.get("raw"), autos["smoothing"])}
    grow = B.grow_px(pw)
    if small is not None and masks is not None:
        block = masks if occ is None else np.maximum(masks, occ)
        cam, _ = B.camera_moves(small, block)
    for t in range(n):
        rgb = np.zeros((ph, pw, 3), np.uint8)
        whole = None
        if masks is not None:
            whole = B.behind(masks[t], None if occ is None else occ[t], line_of(lines, t, pw))
            rgb[..., 2] = np.clip(whole * 255 + 0.5, 0, 255)
        if occ is not None:
            rgb[..., 1] = np.clip(occ[t] * 255 + 0.5, 0, 255)
        if small is not None:
            p8 = (small[t][..., ::-1] * 255 + 0.5).astype(np.uint8)
            cv2.imwrite(os.path.join(out, f"p{t:05d}.jpg"), p8, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if masks is not None:
                clean = small[t].copy()
                fill, filmed, (x0, y0, x1, y1) = B.reveal(small, block, t, B.dilate(masks[t], grow) > 0.05, cam, grow)
                if fill.size:
                    clean[y0:y1, x0:x1] = fill
                    rgb[y0:y1, x0:x1, 0] = ((1 - filmed) * 255).astype(np.uint8)
                if occ is not None:
                    cov = B.covered(masks[t], whole, occ[t])
                    skin = B.skin_under(small[t], masks[t], occ[t], cov)
                    a = np.clip(B.dilate(cov, 1), 0, 1)[..., None]
                    clean = clean * (1 - a) + skin * a
                cv2.imwrite(os.path.join(out, f"b{t:05d}.jpg"),
                            (np.clip(clean[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(out, f"m{t:05d}.png"), rgb)
    raw = autos.get("raw")
    meta = {"v": 1, "key": key, "n": n, "w": W, "h": H, "pw": pw, "ph": ph, "smoothing": autos["smoothing"],
            "has_image": images is not None, "has_mask": masks is not None, "has_occluder": occ is not None,
            "grow": grow, "joints": _num(autos.get("joints")), "feet": _num(autos.get("feet")),
            "box": _num(autos.get("box")), "notes": notes,
            "spine": None if raw is None else {"pts": _num(raw["pts"]), "r": _num(raw["r"]), "unsure": raw["unsure"]}}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, allow_nan=False)
    return {"key": key, "subfolder": f"{FOLDER}/{key}", "n": n, "w": W, "h": H}


# ── tracking route ────────────────────────────────────────────────────────────────────────────────────────────
def track_request(body: dict, root: Optional[str] = None) -> dict:
    key = str(body.get("key") or "")
    folder = os.path.join(root or _root(), key)
    if not KEY_RE.match(key) or not os.path.isfile(os.path.join(folder, "meta.json")):
        return {"ok": False, "error": "These preview frames are gone. Press Get frames and track again."}
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    if not meta["has_image"]:
        return {"ok": False, "error": "Tracking needs the plate. Connect the image input and press Get frames."}
    n, k = int(meta["n"]), meta["pw"] / meta["w"]
    try:
        pts = np.asarray(body.get("pts"), np.float64).reshape(-1, 2) * k
        a, b = int(body.get("frame", 0)), int(body.get("to", n - 1))
        r = float(body.get("r") or 0.03 * meta["w"]) * k
        if not (0 < len(pts) <= 64 and np.isfinite(pts).all() and 0 <= a < n and 0 <= b < n and np.isfinite(r)):
            raise ValueError
    except (TypeError, ValueError):
        return {"ok": False, "error": "The line to track is not valid (1 to 64 points, frames inside the clip)."}

    def gray(f):
        g = cv2.imread(os.path.join(folder, f"p{f:05d}.jpg"), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise OSError(f"preview frame {f} is missing; press Get frames again")
        return g
    try:
        got, lost = B.track_points(gray, pts, a, b, min(r, 0.2 * meta["pw"]))
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "pts": {str(f): np.round(p / k, 1).tolist() for f, p in sorted(got.items())}, "lost": lost}


def register_route() -> bool:
    try:
        import asyncio

        from aiohttp import web
        from server import PromptServer
        if getattr(PromptServer, "instance", None) is None:
            return False

        @PromptServer.instance.routes.post("/c2c/body_resize/track")
        async def _track(request):
            try:
                body = await request.json()
            except Exception:  # noqa: BLE001
                body = None
            if not isinstance(body, dict):
                return web.json_response({"ok": False, "error": "The request is not JSON."}, status=400)
            res = await asyncio.get_running_loop().run_in_executor(None, track_request, body)
            return web.json_response(res, status=200 if res["ok"] else 400)
        return True
    except Exception as exc:  # noqa: BLE001 - outside ComfyUI
        log.debug("track route not registered: %s", exc)
        return False


register_route()
