"""
_control_backends.py — vendored depth/normal model runners for Control AOV.

Self-contained inference for the heavy backends, so Control AOV runs them itself
instead of depending on other ComfyUI node packs. Every backend is:
  - LAZY: nothing imports a model or downloads weights until its run_* fn is called.
  - GUARDED: a missing dependency / weight / repo returns (None, "note") instead of
    raising, so the node (and the whole pack) never breaks — even across ComfyUI or
    package updates.
  - CACHED: each model loads once and is reused.

Sources (transformers / installed packages first; a third_party clone is a dev-box convenience - git ignores it):
  - DepthAnything V1/V2 + Midas/DPT : transformers `pipeline("depth-estimation")` (faithful, stable API).
  - DepthAnything V3                : the installed `depth_anything_3` package (pip install
                                      git+https://github.com/ByteDance-Seed/Depth-Anything-3, Apache-2.0), or a clone.
  - Depth-Pro                       : transformers DepthProForDepthEstimation ("apple/DepthPro-hf"); an installed
                                      `depth_pro` package / ml-depth-pro clone is used first when present.
  - DepthCrafter (video depth)      : third_party/DepthCrafter (DepthCrafterPipeline, in-memory [b,c,h,w]).
  - NormalCrafter (video normals)   : third_party/NormalCrafter (NormalCrafterPipeline).

Tensors in/out are ComfyUI IMAGE convention: [B,H,W,3] float32 0..1.
DOWNLOADS (owner D7.91, L9.153): a Hugging Face repo id is fetched only inside the node's allow_download; otherwise
an installed copy (a local folder, or the Hugging Face cache) is used, or the backend says what is missing.
NOTE: the repo-based runners (DA3/DepthPro/DepthCrafter/NormalCrafter) are written
faithfully to each repo's documented API but are pending a live GPU verification.
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import os
import sys

import numpy as np
import torch

_THIRD_PARTY = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "third_party"))
# The depthcrafter/ and normalcrafter/ inference packages live directly in this
# repo (nodes/depthcrafter, nodes/normalcrafter) so they work on every machine —
# third_party/ is gitignored and only exists on the dev box. Put this nodes/ dir
# on sys.path so `import depthcrafter` / `import normalcrafter` resolve in-repo.
_NODES_DIR = os.path.dirname(__file__)
if _NODES_DIR not in sys.path:
    sys.path.insert(0, _NODES_DIR)
# Repo-dir name (third_party) → in-repo package name, for runners shipped in-repo.
# DA3 / depth-pro are too large to ship in-repo → third_party clone only.
_IN_REPO = {"DepthCrafter": "depthcrafter", "NormalCrafter": "normalcrafter"}
_CACHE = {}

try:  # the pack's consent switch (L7.97); outside the package nothing may download
    from ._download_policy import downloads_allowed as _dl_allowed, hf_cached_snapshot as _hf_cached
except Exception:  # noqa: BLE001
    def _dl_allowed():
        return False

    def _hf_cached(repo_id):
        return None


def _hub_source(repo, what):
    """(source, why): a local folder as is; a repo id when downloading is allowed; else its Hugging Face cache copy.
    (None, why) when the model is not installed and downloading is off - never a silent multi-GB fetch (L9.153)."""
    r = (repo or "").strip()
    if not r:
        return None, f"{what}: no model given"
    if os.path.isdir(r):
        return r, ""
    if _dl_allowed():
        return r, ""
    snap = _hf_cached(r)
    if snap:
        return snap, ""
    return None, (f"{what}: {r} is not installed and downloading is off - tick allow_download on the node (it then "
                  f"goes to the Hugging Face cache), or download it there yourself.")


def _have_module(name):
    try:
        import importlib.util
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001
        return False


# ----------------------------------------------------------------- helpers
def _ensure_path(rel):
    # Prefer a third_party clone if present (dev machines).
    p = os.path.join(_THIRD_PARTY, rel)
    if os.path.isdir(p):
        if p not in sys.path:
            sys.path.insert(0, p)
        return True
    # Otherwise use the in-repo package (nodes/ is already on sys.path).
    pkg = _IN_REPO.get(rel)
    if pkg and os.path.isdir(os.path.join(_NODES_DIR, pkg)):
        return True
    return False


def _bhwc(t):
    if t is None:
        return None
    if t.dim() == 3:
        t = t.unsqueeze(0)
    return t


def _to_pil_list(image_bhwc):
    from PIL import Image
    out = []
    for i in range(image_bhwc.shape[0]):
        a = (image_bhwc[i, ..., :3].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        out.append(Image.fromarray(a))
    return out


def _gray_to_bhwc3(arr_or_t, normalise=True):
    """A single-channel depth (numpy or tensor, any range) → [1,H,W,3]; 0..1 normalised unless normalise=False."""
    t = torch.as_tensor(np.asarray(arr_or_t), dtype=torch.float32)
    while t.dim() > 2:
        t = t.squeeze(0) if t.shape[0] == 1 else t[..., 0]
    if not normalise:
        return t.unsqueeze(0).unsqueeze(-1).repeat(1, 1, 1, 3)
    mn, mx = float(t.min()), float(t.max())
    if mx - mn > 1e-6:
        t = (t - mn) / (mx - mn)
    return t.unsqueeze(0).unsqueeze(-1).repeat(1, 1, 1, 3).clamp(0, 1)


def _clip_norm(frames):
    """Concatenate raw per-frame depths and normalise with ONE min/max over the whole clip. Audit 2026-11-27: a
    min/max per frame re-scaled static background whenever something nearer entered the shot (depth flicker)."""
    t = torch.cat(frames, 0)
    mn, mx = float(t.min()), float(t.max())
    if mx - mn > 1e-6:
        t = (t - mn) / (mx - mn)
    return t.clamp(0, 1)


def _comfy_models_dir(sub):
    """Path to ComfyUI/models/<sub> if resolvable, else ''."""
    try:
        import folder_paths  # type: ignore
        return os.path.join(folder_paths.models_dir, sub)
    except Exception:  # noqa: BLE001
        return ""


def _write_mp4(image_bhwc, path, fps=16):
    """Write a [T,H,W,3] 0..1 batch to an mp4 (RGB→BGR). Used for video-model roundtrips."""
    import cv2
    arr = (image_bhwc[..., :3].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    T, H, W = arr.shape[0], arr.shape[1], arr.shape[2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W, H))
    if not vw.isOpened():
        raise RuntimeError("cv2.VideoWriter could not open mp4 writer")
    try:  # L9.525: Stop releases the writer
        for i in range(T):
            _ic_check()  # L9.525: Stop button
            vw.write(cv2.cvtColor(arr[i], cv2.COLOR_RGB2BGR))
    finally:
        vw.release()


# ----------------------------------------------------------------- classical depth (L7.89, no weights)
CLASSICAL_DEPTH_NOTE = ("classical_approx: APPROXIMATE depth cue, NOT model inference - a heuristic from vertical "
                        "position, local sharpness and haze (brightness/low saturation). Useful as a rough depth "
                        "ControlNet hint on CPU without weights; wrong on overhead shots, skies at the bottom, "
                        "uniform focus and dark scenes.")


def _box_blur(a, k):
    """Separable box blur on a 2-D float array (numpy only, edge-padded)."""
    k = max(1, int(k)) | 1
    if k == 1:
        return a
    r = k // 2
    p = np.pad(a, ((r, r), (0, 0)), mode="edge")
    c = np.cumsum(np.pad(p, ((1, 0), (0, 0))), axis=0)
    a = (c[k:] - c[:-k]) / k
    p = np.pad(a, ((0, 0), (r, r)), mode="edge")
    c = np.cumsum(np.pad(p, ((0, 0), (1, 0))), axis=1)
    return (c[:, k:] - c[:, :-k]) / k


def classical_depth_frame(rgb):
    """One frame [H,W,3] float 0..1 -> raw inverse-depth-like map [H,W] (near = large). Pure NumPy, deterministic."""
    rgb = np.asarray(rgb, dtype=np.float32)[..., :3]
    h, w = rgb.shape[:2]
    luma = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    # 1. ground-plane prior: lower rows are nearer.
    vert = np.repeat(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], w, axis=1)
    # 2. sharpness: local Laplacian energy (in-focus / textured regions read nearer).
    lap = np.zeros_like(luma)
    lap[1:-1, 1:-1] = (4 * luma[1:-1, 1:-1] - luma[:-2, 1:-1] - luma[2:, 1:-1]
                       - luma[1:-1, :-2] - luma[1:-1, 2:])
    k = max(3, (min(h, w) // 16) | 1)
    sharp = _box_blur(np.abs(lap), k)
    if sharp.max() > 1e-8:
        sharp = sharp / sharp.max()
    # 3. aerial perspective: bright, desaturated regions read farther.
    sat = rgb.max(-1) - rgb.min(-1)
    haze = _box_blur(np.clip(luma - sat, 0.0, 1.0), k)
    d = 0.55 * vert + 0.30 * sharp + 0.15 * (1.0 - haze)
    return _box_blur(d, k).astype(np.float32)


def run_classical_depth(image_bhwc):
    """Weight-free approximate depth for every frame; clip-wide normalisation like the model backends."""
    image_bhwc = _bhwc(image_bhwc)
    if image_bhwc is None:
        return None, "classical_approx: no image"
    frames = [_gray_to_bhwc3(classical_depth_frame(image_bhwc[i].detach().cpu().float().numpy()), normalise=False)
              for i in range(image_bhwc.shape[0])]
    return _clip_norm(frames), "WARNING " + CLASSICAL_DEPTH_NOTE


# ----------------------------------------------------------------- classical ID matte (L7.89, no weights)
CLASSICAL_REGIONS_NOTE = ("classical_regions: APPROXIMATE ID matte, NOT model inference - k-means colour+position "
                          "clusters (numpy, no weights). Regions follow colour, not objects: one object can split, two "
                          "similar-coloured objects can merge. Cluster centres come from frame 0 and are reused for "
                          "later frames, so IDs stay stable while the colours do.")
# Fixed, high-contrast ID colours (index = cluster id); deterministic so a re-run gives the same matte.
_REGION_PALETTE = np.array([
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
    [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [170, 110, 40]],
    dtype=np.float32) / 255.0


def _region_features(rgb, pos_weight):
    """[H,W,3] 0..1 -> [H*W,5] features: approximately perceptual colour (opponent space) + weighted x,y."""
    h, w = rgb.shape[:2]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    f = np.stack([luma, (r - g), 0.5 * (r + g) - b,
                  pos_weight * np.repeat(np.linspace(0, 1, w, dtype=np.float32)[None, :], h, 0),
                  pos_weight * np.repeat(np.linspace(0, 1, h, dtype=np.float32)[:, None], w, 1)], -1)
    return f.reshape(-1, 5).astype(np.float32)


def _assign(feat, centres, chunk=131072):
    """Nearest centre per row, chunked so a 4K frame never builds an N x k x 5 temporary (low RAM)."""
    out = np.empty(len(feat), np.int64)
    for i in range(0, len(feat), chunk):
        f = feat[i:i + chunk]
        out[i:i + chunk] = ((f[:, None, :] - centres[None, :, :]) ** 2).sum(-1).argmin(1)
    return out


def classical_region_labels(frames_rgb, k=8, pos_weight=0.35, iters=12, sample=20000):
    """List of [H,W,3] float frames -> list of [H,W] int labels. k-means (k-means++ seeded with a fixed RNG) on a
    subsample of frame 0; every frame is then assigned to those centres. Pure NumPy, deterministic."""
    centres = _classical_region_centres(frames_rgb[0], k, pos_weight, iters, sample)
    out = []
    for fr in frames_rgb:
        fr = np.asarray(fr, np.float32)[..., :3]
        out.append(_assign(_region_features(fr, pos_weight), centres).reshape(fr.shape[:2]))
    return out


def _classical_region_centres(frame0, k=8, pos_weight=0.35, iters=12, sample=20000):
    """k-means centres (luma-sorted) fitted on a subsample of one [H,W,3] frame."""
    rng = np.random.default_rng(0)
    f0 = _region_features(np.asarray(frame0, np.float32)[..., :3], pos_weight)
    pts = f0[rng.choice(len(f0), size=min(sample, len(f0)), replace=False)]
    k = max(2, min(int(k), len(_REGION_PALETTE), len(pts)))
    centres = [pts[rng.integers(len(pts))]]
    for _ in range(1, k):  # k-means++ seeding
        d = ((pts[:, None, :] - np.asarray(centres)[None]) ** 2).sum(-1).min(1)
        centres.append(pts[rng.choice(len(pts), p=d / d.sum())] if d.sum() > 0 else pts[rng.integers(len(pts))])
    centres = np.asarray(centres, np.float32)
    for _ in range(iters):
        lab = _assign(pts, centres)
        new = np.stack([pts[lab == j].mean(0) if np.any(lab == j) else centres[j] for j in range(k)])
        if np.allclose(new, centres, atol=1e-5):
            break
        centres = new.astype(np.float32)
    # stable ID order: sort clusters by luma so the palette assignment does not depend on seeding order
    return centres[np.argsort(centres[:, 0], kind="stable")]


def run_classical_regions(image_bhwc, k=8):
    """Weight-free approximate ID matte for every frame -> ([B,H,W,3] palette colours, note)."""
    image_bhwc = _bhwc(image_bhwc)
    if image_bhwc is None:
        return None, "classical_regions: no image"
    # L7.28: one frame at a time into a preallocated float32 output (was a float copy of every frame + int64 labels
    # + palette list + np.stack + astype copy, ~45 B/pixel of whole-clip temporaries). Output is identical.
    b, h, w = int(image_bhwc.shape[0]), int(image_bhwc.shape[1]), int(image_bhwc.shape[2])

    def frame(i):
        return image_bhwc[i].detach().cpu().float().numpy()[..., :3]

    centres = _classical_region_centres(frame(0), k=k)
    out = np.empty((b, h, w, 3), np.float32)
    for i in range(b):
        _ic_check()  # L9.525: Stop button
        lab = _assign(_region_features(frame(i), 0.35), centres).reshape(h, w)
        np.take(_REGION_PALETTE, lab, axis=0, out=out[i])
        del lab
    return torch.from_numpy(out), "WARNING " + CLASSICAL_REGIONS_NOTE


def run_classical_normals(image_bhwc):
    """Weight-free approximate normals: Sobel normals of the classical_approx depth heuristic."""
    d, _ = run_classical_depth(image_bhwc)
    if d is None:
        return None, "classical_from_image: no image"
    return normals_from_depth(d), ("WARNING classical_from_image: APPROXIMATE normals, NOT model inference - Sobel "
                                   "normals of the classical_approx depth heuristic (see its limits).")


# ----------------------------------------------------------------- transformers depth
_HF_DEPTH_MODELS = {
    ("v2", "small"): "depth-anything/Depth-Anything-V2-Small-hf",
    ("v2", "base"): "depth-anything/Depth-Anything-V2-Base-hf",
    ("v2", "large"): "depth-anything/Depth-Anything-V2-Large-hf",
    ("v1", "small"): "LiheYoung/depth-anything-small-hf",
    ("v1", "base"): "LiheYoung/depth-anything-base-hf",
    ("v1", "large"): "LiheYoung/depth-anything-large-hf",
    ("midas", "small"): "Intel/dpt-hybrid-midas",
    ("midas", "base"): "Intel/dpt-hybrid-midas",
    ("midas", "large"): "Intel/dpt-large",
}


# L9.297: the node's depth_size choices are small / medium / large / giant; the published checkpoints are small / base /
# large (no public V2 / V1 / DPT giant on the Hub, checked 2026-11-20). "medium" used to miss the map and fall back to
# SMALL silently; now medium = base and giant = large with a note saying so.
_HF_SIZE_ALIAS = {"medium": "base", "base": "base", "small": "small", "large": "large"}


def hf_depth_model(version, size):
    """(model_id, note) for a node depth_size; note is "" when the exact size exists."""
    if size == "giant":
        model_id = _HF_DEPTH_MODELS.get((version, "large"))
        return model_id, (f"no giant checkpoint for {version}; used large" if model_id else "")
    model_id = _HF_DEPTH_MODELS.get((version, _HF_SIZE_ALIAS.get(size, size)))
    if model_id:
        return model_id, ""
    model_id = _HF_DEPTH_MODELS.get((version, "small"))
    return model_id, (f"no {size} checkpoint for {version}; used small" if model_id else "")


def run_hf_depth(image_bhwc, version, size, custom_model=""):
    """DepthAnything v1/v2 or Midas/DPT via transformers. version in {v1,v2,midas}."""
    image_bhwc = _bhwc(image_bhwc)
    if image_bhwc is None:
        return None, "hf_depth: no image"
    size_note = ""
    model_id = custom_model.strip()
    if not model_id:
        model_id, size_note = hf_depth_model(version, size)
    if not model_id:
        return None, f"hf_depth: no model for {version}/{size}"
    key = "hf_depth::" + model_id
    try:
        if key not in _CACHE:
            src, why = _hub_source(model_id, "hf_depth")
            if src is None:
                return None, why
            from transformers import pipeline
            dev = 0 if torch.cuda.is_available() else -1
            _CACHE[key] = pipeline("depth-estimation", model=src, device=dev)
        pipe = _CACHE[key]
        frames = []
        for pil in _to_pil_list(image_bhwc):
            _ic_check()  # L9.525: Stop button
            d = pipe(pil)["depth"]  # PIL grayscale
            frames.append(_gray_to_bhwc3(np.array(d), normalise=False))
        return _clip_norm(frames), f"hf_depth ok [{model_id}]" + (f" ({size_note})" if size_note else "")
    except Exception as e:  # missing weights / transformers issue
        return None, f"hf_depth err [{model_id}]: {type(e).__name__}: {e}"


# ----------------------------------------------------------------- DepthAnything V3 (repo)
_DA3_MODELS = {
    "small": "depth-anything/DA3METRIC-LARGE",   # repo ships nested variants; LARGE is the common one
    "base": "depth-anything/DA3METRIC-LARGE",
    "large": "depth-anything/DA3NESTED-GIANT-LARGE",
    "giant": "depth-anything/DA3NESTED-GIANT-LARGE",
}


def run_da3(image_bhwc, size="large", custom_model=""):
    image_bhwc = _bhwc(image_bhwc)
    if image_bhwc is None:
        return None, "da3: no image"
    if not _have_module("depth_anything_3") and not _ensure_path(os.path.join("Depth-Anything-3", "src")) \
            and not _ensure_path("Depth-Anything-3"):
        return None, ("da3: Depth Anything 3 is not installed - pip install "
                      "git+https://github.com/ByteDance-Seed/Depth-Anything-3 (Apache-2.0) into ComfyUI's Python")
    model_id = custom_model.strip() or _DA3_MODELS.get(size, _DA3_MODELS["large"])
    key = "da3::" + model_id
    try:
        if key not in _CACHE:
            src, why = _hub_source(model_id, "da3")
            if src is None:
                return None, why
            from depth_anything_3.api import DepthAnything3
            m = DepthAnything3.from_pretrained(src)
            if torch.cuda.is_available():
                try: m = m.to("cuda")
                except Exception: pass
            _CACHE[key] = m
        model = _CACHE[key]
        frames = []
        for pil in _to_pil_list(image_bhwc):
            _ic_check()  # L9.525: Stop button
            pred = model.inference([pil])  # API takes a list of views
            depth = getattr(pred, "depth", None)
            if depth is None and isinstance(pred, dict):
                depth = pred.get("depth")
            frames.append(_gray_to_bhwc3(depth.detach().cpu().numpy() if torch.is_tensor(depth) else depth,
                                         normalise=False))
        return _clip_norm(frames), f"da3 ok [{model_id}]"
    except Exception as e:
        return None, f"da3 err [{model_id}]: {type(e).__name__}: {e}"


# ----------------------------------------------------------------- Depth-Pro
_DEPTH_PRO_HF = "apple/DepthPro-hf"


def _inverse_depth(depth):
    """Metric depth (near = small) -> inverse depth (near = large), the convention of every other depth backend here
    and of depth ControlNets. L9.153: Depth-Pro returned raw metric depth, i.e. a reversed map."""
    d = depth.detach().cpu().float() if torch.is_tensor(depth) else torch.as_tensor(np.asarray(depth), dtype=torch.float32)
    return 1.0 / d.clamp_min(1e-3)


def run_depth_pro(image_bhwc, custom_model=""):
    """Apple Depth Pro. An installed `depth_pro` package (or ml-depth-pro clone) with its local checkpoint is used
    when present; otherwise transformers' own DepthProForDepthEstimation (no Apple code is copied into this pack)."""
    image_bhwc = _bhwc(image_bhwc)
    if image_bhwc is None:
        return None, "depth_pro: no image"
    use_repo = not custom_model.strip() and (_have_module("depth_pro")
                                             or _ensure_path(os.path.join("ml-depth-pro", "src"))
                                             or _ensure_path("ml-depth-pro"))
    try:
        if use_repo:
            if "depth_pro" not in _CACHE:
                import depth_pro
                model, transform = depth_pro.create_model_and_transforms()
                model.eval()
                if torch.cuda.is_available():
                    try: model = model.to("cuda")
                    except Exception: pass
                _CACHE["depth_pro"] = (model, transform)
            model, transform = _CACHE["depth_pro"]
            frames = []
            for pil in _to_pil_list(image_bhwc):
                _ic_check()  # L9.525: Stop button
                img = transform(pil)
                if torch.cuda.is_available():
                    try: img = img.to("cuda")
                    except Exception: pass
                pred = model.infer(img)
                depth = pred["depth"] if isinstance(pred, dict) else pred
                frames.append(_gray_to_bhwc3(_inverse_depth(depth).numpy(), normalise=False))
            return _clip_norm(frames), "depth_pro ok [depth_pro package]"
        repo = custom_model.strip() or _DEPTH_PRO_HF
        key = "depth_pro_hf::" + repo
        if key not in _CACHE:
            src, why = _hub_source(repo, "depth_pro")
            if src is None:
                return None, why
            from transformers import AutoImageProcessor, DepthProForDepthEstimation
            proc = AutoImageProcessor.from_pretrained(src)
            model = DepthProForDepthEstimation.from_pretrained(src).eval()
            if torch.cuda.is_available():
                try: model = model.to("cuda")
                except Exception: pass
            _CACHE[key] = (model, proc)
        model, proc = _CACHE[key]
        dev = next(model.parameters()).device
        frames = []
        for pil in _to_pil_list(image_bhwc):
            _ic_check()  # L9.525: Stop button
            inputs = proc(images=pil, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model(**inputs)
            post = proc.post_process_depth_estimation(out, target_sizes=[(pil.height, pil.width)])[0]
            frames.append(_gray_to_bhwc3(_inverse_depth(post["predicted_depth"]).numpy(), normalise=False))
        return _clip_norm(frames), f"depth_pro ok [{repo}]"
    except Exception as e:
        return None, f"depth_pro err: {type(e).__name__}: {e}"


# ----------------------------------------------------------------- DepthCrafter (video depth)
def run_depthcrafter(image_bhwc, num_inference_steps=5, guidance_scale=1.0,
                     unet_path="tencent/DepthCrafter", base="stabilityai/stable-video-diffusion-img2vid-xt"):
    image_bhwc = _bhwc(image_bhwc)
    if image_bhwc is None:
        return None, "depthcrafter: no image"
    if not _ensure_path("DepthCrafter"):
        return None, "depthcrafter: third_party/DepthCrafter missing"
    try:
        if "depthcrafter" not in _CACHE:
            unet_src, why = _hub_source(unet_path, "depthcrafter")
            base_src, why2 = _hub_source(base, "depthcrafter")
            if unet_src is None or base_src is None:
                return None, why or why2
            from depthcrafter.depth_crafter_ppl import DepthCrafterPipeline
            from diffusers import UNetSpatioTemporalConditionModel
            unet = UNetSpatioTemporalConditionModel.from_pretrained(
                unet_src, low_cpu_mem_usage=True, torch_dtype=torch.float16)
            pipe = DepthCrafterPipeline.from_pretrained(
                base_src, unet=unet, torch_dtype=torch.float16, variant="fp16")
            if torch.cuda.is_available():
                pipe = pipe.to("cuda")
            _CACHE["depthcrafter"] = pipe
        pipe = _CACHE["depthcrafter"]
        # Audit 2026-11-27: the vendored pipeline takes video [t,c,h,w] in [0,1] (it applies *2-1 itself: passing
        # [-1,1] gave the model [-3,+1]); it prepares latents at height x width (default 576x1024, so any other
        # size crashed) and returns PIL frames unless output_type="np" (that came back as a 5-D, near-white
        # tensor). Now: resize to multiples of 64 (longest side <= 1024, as the upstream run script does), ask
        # for numpy, average the channels, normalise once over the clip and resize back to the input size.
        import torch.nn.functional as F
        T, H, W = int(image_bhwc.shape[0]), int(image_bhwc.shape[1]), int(image_bhwc.shape[2])
        scale = min(1.0, 1024.0 / max(H, W))
        h64 = max(64, int(round(H * scale / 64)) * 64)
        w64 = max(64, int(round(W * scale / 64)) * 64)
        vid = image_bhwc[..., :3].permute(0, 3, 1, 2).float().clamp(0, 1)
        if (h64, w64) != (H, W):
            vid = F.interpolate(vid, size=(h64, w64), mode="bilinear", align_corners=False).clamp(0, 1)
        res = pipe(vid, height=h64, width=w64, output_type="np",
                   num_inference_steps=int(num_inference_steps), guidance_scale=float(guidance_scale))
        frames = res.frames if hasattr(res, "frames") else res
        depth = torch.as_tensor(np.asarray(frames[0])).float()  # [T,h,w,C]
        if depth.dim() == 4:
            depth = depth.mean(-1)
        mn, mx = float(depth.min()), float(depth.max())
        if mx - mn > 1e-6:
            depth = (depth - mn) / (mx - mn)
        if tuple(depth.shape[-2:]) != (H, W):
            depth = F.interpolate(depth.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        return depth.unsqueeze(-1).repeat(1, 1, 1, 3).clamp(0, 1).contiguous(), "depthcrafter ok"
    except Exception as e:
        return None, f"depthcrafter err: {type(e).__name__}: {e}"


# ----------------------------------------------------------------- DVD (Wan2.1 deterministic video depth)
def run_dvd(image_bhwc, window_size=81, overlap=21, height=480, width=640, ckpt_dir=""):
    """DVD — EnVision-Research/DVD: deterministic single-pass *video* depth built on
    Wan 2.1 (DiffSynth). Relative depth, temporally stable.

    Code: third_party/DVD (Apache-2.0) — too large to ship in-repo (like DA3 /
    depth-pro), so it is a third_party clone that must be synced to the Linux box.
    Weights: HF ``FayeHongfeiZhang/DVD`` (model_config.yaml + model.safetensors,
    **CC BY-NC 4.0 — non-commercial only**). Place them in ComfyUI/models/DVD/ or
    set DVD_CKPT_DIR. Heavy: needs DiffSynth + the Wan 2.1 base model + a big GPU.
    """
    image_bhwc = _bhwc(image_bhwc)
    if image_bhwc is None:
        return None, "dvd: no image"
    dvd_root = (os.environ.get("C2C_DVD_DIR") or "").strip() or os.path.join(_THIRD_PARTY, "DVD")
    if not os.path.isdir(dvd_root):
        return None, ("dvd: the DVD code is not installed - clone https://github.com/EnVision-Research/DVD "
                      "(Apache-2.0) and set C2C_DVD_DIR to it, or clone it into ComfyUI-CustomNodePacks/third_party/DVD.")
    # Resolve the checkpoint dir (must contain model_config.yaml + model.safetensors).
    cands = [c for c in [
        (ckpt_dir or "").strip(),
        os.environ.get("DVD_CKPT_DIR", ""),
        _comfy_models_dir("DVD"),
        os.path.join(dvd_root, "ckpt"),
    ] if c]
    def _has_ckpt(c):
        return (c and os.path.isfile(os.path.join(c, "model.safetensors"))
                and os.path.isfile(os.path.join(c, "model_config.yaml")))
    ckpt = next((c for c in cands if _has_ckpt(c)), None)
    if ckpt is None:
        # DOWNLOAD the DVD checkpoint from HF only with the node's allow_download (owner D7.91; it used to start
        # silently). CC BY-NC 4.0 - non-commercial use only. One-time, ~GBs. Lands in ComfyUI/models/DVD.
        dest = _comfy_models_dir("DVD") or os.path.join(dvd_root, "ckpt")
        if not _dl_allowed():
            return None, (f"dvd: weights not installed and downloading is off - tick allow_download, or place "
                          f"FayeHongfeiZhang/DVD (model_config.yaml + model.safetensors; CC BY-NC 4.0) in {dest}.")
        try:
            from huggingface_hub import snapshot_download
            os.makedirs(dest, exist_ok=True)
            print(f"[control_aov] DVD weights not found -> auto-downloading "
                  f"FayeHongfeiZhang/DVD into {dest} (one-time, large; CC BY-NC 4.0 "
                  f"non-commercial) ...", flush=True)
            snapshot_download(
                repo_id="FayeHongfeiZhang/DVD", local_dir=dest,
                allow_patterns=["model_config.yaml", "model.safetensors"],
            )
            ckpt = dest if _has_ckpt(dest) else None
        except Exception as exc:  # noqa: BLE001
            return None, (f"dvd: auto-download failed ({type(exc).__name__}: {exc}). "
                          f"Install huggingface_hub / check network, or manually place "
                          f"FayeHongfeiZhang/DVD weights in ComfyUI/models/DVD/.")
        if ckpt is None:
            return None, "dvd: weights still missing after auto-download attempt."
    try:
        # DVD imports `diffsynth`, `examples` and test_script/test_single_video —
        # put the repo root + test_script on sys.path.
        for p in (dvd_root, os.path.join(dvd_root, "test_script")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from omegaconf import OmegaConf
        from argparse import Namespace
        import test_single_video as _dvd  # type: ignore
        if "dvd" not in _CACHE:
            yaml_args = OmegaConf.load(os.path.join(ckpt, "model_config.yaml"))
            _CACHE["dvd"] = _dvd.load_model(ckpt, yaml_args)
        model = _CACHE["dvd"]
        # Temp-video roundtrip so DVD's own read_video + resize preprocessing is used
        # verbatim (least error-prone, mirrors the depthcrafter pattern).
        import tempfile
        tmp = os.path.join(tempfile.gettempdir(), "c2c_dvd_in.mp4")
        _write_mp4(image_bhwc, tmp, fps=16)
        try:
            input_tensor, orig_size, _fps = _dvd.load_video_data(
                Namespace(input_video=tmp, height=int(height), width=int(width)))
            depth = _dvd.predict_depth(
                model, input_tensor, orig_size,
                Namespace(window_size=int(window_size), overlap=int(overlap)))
        finally:
            try:
                os.remove(tmp)
            except Exception:  # noqa: BLE001
                pass
        # depth: [T,H,W,1] float (unnormalised) → BHWC 3-channel, normalised 0..1.
        d = torch.as_tensor(np.asarray(depth)).float()
        if d.dim() == 4 and d.shape[-1] == 1:
            d = d[..., 0]
        while d.dim() > 3:
            d = d[0]
        mn, mx = float(d.min()), float(d.max())
        if mx - mn > 1e-6:
            d = (d - mn) / (mx - mn)
        d = d.unsqueeze(-1).repeat(1, 1, 1, 3).clamp(0, 1)
        return d, f"dvd ok [{os.path.basename(ckpt.rstrip(os.sep)) or ckpt}]"
    except Exception as e:  # noqa: BLE001
        return None, f"dvd err: {type(e).__name__}: {e}"


# ----------------------------------------------------------------- NormalCrafter (video normals)
def run_normalcrafter(image_bhwc, unet_path="Yanrui95/NormalCrafter",
                      base="stabilityai/stable-video-diffusion-img2vid-xt"):
    image_bhwc = _bhwc(image_bhwc)
    if image_bhwc is None:
        return None, "normalcrafter: no image"
    if not _ensure_path("NormalCrafter"):
        return None, "normalcrafter: third_party/NormalCrafter missing"
    try:
        if "normalcrafter" not in _CACHE:
            unet_src, why = _hub_source(unet_path, "normalcrafter")
            base_src, why2 = _hub_source(base, "normalcrafter")
            if unet_src is None or base_src is None:
                return None, why or why2
            unet_path, base = unet_src, base_src
            from normalcrafter.normal_crafter_ppl import NormalCrafterPipeline
            from normalcrafter.unet import DiffusersUNetSpatioTemporalConditionModelNormalCrafter
            from diffusers import AutoencoderKLTemporalDecoder
            unet = DiffusersUNetSpatioTemporalConditionModelNormalCrafter.from_pretrained(
                unet_path, subfolder="unet", low_cpu_mem_usage=True, torch_dtype=torch.float16)
            vae = AutoencoderKLTemporalDecoder.from_pretrained(unet_path, subfolder="vae", torch_dtype=torch.float16)
            pipe = NormalCrafterPipeline.from_pretrained(base, unet=unet, vae=vae, torch_dtype=torch.float16, variant="fp16")
            if torch.cuda.is_available():
                pipe = pipe.to("cuda")
            _CACHE["normalcrafter"] = pipe
        pipe = _CACHE["normalcrafter"]
        # Audit 2026-11-27: NormalCrafterPipeline has no infer() (every run failed with AttributeError). Its
        # __call__ takes a list of PIL frames and returns .frames = [B,T,H,W,3] numpy in [-1,1]; its window logic
        # needs window_size <= frame count.
        T = int(image_bhwc.shape[0])
        window = min(14, T)
        res = pipe(_to_pil_list(image_bhwc), decode_chunk_size=7, time_step_size=min(10, window), window_size=window)
        frames = res.frames if hasattr(res, "frames") else res
        normals = torch.as_tensor(np.asarray(frames[0])).float()   # [T,H,W,3] in [-1,1]
        normals = (normals + 1.0) * 0.5
        return normals.clamp(0, 1), "normalcrafter ok"
    except Exception as e:
        return None, f"normalcrafter err: {type(e).__name__}: {e}"


# ----------------------------------------------------------------- normals from depth (no model)
def normals_from_depth(depth_bhwc):
    """Sobel-from-depth Lambertian normals — no model, always works."""
    d = _bhwc(depth_bhwc)
    if d is None:
        return None
    g = (d[..., 0] if d.shape[-1] >= 1 else d).unsqueeze(1)  # [B,1,H,W]
    import torch.nn.functional as F
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3).contiguous()
    gx = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), kx)
    gy = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), ky)
    nz = torch.ones_like(gx)
    n = torch.cat([-gx, -gy, nz], dim=1)
    n = n / (n.norm(dim=1, keepdim=True) + 1e-6)
    n = (n * 0.5 + 0.5).permute(0, 2, 3, 1)  # [B,H,W,3] 0..1
    return n.clamp(0, 1).contiguous()


def _release_control_cache() -> None:
    _CACHE.clear()


try:
    from ._c2c_memguard import register as _c2c_mem_register
    _c2c_mem_register("cnp.control_backends", _release_control_cache, lambda: bool(_CACHE))
except Exception:
    pass
