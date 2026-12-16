"""L9.560: Sapiens2 body-part ID layers for MaskOps (experimental, opt-in, backend only).

A post-pass on MaskOpsMEC's finished matte: each subject's alpha (``object_alphas`` when the run has more than one
object, else the alpha) is split into per-body-part soft layers with Meta Sapiens2 body-part segmentation (29 classes,
transformers ``Sapiens2ForSemanticSegmentation``), optionally written as one Cryptomatte EXR per frame
(``_cryptomatte.write_exr``).

Per frame and per subject: the bbox of the plane (> 0.02) grown by 12 % per side (at least 64 px a side, clamped to
the frame) is cropped from the plate, LETTERBOXED onto a 1024 x 768 canvas (scale s = min(1024/h, 768/w), centred,
filled with the mean colour = 0 after normalising; the processor's own resize squashes the aspect and is not used),
run in chunks of 4 crops, soft-maxed over the 29 classes, sliced back to the pasted region and resized to the crop.
Measured before this item: whole-frame inference misses small background people, a tight per-subject crop finds them.

Layer for class c (1..28) = subject_alpha * p_c; ``<label>/Other`` = subject_alpha * p_0 (what the model does not call
a body part) plus the subject's alpha outside the crop - so one subject's layers sum to its alpha (Cryptomatte
coverage). Per-frame, no temporal smoothing.

Licence: the Sapiens2 weights are under the Meta Sapiens2 License (not open source; it forbids surveillance,
biometric processing and deepfake / impersonation use). Nothing is downloaded unless MaskOps' auto_download is on.
Default "off" = the pass never runs (node outputs bit-identical).
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

from . import _cryptomatte

NAMES = ("part_layers", "part_select", "part_apply", "cryptomatte_path")
MODEL_CHOICES = ("off", "sapiens2-0.4b", "sapiens2-0.8b", "sapiens2-1b", "sapiens2-5b")
REPOS = {"sapiens2-0.4b": "facebook/sapiens2-seg-0.4b", "sapiens2-0.8b": "facebook/sapiens2-seg-0.8b",
         "sapiens2-1b": "facebook/sapiens2-seg-1b", "sapiens2-5b": "facebook/sapiens2-seg-5b"}
APPLY_MODES = ("layers only", "cut alpha to selection")
LICENCE = "Meta Sapiens2 License (not open source)"
NOTE = "experimental; per-frame, no temporal smoothing"

CLASSES = ("Background", "Apparel", "Eyeglass", "Face_Neck", "Hair", "Left_Foot", "Left_Hand", "Left_Lower_Arm",
           "Left_Lower_Leg", "Left_Shoe", "Left_Sock", "Left_Upper_Arm", "Left_Upper_Leg", "Lower_Clothing",
           "Right_Foot", "Right_Hand", "Right_Lower_Arm", "Right_Lower_Leg", "Right_Shoe", "Right_Sock",
           "Right_Upper_Arm", "Right_Upper_Leg", "Torso", "Upper_Clothing", "Lower_Lip", "Upper_Lip",
           "Lower_Teeth", "Upper_Teeth", "Tongue")
OTHER = "Other"


def _ids(*names: str) -> Tuple[int, ...]:
    return tuple(CLASSES.index(n) for n in names)


_LR = lambda *parts: tuple(f"{side}_{p}" for p in parts for side in ("Left", "Right"))  # noqa: E731
_MOUTH = ("Lower_Lip", "Upper_Lip", "Lower_Teeth", "Upper_Teeth", "Tongue")
GROUPS: Dict[str, Tuple[int, ...]] = {
    "skin": _ids("Face_Neck", "Torso", *_LR("Upper_Arm", "Lower_Arm", "Hand", "Upper_Leg", "Lower_Leg", "Foot")),
    "head": _ids("Face_Neck", "Hair", "Eyeglass", *_MOUTH),
    "mouth": _ids(*_MOUTH),
    "hands": _ids("Left_Hand", "Right_Hand"),
    "arms": _ids(*_LR("Upper_Arm", "Lower_Arm", "Hand")),
    "legs": _ids(*_LR("Upper_Leg", "Lower_Leg", "Foot")),
    "clothes": _ids("Apparel", "Upper_Clothing", "Lower_Clothing", *_LR("Shoe", "Sock")),
    "body": tuple(range(1, 29)),
}

CANVAS_H, CANVAS_W = 1024, 768
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PRESENCE = 0.02                 # a subject pixel counts for its bbox above this alpha
MARGIN = 0.12                   # bbox grown by this share of its side, each side
MIN_SIDE = 64                   # crop side at least this many pixels (clamped to the frame)
CHUNK = 4                       # crops per forward pass
MEM_LIMIT_BYTES = 6 * 1024 ** 3


def appended_inputs():
    return {
        "part_layers": (list(MODEL_CHOICES), {
            "default": "off",
            "tooltip": "Experimental: split each subject's matte into soft body-part ID layers (29 Meta Sapiens2 "
                       "classes: hair, face/neck, hands, arms, legs, clothes, lips, teeth ...) -> outputs part_alphas "
                       "/ part_names. The weights are under the Meta Sapiens2 License (not open source; it forbids "
                       "surveillance, biometric processing and deepfake / impersonation use - you are responsible "
                       "for your use). Weights download only with auto_download on (models/sapiens2/). Speed: 0.4b "
                       "is about 6 s per frame per subject on CPU, far faster on GPU. off = as before.",
        }),
        "part_select": ("STRING", {
            "default": "",
            "tooltip": "Which part layers to keep: comma-separated class names (Hair, Face_Neck, Left_Hand ...; "
                       "case, spaces, '_' and '-' do not matter), groups @skin @head @mouth @hands @arms @legs "
                       "@clothes @body, and -name / -@group to remove (e.g. '@head, -Hair'). Empty = every part "
                       "plus an 'Other' layer (whatever the model does not call a body part).",
        }),
        "part_apply": (list(APPLY_MODES), {
            "default": "layers only",
            "tooltip": "layers only: alpha is unchanged, the layers come out on part_alphas. cut alpha to selection: "
                       "alpha (and object_alphas, preview, foreground, binary_mask ...) become the sum of the "
                       "selected part layers.",
        }),
        "cryptomatte_path": ("STRING", {
            "default": "",
            "tooltip": "Optional: write the part layers as one Cryptomatte EXR per frame (plate RGB + "
                       "CryptoObject layers, readable by Nuke's Cryptomatte). A file prefix inside ComfyUI's output "
                       "folder, e.g. crypto/shot01 -> output/crypto/shot01_00001.exr. Needs OpenImageIO. Empty = no "
                       "files.",
        }),
    }


def is_off(part_layers="off") -> bool:
    return str(part_layers or "off") == "off"


# ---------------------------------------------------------------------------------------------------------------- #
def _key(s: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(s).strip().lower())


_BY_KEY = {_key(n): i for i, n in enumerate(CLASSES) if i > 0}


def _grammar_error(token: str) -> ValueError:
    return ValueError(f"part_select: unknown part {token!r}. Valid names: {', '.join(CLASSES[1:])}. Groups: "
                      f"{', '.join('@' + g for g in GROUPS)}. Use -name or -@group to remove.")


def parse_select(text: str) -> Tuple[Tuple[int, ...], bool]:
    """``part_select`` -> (sorted selected class ids among 1..28, keep the Other layer). Empty = every part + Other.
    Only removals (e.g. '-@clothes') start from every part."""
    toks = [t.strip() for t in str(text or "").split(",")]
    toks = [t for t in toks if t]
    if not toks:
        return tuple(range(1, 29)), True
    add, rem = set(), set()
    any_add = False
    for tok in toks:
        neg = tok.startswith("-")
        body = tok[1:].strip() if neg else tok
        if body.startswith("@"):
            ids = GROUPS.get(_key(body[1:]))
            if ids is None:
                raise _grammar_error(tok)
            ids = set(ids)
        else:
            i = _BY_KEY.get(_key(body))
            if i is None:
                raise _grammar_error(tok)
            ids = {i}
        if neg:
            rem |= ids
        else:
            any_add = True
            add |= ids
    base = add if any_add else set(range(1, 29))
    return tuple(sorted(base - rem)), False


# ---------------------------------------------------------------------------------------------------------------- #
def letterbox(crop_chw: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """(C, h, w) -> ((C, 1024, 768) canvas, (y0, x0, nh, nw) of the pasted region). The canvas is 0 elsewhere (the
    mean colour once normalised)."""
    C, h, w = crop_chw.shape
    s = min(CANVAS_H / float(h), CANVAS_W / float(w))
    nh = int(min(CANVAS_H, max(1, round(h * s))))
    nw = int(min(CANVAS_W, max(1, round(w * s))))
    r = torch.nn.functional.interpolate(crop_chw[None].float(), size=(nh, nw), mode="bilinear",
                                        align_corners=False)[0]
    y0, x0 = (CANVAS_H - nh) // 2, (CANVAS_W - nw) // 2
    canvas = torch.zeros((C, CANVAS_H, CANVAS_W), dtype=r.dtype, device=r.device)
    canvas[:, y0:y0 + nh, x0:x0 + nw] = r
    return canvas, (y0, x0, nh, nw)


def unletterbox(canvas_chw: torch.Tensor, region: Tuple[int, int, int, int], size: Tuple[int, int]) -> torch.Tensor:
    """The pasted region of a (C, 1024, 768) map back at the crop size (C, h, w), bilinear."""
    y0, x0, nh, nw = region
    sl = canvas_chw[:, y0:y0 + nh, x0:x0 + nw]
    if tuple(sl.shape[-2:]) == tuple(size):
        return sl
    return torch.nn.functional.interpolate(sl[None].float(), size=tuple(size), mode="bilinear",
                                           align_corners=False)[0]


def crop_box(plane_hw: torch.Tensor) -> Optional[Tuple[int, int, int, int]]:
    """(y0, y1, x0, x1) crop of a subject plane: bbox of > PRESENCE, 12 % margin a side, >= 64 px a side, clamped.
    None = no subject pixel in this frame."""
    H, W = int(plane_hw.shape[-2]), int(plane_hw.shape[-1])
    m = plane_hw > PRESENCE
    if not bool(m.any()):
        return None
    rows = torch.nonzero(m.any(1)).flatten()
    cols = torch.nonzero(m.any(0)).flatten()
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    my, mx = int(round((y1 - y0) * MARGIN)), int(round((x1 - x0) * MARGIN))
    y0, y1, x0, x1 = y0 - my, y1 + my, x0 - mx, x1 + mx

    def _grow(a, b, n):
        side = min(MIN_SIDE, n)
        if b - a < side:
            c = (a + b) / 2.0
            a = int(round(c - side / 2.0))
            b = a + side
        a, b = max(0, a), min(n, b)
        if b - a < side:                                   # clamped at an edge: extend inward
            a, b = (0, side) if a == 0 else (n - side, n)
        return a, b

    y0, y1 = _grow(y0, y1, H)
    x0, x1 = _grow(x0, x1, W)
    return y0, y1, x0, x1


# ---------------------------------------------------------------------------------------------------------------- #
_MODEL_CACHE: Dict[tuple, Any] = {}


def _device() -> torch.device:
    try:
        import comfy.model_management as _mm  # type: ignore
        return torch.device(_mm.get_torch_device())
    except Exception:  # noqa: BLE001
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model(repo: str, device, dtype):
    """Sapiens2 segmentation model on ``device`` (cached per repo / device / dtype). Missing weights with
    auto_download off -> ModelNotDownloaded (names the folder), propagated as the node's error."""
    key = (repo, str(device), str(dtype))
    m = _MODEL_CACHE.get(key)
    if m is None:
        from ..model_manager import resolve_transformers_repo
        folder = resolve_transformers_repo(repo, "sapiens2", widget="auto_download")
        try:
            from transformers import Sapiens2ForSemanticSegmentation  # type: ignore[attr-defined]
        except ImportError as exc:
            raise RuntimeError("part_layers needs transformers >= 5.10 (Sapiens2ForSemanticSegmentation); this "
                               f"install cannot import it ({exc}). Update transformers or set part_layers = off.") \
                from exc
        m = Sapiens2ForSemanticSegmentation.from_pretrained(folder, torch_dtype=dtype).eval()
        _MODEL_CACHE[key] = m
    if torch.device(device).type == "cuda":
        try:                                       # ask ComfyUI to make room before the model moves to the GPU
            import comfy.model_management as _mm  # type: ignore
            _mm.soft_empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return m.to(device)


def _release(repo: str, device, dtype, keep: bool) -> None:
    """keep_model_loaded off: drop the cached model (else it stays in RAM, on the CPU, for the next run)."""
    if not keep:
        _MODEL_CACHE.pop((repo, str(device), str(dtype)), None)


def _offload(model) -> None:
    try:
        if hasattr(model, "to"):
            model.to("cpu")
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _param_dtype(model, fallback):
    try:
        return next(iter(model.parameters())).dtype
    except Exception:  # noqa: BLE001
        return fallback


# ---------------------------------------------------------------------------------------------------------------- #
def subjects_of(alpha: torch.Tensor, object_alphas, object_labels) -> Tuple[torch.Tensor, List[str]]:
    """(subject planes [S, B, H, W] float32 CPU, unique labels). object_alphas is used when it holds O > 1 objects
    (object-major O*B planes); otherwise the one subject is the alpha."""
    a = alpha.detach().float().cpu().clamp(0, 1)
    B = int(a.shape[0])
    planes = a[None]
    if isinstance(object_alphas, torch.Tensor) and object_alphas.ndim == 3 and \
            tuple(object_alphas.shape[1:]) == tuple(a.shape[1:]) and int(object_alphas.shape[0]) % B == 0 and \
            int(object_alphas.shape[0]) // B > 1:
        O = int(object_alphas.shape[0]) // B
        planes = object_alphas.detach().float().cpu().clamp(0, 1).view(O, B, *a.shape[1:])
    S = int(planes.shape[0])
    labs = [str(x) for x in (object_labels or [])]
    if len(labs) >= S:
        labels = [labs[i].strip() or (f"obj{i + 1}" if S > 1 else "subject") for i in range(S)]
    else:
        labels = ["subject"] if S == 1 else [f"obj{i + 1}" for i in range(S)]
    labels = [lb.replace("/", "_") for lb in labels]
    return planes, _cryptomatte.unique_names(labels)


def _check_memory(n_layers: int, B: int, H: int, W: int) -> None:
    need = int(n_layers) * int(B) * int(H) * int(W) * 4
    if need > MEM_LIMIT_BYTES:
        raise ValueError(f"part_layers: {n_layers} layers x {B} frames x {H}x{W} would need about "
                         f"{need / 1024 ** 3:.1f} GiB (limit {MEM_LIMIT_BYTES / 1024 ** 3:.1f} GiB). Narrow "
                         "part_select or the frame range (start_frame / max_frames_to_track / the viewer's range).")


def _frame_rgb(image: torch.Tensor, b: int, H: int, W: int) -> torch.Tensor:
    """Frame b of the plate as (3, H, W) float32 0..1 at the matte size."""
    Bi = int(image.shape[0])
    fr = image[min(b, Bi - 1), ..., :3].detach().float().cpu().clamp(0, 1).permute(2, 0, 1)
    if tuple(fr.shape[-2:]) != (H, W):
        fr = torch.nn.functional.interpolate(fr[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    return fr


def run(image, alpha, object_alphas, object_labels, model_choice, select, device=None, keep_model_loaded=True):
    """-> (part_alphas [P*B, H, W] float32 layer-major, names [P], info dict). See the module docstring."""
    t0 = time.time()
    choice = str(model_choice or "off")
    if choice not in REPOS:
        raise ValueError(f"part_layers {choice!r} is not one of {', '.join(MODEL_CHOICES)}.")
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError("part_layers needs the image (B,H,W,C) the matte was made from.")
    if not isinstance(alpha, torch.Tensor) or alpha.ndim != 3:
        raise ValueError("part_layers needs the alpha (B,H,W).")
    if int(image.shape[0]) > 1 and int(image.shape[0]) != int(alpha.shape[0]):
        raise ValueError(f"part_layers: the image has {int(image.shape[0])} frames but the alpha has "
                         f"{int(alpha.shape[0])}; give the plate the matte was made from (same frame count).")
    repo = REPOS[choice]
    sel_ids, keep_other = parse_select(select)
    planes, labels = subjects_of(alpha, object_alphas, object_labels)
    S, B, H, W = (int(x) for x in planes.shape)
    cls_keep = list(sel_ids) + ([0] if keep_other else [])        # class 0 = the Other layer
    K = len(cls_keep)
    _check_memory(S * K, B, H, W)
    layers = torch.zeros((S, K, B, H, W), dtype=torch.float32)
    k_other = K - 1 if keep_other else None
    jobs = []
    for b in range(B):
        for s in range(S):
            box = crop_box(planes[s, b])
            if box is None:
                if k_other is not None:
                    layers[s, k_other, b] = planes[s, b]       # faint leftovers (<= 0.02): the Other layer
                continue
            jobs.append((b, s, box))
    dev = torch.device(device) if device is not None else _device()
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    sel_idx = torch.tensor(cls_keep, dtype=torch.long)
    model = _load_model(repo, dev, dtype) if jobs else None
    try:
        frame_cache: Dict[int, torch.Tensor] = {}
        for c0 in range(0, len(jobs), CHUNK):
            _ic_check()                                      # Stop at the next chunk boundary
            chunk = jobs[c0:c0 + CHUNK]
            canv, regions = [], []
            for b, s, (y0, y1, x0, x1) in chunk:
                if b not in frame_cache:
                    frame_cache.clear()                      # at most one plate frame kept
                    frame_cache[b] = _frame_rgb(image, b, H, W)
                crop = (frame_cache[b][:, y0:y1, x0:x1] - mean) / std
                cv, reg = letterbox(crop)
                canv.append(cv)
                regions.append(reg)
            x = torch.stack(canv, 0).to(device=dev, dtype=_param_dtype(model, dtype))
            with torch.no_grad():
                logits = model(pixel_values=x).logits
            for j, (b, s, (y0, y1, x0, x1)) in enumerate(chunk):
                ry0, rx0, nh, nw = regions[j]
                lg = logits[j, :, ry0:ry0 + nh, rx0:rx0 + nw].float()
                prob = torch.softmax(lg, dim=0)
                prob = unletterbox(prob, (0, 0, nh, nw), (y1 - y0, x1 - x0)).cpu()
                sub = planes[s, b]
                layers[s, :, b, y0:y1, x0:x1] = sub[y0:y1, x0:x1][None] * prob.index_select(0, sel_idx)
                if k_other is not None:                       # subject alpha outside the crop: the Other layer
                    outside = sub.clone()
                    outside[y0:y1, x0:x1] = 0
                    layers[s, k_other, b] += outside
            del logits, x
    finally:
        if model is not None:
            _offload(model)
            _release(repo, dev, dtype, bool(keep_model_loaded))
    names, keep = [], []
    for s in range(S):
        for k, c in enumerate(cls_keep):
            if bool((layers[s, k] > 0).any()):
                keep.append((s, k))
                names.append(f"{labels[s]}/{OTHER if c == 0 else CLASSES[c]}")
    if keep:
        # compact the kept layers to the front IN PLACE (j <= i always): no second full copy, so the peak stays
        # the one tensor _check_memory counted
        flat = layers.view(S * K, B, H, W)
        for j, (s, k) in enumerate(keep):
            i = s * K + k
            if i != j:
                flat[j].copy_(flat[i])
        part = flat[:len(keep)].reshape(len(keep) * B, H, W)
        del flat
    else:
        part = torch.zeros((0, H, W), dtype=torch.float32)
    del layers
    info = {"model": choice, "repo": repo, "licence": LICENCE, "subjects": labels, "layers": names, "frames": B,
            "crops": len(jobs), "seconds": round(time.time() - t0, 3), "exr": [], "note": NOTE}
    return part, names, info


# ---------------------------------------------------------------------------------------------------------------- #
def selected_mask(names: Sequence[str]) -> List[bool]:
    """Which layers count for "cut alpha to selection" (every layer but Other)."""
    return [str(n).rsplit("/", 1)[-1] != OTHER for n in names]


def apply(alpha: torch.Tensor, object_alphas, part_alphas: torch.Tensor, names: Sequence[str],
          subjects: Sequence[str], mode: str = "layers only"):
    """-> (alpha, object_alphas). "layers only" = both unchanged (the same objects). "cut alpha to selection": the
    alpha = sum of the selected layers (not Other) per frame, clamped 0..1; object_alphas with O > 1 planes (one per
    subject, object-major) cut the same way per subject."""
    mode = str(mode or APPLY_MODES[0])
    if mode not in APPLY_MODES:
        raise ValueError(f"part_apply {mode!r} is not one of {', '.join(APPLY_MODES)}.")
    if mode == APPLY_MODES[0]:
        return alpha, object_alphas
    B, H, W = (int(x) for x in alpha.shape)
    P = len(names)
    lay = part_alphas.detach().float().cpu().reshape(P, B, H, W) if P else torch.zeros((0, B, H, W))
    use = selected_mask(names)
    subj = [str(n).rsplit("/", 1)[0] for n in names]
    per = {lb: torch.zeros((B, H, W)) for lb in subjects}
    for p in range(P):
        if use[p] and subj[p] in per:
            per[subj[p]] += lay[p]
    total = torch.zeros((B, H, W))
    for v in per.values():
        total += v
    new_alpha = total.clamp(0, 1).to(device=alpha.device, dtype=alpha.dtype)
    new_obj = object_alphas
    S = len(subjects)
    if S > 1 and isinstance(object_alphas, torch.Tensor) and object_alphas.ndim == 3 and \
            int(object_alphas.shape[0]) == S * B and tuple(object_alphas.shape[1:]) == (H, W):
        new_obj = torch.cat([per[lb].clamp(0, 1) for lb in subjects], 0).to(device=object_alphas.device,
                                                                             dtype=object_alphas.dtype)
    return new_alpha, new_obj


# ---------------------------------------------------------------------------------------------------------------- #
def _output_dir() -> str:
    try:
        import folder_paths  # type: ignore
        return str(folder_paths.get_output_directory())
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"cryptomatte_path needs ComfyUI's output directory (folder_paths): {exc}") from exc


def resolve_exr_prefix(rel: str, root: Optional[str] = None) -> Optional[str]:
    """``cryptomatte_path`` -> the absolute file prefix inside the output directory (no frame number, no .exr), or
    None when empty. Absolute paths, drive letters and '..' are refused."""
    r = str(rel or "").strip()
    if not r:
        return None
    if os.path.isabs(r) or r.startswith(("/", "\\")) or ":" in r:
        raise ValueError(f"cryptomatte_path {rel!r}: give a relative prefix inside ComfyUI's output folder "
                         "(e.g. crypto/shot01), not an absolute path or a drive.")
    parts = [p for p in re.split(r"[\\/]+", r)]
    if any(p.strip() == ".." for p in parts):
        raise ValueError(f"cryptomatte_path {rel!r}: '..' is not allowed (the files stay inside the output folder).")
    parts = [p for p in parts if p not in ("", ".")]
    if not parts or r.endswith(("/", "\\")):
        raise ValueError(f"cryptomatte_path {rel!r}: end it with a file-name prefix (e.g. crypto/shot01).")
    if parts[-1].lower().endswith(".exr"):
        parts[-1] = parts[-1][:-4]
        if not parts[-1]:
            raise ValueError(f"cryptomatte_path {rel!r}: end it with a file-name prefix (e.g. crypto/shot01).")
    base = os.path.realpath(root if root is not None else _output_dir())
    full = os.path.realpath(os.path.join(base, *parts))   # resolves symlinks / junctions inside the output folder
    try:
        inside = os.path.commonpath([base, full]) == base
    except ValueError:                                     # another drive
        inside = False
    if not inside:
        raise ValueError(f"cryptomatte_path {rel!r} leaves the output folder.")
    return full


def require_oiio() -> None:
    try:
        import OpenImageIO  # type: ignore[import-not-found]  # noqa: F401
    except Exception:  # noqa: BLE001
        raise RuntimeError("cryptomatte_path is set but OpenImageIO is not installed, so the Cryptomatte EXRs "
                           "cannot be written (pip install OpenImageIO), or clear cryptomatte_path.") from None


def write_cryptomatte(prefix: str, part_alphas: torch.Tensor, names: Sequence[str], image: torch.Tensor,
                      frames: int) -> List[str]:
    """One EXR per frame: ``<prefix>_00001.exr`` ... (plate RGB + CryptoObject). Parent folders are created."""
    P = len(names)
    if P == 0:
        return []
    B = int(frames)
    H, W = int(part_alphas.shape[-2]), int(part_alphas.shape[-1])
    lay = part_alphas.detach().float().cpu().reshape(P, B, H, W)
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    paths = []
    for b in range(B):
        _ic_check()
        rgb = _frame_rgb(image, b, H, W).permute(1, 2, 0).numpy()
        path = f"{prefix}_{b + 1:05d}.exr"
        _cryptomatte.write_exr(path, lay[:, b].numpy(), list(names), rgb=rgb, type_name="CryptoObject")
        paths.append(path)
    return paths


def process(image, alpha, object_alphas, object_labels, model_choice, select, apply_mode="layers only",
            cryptomatte_path="", device=None, output_root: Optional[str] = None, keep_model_loaded=True):
    """The node's whole pass: validate (path, OpenImageIO, apply mode) before any inference, run, write the EXRs,
    cut. -> (alpha, object_alphas, part_alphas, names, info)."""
    if str(apply_mode or APPLY_MODES[0]) not in APPLY_MODES:
        raise ValueError(f"part_apply {apply_mode!r} is not one of {', '.join(APPLY_MODES)}.")
    prefix = resolve_exr_prefix(cryptomatte_path, output_root)
    if prefix is not None:
        require_oiio()
    part, names, info = run(image, alpha, object_alphas, object_labels, model_choice, select, device=device,
                            keep_model_loaded=keep_model_loaded)
    B = int(alpha.shape[0])
    if prefix is not None:
        info["exr"] = write_cryptomatte(prefix, part, names, image, B)
        if not names:
            info["exr_note"] = "no part layer is non-zero: no EXR written"
    info["manifest"] = _cryptomatte.manifest(names)
    info["apply"] = str(apply_mode or APPLY_MODES[0])
    new_alpha, new_obj = apply(alpha, object_alphas, part, names, info["subjects"], apply_mode)
    return new_alpha, new_obj, part, names, info
