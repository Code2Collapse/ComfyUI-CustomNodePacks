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
L9.568: a subject plane holding several separated figures (8-connected components; specks under 2 % of the
largest merge into the nearest figure; at most 16 figures) is cropped per figure, so each figure gets its own
resolution; one figure = the old single crop. Depth: the figures are linked across frames into tracks (box
centres, greedy), each track normalised over the whole clip; a frame where that object is one blob joins the nearest
track. An object that never splits keeps the old per-subject clip range.

Layer for class c (1..28) = subject_alpha * p_c; ``<label>/Other`` = subject_alpha * p_0 (what the model does not call
a body part) plus the subject's alpha outside the crop - so one subject's layers sum to its alpha (Cryptomatte
coverage). Per-frame, no temporal smoothing.

Licence: the Sapiens2 weights are under the Meta Sapiens2 License (not open source; it forbids surveillance,
biometric processing and deepfake / impersonation use). Nothing is downloaded unless MaskOps' auto_download is on.
Default "off" = the pass never runs (node outputs bit-identical).
"""
from __future__ import annotations

import logging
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

try:
    from .._gpu_oom import is_gpu_oom
except ImportError:  # imported stand-alone
    def is_gpu_oom(exc: BaseException) -> bool:
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

from . import _cryptomatte

log = logging.getLogger("MEC.MaskMatting")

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
MIN_DOMINANT_PX = 32            # a class is kept for a subject only where it is the TOP class on >= this many of the
                                # subject's pixels (all frames); the floor alone kept 58/58 layers on a real frame
PROB_FLOOR = 0.01               # class probabilities below this are dropped (then renormalised): a softmax is never
                                # exactly 0, so without it every one of the 29 classes survived as a faint ghost layer
                                # (measured on a real frame, 2026-12-16: 58 layers for 2 subjects). 1/29 > floor, so
                                # every pixel keeps at least its top class and the layers still sum to the alpha.
MARGIN = 0.12                   # bbox grown by this share of its side, each side
MIN_SIDE = 64                   # crop side at least this many pixels (clamped to the frame)
CHUNK = 4                       # crops per forward pass
MEM_LIMIT_BYTES = 6 * 1024 ** 3
# L9.568: one object's plane holding several separated figures (a merged "person:4" object, one object for a crowd)
# is cropped per figure: 8-connected components of > PRESENCE; a component below FIG_MIN_FRAC of the object's largest
# one is no figure (merged into the nearest kept one); at most FIG_MAX figures per object and frame (the smaller rest
# merge into the nearest kept one). One figure = the old single crop (bit-identical).
FIG_MIN_FRAC = 0.02
FIG_MAX = 16
# L9.568 tracks: a figure continues a track when its box centre lies within TRACK_MAX_D x the mean half-diagonal of
# the two boxes (greedy, nearest pair first); else it starts a new track.
TRACK_MAX_D = 1.0
# L9.568 correction: a track not seen in a split frame for more than TRACK_TTL frames retires; at most TRACK_LIVE_MAX
# live tracks (bounds the matching to figures x live tracks per frame). A merged blob's pixels are split among the
# tracks around it in TRACK_SPLIT_ITERS Lloyd iterations; a pixel sets its track's depth range only when its
# normalised distance is <= TRACK_SPLIT_SURE x the next track's (the split boundary is not trusted for the range).
TRACK_TTL = 12
TRACK_LIVE_MAX = FIG_MAX
TRACK_SPLIT_ITERS = 10
TRACK_SPLIT_SURE = 0.5
#: float32-plane equivalents per subject and frame the split bookkeeping can hold besides the guards' planes: figure
#: masks (bool, inside their margin-grown boxes: <= (1 + 2 * MARGIN)^2 x the figures' areas, typically under
#: 2 bytes / px) + ``outside`` (bool, 1 byte / px) -> <= 4 bytes / px = 1 plane in the common case. Not a hard bound:
#: FIG_MAX heavily overlapping margin boxes can hold more. _figure_split's one-frame temporaries (labels int32,
#: nearest-index int64 x 2, distances float64 of the object's bbox) add FIG_FRAME_PLANES once, not per frame.
FIG_PLANES = 1
FIG_FRAME_PLANES = 9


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


def _load_cls(cls_name: str, widget: str, repo: str, device, dtype):
    """A Sapiens2 transformers model class ``cls_name`` on ``device`` (cached per repo / device / dtype). Missing
    weights with auto_download off -> ModelNotDownloaded (names the folder), propagated as the node's error.
    ``widget`` names the input to switch off in the error text."""
    key = (repo, str(device), str(dtype))
    m = _MODEL_CACHE.get(key)
    if m is None:
        from ..model_manager import resolve_transformers_repo
        folder = resolve_transformers_repo(repo, "sapiens2", widget="auto_download")
        try:
            import transformers  # type: ignore
            klass = getattr(transformers, cls_name)
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(f"{widget} needs transformers >= 5.10 ({cls_name}); this install cannot import it "
                               f"({exc}). Update transformers or set {widget} = off.") from exc
        m = klass.from_pretrained(folder, torch_dtype=dtype).eval()
        _MODEL_CACHE[key] = m
    if torch.device(device).type == "cuda":
        try:                                       # ask ComfyUI to make room before the model moves to the GPU
            import comfy.model_management as _mm  # type: ignore
            _mm.soft_empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return m.to(device)


def _load_model(repo: str, device, dtype):
    """Sapiens2 segmentation model (see _load_cls)."""
    return _load_cls("Sapiens2ForSemanticSegmentation", "part_layers", repo, device, dtype)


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


def _check_memory(n_layers: int, B: int, H: int, W: int, S: int = 0) -> None:
    """Estimate of the parts pass: the n_layers float32 planes per frame + (L9.568) FIG_PLANES per subject and frame
    for the figure split's masks / ``outside`` and its one-frame temporaries (see FIG_PLANES: an estimate)."""
    need = (int(n_layers) + FIG_PLANES * int(S)) * int(B) * int(H) * int(W) * 4 + FIG_FRAME_PLANES * int(H) * int(W) * 4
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


def _dev_dtype(device=None):
    dev = torch.device(device) if device is not None else _device()
    return dev, (torch.float16 if dev.type == "cuda" else torch.float32)


def _figure_split(plane_hw: torch.Tensor):
    """L9.568: -> None when the plane is one figure (the old single crop), else ([(crop box, figure mask inside
    the box)] largest figure first, outside) with ``outside`` a [H,W] bool of the plane's pixels (> 0) that lie
    outside their own figure's crop (None when there are none). Every pixel > 0 belongs to exactly one figure (the
    nearest kept component), so the figures' masks are disjoint and cover the plane. Needs scipy (absent = no split)."""
    m = plane_hw > PRESENCE
    if not bool(m.any()):
        return None
    try:
        from scipy import ndimage  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - scipy ships with ComfyUI's requirements
        return None
    anyp = plane_hw > 0
    rows = torch.nonzero(anyp.any(1)).flatten()
    cols = torch.nonzero(anyp.any(0)).flatten()
    ry0, ry1, rx0, rx1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    lab, n = ndimage.label(m[ry0:ry1, rx0:rx1].numpy(), structure=np.ones((3, 3), dtype=bool))
    if n < 2:
        return None
    areas = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    order = np.argsort(-areas, kind="stable")
    keep = [int(i) for i in order if areas[i] >= FIG_MIN_FRAC * float(areas[order[0]])][:FIG_MAX]
    if len(keep) < 2:
        return None
    remap = np.zeros(n + 1, dtype=np.int32)
    remap[np.asarray(keep) + 1] = np.arange(1, len(keep) + 1, dtype=np.int32)
    kl = remap[lab]                                           # 1..K = kept figure, 0 = speck / background
    _, (iy, ix) = ndimage.distance_transform_edt(kl == 0, return_indices=True)
    fig = torch.from_numpy(kl[iy, ix].astype(np.int64))       # nearest kept figure for every pixel of the bbox
    sub_any = anyp[ry0:ry1, rx0:rx1]
    fig[~sub_any] = 0
    H, W = int(plane_hw.shape[-2]), int(plane_hw.shape[-1])
    figs = []
    inside = torch.zeros((H, W), dtype=torch.bool)
    for f in range(1, len(keep) + 1):
        fm = torch.zeros((H, W), dtype=torch.bool)
        fm[ry0:ry1, rx0:rx1] = fig == f
        box = crop_box(plane_hw * fm)
        if box is None:                                       # cannot happen: a kept component is > PRESENCE
            continue
        y0, y1, x0, x1 = box
        loc = fm[y0:y1, x0:x1].clone()
        inside[y0:y1, x0:x1] |= loc
        figs.append((box, loc))
    outside = anyp & ~inside
    return figs, (outside if bool(outside.any()) else None)


def _plane_jobs(plane_hw: torch.Tensor, b: int, s: int, box, outside: Optional[dict] = None,
                split: Optional[dict] = None) -> list:
    """L9.568: the jobs of one present subject plane in one frame: the old ``(b, s, box)`` when it is one figure,
    else one ``(b, s, figure box, figure mask inside the box)`` per figure (``outside[(b, s)]`` = its pixels outside
    their own figure's crop, ``split[s]`` = the most figures seen in one frame)."""
    fs = _figure_split(plane_hw)
    if fs is None:
        return [(b, s, box)]
    figs, out = fs
    if outside is not None and out is not None:
        outside[(b, s)] = out
    if split is not None:
        split[s] = max(int(split.get(s, 0)), len(figs))
    return [(b, s, fb, fm) for fb, fm in figs]


def _split_info(info: dict, split: dict, labels: Sequence[str], what: str) -> None:
    """L9.568: report the figure split in the info dict (only when it happened; otherwise info is unchanged)."""
    if not split:
        return
    info["figures_split"] = {labels[s] if s < len(labels) else f"obj{s + 1}": n for s, n in sorted(split.items())}
    n = max(split.values())
    info["note"] = (f"{info.get('note', '')}; split {n} figures (an object holding separated figures is cropped "
                    f"per figure, at most {FIG_MAX}; specks under {FIG_MIN_FRAC:.0%} of the largest merge into the "
                    f"nearest figure){what}")


def _subject_jobs(planes: torch.Tensor, outside: Optional[dict] = None, split: Optional[dict] = None) -> list:
    """One (frame, subject, crop box) per subject present in a frame, frame-major. L9.568: a subject plane holding
    several separated figures gives one (frame, subject, crop box, figure mask) job per figure instead (see
    _plane_jobs)."""
    S, B = int(planes.shape[0]), int(planes.shape[1])
    jobs = []
    for b in range(B):
        for s in range(S):
            box = crop_box(planes[s, b])
            if box is not None:
                jobs.extend(_plane_jobs(planes[s, b], b, s, box, outside, split))
    return jobs


def _run_jobs(image, jobs, H, W, load, repo, dev, dtype, keep_model_loaded, forward, consume) -> None:
    """The shared crop loop (slice 1, unchanged behaviour): load the model (only when there are jobs), cut each
    job's crop from the plate (normalised, letterboxed), run ``forward(model, x)`` in chunks of CHUNK crops, hand
    ``consume(job, map)`` the model's map sliced to the pasted region (C, nh, nw) at canvas resolution, then offload
    and (keep_model_loaded off) drop the model. ``forward`` returns a tensor [N, C, 1024, 768].

    L9.565: a GPU out-of-memory in ``forward`` (is_gpu_oom: OutOfMemoryError or torch 2.14's AcceleratorError) frees
    the cache after the except block, halves the chunk (4 -> 2 -> 1) and retries the same crops; at 1 crop the model
    moves to the CPU in float32 for the remaining crops (one warning). Crops already consumed are not run again. The
    non-OOM path is the slice-1 loop unchanged. Stop still propagates (only an OOM RuntimeError is caught)."""
    if not jobs:
        return
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    model = load()
    cur_dev = torch.device(dev)
    on_cpu_fallback = False
    warned = [False]

    def _warn(msg: str) -> None:
        if not warned[0]:
            warned[0] = True
            log.warning("[MaskOps] Sapiens2 %s: %s", repo, msg)

    try:
        frame_cache: Dict[int, torch.Tensor] = {}
        n = CHUNK
        c0 = 0
        while c0 < len(jobs):
            _ic_check()                                      # Stop at the next chunk boundary
            chunk = jobs[c0:c0 + n]
            canv, regions = [], []
            for job in chunk:
                b, (y0, y1, x0, x1) = job[0], job[2]                # L9.568: a figure job has a 4th element
                if b not in frame_cache:
                    frame_cache.clear()                      # at most one plate frame kept
                    frame_cache[b] = _frame_rgb(image, b, H, W)
                crop = (frame_cache[b][:, y0:y1, x0:x1] - mean) / std
                cv, reg = letterbox(crop)
                canv.append(cv)
                regions.append(reg)
            oom = False
            try:
                x = torch.stack(canv, 0).to(device=cur_dev, dtype=_param_dtype(model, dtype))
                with torch.no_grad():
                    maps = forward(model, x)
            except RuntimeError as exc:
                if cur_dev.type != "cuda" or not is_gpu_oom(exc):
                    raise
                oom = True
            if oom:
                # after the except block: its traceback no longer pins the failed chunk's tensors
                x = maps = None
                canv = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if n > 1:
                    n = max(1, n // 2)
                    _warn("GPU out of memory; retrying with smaller chunks (down to 1 crop, then the CPU)")
                else:
                    _warn("GPU out of memory at 1 crop; the remaining crops run on the CPU (slower)")
                    model = model.to(device="cpu", dtype=torch.float32)
                    cur_dev = torch.device("cpu")
                    on_cpu_fallback = True
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                continue
            for j, job in enumerate(chunk):
                ry0, rx0, nh, nw = regions[j]
                consume(job, maps[j, :, ry0:ry0 + nh, rx0:rx0 + nw])
            del maps, x
            c0 += len(chunk)
    finally:
        if on_cpu_fallback:                                  # the cached model keeps its load dtype (fp16 round trip
            try:                                             # through fp32 is exact)
                model.to(dtype=dtype)
            except Exception:  # noqa: BLE001
                pass
        _offload(model)
        _release(repo, dev, dtype, bool(keep_model_loaded))


def _floor_probs(prob: torch.Tensor, floor: float = PROB_FLOOR) -> torch.Tensor:
    """[C,h,w] class probabilities -> the same with values < floor set to 0 and each pixel renormalised to sum 1."""
    p = torch.where(prob >= floor, prob, torch.zeros_like(prob))
    return p / p.sum(0, keepdim=True).clamp_min(1e-12)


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
    _check_memory(S * K, B, H, W, S)
    layers = torch.zeros((S, K, B, H, W), dtype=torch.float32)
    k_other = K - 1 if keep_other else None
    jobs = []
    outside: Dict[Tuple[int, int], torch.Tensor] = {}
    split: Dict[int, int] = {}
    for b in range(B):
        for s in range(S):
            box = crop_box(planes[s, b])
            if box is None:
                if k_other is not None:
                    layers[s, k_other, b] = planes[s, b]       # faint leftovers (<= 0.02): the Other layer
                continue
            jobs.extend(_plane_jobs(planes[s, b], b, s, box, outside, split))
    if k_other is not None:                                   # L9.568: split figures' alpha outside their crops
        for (b, s), out in outside.items():
            layers[s, k_other, b] += planes[s, b] * out
    dev, dtype = _dev_dtype(device)
    sel_idx = torch.tensor(cls_keep, dtype=torch.long)
    dom = torch.zeros((S, K), dtype=torch.long)                   # top-class pixel counts per subject and layer

    def _forward(model, x):
        return model(pixel_values=x).logits

    def _consume(job, region_map):
        b, s, (y0, y1, x0, x1) = job[:3]
        prob = torch.softmax(region_map.float(), dim=0)
        prob = unletterbox(prob, (0, 0, int(prob.shape[-2]), int(prob.shape[-1])), (y1 - y0, x1 - x0)).cpu()
        prob = _floor_probs(prob)
        sub = planes[s, b]
        top = prob.argmax(0)
        if len(job) > 3:                                      # L9.568: one figure of a split subject plane
            fsub = sub[y0:y1, x0:x1] * job[3]                 # figures are disjoint: their layers add up
            inside = fsub > PRESENCE
            for k, c in enumerate(cls_keep):
                dom[s, k] += int(((top == c) & inside).sum())
            layers[s, :, b, y0:y1, x0:x1] += fsub[None] * prob.index_select(0, sel_idx)
            return
        inside = sub[y0:y1, x0:x1] > PRESENCE
        for k, c in enumerate(cls_keep):
            dom[s, k] += int(((top == c) & inside).sum())
        layers[s, :, b, y0:y1, x0:x1] = sub[y0:y1, x0:x1][None] * prob.index_select(0, sel_idx)
        if k_other is not None:                               # subject alpha outside the crop: the Other layer
            outside = sub.clone()
            outside[y0:y1, x0:x1] = 0
            layers[s, k_other, b] += outside

    _run_jobs(image, jobs, H, W, lambda: _load_model(repo, dev, dtype), repo, dev, dtype, keep_model_loaded,
              _forward, _consume)
    dropped = _drop_ghost_layers(layers, dom, k_other)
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
            "crops": len(jobs), "seconds": round(time.time() - t0, 3), "exr": [], "note": NOTE,
            "ghost_layers_dropped": {labels[si]: [OTHER if cls_keep[k] == 0 else CLASSES[cls_keep[k]] for k in ks]
                                     for si, ks in dropped.items() if ks}}
    _split_info(info, split, labels, "")
    return part, names, info


def _drop_ghost_layers(layers: torch.Tensor, dom: torch.Tensor, k_other, min_px: int = MIN_DOMINANT_PX):
    """In place on layers [S,K,B,H,W]: a layer whose class is the top class on fewer than ``min_px`` of its subject's
    pixels is a ghost (soft probability spill, never a real part; Other is never dropped); its mass moves to the subject's kept layers in
    proportion (pixels where no kept layer has mass go to Other when kept, else to the most dominant kept layer), so
    each pixel's total is unchanged. A subject keeps at least its most dominant layer. -> {subject: [dropped k]}."""
    S, K = int(layers.shape[0]), int(layers.shape[1])
    dropped = {}
    for s in range(S):
        if not bool(dom[s].any()):
            dropped[s] = []
            continue
        # Other is the bucket for alpha the model never saw (faint pixels outside the crop): never a ghost
        alive = [k for k in range(K) if int(dom[s, k]) >= min_px or k == k_other] or [int(dom[s].argmax())]
        dead = [k for k in range(K) if k not in alive]
        dropped[s] = dead
        if not dead:
            continue
        total = layers[s].sum(0)
        alive_sum = layers[s, alive].sum(0)
        scale = torch.where(alive_sum > 0, total / alive_sum.clamp_min(1e-12), torch.zeros_like(total))
        for k in alive:
            layers[s, k] *= scale
        orphan = torch.where(alive_sum > 0, torch.zeros_like(total), total)
        sink = k_other if (k_other is not None and k_other in alive) else max(alive, key=lambda k: int(dom[s, k]))
        layers[s, sink] += orphan
        for k in dead:
            layers[s, k].zero_()
    return dropped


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


def require_oiio(what: str = "Cryptomatte") -> None:
    try:
        import OpenImageIO  # type: ignore[import-not-found]  # noqa: F401
    except Exception:  # noqa: BLE001
        raise RuntimeError(f"cryptomatte_path is set but OpenImageIO is not installed, so the {what} EXRs "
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


# ================================================================================================================ #
# L9.560 slice 2: Sapiens2 surface normals + metric pointmap (geometry_layers / geometry_model)
# ================================================================================================================ #
GEO_NAMES = ("geometry_layers", "geometry_model")
ALL_NAMES = NAMES + GEO_NAMES                    # slice 1 + slice 2, in their append order
GEO_CHOICES = ("off", "normals", "pointmap", "normals + pointmap")
GEO_SIZES = ("0.4b", "0.8b", "1b", "5b")
GEO_REPOS = {"normals": {z: f"facebook/sapiens2-normal-{z}" for z in GEO_SIZES},
             "pointmap": {z: f"facebook/sapiens2-pointmap-{z}" for z in GEO_SIZES}}
GEO_CLASSES = {"normals": "Sapiens2ForNormalEstimation", "pointmap": "Sapiens2ForPointmapEstimation"}
GEO_NOTE = ("experimental; per-frame, no temporal smoothing. XYZ is in each subject crop's camera (crop-centred "
            "X/Y). Z is NOT comparable across subjects (measured: a small far person reads nearer than the lead, "
            "per crop and full frame alike), so depth is normalised per subject: body relief, not scene order")
#: per-pixel float32 planes the geometry pass holds at once besides the S subject planes and 3 per task: union 1 +
#: owner 2 (int64) + covered 1 + outputs (alpha 1, normals 3, pointmap 3, depth 1) + EXR / composite temporaries 6
GEO_PLANES = 18


def geometry_inputs():
    return {
        "geometry_layers": (list(GEO_CHOICES), {
            "default": "off",
            "tooltip": "Experimental: per-subject Meta Sapiens2 surface normals and / or a metric pointmap (XYZ in "
                       "metres) inside the matte -> outputs normals / pointmap / depth (and N.* / P.* channels in a "
                       "<prefix>_geo EXR when cryptomatte_path is set). Runs on its own (part_layers may be off). "
                       "Weights under the Meta Sapiens2 License (not open source; it forbids surveillance, "
                       "biometric processing and deepfake / impersonation use - you are responsible for your use); "
                       "they download only with auto_download on (models/sapiens2/). off = as before.",
        }),
        "geometry_model": (list(GEO_SIZES), {
            "default": "0.4b",
            "tooltip": "Sapiens2 size for geometry_layers. 0.4b: about 7 s (normals) / 11 s (pointmap) per subject "
                       "per frame on CPU, far faster on GPU; 0.8b / 1b: slower, finer; 5b: about 20 GB of fp32 "
                       "weights per task (run in fp16 on the GPU, needs a large card). Meta Sapiens2 License (not "
                       "open source).",
        }),
    }


def geo_is_off(geometry_layers="off") -> bool:
    return str(geometry_layers or "off") == "off"


def _geo_tasks(choice: str) -> Tuple[str, ...]:
    c = str(choice or "off")
    if c not in GEO_CHOICES:
        raise ValueError(f"geometry_layers {choice!r} is not one of {', '.join(GEO_CHOICES)}.")
    return {"off": (), "normals": ("normals",), "pointmap": ("pointmap",),
            "normals + pointmap": ("normals", "pointmap")}[c]


def _load_geo_model(task: str, repo: str, device, dtype):
    """Sapiens2 normal / pointmap model (see _load_cls)."""
    return _load_cls(GEO_CLASSES[task], "geometry_layers", repo, device, dtype)


def _check_geo_memory(B: int, H: int, W: int, S: int = 1, n_tasks: int = 2) -> None:
    """Estimate: 2 S subject planes (masked copy) + 3 per task + GEO_PLANES + (L9.568) FIG_PLANES per subject for the
    figure masks kept in the jobs / tracks, plus the split's one-frame temporaries (FIG_FRAME_PLANES)."""
    need = ((2 + FIG_PLANES) * int(S) + 3 * int(n_tasks) + GEO_PLANES) * int(B) * int(H) * int(W) * 4 \
        + FIG_FRAME_PLANES * int(H) * int(W) * 4
    if need > MEM_LIMIT_BYTES:
        raise ValueError(f"geometry_layers: {B} frames x {H}x{W} would need about {need / 1024 ** 3:.1f} GiB "
                         f"(limit {MEM_LIMIT_BYTES / 1024 ** 3:.1f} GiB). Narrow the frame range (start_frame / "
                         "max_frames_to_track / the viewer's range).")


def run_geometry(image, alpha, object_alphas, object_labels, layers_choice, size, device=None,
                 keep_model_loaded=True):
    """The public 6-tuple (see _run_geometry). Its info reports the figure split (crops) only: depth normalisation
    is geometry_outputs' (per subject over the clip; per tracked figure when given the tracks, as process_geometry
    does)."""
    return _run_geometry(image, alpha, object_alphas, object_labels, layers_choice, size, device=device,
                         keep_model_loaded=keep_model_loaded)[:6]


def _run_geometry(image, alpha, object_alphas, object_labels, layers_choice, size, device=None,
                  keep_model_loaded=True):
    """L9.568: run_geometry's 6-tuple + the figure tracks of the split subjects (see _track_figures; empty when no
    plane split in any frame).
    run_geometry: -> (normals [B,H,W,3] raw unit vectors, xyz [B,H,W,3] metric, alpha_union [B,H,W], covered [B,H,W] bool,
    info, owner [B,H,W] int64 subject index). Same subjects and crops as ``run``; where subjects overlap the higher alpha wins per pixel (first subject
    on a tie). Pixels no crop covers (faint <= 0.02 leftovers) are 0 and not covered. ``normals`` / ``xyz`` are None
    for a task that was not asked."""
    t0 = time.time()
    tasks = _geo_tasks(layers_choice)
    if not tasks:
        raise ValueError("run_geometry: geometry_layers is off.")
    z = str(size or GEO_SIZES[0])
    if z not in GEO_SIZES:
        raise ValueError(f"geometry_model {size!r} is not one of {', '.join(GEO_SIZES)}.")
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError("geometry_layers needs the image (B,H,W,C) the matte was made from.")
    if not isinstance(alpha, torch.Tensor) or alpha.ndim != 3:
        raise ValueError("geometry_layers needs the alpha (B,H,W).")
    if int(image.shape[0]) > 1 and int(image.shape[0]) != int(alpha.shape[0]):
        raise ValueError(f"geometry_layers: the image has {int(image.shape[0])} frames but the alpha has "
                         f"{int(alpha.shape[0])}; give the plate the matte was made from (same frame count).")
    planes, labels = subjects_of(alpha, object_alphas, object_labels)
    S, B, H, W = (int(x) for x in planes.shape)
    _check_geo_memory(B, H, W, S, len(tasks))
    split: Dict[int, int] = {}
    jobs = _subject_jobs(planes, None, split)                     # pixels outside a figure's crop: not covered
    has_job = torch.zeros((S, B), dtype=torch.bool)
    for job in jobs:
        has_job[job[1], job[0]] = True
    if not bool(has_job.all()):                                   # a subject with no crop in a frame never owns
        planes = planes * has_job[:, :, None, None].to(planes.dtype)
    union, owner = planes.max(0)                                  # [B,H,W]: first subject wins a tie
    covered = torch.zeros((B, H, W), dtype=torch.bool)
    for job in jobs:
        b, s, (y0, y1, x0, x1) = job[:3]
        sel = owner[b, y0:y1, x0:x1] == s
        if len(job) > 3:                                          # L9.568: a figure covers its own pixels only
            sel &= job[3]
        covered[b, y0:y1, x0:x1] |= sel
    covered &= union > 0
    dev, dtype = _dev_dtype(device)
    maps: Dict[str, Optional[torch.Tensor]] = {"normals": None, "pointmap": None}
    repos = {}
    for task in tasks:
        repo = GEO_REPOS[task][z]
        repos[task] = repo
        acc = torch.zeros((B, H, W, 3), dtype=torch.float32)
        maps[task] = acc

        if task == "normals":
            def _forward(model, x):
                return model(pixel_values=x).normals
        else:
            def _forward(model, x):
                o = model(pixel_values=x)
                sc = o.scales.float().reshape(int(o.pointmaps.shape[0]), 1, 1, 1)
                return o.pointmaps.float() / sc                  # metric XYZ (post_process_pointmap_estimation)

        def _consume(job, region_map, _acc=acc, _task=task):
            b, s, (y0, y1, x0, x1) = job[:3]
            m = region_map.float()
            m = unletterbox(m, (0, 0, int(m.shape[-2]), int(m.shape[-1])), (y1 - y0, x1 - x0)).cpu()
            if _task == "normals":                               # bilinear resample: back to unit length
                n = m.norm(dim=0, keepdim=True)
                m = torch.where(n > 1e-6, m / n.clamp_min(1e-6), m)
            own = (owner[b, y0:y1, x0:x1] == s) & covered[b, y0:y1, x0:x1]
            if len(job) > 3:                                     # L9.568: this figure's pixels only
                own &= job[3]
            reg = _acc[b, y0:y1, x0:x1]
            reg[own] = m.permute(1, 2, 0)[own]

        _run_jobs(image, jobs, H, W, lambda _t=task, _r=repo: _load_geo_model(_t, _r, dev, dtype), repo, dev,
                  dtype, keep_model_loaded, _forward, _consume)
    info = {"model": z, "layers": str(layers_choice), "repos": repos, "licence": LICENCE, "subjects": labels,
            "frames": B, "crops": len(jobs) * len(tasks), "seconds": round(time.time() - t0, 3),
            "z_min_m": None, "z_max_m": None, "exr": [], "note": GEO_NOTE}
    _split_info(info, split, labels, "")
    tracks = _track_figures(jobs, owner, covered)
    return maps["normals"], maps["pointmap"], union, covered, info, owner, tracks


def _box_d(a, b) -> float:
    """Box-centre distance over the mean half-diagonal of the two boxes (y0, y1, x0, x1)."""
    cy = 0.5 * (a[0] + a[1] - b[0] - b[1])
    cx = 0.5 * (a[2] + a[3] - b[2] - b[3])
    da = ((a[1] - a[0]) ** 2 + (a[3] - a[2]) ** 2) ** 0.5
    db = ((b[1] - b[0]) ** 2 + (b[3] - b[2]) ** 2) ** 0.5
    return float((cy * cy + cx * cx) ** 0.5 / max(0.25 * (da + db), 1e-6))


def _box_c(box) -> Tuple[float, float]:
    return 0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3])


def _shift_box(box, dy: float, dx: float) -> tuple:
    return (box[0] + dy, box[1] + dy, box[2] + dx, box[3] + dx)


def _predict(obs, b: int) -> tuple:
    """Constant-velocity box at frame ``b`` from a track's last two observations [(frame, box)] (one = held)."""
    bl, xl = obs[-1]
    if len(obs) < 2 or b == bl:
        return xl
    bp, xp = obs[-2]
    (cy1, cx1), (cy0, cx0) = _box_c(xl), _box_c(xp)
    k = (b - bl) / float(bl - bp)
    return _shift_box(xl, (cy1 - cy0) * k, (cx1 - cx0) * k)


def _lerp_box(a, b, w: float) -> tuple:
    return tuple(a[i] + (b[i] - a[i]) * w for i in range(4))


def _overlap(a, b) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[2], b[2])


def _split_blob(pix, box, cands):
    """L9.568: split a merged blob's pixels among the candidate tracks [(track, predicted box)]: Lloyd iterations on
    the pixel coordinates, distance normalised by each track's predicted half box size, seeded at the predicted box
    centres (argmin ties: the first candidate). -> [(track, uint8 mask in ``box``: 1 = its pixel, 2 = its pixel and
    sure (its normalised distance <= TRACK_SPLIT_SURE x the next track's))] for the tracks that get pixels."""
    y0, x0 = box[0], box[2]
    ys, xs = torch.nonzero(pix, as_tuple=True)
    if ys.numel() == 0:
        return []
    p = torch.stack([ys.double() + y0 + 0.5, xs.double() + x0 + 0.5], 1)              # [N, 2] pixel centres
    c = torch.tensor([_box_c(pb) for _t, pb in cands], dtype=torch.float64)          # [K, 2]
    hs = torch.tensor([(0.5 * (pb[1] - pb[0]), 0.5 * (pb[3] - pb[2])) for _t, pb in cands],
                      dtype=torch.float64).clamp_min(1.0)
    lab = None
    for _ in range(TRACK_SPLIT_ITERS):
        d = (((p[None] - c[:, None]) / hs[:, None]) ** 2).sum(-1)                   # [K, N]
        new = d.argmin(0)
        if lab is not None and torch.equal(new, lab):
            break
        lab = new
        for k in range(len(cands)):
            sel = lab == k
            if bool(sel.any()):
                c[k] = p[sel].mean(0)
    d = (((p[None] - c[:, None]) / hs[:, None]) ** 2).sum(-1)
    lab = d.argmin(0)
    if len(cands) > 1:
        two = d.topk(2, dim=0, largest=False).values
        sure = two[0].sqrt() <= TRACK_SPLIT_SURE * two[1].sqrt()
    else:
        sure = torch.ones_like(lab, dtype=torch.bool)
    out = []
    for k, (t, _pb) in enumerate(cands):
        sel = lab == k
        if not bool(sel.any()):
            continue
        m = torch.zeros(pix.shape, dtype=torch.uint8)
        m[ys[sel], xs[sel]] = 1
        m[ys[sel & sure], xs[sel & sure]] = 2
        out.append((t, m))
    return out


def _track_figures(jobs, owner=None, covered=None, stats: Optional[dict] = None) -> list:
    """L9.568: link the figures of every subject that splits in ANY frame into tracks over the clip.
    -> [(b, s, box, mask or None, track)] covering every pixel of those subjects' jobs; ``track`` = (s, k), k from 0
    in order of first appearance. ``mask``: a split frame's figure mask (bool); None = the whole subject in that box
    (a frame where it is one blob, joined to one track); uint8 = this track's share of a merged blob (1 = its pixel,
    2 = also sure: only those set the track's range). Subjects that never split are absent.
    Pass 1 links the split frames' figures frame by frame: each live track predicts its box at the frame from its
    last two observations (constant velocity of the box centre), greedy nearest pair of figure box / predicted box
    first (ties by figure then track order), d > TRACK_MAX_D starts a new track. A track not seen for more than
    TRACK_TTL frames retires; at most TRACK_LIVE_MAX live tracks (a new one retires the longest unseen). Cost per
    frame: figures x live tracks.
    Pass 2, a frame where the subject is one blob: the tracks seen in the nearest split frame before / after (each
    within TRACK_TTL) predict their box (interpolated between the two, else held); those overlapping the blob's box
    split its PIXELS (_split_blob; the pixels are ``owner == s`` and ``covered`` when given, else the whole box). One
    candidate takes the whole blob. None: the nearest track of those two frames within TRACK_MAX_D, else (or when
    the candidates' split leaves all pixels to one: people on top of each other) the blob continues the previous
    frame's blob-only track (d <= TRACK_MAX_D) or starts one. The inference crop stays one job;
    only the depth ownership is split."""
    import bisect
    split_s = sorted({j[1] for j in jobs if len(j) > 3})
    out = []
    max_live = 0
    for s in split_s:
        sj = [j for j in jobs if j[1] == s]
        frames = sorted({j[0] for j in sj})
        figs = {b: [j for j in sj if j[0] == b] for b in frames}
        obs: List[List[tuple]] = []                               # per track: its last two (frame, box)
        live: List[int] = []                                      # live track ids, in creation order
        seen: Dict[int, Dict[int, tuple]] = {}                    # split frame -> {track: box}
        assigned: Dict[int, list] = {}                            # frame -> [(job index, track, mask)]
        sframes = []
        for b in frames:
            fj = figs[b]
            if len(fj[0]) < 4:                                   # unsplit frame: pass 2
                continue
            sframes.append(b)
            live = [t for t in live if b - obs[t][-1][0] <= TRACK_TTL]
            pred = [_predict(obs[t], b) for t in live]
            pairs = sorted((_box_d(fj[i][2], pred[li]), i, li) for i in range(len(fj)) for li in range(len(live)))
            ti: List[Optional[int]] = [None] * len(fj)
            used = set()
            for d, i, li in pairs:
                if d > TRACK_MAX_D:
                    break
                if ti[i] is None and li not in used:
                    ti[i] = live[li]
                    used.add(li)
            for i in range(len(fj)):
                if ti[i] is None:
                    if len(live) >= TRACK_LIVE_MAX:              # retire the longest unseen unmatched live track
                        busy = set(t for t in ti if t is not None)
                        old = [t for t in live if t not in busy]
                        if old:
                            live.remove(min(old, key=lambda t: (obs[t][-1][0], t)))
                    obs.append([])
                    ti[i] = len(obs) - 1
                    live.append(ti[i])
                o = obs[ti[i]]
                o.append((b, fj[i][2]))
                if len(o) > 2:
                    del o[0]
            max_live = max(max_live, len(live))
            seen[b] = {t: fj[i][2] for i, t in enumerate(ti)}
            assigned[b] = [(i, t, fj[i][3]) for i, t in enumerate(ti)]
        blob_t: Optional[int] = None                              # the previous frame's blob-only track
        blob_b, blob_box = None, None
        for b in frames:
            fj = figs[b]
            if len(fj[0]) >= 4:
                continue
            box = fj[0][2]
            k = bisect.bisect_left(sframes, b)
            near = [f for f in (sframes[k - 1] if k > 0 else None, sframes[k] if k < len(sframes) else None)
                    if f is not None]
            bp = sframes[k - 1] if k > 0 and b - sframes[k - 1] <= TRACK_TTL else None
            bn = sframes[k] if k < len(sframes) and sframes[k] - b <= TRACK_TTL else None
            cands = []
            for t in sorted(set(seen.get(bp, {})) | set(seen.get(bn, {}))):
                xp, xn = seen.get(bp, {}).get(t), seen.get(bn, {}).get(t)
                pb = _lerp_box(xp, xn, (b - bp) / float(bn - bp)) if xp is not None and xn is not None else (xp or xn)
                if _overlap(pb, box):
                    cands.append((t, pb))
            if len(cands) > 1:
                y0, y1, x0, x1 = box
                if owner is not None and covered is not None:
                    pix = (owner[b, y0:y1, x0:x1] == s) & covered[b, y0:y1, x0:x1]
                else:
                    pix = torch.ones((y1 - y0, x1 - x0), dtype=torch.bool)
                parts = _split_blob(pix, box, cands)
                if len(parts) > 1:
                    assigned[b] = [(0, t, m) for t, m in parts]
                    continue
                cands = []                                        # tracks on top of each other (one occludes the
                near = []                                         # other): no owner, the blob-only track below
            elif cands:
                assigned[b] = [(0, cands[0][0], None)]
                continue
            best = None
            for f in near:                                        # no overlap: the nearest track of those frames
                for t, xb in seen[f].items():
                    d = _box_d(box, xb)
                    if d <= TRACK_MAX_D and (best is None or (d, abs(f - b), t) < best):
                        best = (d, abs(f - b), t)
            if best is not None:
                t = best[2]
            elif blob_t is not None and blob_b == b - 1 and _box_d(box, blob_box) <= TRACK_MAX_D:
                t = blob_t
            else:
                obs.append([])
                t = len(obs) - 1
            blob_t, blob_b, blob_box = t, b, box
            assigned[b] = [(0, t, None)]
        order: Dict[int, int] = {}                                # renumber by first appearance (frame, figure)
        for b in frames:
            for _i, t, _m in assigned[b]:
                order.setdefault(t, len(order))
        for b in frames:
            for i, t, m in assigned[b]:
                out.append((b, s, figs[b][i][2], m, (s, order[t])))
        if stats is not None:
            stats["tracks"] = int(stats.get("tracks", 0)) + len(order)
    if stats is not None:
        stats["max_live"] = max_live
    return out


def _depth_range(z, sel, present):
    """(min, max) Z of the pixels in ``sel`` above PRESENCE (all of ``sel`` when none is)."""
    zc = z[sel & present] if bool((sel & present).any()) else z[sel]
    return float(zc.min()), float(zc.max())


def _ranges_over(z, present, parts):
    """(min, max) Z over several (b, box, sel) regions with _depth_range's presence rule applied to their union."""
    zp, za = [], []
    for b, (y0, y1, x0, x1), sel in parts:
        zc = z[b, y0:y1, x0:x1]
        pc = sel & present[b, y0:y1, x0:x1]
        za.append(zc[sel])
        if bool(pc.any()):
            zp.append(zc[pc])
    zc = torch.cat(zp) if zp else torch.cat(za)
    return float(zc.min()), float(zc.max())


def geometry_outputs(normals, xyz, union, covered, info, owner=None, figures=None):
    """(raw maps) -> (normals IMAGE, pointmap IMAGE, depth MASK) composited by the subject alpha; fills
    info z_min_m / z_max_m (all subjects) and z_range_m (per subject label). normals rgb = alpha * (n * 0.5 + 0.5);
    pointmap = alpha * XYZ (metric, not 0..1); depth = Z normalised over the whole clip PER SUBJECT (``owner``
    [B,H,W] subject index; None = one subject), near = 1, 0 outside: Sapiens2 Z is not comparable across subjects.
    A task that did not run gives zeros. L9.568: ``figures`` = figure tracks [(b, s, box, mask or None, track)] of
    the subjects that split (_track_figures); such a subject's depth is normalised per TRACK, each track's near..far
    taken over the whole clip (same presence rule; a uint8 share of a merged blob sets the range with its sure
    pixels only); z_range_m still reports the whole subject and info gains figure_tracks. None / empty = the old
    result bit for bit."""
    B, H, W = (int(x) for x in union.shape)
    a = (union * covered.float())[..., None]
    n_img = a * (normals * 0.5 + 0.5) if normals is not None else torch.zeros((B, H, W, 3))
    p_img = a * xyz if xyz is not None else torch.zeros((B, H, W, 3))
    depth = torch.zeros((B, H, W), dtype=torch.float32)
    if xyz is not None and bool(covered.any()):
        present = union > PRESENCE                             # faint fringe pixels do not set the range
        z = xyz[..., 2]
        z0, z1 = _depth_range(z, covered, present)
        info["z_min_m"], info["z_max_m"] = round(z0, 6), round(z1, 6)
        own = torch.zeros_like(covered, dtype=torch.long) if owner is None else owner.long()
        names = list(info.get("subjects") or [])
        ranges = {}
        tracked = {f[1] for f in (figures or ())}
        for s in torch.unique(own[covered]).tolist():          # one near..far range per subject, over the clip
            sel = covered & (own == s)
            s0, s1 = _depth_range(z, sel, present)
            ranges[names[s] if s < len(names) else f"obj{s + 1}"] = [round(s0, 6), round(s1, 6)]
            if s in tracked:                                   # L9.568: normalised per track below
                continue
            depth[sel] = ((s1 - z[sel]) / (s1 - s0)).clamp(0, 1) if s1 > s0 else 1.0
        if figures:
            groups: Dict[tuple, list] = {}
            for b, s, (y0, y1, x0, x1), fm, t in figures:
                sel = covered[b, y0:y1, x0:x1] & (own[b, y0:y1, x0:x1] == s)
                rng = None
                if fm is not None and fm.dtype == torch.uint8:   # a share of a merged blob: sure pixels set the range
                    rng = sel & (fm > 1)
                    sel = sel & (fm > 0)
                elif fm is not None:
                    sel &= fm
                if bool(sel.any()):
                    groups.setdefault(t, []).append((b, (y0, y1, x0, x1), sel, sel if rng is None else rng))
            for t in sorted(groups):                           # one near..far range per track, over the clip
                rp = [(b, bx, r) for b, bx, _s, r in groups[t] if bool(r.any())]
                f0, f1 = _ranges_over(z, present, rp or [(b, bx, sl) for b, bx, sl, _r in groups[t]])
                for b, (y0, y1, x0, x1), sel, _r in groups[t]:
                    zc = z[b, y0:y1, x0:x1]
                    d = depth[b, y0:y1, x0:x1]                 # a view: written in place
                    d[sel] = ((f1 - zc[sel]) / (f1 - f0)).clamp(0, 1) if f1 > f0 else 1.0
            ntr: Dict[int, int] = {}
            for s, _k in {f[4] for f in figures}:
                ntr[s] = ntr.get(s, 0) + 1
            info["figure_tracks"] = {names[s] if s < len(names) else f"obj{s + 1}": n for s, n in sorted(ntr.items())}
            info["note"] = (f"{info.get('note', '')}; depth of a split object is normalised per tracked figure over "
                            f"the clip (figures linked across frames by constant-velocity box centre; a frame where "
                            f"the object is one blob has its pixels split among the tracks around it); z_range_m "
                            f"reports the whole object")
        info["z_range_m"] = ranges
    return n_img.float(), p_img.float(), depth


def write_geometry_exr(prefix: str, normals, xyz, union, covered) -> List[str]:
    """One EXR per frame ``<prefix>_geo_00001.exr``: N.X N.Y N.Z (raw normals, alpha-masked), P.X P.Y P.Z (metric
    XYZ, alpha-masked) and A (subject alpha union), float32. A task that did not run is written as zeros."""
    import OpenImageIO as oiio  # type: ignore[import-not-found]
    B, H, W = (int(x) for x in union.shape)
    a = (union * covered.float())[..., None]
    nn = a * normals if normals is not None else torch.zeros((B, H, W, 3))
    pp = a * xyz if xyz is not None else torch.zeros((B, H, W, 3))
    chans = ("N.X", "N.Y", "N.Z", "P.X", "P.Y", "P.Z", "A")
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    paths = []
    for b in range(B):
        _ic_check()
        data = torch.cat([nn[b], pp[b], (union[b] * covered[b].float())[..., None]], -1).numpy().astype(np.float32)
        path = f"{prefix}_geo_{b + 1:05d}.exr"
        spec = oiio.ImageSpec(W, H, len(chans), oiio.FLOAT)
        spec.channelnames = chans
        spec.attribute("compression", "zip")
        out = oiio.ImageOutput.create(path)
        if out is None:
            raise RuntimeError(f"geometry EXR: cannot create {path}: {oiio.geterror()}")
        try:
            if not out.open(path, spec):
                raise RuntimeError(f"geometry EXR: cannot open {path}: {out.geterror()}")
            if not out.write_image(np.ascontiguousarray(data)):
                raise RuntimeError(f"geometry EXR: cannot write {path}: {out.geterror()}")
        finally:
            out.close()
        paths.append(path)
    return paths


def check_geometry_args(layers_choice, size, cryptomatte_path="", output_root: Optional[str] = None):
    """Validate geometry_layers / geometry_model / cryptomatte_path (+ OpenImageIO when it is set) without running
    anything; -> the EXR prefix or None. The node calls it before the matte run, process_geometry again."""
    _geo_tasks(layers_choice)
    if str(size or GEO_SIZES[0]) not in GEO_SIZES:
        raise ValueError(f"geometry_model {size!r} is not one of {', '.join(GEO_SIZES)}.")
    prefix = resolve_exr_prefix(cryptomatte_path, output_root)
    if prefix is not None:
        require_oiio("geometry")
    return prefix


def process_geometry(image, alpha, object_alphas, object_labels, layers_choice, size, cryptomatte_path="",
                     device=None, output_root: Optional[str] = None, keep_model_loaded=True):
    """The node's geometry pass: validate (choice, size, path, OpenImageIO) before any inference, run, write the
    geo EXRs. -> (normals IMAGE, pointmap IMAGE, depth MASK, info)."""
    prefix = check_geometry_args(layers_choice, size, cryptomatte_path, output_root)
    normals, xyz, union, covered, info, owner, tracks = _run_geometry(image, alpha, object_alphas, object_labels,
                                                                      layers_choice, size, device=device,
                                                                      keep_model_loaded=keep_model_loaded)
    n_img, p_img, depth = geometry_outputs(normals, xyz, union, covered, info, owner, tracks)
    if prefix is not None:
        info["exr"] = write_geometry_exr(prefix, normals, xyz, union, covered)
    return n_img, p_img, depth, info
