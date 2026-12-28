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
largest merge into the nearest figure; at most 16 figures) is cropped per figure for the PART LAYERS, so each
figure gets its own crop resolution; one figure = the old single crop. The geometry pass keeps one crop per object
and one clip-wide depth range per object (per-figure depth via box tracking was not reliable, L9.568 scope cut); it
only warns in its info when an object holds several figures.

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
#: float32-plane equivalents per subject and frame the part layers' split bookkeeping can hold besides the layers:
#: figure masks (bool, inside their margin-grown boxes: <= (1 + 2 * MARGIN)^2 x the figures' areas, typically under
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

# Natural friendly aliases so artists never have to guess exact underscores or @ prefixes
_ALIASES: Dict[str, Tuple[int, ...]] = {
    "face": (_BY_KEY["faceneck"],),
    "neck": (_BY_KEY["faceneck"],),
    "lips": (_BY_KEY["upperlip"], _BY_KEY["lowerlip"]),
    "lip": (_BY_KEY["upperlip"], _BY_KEY["lowerlip"]),
    "teeth": (_BY_KEY["upperteeth"], _BY_KEY["lowerteeth"]),
    "leftarm": (_BY_KEY["leftupperarm"], _BY_KEY["leftlowerarm"]),
    "rightarm": (_BY_KEY["rightupperarm"], _BY_KEY["rightlowerarm"]),
    "leftleg": (_BY_KEY["leftupperleg"], _BY_KEY["leftlowerleg"]),
    "rightleg": (_BY_KEY["rightupperleg"], _BY_KEY["rightlowerleg"]),
    "feet": (_BY_KEY["leftfoot"], _BY_KEY["rightfoot"]),
    "shoes": (_BY_KEY["leftshoe"], _BY_KEY["rightshoe"]),
    "socks": (_BY_KEY["leftsock"], _BY_KEY["rightsock"]),
    "glasses": (_BY_KEY["eyeglass"],),
    "eyeglasses": (_BY_KEY["eyeglass"],),
}


def _grammar_error(token: str) -> ValueError:
    return ValueError(f"part_select: unknown part {token!r}. Valid names: {', '.join(CLASSES[1:])}. Groups: "
                      f"{', '.join('@' + g for g in GROUPS)} (bare group names like 'arms' also work). Use -name or -@group to remove.")


def parse_select(text: str) -> Tuple[Tuple[int, ...], bool]:
    """``part_select`` -> (sorted selected class ids among 1..28, keep the Other layer). Empty = every part + Other.
    Accepts class names, @groups, bare group names (e.g. 'arms' -> @arms), and friendly aliases ('lips', 'left arm').
    Supports both comma-separated and space-separated tokens (e.g. '@skin -@hands' or 'skin, -hands').
    Only removals (e.g. '-@clothes' or '-clothes') start from every part."""
    raw = str(text or "").strip()
    if not raw:
        return tuple(range(1, 29)), True
    # Split on commas/semicolons first; within each segment split on whitespace before +/- or @ or known tokens
    toks: List[str] = []
    for seg in re.split(r"[,;]+", raw):
        s = seg.strip()
        if not s:
            continue
        # If the whole segment is a known multi-word alias like "left arm", keep it intact
        k_whole = _key(s.lstrip("+-@"))
        if k_whole in _BY_KEY or k_whole in GROUPS or k_whole in _ALIASES:
            toks.append(s)
        else:
            toks.extend(p for p in s.split() if p)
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
            k = _key(body)
            i = _BY_KEY.get(k)
            if i is not None:
                ids = {i}
            elif k in GROUPS:
                ids = set(GROUPS[k])
            elif k in _ALIASES:
                ids = set(_ALIASES[k])
            else:
                raise _grammar_error(tok)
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


def _on_gpu(model) -> bool:
    try:
        return any(p.device.type not in ("cpu", "meta") for p in model.parameters())
    except Exception:  # noqa: BLE001 - not a torch module
        return False


def _guard_release() -> None:
    """Drop the cached models that sit on the GPU (a run in progress keeps its own reference). The ones parked in RAM
    by keep_model_loaded hold no VRAM and stay."""
    for key in [k for k, m in list(_MODEL_CACHE.items()) if _on_gpu(m)]:
        _MODEL_CACHE.pop(key, None)


try:  # L9.655: a run parks its model on the CPU, but one that failed while moving to the GPU stayed there unseen
    from .._c2c_memguard import register as _c2c_mem_register
    _c2c_mem_register("cnp.sapiens2", _guard_release, lambda: any(_on_gpu(m) for m in list(_MODEL_CACHE.values())))
except Exception:  # noqa: BLE001 - the guard is optional
    pass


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


def _effective_mem_limit() -> int:
    """Respect MEM_LIMIT_BYTES (6 GiB floor) while scaling cleanly on high-RAM/VRAM VFX workstations."""
    env_gb = os.environ.get("C2C_SAPIENS_MEM_LIMIT_GB")
    if env_gb:
        try:
            return max(1 << 30, int(float(env_gb) * (1024 ** 3)))
        except ValueError:
            pass
    best = MEM_LIMIT_BYTES
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_bytes = int(line.split()[1]) * 1024
                    best = max(best, int(avail_bytes * 0.65))
                    break
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            free_vram, _tot = torch.cuda.mem_get_info()
            best = max(best, int(free_vram * 0.65))
    except Exception:
        pass
    return best


def _check_memory(n_layers: int, B: int, H: int, W: int, fig_planes: int = 0, bytes_per_elem: int = 2) -> None:
    """Estimate of the parts pass in 16-bit float (float16, 2 bytes/px — never 8-bit) + figure-split bookkeeping."""
    limit = _effective_mem_limit()
    need = int(n_layers) * int(B) * int(H) * int(W) * int(bytes_per_elem) + int(fig_planes) * int(H) * int(W) * 4
    if need > limit:
        raise ValueError(f"part_layers: {n_layers} layers (16-bit float) x {B} frames x {H}x{W} would need up to "
                         f"{need / 1024 ** 3:.1f} GiB (limit {limit / 1024 ** 3:.1f} GiB). Switch part_apply to "
                         "'cut alpha to selection', narrow part_select, or set C2C_SAPIENS_MEM_LIMIT_GB.")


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


def _figure_components(plane_hw: torch.Tensor):
    """L9.568: the figure rule shared by the part-layer split and the geometry warning -> None when the plane is one
    figure (or empty, or scipy is absent), else (pixels > 0 [H,W] bool, their bbox (y0, y1, x0, x1), the bbox's
    8-connected component labels of > PRESENCE, the component count, the kept components largest first: at least
    FIG_MIN_FRAC of the largest, at most FIG_MAX, at least 2)."""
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
    return anyp, (ry0, ry1, rx0, rx1), lab, n, keep


def figure_count(plane_hw: torch.Tensor) -> int:
    """L9.568: how many separate figures one subject plane holds in one frame (the part-layer split's rule, no
    inference, no masks): 0 = empty, 1 = one figure (or scipy absent), else 2..FIG_MAX."""
    comp = _figure_components(plane_hw)
    if comp is not None:
        return len(comp[4])
    return 1 if bool((plane_hw > PRESENCE).any()) else 0


def _figure_split(plane_hw: torch.Tensor):
    """L9.568: -> None when the plane is one figure (the old single crop), else ([(crop box, figure mask inside
    the box)] largest figure first, outside) with ``outside`` a [H,W] bool of the plane's pixels (> 0) that lie
    outside their own figure's crop (None when there are none). Every pixel > 0 belongs to exactly one figure (the
    nearest kept component), so the figures' masks are disjoint and cover the plane. Needs scipy (absent = no split)."""
    comp = _figure_components(plane_hw)
    if comp is None:
        return None
    anyp, (ry0, ry1, rx0, rx1), lab, n, keep = comp
    from scipy import ndimage  # type: ignore[import-not-found]  # present: _figure_components imported it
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


def _subject_jobs(planes: torch.Tensor) -> List[Tuple[int, int, Tuple[int, int, int, int]]]:
    """One (frame, subject, crop box) per subject present in a frame, frame-major."""
    S, B = int(planes.shape[0]), int(planes.shape[1])
    jobs = []
    for b in range(B):
        for s in range(S):
            box = crop_box(planes[s, b])
            if box is not None:
                jobs.append((b, s, box))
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


def run(image, alpha, object_alphas, object_labels, model_choice, select, device=None, keep_model_loaded=True,
        stream_cut_only: bool = False):
    """-> (part_alphas [P*B, H, W] float32 layer-major, names [P], info dict). See the module docstring.
    When stream_cut_only=True (auto-enabled on large clips in 'cut alpha to selection' mode), accumulates ONLY
    the summed selected mask per subject ([S, 1, B, H, W]) instead of all K layers — 29x less RAM, zero OOM."""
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
    # Streaming single-plane accumulation when cutting alpha on long/high-res clips (avoids 60+ GiB RAM blowups)
    if stream_cut_only:
        _check_memory(S, B, H, W)
        acc = torch.zeros((S, B, H, W), dtype=torch.float32)
        jobs = []
        outside: Dict[Tuple[int, int], torch.Tensor] = {}
        split: Dict[int, int] = {}
        for b in range(B):
            for s in range(S):
                box = crop_box(planes[s, b])
                if box is None:
                    if keep_other:
                        acc[s, b] = planes[s, b]
                    continue
                jobs.extend(_plane_jobs(planes[s, b], b, s, box, outside, split))
        if keep_other:
            for (b, s), out_m in outside.items():
                acc[s, b] += planes[s, b] * out_m
        dev, dtype = _dev_dtype(device)
        sel_idx = torch.tensor(cls_keep, dtype=torch.long)

        def _forward_s(model, x):
            return model(pixel_values=x).logits

        def _consume_s(job, region_map):
            b, s, (y0, y1, x0, x1) = job[:3]
            prob = torch.softmax(region_map.float(), dim=0)
            prob = unletterbox(prob, (0, 0, int(prob.shape[-2]), int(prob.shape[-1])), (y1 - y0, x1 - x0)).cpu()
            prob = _floor_probs(prob)
            sel_prob = prob.index_select(0, sel_idx).sum(dim=0).clamp(0.0, 1.0)
            sub = planes[s, b]
            if len(job) > 3:
                acc[s, b, y0:y1, x0:x1] += (sub[y0:y1, x0:x1] * job[3]) * sel_prob
            else:
                acc[s, b, y0:y1, x0:x1] = sub[y0:y1, x0:x1] * sel_prob
                if keep_other:
                    out_m = sub.clone()
                    out_m[y0:y1, x0:x1] = 0
                    acc[s, b] += out_m

        _run_jobs(image, jobs, H, W, lambda: _load_model(repo, dev, dtype), repo, dev, dtype, keep_model_loaded,
                  _forward_s, _consume_s)
        names = [f"{labels[s]}/selection" for s in range(S)]
        part = acc.reshape(S * B, H, W).clamp(0.0, 1.0)
        info = {"model": choice, "repo": repo, "licence": LICENCE, "subjects": labels, "layers": names, "frames": B,
                "crops": len(jobs), "seconds": round(time.time() - t0, 3), "exr": [],
                "note": f"{NOTE} (streamed single-plane cut to avoid {S * K * B * H * W * 4 / 1024 ** 3:.1f} GiB RAM)",
                "streamed": True}
        _split_info(info, split, labels, "")
        return part, names, info
    _check_memory(S * K, B, H, W, bytes_per_elem=2)
    # Lazy 16-bit float (float16) per-class allocation: never allocate absent classes (cuts 61 GiB -> ~10 GiB, 16-bit precision!)
    # On high-VRAM GPUs (e.g. 96 GB RTX PRO 6000) store active layer buffers on GPU if free VRAM easily holds them.
    dev, dtype = _dev_dtype(device)
    est_f16_bytes = S * K * B * H * W * 2
    buf_device = torch.device("cpu")
    if dev.type == "cuda":
        try:
            free_vram, _tot = torch.cuda.mem_get_info(dev)
            if free_vram > max(est_f16_bytes + (6 << 30), 16 << 30):
                buf_device = dev
        except Exception:
            pass
    layer_bufs: Dict[Tuple[int, int], torch.Tensor] = {}

    def _get_buf(s_idx: int, k_idx: int) -> torch.Tensor:
        key = (s_idx, k_idx)
        buf = layer_bufs.get(key)
        if buf is None:
            try:
                buf = torch.zeros((B, H, W), dtype=torch.float16, device=buf_device)
            except RuntimeError as exc:                     # torch 2.14 OOM = AcceleratorError (L9.555)
                if not is_gpu_oom(exc):
                    raise
                buf = torch.zeros((B, H, W), dtype=torch.float16, device="cpu")
            layer_bufs[key] = buf
        return buf

    k_other = K - 1 if keep_other else None
    jobs = []
    outside: Dict[Tuple[int, int], torch.Tensor] = {}
    split: Dict[int, int] = {}
    for b in range(B):
        for s in range(S):
            box = crop_box(planes[s, b])
            if box is None:
                if k_other is not None and bool((planes[s, b] > 0).any()):
                    _get_buf(s, k_other)[b] = planes[s, b].to(device=_get_buf(s, k_other).device, dtype=torch.float16)
                continue
            jobs.extend(_plane_jobs(planes[s, b], b, s, box, outside, split))
    fig_frames = len({(j[0], j[1]) for j in jobs if len(j) > 3})
    if fig_frames:                                            # L9.568: only a clip that really splits pays
        _check_memory(S * K, B, H, W, FIG_PLANES * fig_frames + FIG_FRAME_PLANES, bytes_per_elem=2)
    if k_other is not None:                                   # L9.568: split figures' alpha outside their crops
        for (b, s), out in outside.items():
            ov = planes[s, b] * out
            if bool((ov > 0).any()):
                tb = _get_buf(s, k_other)
                tb[b] = (tb[b].float() + ov.to(device=tb.device)).to(dtype=torch.float16)
    sel_idx = torch.tensor(cls_keep, dtype=torch.long, device=dev)
    dom = torch.zeros((S, K), dtype=torch.long)                   # top-class pixel counts per subject and layer

    def _forward(model, x):
        return model(pixel_values=x).logits

    def _consume(job, region_map):
        b, s, (y0, y1, x0, x1) = job[:3]
        # Run softmax + unletterbox + floor + alpha multiply on GPU (fast, 32-bit math -> stored as 16-bit float16)
        prob = torch.softmax(region_map.float(), dim=0)
        prob = unletterbox(prob, (0, 0, int(prob.shape[-2]), int(prob.shape[-1])), (y1 - y0, x1 - x0))
        prob = _floor_probs(prob)
        sub_cpu = planes[s, b]
        sub_crop = sub_cpu[y0:y1, x0:x1].to(device=prob.device, dtype=torch.float32)
        if len(job) > 3:
            sub_crop = sub_crop * job[3].to(device=prob.device, dtype=torch.float32)
        top = prob.argmax(0)
        inside = sub_crop > PRESENCE
        sel_probs = prob.index_select(0, sel_idx.to(prob.device))  # [K, ch, cw] on GPU
        layer_vals = (sub_crop[None] * sel_probs).to(dtype=torch.float16)  # 16-bit float!
        # Only allocate & write classes that are actually non-zero on this crop
        nonzero_k = (layer_vals > 0).flatten(1).any(dim=1).cpu().tolist()
        for k, c in enumerate(cls_keep):
            if not nonzero_k[k]:
                continue
            dom[s, k] += int(((top == c) & inside).sum().item())
            tb = _get_buf(s, k)
            patch = layer_vals[k].to(device=tb.device)
            if len(job) > 3:
                tb[b, y0:y1, x0:x1] = (tb[b, y0:y1, x0:x1].float() + patch.float()).to(dtype=torch.float16)
            else:
                tb[b, y0:y1, x0:x1] = patch
        if len(job) <= 3 and k_other is not None:
            out_m = sub_cpu.clone()
            out_m[y0:y1, x0:x1] = 0
            if bool((out_m > 0).any()):
                tb = _get_buf(s, k_other)
                tb[b] = (tb[b].float() + out_m.to(device=tb.device)).to(dtype=torch.float16)

    _run_jobs(image, jobs, H, W, lambda: _load_model(repo, dev, dtype), repo, dev, dtype, keep_model_loaded,
              _forward, _consume)
    # Ghost layer drop + compact kept 16-bit float layers
    dropped: Dict[int, List[int]] = {}
    names, keep_tensors = [], []
    for s in range(S):
        for k, c in enumerate(cls_keep):
            buf = layer_bufs.pop((s, k), None)
            if buf is None:
                continue
            if k != k_other and int(dom[s, k]) < MIN_DOMINANT_PX:
                dropped.setdefault(s, []).append(k)
                del buf
                continue
            if bool((buf > 0).any()):
                keep_tensors.append(buf.cpu())
                names.append(f"{labels[s]}/{OTHER if c == 0 else CLASSES[c]}")
            del buf
    if keep_tensors:
        # Keep float16 (16-bit) on large clips to avoid doubling RAM, cast to float32 on small clips for back-compat
        out_dtype = torch.float16 if (len(keep_tensors) * B * H * W * 4 > (4 << 30)) else torch.float32
        part = torch.cat([t.to(dtype=out_dtype) for t in keep_tensors], dim=0)
        del keep_tensors
    else:
        part = torch.zeros((0, H, W), dtype=torch.float32)
    info = {"model": choice, "repo": repo, "licence": LICENCE, "subjects": labels, "layers": names, "frames": B,
            "crops": len(jobs), "seconds": round(time.time() - t0, 3), "exr": [], "note": NOTE,
            "storage_dtype": "float16 (16-bit)" if part.dtype == torch.float16 else "float32 (32-bit)",
            "storage_device": str(buf_device),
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
    lay = part_alphas.detach().cpu().reshape(P, B, H, W) if P else torch.zeros((0, B, H, W))
    use = selected_mask(names)
    subj = [str(n).rsplit("/", 1)[0] for n in names]
    per = {lb: torch.zeros((B, H, W), dtype=torch.float32) for lb in subjects}
    for p in range(P):
        if use[p] and subj[p] in per:
            per[subj[p]] += lay[p].float()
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
    lay = part_alphas.detach().cpu().reshape(P, B, H, W)
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    paths = []
    for b in range(B):
        _ic_check()
        rgb = _frame_rgb(image, b, H, W).permute(1, 2, 0).numpy()
        path = f"{prefix}_{b + 1:05d}.exr"
        _cryptomatte.write_exr(path, lay[:, b].float().numpy(), list(names), rgb=rgb, type_name="CryptoObject")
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
    # Auto-stream single-plane accumulation whenever 'cut alpha to selection' would exceed RAM if holding all K layers
    use_stream = False
    if str(apply_mode or APPLY_MODES[0]) == "cut alpha to selection" and prefix is None:
        sel_ids, keep_other = parse_select(select)
        K_est = len(sel_ids) + (1 if keep_other else 0)
        B_est, H_est, W_est = int(alpha.shape[0]), int(alpha.shape[1]), int(alpha.shape[2])
        if K_est * B_est * H_est * W_est * 4 > _effective_mem_limit():
            use_stream = True
    part, names, info = run(image, alpha, object_alphas, object_labels, model_choice, select, device=device,
                            keep_model_loaded=keep_model_loaded, stream_cut_only=use_stream)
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


PIPELINE_MODES = ("post_filter", "sapiens_seed_to_sam", "sam_plus_sapiens_per_frame", "sapiens_direct", "cotracker3_patch")
SAPIENS_OPS = ("keep_only", "subtract", "add")


def pipeline_inputs():
    return {
        "sapiens_pipeline": (list(PIPELINE_MODES), {
            "default": "post_filter",
            "tooltip": "Tracking & Sapiens2 pipeline mode: "
                       "post_filter = SAM 3.1 -> ViTMatte -> Sapiens2 (default); "
                       "sapiens_seed_to_sam = Sapiens2 isolates exact body parts on Frame 0 -> SAM 3.1 tracks -> ViTMatte; "
                       "sam_plus_sapiens_per_frame = SAM 3.1 tracks + Sapiens2 Keep/Subtract/Add BEFORE ViTMatte; "
                       "sapiens_direct = Sapiens2 directly on single frame or full video -> ViTMatte; "
                       "cotracker3_patch = CoTracker3 dense point tracker for Pen spline / Brush patch / small skin regions (zero bleed).",
        }),
        "sapiens_op": (list(SAPIENS_OPS), {
            "default": "keep_only",
            "tooltip": "How Sapiens2 modifies SAM 3.1's mask in sam_plus_sapiens_per_frame: "
                       "keep_only = keep ONLY selected parts (SAM n Sapiens2); "
                       "subtract = cut selected parts out of SAM (and add them to cut_mask for latent protection); "
                       "add = union selected Sapiens2 parts onto SAM.",
        }),
    }


def sapiens_mask_for_frames(image: torch.Tensor, alpha_or_none: Optional[torch.Tensor], model_choice: str,
                            select: str, device=None, keep_model_loaded: bool = True,
                            click_pts: Optional[Sequence[Tuple[float, float]]] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run Sapiens2 in streaming GPU-first mode on ``image`` [B,H,W,3] to produce a single 32-bit float mask [B,H,W]
    for ``select`` (defaulting to the class under ``click_pts`` if ``select`` is empty and clicks are given, else ``@body``)."""
    B, H, W = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
    base_alpha = alpha_or_none if (isinstance(alpha_or_none, torch.Tensor) and tuple(alpha_or_none.shape) == (B, H, W)) \
        else torch.ones((B, H, W), dtype=torch.float32)
    eff_select = str(select or "").strip()
    if not eff_select and click_pts:
        img0_u8 = (image[0].detach().cpu().float().clamp(0.0, 1.0).numpy() * 255.0 + 0.5).astype(np.uint8)
        prev_res = preview_frame(img0_u8, model_choice=model_choice, part_select="",
                                 keep_model_loaded=keep_model_loaded, return_cls_map=True)
        picked = set()
        cls_map = prev_res.get("_cls_map")
        if cls_map is not None:
            mh, mw = int(cls_map.shape[0]), int(cls_map.shape[1])
            for cx, cy in click_pts:
                xi = max(0, min(mw - 1, int(round(cx * (mw - 1) if cx <= 1.0 else cx * mw / max(1, W)))))
                yi = max(0, min(mh - 1, int(round(cy * (mh - 1) if cy <= 1.0 else cy * mh / max(1, H)))))
                cid = int(cls_map[yi, xi])
                if 0 < cid < len(CLASSES):
                    picked.add(CLASSES[cid])
        if picked:
            eff_select = ", ".join(sorted(picked))
    if not eff_select:
        eff_select = "@body"
    part, _names, info = run(image, base_alpha, None, ["Subject"], model_choice, eff_select,
                             device=device, keep_model_loaded=keep_model_loaded, stream_cut_only=True)
    info["resolved_select"] = eff_select
    return part.clamp(0.0, 1.0).float(), info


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
    need = (2 * int(S) + 3 * int(n_tasks) + GEO_PLANES) * int(B) * int(H) * int(W) * 4  # 2 S: masked copy
    if need > MEM_LIMIT_BYTES:
        raise ValueError(f"geometry_layers: {B} frames x {H}x{W} would need about {need / 1024 ** 3:.1f} GiB "
                         f"(limit {MEM_LIMIT_BYTES / 1024 ** 3:.1f} GiB). Narrow the frame range (start_frame / "
                         "max_frames_to_track / the viewer's range).")


def run_geometry(image, alpha, object_alphas, object_labels, layers_choice, size, device=None,
                 keep_model_loaded=True):
    """-> (normals [B,H,W,3] raw unit vectors, xyz [B,H,W,3] metric, alpha_union [B,H,W], covered [B,H,W] bool,
    info, owner [B,H,W] int64 subject index). Same subjects as ``run``, one crop per subject (``run`` crops each separate figure, L9.568); where subjects overlap the higher alpha wins per pixel (first subject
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
    jobs = _subject_jobs(planes)
    figs = _figures_per_object(planes, jobs)                      # L9.568: warning only, the crops are unchanged
    has_job = torch.zeros((S, B), dtype=torch.bool)
    for b, s, _box in jobs:
        has_job[s, b] = True
    if not bool(has_job.all()):                                   # a subject with no crop in a frame never owns
        planes = planes * has_job[:, :, None, None].to(planes.dtype)
    union, owner = planes.max(0)                                  # [B,H,W]: first subject wins a tie
    covered = torch.zeros((B, H, W), dtype=torch.bool)
    for b, s, (y0, y1, x0, x1) in jobs:
        covered[b, y0:y1, x0:x1] |= owner[b, y0:y1, x0:x1] == s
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
            b, s, (y0, y1, x0, x1) = job
            m = region_map.float()
            m = unletterbox(m, (0, 0, int(m.shape[-2]), int(m.shape[-1])), (y1 - y0, x1 - x0)).cpu()
            if _task == "normals":                               # bilinear resample: back to unit length
                n = m.norm(dim=0, keepdim=True)
                m = torch.where(n > 1e-6, m / n.clamp_min(1e-6), m)
            own = (owner[b, y0:y1, x0:x1] == s) & covered[b, y0:y1, x0:x1]
            reg = _acc[b, y0:y1, x0:x1]
            reg[own] = m.permute(1, 2, 0)[own]

        _run_jobs(image, jobs, H, W, lambda _t=task, _r=repo: _load_geo_model(_t, _r, dev, dtype), repo, dev,
                  dtype, keep_model_loaded, _forward, _consume)
    info = {"model": z, "layers": str(layers_choice), "repos": repos, "licence": LICENCE, "subjects": labels,
            "frames": B, "crops": len(jobs) * len(tasks), "seconds": round(time.time() - t0, 3),
            "z_min_m": None, "z_max_m": None, "exr": [], "note": GEO_NOTE}
    _figures_warning(info, figs, labels, "pointmap" in tasks)
    return maps["normals"], maps["pointmap"], union, covered, info, owner


def _figures_per_object(planes: torch.Tensor, jobs) -> Dict[int, int]:
    """L9.568: {subject index: the most separate figures it holds in one frame} for the subjects holding more than
    one figure in any frame (figure_count on each frame with a crop; no inference)."""
    most: Dict[int, int] = {}
    for b, s, _box in jobs:
        n = figure_count(planes[s, b])
        if n > 1:
            most[s] = max(most.get(s, 0), n)
    return most


def _figures_warning(info: dict, figs: Dict[int, int], labels: Sequence[str], depth: bool = True) -> None:
    """L9.568: when an object holds several separate figures, say in the geometry info that its depth is one
    clip-wide range over all of them (info unchanged otherwise)."""
    if not figs:
        return
    names = {s: labels[s] if s < len(labels) else f"obj{s + 1}" for s in figs}
    info["figures_per_object"] = {names[s]: n for s, n in sorted(figs.items())}
    if depth:
        what = ("depth is normalised over the whole object, so near/far between those people is not meaningful "
                "(Sapiens2 depth is not comparable across people); use one object per person for per-person depth")
    else:
        what = ("geometry uses one crop over all of them (lower detail per person); use one object per person "
                "for per-person geometry")
    msgs = [f"{names[s]} holds up to {n} separate figures: {what}" for s, n in sorted(figs.items())]
    info["note"] = f"{info.get('note', '')}; WARNING: " + "; ".join(msgs)


def _depth_range(z, sel, present):
    """(min, max) Z of the pixels in ``sel`` above PRESENCE (all of ``sel`` when none is)."""
    zc = z[sel & present] if bool((sel & present).any()) else z[sel]
    return float(zc.min()), float(zc.max())


def geometry_outputs(normals, xyz, union, covered, info, owner=None):
    """(raw maps) -> (normals IMAGE, pointmap IMAGE, depth MASK) composited by the subject alpha; fills
    info z_min_m / z_max_m (all subjects) and z_range_m (per subject label). normals rgb = alpha * (n * 0.5 + 0.5);
    pointmap = alpha * XYZ (metric, not 0..1); depth = Z normalised over the whole clip PER SUBJECT (``owner``
    [B,H,W] subject index; None = one subject), near = 1, 0 outside: Sapiens2 Z is not comparable across subjects.
    A task that did not run gives zeros."""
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
        for s in torch.unique(own[covered]).tolist():          # one near..far range per subject, over the clip
            sel = covered & (own == s)
            s0, s1 = _depth_range(z, sel, present)
            ranges[names[s] if s < len(names) else f"obj{s + 1}"] = [round(s0, 6), round(s1, 6)]
            depth[sel] = ((s1 - z[sel]) / (s1 - s0)).clamp(0, 1) if s1 > s0 else 1.0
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
    normals, xyz, union, covered, info, owner = run_geometry(image, alpha, object_alphas, object_labels,
                                                             layers_choice, size, device=device,
                                                             keep_model_loaded=keep_model_loaded)
    n_img, p_img, depth = geometry_outputs(normals, xyz, union, covered, info, owner)
    if prefix is not None:
        info["exr"] = write_geometry_exr(prefix, normals, xyz, union, covered)
    return n_img, p_img, depth, info


# ---------------------------------------------------------------------------------------------------------------- #
# 1-frame Sapiens2 visual part-map preview route: POST /c2c/mask_matting/sapiens_preview
# Distinct high-contrast color per Sapiens2 class (1..28) so artists see every part visually before running a clip.
PART_COLORS: Dict[int, str] = {
    1: "#64748b",  # Apparel
    2: "#fbbf24",  # Face_Neck
    3: "#a855f7",  # Hair
    4: "#38bdf8",  # Left_Foot
    5: "#22c55e",  # Left_Hand
    6: "#10b981",  # Left_Lower_Arm
    7: "#0ea5e9",  # Left_Lower_Leg
    8: "#6366f1",  # Left_Shoe
    9: "#818cf8",  # Left_Sock
    10: "#34d399", # Left_Upper_Arm
    11: "#0284c7", # Left_Upper_Leg
    12: "#f97316", # Lower_Clothing
    13: "#06b6d4", # Right_Foot
    14: "#84cc16", # Right_Hand
    15: "#4ade80", # Right_Lower_Arm
    16: "#14b8a6", # Right_Lower_Leg
    17: "#8b5cf6", # Right_Shoe
    18: "#a78bfa", # Right_Sock
    19: "#2dd4bf", # Right_Upper_Arm
    20: "#0d9488", # Right_Upper_Leg
    21: "#f59e0b", # Torso
    22: "#ea580c", # Upper_Clothing
    23: "#f43f5e", # Lower_Lip
    24: "#fb7185", # Upper_Lip
    25: "#fef08a", # Lower_Teeth
    26: "#fde047", # Upper_Teeth
    27: "#e11d48", # Tongue
    28: "#e2e8f0", # Eyeglass
}

_PREVIEW_ROUTES_REGISTERED: list = []


def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    s = h.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def preview_frame(img_hwc_u8: np.ndarray, model_choice: str = "sapiens2-0.4b", part_select: str = "",
                  auto_download: bool = False, keep_model_loaded: bool = True,
                  return_cls_map: bool = False) -> Dict[str, Any]:
    """Run Sapiens2 on a single uint8 HWC frame and return a color-coded overlay PNG + detected parts list."""
    import base64
    import io as _io
    from PIL import Image
    from .._download_policy import allow_downloads

    t0 = time.perf_counter()
    choice = str(model_choice or "sapiens2-0.4b").strip()
    if choice not in REPOS and f"sapiens2-{choice}" in REPOS:
        choice = f"sapiens2-{choice}"
    if choice == "off" or choice not in REPOS:
        choice = "sapiens2-0.4b"
    sel_ids, _keep_other = parse_select(part_select)
    sel_set = set(sel_ids)
    has_filter = bool(str(part_select or "").strip())

    h, w = int(img_hwc_u8.shape[0]), int(img_hwc_u8.shape[1])
    img_t = torch.from_numpy(img_hwc_u8.astype(np.float32) / 255.0).unsqueeze(0)
    alpha_t = torch.ones((1, h, w), dtype=torch.float32)

    with allow_downloads(bool(auto_download)):
        part_alphas, names, _info = run(img_t, alpha_t, None, None, choice, "", keep_model_loaded=bool(keep_model_loaded))
    # Map each compacted layer plane back to its TRUE Sapiens2 class ID via `names` (never assume fixed indices 0..27!)
    pa = part_alphas.detach().cpu().float().numpy()  # [P, H, W]
    top_idx = np.zeros((h, w), dtype=np.uint8)
    top_val = np.zeros((h, w), dtype=np.float32)
    for plane_i, full_name in enumerate(names):
        if plane_i >= pa.shape[0]:
            break
        part_name = str(full_name).rsplit("/", 1)[-1]
        if part_name == OTHER or part_name not in CLASSES:
            continue
        cid = CLASSES.index(part_name)
        plane = pa[plane_i]
        better = plane > top_val
        top_val = np.where(better, plane, top_val)
        top_idx = np.where(better, np.uint8(cid), top_idx)
    valid = (top_val >= 0.20) & (top_idx > 0)

    overlay = img_hwc_u8.astype(np.float32).copy()
    total_px = max(1, h * w)
    detected = []
    for cid in range(1, 29):
        mask = valid & (top_idx == cid)
        cnt = int(mask.sum())
        if cnt < 16:
            continue
        pct = round(cnt * 100.0 / total_px, 2)
        col_hex = PART_COLORS.get(cid, "#a855f7")
        r, g, b = _hex_to_rgb(col_hex)
        is_sel = cid in sel_set
        blend = 0.58 if (not has_filter or is_sel) else 0.14
        overlay[mask, 0] = overlay[mask, 0] * (1.0 - blend) + r * blend
        overlay[mask, 1] = overlay[mask, 1] * (1.0 - blend) + g * blend
        overlay[mask, 2] = overlay[mask, 2] * (1.0 - blend) + b * blend
        detected.append({
            "id": cid,
            "name": CLASSES[cid],
            "color": col_hex,
            "pct": pct,
            "selected": is_sel,
        })

    detected.sort(key=lambda d: d["pct"], reverse=True)
    u8_out = np.clip(overlay + 0.5, 0, 255).astype(np.uint8)
    buf = _io.BytesIO()
    Image.fromarray(u8_out, "RGB").save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    res_dict = {
        "ok": True,
        "png_base64": b64,
        "parts": detected,
        "all_classes": list(CLASSES[1:]),
        "groups": {k: [CLASSES[i] for i in v] for k, v in GROUPS.items()},
        "colors": {CLASSES[cid]: PART_COLORS.get(cid, "#a855f7") for cid in range(1, 29)},
        "width": w,
        "height": h,
        "ms": ms,
        "model": choice,
    }
    if return_cls_map:
        res_dict["_cls_map"] = np.where(valid, top_idx, np.uint8(0))
    return res_dict


def register_routes() -> bool:
    if _PREVIEW_ROUTES_REGISTERED:
        return True
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:  # noqa: BLE001
        return False
    server = getattr(PromptServer, "instance", None)
    routes = getattr(server, "routes", None) if server is not None else None
    if routes is None or getattr(routes, "post", None) is None:
        return False

    async def sapiens_preview(request):
        remote = getattr(request, "remote", None) or ""
        if remote and remote not in ("127.0.0.1", "::1", "localhost"):
            return web.json_response({"ok": False, "error": "Localhost only."}, status=403)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body."}, status=400)

        import asyncio
        import base64
        import io as _io
        from PIL import Image

        img_spec = body.get("image") or {}
        img_u8 = None
        try:
            if isinstance(img_spec, dict) and img_spec.get("png_base64"):
                raw = base64.b64decode(img_spec["png_base64"].split(",")[-1])
                with Image.open(_io.BytesIO(raw)) as im:
                    img_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
            elif isinstance(img_spec, dict) and img_spec.get("filename"):
                import folder_paths
                kind = img_spec.get("type", "input")
                root = {"input": folder_paths.get_input_directory(),
                        "output": folder_paths.get_output_directory(),
                        "temp": folder_paths.get_temp_directory()}.get(kind, folder_paths.get_input_directory())
                sub = str(img_spec.get("subfolder") or "").strip("/\\")
                full = os.path.realpath(os.path.join(root, sub, str(img_spec["filename"])))
                if os.path.commonpath([os.path.realpath(root), full]) != os.path.realpath(root):
                    return web.json_response({"ok": False, "error": "Path outside root."}, status=403)
                with Image.open(full) as im:
                    img_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            return web.json_response({"ok": False, "error": f"Could not decode preview image: {exc}"}, status=400)

        if img_u8 is None:
            return web.json_response({"ok": False, "error": "Provide image.png_base64 or image.filename."}, status=400)

        model_choice = str(body.get("model") or "sapiens2-0.4b")
        part_select = str(body.get("part_select") or "")
        auto_download = bool(body.get("auto_download", False))
        keep_model_loaded = bool(body.get("keep_model_loaded", True))
        try:
            res = await asyncio.get_running_loop().run_in_executor(
                None, preview_frame, img_u8, model_choice, part_select, auto_download, keep_model_loaded
            )
            return web.json_response(res)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": f"Sapiens2 preview failed: {exc}"}, status=500)

    routes.post("/c2c/mask_matting/sapiens_preview")(sapiens_preview)
    _PREVIEW_ROUTES_REGISTERED.append("/c2c/mask_matting/sapiens_preview")
    return True
