"""LoRA with/without A/B scorecard (L9.467 slice 3). Pure module, no node registration.

Input: paired outputs of the SAME graph with and without the LoRA (same prompt, seed, sampler, resolution, frame
count), paired by (prompt_id, seed), plus optional reference / training images. Output: a report dict with one of
four verdicts and the caveats that go with it.

    EFFECTIVE              primary endpoint CI (prompt-level cluster bootstrap) excludes 0 upward, no guard failed
    EFFECTIVE_WITH_COSTS   primary significant, but a guard failed or a flag fired (memorisation, base mismatch ...)
    NO_MEASURABLE_EFFECT   primary CI includes 0
    INSUFFICIENT_SAMPLES   fewer than ``min_pairs`` pairs, or the primary metric could not run (no embedder / refs)

Statistics (plan docs/research/lora_effectiveness_score_plan_2026-12-06.md + its adversarial review):
- ONE pre-registered primary endpoint (concept delta, or identity delta); everything else is descriptive or a guard.
- Guards are a family: sign-test p values are Holm-adjusted; a guard fails only when the Holm p < alpha AND the mean
  is past its tolerance in the bad direction.
- Bootstrap resamples prompts, then seeds within each prompt (seeds are nested in prompts).
- KID only with >= 50 per side; FID only with >= 2000 per side; both in the embedder's feature space (labelled), so
  they are NOT comparable to published Inception FID/KID.
- SSIM / PSNR vs the base arm measure how MUCH the LoRA changes the image, not whether the change is good.
- Memorisation guard: max cosine of an output to its nearest single reference > 0.95 (neutral prompts if groups
  are given, else all) -> MEMORISATION flag.
- A missing embedder never becomes "0 similarity": the metric is NOT RUN with the reason.

Optional deps (open_clip, transformers, lpips, insightface, cv2) are imported lazily inside the embedder classes.
Original code (Apache-2.0).
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:  # package import (nodes._lora_ab) or flat file load (CLI)
    from . import _compare_metrics as CM  # type: ignore
except Exception:  # pragma: no cover - flat load
    import importlib.util as _ilu
    _p = Path(__file__).with_name("_compare_metrics.py")
    _s = _ilu.spec_from_file_location("c2c_compare_metrics", _p)
    CM = _ilu.module_from_spec(_s)
    _s.loader.exec_module(CM)  # type: ignore

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".gif"}
VERDICTS = ("EFFECTIVE", "EFFECTIVE_WITH_COSTS", "NO_MEASURABLE_EFFECT", "INSUFFICIENT_SAMPLES")
KID_MIN, FID_MIN = 50, 2000

CAVEATS = [
    "CLIP / DINO similarity measures what those models notice, not human judgement.",
    "Identity from ArcFace fails on profile views and tiny faces; frames without a detected face are excluded and counted.",
    "KID needs >= 50 per side and FID >= 2000 per side; below that they are NOT RUN. Both use the embedder's features, "
    "not Inception, so they are not comparable to published numbers.",
    "SSIM / PSNR vs the base arm measure the SIZE of the change, not whether it is good; a lower SSIM is not 'more effective'.",
    "No image-quality claim is made from this score alone (ORDERS standing order 6); keep A/B screenshots with the report.",
    "Only the primary endpoint decides significance; all other metrics are descriptive or Holm-corrected guards.",
]


class PairingError(ValueError):
    """The with/without arms cannot be paired (missing keys, different size or frame count)."""


@dataclass
class Settings:
    min_pairs: int = 16
    n_boot: int = 2000
    boot_seed: int = 1234
    alpha: float = 0.05
    primary: str = "concept"            # concept | identity
    tol_adherence: float = 0.01        # CLIP text-score drop allowed
    tol_diversity: float = 0.02        # pairwise-distance drop allowed
    tol_clipping: float = 0.02         # clipped-pixel fraction increase allowed
    tol_flicker: float = 0.005         # mean |2nd temporal diff| increase allowed
    memorisation_cos: float = 0.95
    max_long: int = 512
    max_frames: int = 64
    embed_frames: int = 8
    kid: bool = True
    fid: bool = False
    kid_subsets: int = 20
    base_mismatch_psnr: float = 50.0


# ----------------------------------------------------------------------------------------------- media + pairing
def load_media(path, max_long: int = 512, max_frames: int = 64) -> torch.Tensor:
    """[T, H, W, 3] float 0-1. Images give T=1. Long side area-downscaled to max_long; video capped at max_frames
    (evenly sampled) to bound RAM."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in IMAGE_EXT:
        from PIL import Image
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        frames = torch.from_numpy(arr)[None]
    elif ext in VIDEO_EXT:
        try:
            import cv2  # noqa: WPS433
        except Exception as exc:  # pragma: no cover
            raise ImportError(f"reading video needs opencv-python (cv2): {exc}") from exc
        cap = cv2.VideoCapture(str(p))
        out = []
        try:  # L9.525: Stop releases the capture
            while True:
                _ic_check()  # L9.525: Stop button
                ok, fr = cap.read()
                if not ok:
                    break
                out.append(torch.from_numpy(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0))
        finally:
            cap.release()
        if not out:
            raise ValueError(f"no frames decoded from {p}")
        if len(out) > max_frames:
            idx = np.linspace(0, len(out) - 1, max_frames).round().astype(int)
            out = [out[i] for i in idx]
        frames = torch.stack(out)
    else:
        raise ValueError(f"unsupported media type: {p}")
    h, w = frames.shape[1:3]
    s = min(1.0, max_long / float(max(h, w)))
    if s < 1.0:
        size = (max(1, int(round(h * s))), max(1, int(round(w * s))))
        frames = F.interpolate(frames.permute(0, 3, 1, 2), size=size, mode="area").permute(0, 2, 3, 1)
    return frames.clamp(0, 1).contiguous()


def _key_from(rel: Path) -> Tuple[str, str]:
    parts = rel.with_suffix("").parts
    if len(parts) >= 2:
        return "/".join(parts[:-1]), parts[-1]
    stem = parts[0]
    if "_" in stem:
        a, b = stem.rsplit("_", 1)
        return a, b
    return stem, "0"


def scan_arm(folder) -> Dict[Tuple[str, str], Path]:
    """Map (prompt_id, seed) -> file. Layout ``<prompt_id>/<seed>.<ext>`` or flat ``<prompt_id>_<seed>.<ext>``."""
    root = Path(folder)
    if not root.is_dir():
        raise PairingError(f"not a folder: {root}")
    out: Dict[Tuple[str, str], Path] = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix.lower() in IMAGE_EXT | VIDEO_EXT:
            k = _key_from(f.relative_to(root))
            if k in out:
                raise PairingError(f"duplicate pair key {k}: {out[k].name} and {f.name}")
            out[k] = f
    return out


@dataclass
class Pair:
    prompt_id: str
    seed: str
    with_path: str
    without_path: str
    group: str = ""
    text: str = ""


def pairs_from_folders(with_dir, without_dir, prompts: Optional[dict] = None) -> List[Pair]:
    a, b = scan_arm(with_dir), scan_arm(without_dir)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        raise PairingError(f"pairing broken: {len(only_a)} key(s) only in WITH {only_a[:5]}, "
                           f"{len(only_b)} only in WITHOUT {only_b[:5]} (same prompt_id/seed layout needed)")
    return _attach_prompts([Pair(k[0], k[1], str(a[k]), str(b[k])) for k in sorted(a)], prompts)


def _attach_prompts(pairs: List[Pair], prompts: Optional[dict]) -> List[Pair]:
    for p in pairs:
        info = (prompts or {}).get(p.prompt_id)
        if isinstance(info, str):
            p.text = p.text or info
        elif isinstance(info, dict):
            p.text = p.text or str(info.get("text", ""))
            p.group = p.group or str(info.get("group", ""))
    return pairs


def pairs_from_manifest(path) -> Tuple[List[Pair], dict]:
    """Manifest JSON: {"pairs": [{"prompt_id", "seed", "with", "without", "group"?, "text"?}], "prompts"?: {...},
    "references"?: dir, "base_check"?: {"arm0": path, "no_lora": path}}. Relative paths resolve against the file."""
    mp = Path(path)
    data = json.loads(mp.read_text(encoding="utf-8"))
    base = mp.parent
    seen = set()
    pairs = []
    for i, r in enumerate(data.get("pairs", [])):
        missing = [k for k in ("prompt_id", "seed", "with", "without") if k not in r]
        if missing:
            raise PairingError(f"manifest pair {i} lacks {missing}")
        if "seed_without" in r and str(r["seed_without"]) != str(r["seed"]):
            raise PairingError(f"manifest pair {i}: seeds differ between arms ({r['seed']} vs {r['seed_without']})")
        key = (str(r["prompt_id"]), str(r["seed"]))
        if key in seen:
            raise PairingError(f"manifest duplicate pair key {key}")
        seen.add(key)
        pairs.append(Pair(key[0], key[1], str((base / r["with"]).resolve()), str((base / r["without"]).resolve()),
                          str(r.get("group", "")), str(r.get("text", ""))))
    return _attach_prompts(pairs, data.get("prompts")), data


def list_media(folder) -> List[Path]:
    root = Path(folder)
    return [f for f in sorted(root.rglob("*")) if f.is_file() and f.suffix.lower() in IMAGE_EXT | VIDEO_EXT]


# ----------------------------------------------------------------------------------------------- statistics
def sign_test_p(deltas: Sequence[float]) -> float:
    """Two-sided exact sign test (zeros dropped)."""
    d = [x for x in deltas if x != 0]
    n = len(d)
    if n == 0:
        return 1.0
    k = min(sum(1 for x in d if x > 0), sum(1 for x in d if x < 0))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def cluster_bootstrap_ci(groups: Dict[str, Sequence[float]], n_boot: int = 2000, seed: int = 1234,
                         level: float = 0.95) -> Tuple[float, float]:
    """Percentile CI of the pooled mean, resampling prompts, then seeds within each sampled prompt."""
    gs = [np.asarray(v, dtype=np.float64) for v in groups.values() if len(v)]
    if not gs:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    P = len(gs)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        tot, cnt = 0.0, 0
        for gi in rng.integers(0, P, P):
            g = gs[gi]
            s = g[rng.integers(0, len(g), len(g))]
            tot += s.sum()
            cnt += len(s)
        stats[b] = tot / cnt
    lo, hi = np.percentile(stats, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def naive_bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 1234,
                       level: float = 0.95) -> Tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    stats = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    lo, hi = np.percentile(stats, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def summarise(by_prompt: Dict[str, List[float]], st: Settings) -> dict:
    flat = [x for v in by_prompt.values() for x in v]
    if not flat:
        return {"status": "NOT RUN", "reason": "no values"}
    lo, hi = cluster_bootstrap_ci(by_prompt, st.n_boot, st.boot_seed)
    return {"status": "RUN", "n": len(flat), "prompts": len(by_prompt), "mean": float(np.mean(flat)),
            "median": float(np.median(flat)), "ci95": [lo, hi], "sign_p": sign_test_p(flat)}


def kid(x: torch.Tensor, y: torch.Tensor, subsets: int = 20, subset_size: Optional[int] = None,
        seed: int = 0) -> Tuple[float, float]:
    """Unbiased polynomial-kernel MMD^2 (Binkowski et al. 2018), mean and std over subsets."""
    x, y = x.double(), y.double()
    d = x.shape[1]
    m = subset_size or min(len(x), len(y), 1000)
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(subsets):
        a = x[torch.randperm(len(x), generator=g)[:m]]
        b = y[torch.randperm(len(y), generator=g)[:m]]
        kxx = (a @ a.T / d + 1) ** 3
        kyy = (b @ b.T / d + 1) ** 3
        kxy = (a @ b.T / d + 1) ** 3
        s = (kxx.sum() - kxx.diag().sum()) / (m * (m - 1)) + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1)) \
            - 2 * kxy.mean()
        vals.append(float(s))
    return float(np.mean(vals)), float(np.std(vals))


def frechet(x: torch.Tensor, y: torch.Tensor) -> float:
    from scipy import linalg
    x, y = x.double().numpy(), y.double().numpy()
    mu1, mu2 = x.mean(0), y.mean(0)
    s1, s2 = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


# ----------------------------------------------------------------------------------------------- pixel / video
def clipped_fraction(fr: torch.Tensor) -> float:
    c = fr[..., :3]
    return float(((c <= 1 / 255) | (c >= 254 / 255)).any(-1).float().mean())


def _luma_small(fr: torch.Tensor, long: int = 256) -> torch.Tensor:
    y = (0.2126 * fr[..., 0] + 0.7152 * fr[..., 1] + 0.0722 * fr[..., 2])[:, None]
    h, w = y.shape[-2:]
    s = min(1.0, long / float(max(h, w)))
    if s < 1.0:
        y = F.interpolate(y, size=(max(1, round(h * s)), max(1, round(w * s))), mode="area")
    return y[:, 0]


def motion_magnitude(fr: torch.Tensor) -> Optional[float]:
    """Mean |first temporal difference| of luma; None (NOT RUN) below 2 frames."""
    if fr.shape[0] < 2:
        return None
    y = _luma_small(fr)
    return float((y[1:] - y[:-1]).abs().mean())


def flicker(fr: torch.Tensor) -> Optional[float]:
    """Mean |second temporal difference| of luma (high-pass in time); None (NOT RUN) below 3 frames."""
    if fr.shape[0] < 3:
        return None
    y = _luma_small(fr)
    return float((y[2:] - 2 * y[1:-1] + y[:-2]).abs().mean())


# ----------------------------------------------------------------------------------------------- embedders
class Embedder:
    """Protocol: ``name``, ``embed(frames [N,H,W,3] 0-1) -> [N,D] L2-normalised``; optional ``embed_text``."""
    name = "base"
    model_id = "base"

    def embed(self, frames: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    embed_text = None


def _prep(frames: torch.Tensor, size: int, mean, std) -> torch.Tensor:
    x = frames[..., :3].permute(0, 3, 1, 2).float()
    h, w = x.shape[-2:]
    s = size / float(min(h, w))
    x = F.interpolate(x, size=(max(size, round(h * s)), max(size, round(w * s))), mode="bicubic",
                      align_corners=False, antialias=True).clamp(0, 1)
    h, w = x.shape[-2:]
    t, l = (h - size) // 2, (w - size) // 2
    x = x[..., t:t + size, l:l + size]
    m = torch.tensor(mean).view(1, 3, 1, 1)
    sd = torch.tensor(std).view(1, 3, 1, 1)
    return (x - m) / sd


class DinoEmbedder(Embedder):
    name = "dino"

    def __init__(self, model_dir, device="cpu"):
        try:
            from transformers import AutoModel
        except Exception as exc:
            raise ImportError(f"DINOv2 needs transformers: {exc}") from exc
        self.model = AutoModel.from_pretrained(str(model_dir)).eval().to(device)
        self.device = device
        self.model_id = f"dinov2:{Path(model_dir).name}"

    @torch.no_grad()
    def embed(self, frames):
        out = []
        for i in range(0, len(frames), 16):
            _ic_check()  # L9.525: Stop button
            x = _prep(frames[i:i + 16], 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)).to(self.device)
            o = self.model(pixel_values=x)
            v = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
            out.append(F.normalize(v.float().cpu(), dim=-1))
        return torch.cat(out)


class ClipEmbedder(Embedder):
    name = "clip"

    def __init__(self, model_dir, arch="ViT-B-32", device="cpu"):
        try:
            import open_clip
        except Exception as exc:
            raise ImportError(f"CLIP needs open_clip_torch: {exc}") from exc
        w = Path(model_dir) / "open_clip_model.safetensors"
        if not w.is_file():
            raise FileNotFoundError(f"CLIP weights missing: {w}")
        self.model = open_clip.create_model(arch, pretrained=str(w)).eval().to(device)
        self.tok = open_clip.get_tokenizer(arch)
        self.device = device
        self.model_id = f"open_clip:{arch}:{Path(model_dir).name}"

    @torch.no_grad()
    def embed(self, frames):
        out = []
        for i in range(0, len(frames), 16):
            _ic_check()  # L9.525: Stop button
            x = _prep(frames[i:i + 16], 224, (0.48145466, 0.4578275, 0.40821073),
                      (0.26862954, 0.26130258, 0.27577711)).to(self.device)
            out.append(F.normalize(self.model.encode_image(x).float().cpu(), dim=-1))
        return torch.cat(out)

    @torch.no_grad()
    def embed_text(self, texts):
        return F.normalize(self.model.encode_text(self.tok(list(texts)).to(self.device)).float().cpu(), dim=-1)


class LpipsDistance:
    name = "lpips"

    def __init__(self, torch_home=None, device="cpu"):
        try:
            import lpips
        except Exception as exc:
            raise ImportError(f"LPIPS needs the lpips package: {exc}") from exc
        old = os.environ.get("TORCH_HOME")
        if torch_home:
            os.environ["TORCH_HOME"] = str(torch_home)
        try:
            self.m = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
        finally:
            if torch_home:
                if old is None:
                    os.environ.pop("TORCH_HOME", None)
                else:
                    os.environ["TORCH_HOME"] = old
        self.device = device

    @torch.no_grad()
    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> float:
        def t(x):
            x = x[..., :3].permute(0, 3, 1, 2).float()
            x = F.interpolate(x, size=(256, 256), mode="area")
            return (x * 2 - 1).to(self.device)
        return float(self.m(t(a), t(b)).mean())


class ArcFaceEmbedder(Embedder):
    """insightface buffalo_l (NON-COMMERCIAL research licence). Frames with no face are skipped and counted."""
    name = "arcface"

    def __init__(self, root, device="cpu"):
        try:
            from insightface.app import FaceAnalysis
        except Exception as exc:
            raise ImportError(f"ArcFace identity needs insightface (+ onnx/onnxruntime) importable: "
                              f"{type(exc).__name__}: {exc}") from exc
        self.app = FaceAnalysis(name="buffalo_l", root=str(root), providers=["CPUExecutionProvider"],
                                allowed_modules=["detection", "recognition"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        self.model_id = "insightface:buffalo_l"
        self.no_face = 0

    def embed(self, frames):
        vecs = []
        for fr in frames:
            bgr = (fr[..., :3].numpy()[..., ::-1] * 255).round().astype(np.uint8).copy()
            faces = self.app.get(bgr)
            if not faces:
                self.no_face += 1
                vecs.append(torch.full((512,), float("nan")))
                continue
            f = max(faces, key=lambda z: (z.bbox[2] - z.bbox[0]) * (z.bbox[3] - z.bbox[1]))
            vecs.append(F.normalize(torch.from_numpy(f.normed_embedding).float(), dim=0))
        return torch.stack(vecs)


def default_models_dir() -> Path:
    env = os.environ.get("C2C_METRICS_DIR")
    if env:
        return Path(env)
    try:
        import folder_paths  # type: ignore
        return Path(folder_paths.models_dir) / "c2c_metrics"
    except Exception:
        return Path(__file__).resolve().parents[3] / "models" / "c2c_metrics"


def build_embedders(names: Sequence[str], models_dir=None, device="cpu") -> Tuple[dict, dict]:
    """Returns (embedders, not_run_reasons). Never raises for a missing optional dependency."""
    md = Path(models_dir) if models_dir else default_models_dir()
    makers: Dict[str, Callable] = {
        "dino": lambda: DinoEmbedder(md / "dinov2-small", device),
        "clip": lambda: ClipEmbedder(md / "CLIP-ViT-B-32-laion2B-s34B-b79K", device=device),
        "lpips": lambda: LpipsDistance(md / "torch", device),
        "arcface": lambda: ArcFaceEmbedder(md / "insightface", device),
    }
    got, why = {}, {}
    for n in names:
        if n not in makers:
            why[n] = f"unknown embedder '{n}'"
            continue
        try:
            got[n] = makers[n]()
        except Exception as exc:
            why[n] = f"{type(exc).__name__}: {exc}"
    return got, why


# ----------------------------------------------------------------------------------------------- cache
class EmbeddingCache:
    """Cache keyed by sha256(file bytes) + embedder model id + frame selection; lives in the OS temp dir."""

    def __init__(self, folder=None):
        self.dir = Path(folder or Path(tempfile.gettempdir()) / "c2c_lora_ab_cache")

    @staticmethod
    def key(path, model_id: str, extra: str = "") -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return hashlib.sha256(f"{h.hexdigest()}|{model_id}|{extra}".encode()).hexdigest()

    def get_or(self, path, model_id, extra, fn):
        k = self.key(path, model_id, extra)
        p = self.dir / f"{k}.pt"
        if p.is_file():
            try:
                return torch.load(p, weights_only=True)
            except Exception:
                pass
        v = fn()
        self.dir.mkdir(parents=True, exist_ok=True)
        torch.save(v, p)
        return v


# ----------------------------------------------------------------------------------------------- scoring
def _pick(frames: torch.Tensor, k: int) -> torch.Tensor:
    if frames.shape[0] <= k:
        return frames
    return frames[np.linspace(0, frames.shape[0] - 1, k).round().astype(int)]


def _nanmean_rows(v: torch.Tensor) -> Optional[torch.Tensor]:
    ok = ~torch.isnan(v).any(-1)
    if not ok.any():
        return None
    return F.normalize(v[ok].mean(0), dim=0)


def score(pairs: List[Pair], references: Optional[Sequence] = None, embedders: Optional[dict] = None,
          not_run: Optional[dict] = None, settings: Optional[Settings] = None, cache: Optional[EmbeddingCache] = None,
          base_check: Optional[dict] = None, concept_embedder: Optional[str] = None) -> dict:
    """Score paired outputs. ``embedders``: {"dino"/"clip"/"<any>": Embedder, "lpips": LpipsDistance,
    "arcface": ArcFaceEmbedder}. ``references``: list of media paths."""
    st = settings or Settings()
    emb = dict(embedders or {})
    nr = dict(not_run or {})
    cache = cache or EmbeddingCache()
    refs = [Path(r) for r in (references or [])]
    metrics: Dict[str, dict] = {}
    flags: List[str] = []
    notes: List[str] = []

    if not pairs:
        raise PairingError("no pairs")
    groups = {p.group for p in pairs if p.group}

    concept_names = [n for n in emb if n not in ("lpips", "arcface")]
    cname = concept_embedder or ("dino" if "dino" in concept_names else (concept_names[0] if concept_names else None))
    cemb = emb.get(cname) if cname else None
    clip = emb.get("clip") if getattr(emb.get("clip"), "embed_text", None) else None
    arc = emb.get("arcface")
    lp = emb.get("lpips")

    def emb_media(e, path, frames):
        sel = _pick(frames, st.embed_frames)
        return cache.get_or(path, e.model_id, f"k={st.embed_frames}|L={st.max_long}", lambda: e.embed(sel))

    # references
    ref_c, ref_a = None, None
    if refs and cemb is not None:
        ref_c = torch.cat([emb_media(cemb, r, load_media(r, st.max_long, st.max_frames)).mean(0, keepdim=True)
                           for r in refs])
        ref_c = F.normalize(ref_c, dim=-1)
    if refs and arc is not None:
        rows = [_nanmean_rows(emb_media(arc, r, load_media(r, st.max_long, st.max_frames))) for r in refs]
        rows = [r for r in rows if r is not None]
        ref_a = F.normalize(torch.stack(rows).mean(0), dim=0) if rows else None

    per: Dict[str, Dict[str, List[float]]] = {}
    per_prompt_emb: Dict[str, Dict[str, list]] = {}
    per_prompt_frames: Dict[str, Dict[str, list]] = {}
    memo_cos: List[float] = []
    feats_w, feats_wo = [], []
    no_face = {"with": 0, "without": 0, "frames": 0}
    video_counts = {"pairs_lt2": 0, "pairs_lt3": 0, "video_pairs": 0}

    def add(name, pid, val):
        per.setdefault(name, {}).setdefault(pid, []).append(float(val))

    for p in pairs:
        _ic_check()  # L9.525: Stop button
        fw = load_media(p.with_path, st.max_long, st.max_frames)
        fo = load_media(p.without_path, st.max_long, st.max_frames)
        if fw.shape != fo.shape:
            raise PairingError(f"pair {p.prompt_id}/{p.seed}: arms differ in frames/resolution "
                               f"{tuple(fw.shape)} vs {tuple(fo.shape)}")
        add("pixel_psnr_db", p.prompt_id, float(CM.psnr(fw, fo).clamp(max=99).mean()))
        if min(fw.shape[1:3]) >= 11:  # 11-tap SSIM window
            add("pixel_ssim", p.prompt_id, float(CM.ssim(fw, fo).mean()))
        add("clipping_delta", p.prompt_id, clipped_fraction(fw) - clipped_fraction(fo))
        if fw.shape[0] > 1 or Path(p.with_path).suffix.lower() in VIDEO_EXT:
            video_counts["video_pairs"] += 1
            mw, mo = motion_magnitude(fw), motion_magnitude(fo)
            if mw is None:
                video_counts["pairs_lt2"] += 1
            else:
                add("motion_delta", p.prompt_id, mw - mo)
            kw, ko = flicker(fw), flicker(fo)
            if kw is None:
                video_counts["pairs_lt3"] += 1
            else:
                add("flicker_delta", p.prompt_id, kw - ko)
        if cemb is not None:
            ew, eo = emb_media(cemb, p.with_path, fw), emb_media(cemb, p.without_path, fo)
            mw_, mo_ = F.normalize(ew.mean(0), dim=0), F.normalize(eo.mean(0), dim=0)
            feats_w.append(mw_)
            feats_wo.append(mo_)
            per_prompt_emb.setdefault(p.prompt_id, {"w": [], "o": []})
            per_prompt_emb[p.prompt_id]["w"].append(mw_)
            per_prompt_emb[p.prompt_id]["o"].append(mo_)
            if ew.shape[0] > 1:
                add("subject_consistency_delta", p.prompt_id,
                    float((ew[1:] @ ew[0]).mean() - (eo[1:] @ eo[0]).mean()))
            if ref_c is not None:
                cen = F.normalize(ref_c.mean(0), dim=0)
                d = float(mw_ @ cen - mo_ @ cen)
                add("concept_delta", p.prompt_id, d)
                if p.group == "neutral":
                    add("leakage_neutral_concept_delta", p.prompt_id, d)
                if (not groups) or p.group == "neutral":
                    memo_cos.append(float((ew @ ref_c.T).max()))
        if clip is not None and p.text:
            t = clip.embed_text([p.text])[0]
            cw = emb_media(clip, p.with_path, fw)
            co = emb_media(clip, p.without_path, fo)
            add("adherence_delta", p.prompt_id, float((cw @ t).mean() - (co @ t).mean()))
        if arc is not None and ref_a is not None:
            aw, ao = emb_media(arc, p.with_path, fw), emb_media(arc, p.without_path, fo)
            sw, so = aw @ ref_a, ao @ ref_a
            no_face["frames"] += len(sw)
            no_face["with"] += int(torch.isnan(sw).sum())
            no_face["without"] += int(torch.isnan(so).sum())
            if not torch.isnan(sw).all() and not torch.isnan(so).all():
                add("identity_delta", p.prompt_id, float(np.nanmean(sw.numpy()) - np.nanmean(so.numpy())))
                if len(sw) > 1 and not torch.isnan(sw).any():
                    add("identity_min_frame_with", p.prompt_id, float(sw.min()))
                    add("identity_std_frame_with", p.prompt_id, float(sw.std()))
        if lp is not None:
            per_prompt_frames.setdefault(p.prompt_id, {"w": [], "o": []})
            per_prompt_frames[p.prompt_id]["w"].append(_pick(fw, 1))
            per_prompt_frames[p.prompt_id]["o"].append(_pick(fo, 1))

    # diversity: one value per prompt (needs >= 2 seeds)
    div_src = None
    for pid in per_prompt_emb if lp is None else per_prompt_frames:
        _ic_check()  # L9.525: Stop button
        if lp is not None:
            w, o = per_prompt_frames[pid]["w"], per_prompt_frames[pid]["o"]
            dist = lambda xs: np.mean([lp(xs[i], xs[j]) for i in range(len(xs)) for j in range(i + 1, len(xs))])
            div_src = "lpips"
        else:
            w, o = per_prompt_emb[pid]["w"], per_prompt_emb[pid]["o"]
            dist = lambda xs: np.mean([1 - float(xs[i] @ xs[j]) for i in range(len(xs)) for j in range(i + 1, len(xs))])
            div_src = f"1-cos({cname})"
        if len(w) >= 2:
            add("diversity_delta", pid, dist(w) - dist(o))

    for k, v in per.items():
        metrics[k] = summarise(v, st)
    if "diversity_delta" in metrics:
        metrics["diversity_delta"]["source"] = div_src

    # NOT RUN bookkeeping (never 0)
    def nrun(name, reason):
        metrics.setdefault(name, {"status": "NOT RUN", "reason": reason})
    nrun("concept_delta", "no reference images" if not refs else f"no concept embedder ({nr or 'none given'})")
    nrun("adherence_delta", "needs CLIP and prompt text" if "clip" not in nr else f"clip: {nr['clip']}")
    nrun("identity_delta", f"arcface: {nr.get('arcface', 'not requested')}" if arc is None
         else "no face in references / outputs")
    nrun("diversity_delta", "needs >= 2 seeds per prompt and lpips or an embedder")
    if video_counts["video_pairs"]:
        nrun("flicker_delta", "every clip has < 3 frames")
        nrun("motion_delta", "every clip has < 2 frames")
        if video_counts["pairs_lt2"]:
            notes.append(f"{video_counts['pairs_lt2']} clip pair(s) have < 2 frames: flicker/motion NOT RUN for them")
    else:
        nrun("flicker_delta", "image inputs (< 2 frames)")
        nrun("motion_delta", "image inputs (< 2 frames)")
    if no_face["frames"]:
        metrics["identity_delta"]["no_face_frames"] = dict(no_face)
    nrun("pixel_ssim", "frames smaller than the 11 px SSIM window")
    metrics["pixel_ssim"] = {**metrics["pixel_ssim"], "label": "size of change vs base, not quality"}
    metrics["pixel_psnr_db"] = {**metrics["pixel_psnr_db"], "label": "size of change vs base, not quality"}

    # distribution metrics vs references
    nref = len(refs)
    if st.kid:
        if feats_w and ref_c is not None and min(len(feats_w), nref) >= KID_MIN:
            fw_, fo_ = torch.stack(feats_w), torch.stack(feats_wo)
            kw, kws = kid(fw_, ref_c, st.kid_subsets)
            ko, kos = kid(fo_, ref_c, st.kid_subsets)
            metrics["kid_vs_refs"] = {"status": "RUN", "feature_space": cname, "with": [kw, kws],
                                      "without": [ko, kos], "lower_is_closer": True}
        else:
            metrics["kid_vs_refs"] = {"status": "NOT RUN",
                                      "reason": f"KID gate: needs >= {KID_MIN} per side (outputs {len(feats_w)}, "
                                                f"references {nref}) and a concept embedder"}
    if st.fid:
        if feats_w and ref_c is not None and min(len(feats_w), nref) >= FID_MIN:
            metrics["fid_vs_refs"] = {"status": "RUN", "feature_space": cname,
                                      "with": frechet(torch.stack(feats_w), ref_c),
                                      "without": frechet(torch.stack(feats_wo), ref_c)}
        else:
            metrics["fid_vs_refs"] = {"status": "NOT RUN",
                                      "reason": f"FID gate: needs >= {FID_MIN} per side (outputs {len(feats_w)}, "
                                                f"references {nref})"}

    # memorisation guard
    if memo_cos:
        mx = max(memo_cos)
        metrics["memorisation_max_cos"] = {"status": "RUN", "max": mx, "n": len(memo_cos),
                                           "threshold": st.memorisation_cos,
                                           "scope": "neutral prompts" if groups else "all outputs"}
        if mx > st.memorisation_cos:
            flags.append(f"MEMORISATION: an output is within cos {mx:.3f} of a single reference "
                         f"(> {st.memorisation_cos})")

    # base mismatch check (arm 0 vs a true no-LoRA graph)
    if base_check:
        a = load_media(base_check["arm0"], st.max_long, st.max_frames)
        b = load_media(base_check["no_lora"], st.max_long, st.max_frames)
        ps = float(CM.psnr(a, b).min()) if a.shape == b.shape else -1.0
        metrics["base_check_psnr_db"] = {"status": "RUN", "min_psnr": ps}
        if ps < st.base_mismatch_psnr:
            flags.append(f"BASE_MISMATCH: strength-0 arm differs from the no-LoRA graph (PSNR {ps:.1f} dB "
                         f"< {st.base_mismatch_psnr})")

    # guards (Holm family)
    guard_spec = {"adherence_delta": (-1, st.tol_adherence), "diversity_delta": (-1, st.tol_diversity),
                  "clipping_delta": (+1, st.tol_clipping), "flicker_delta": (+1, st.tol_flicker)}
    run_guards = {k: metrics[k] for k in guard_spec if metrics.get(k, {}).get("status") == "RUN"}
    adj = holm({k: v["sign_p"] for k, v in run_guards.items()})
    guards_failed = []
    for k, v in run_guards.items():
        sgn, tol = guard_spec[k]
        v["holm_p"] = adj[k]
        bad = (v["mean"] * sgn) > tol
        v["guard"] = "FAIL" if (bad and adj[k] < st.alpha) else "PASS"
        if v["guard"] == "FAIL":
            guards_failed.append(f"{k}: mean {v['mean']:+.4f} past tolerance {tol} (Holm p {adj[k]:.3g})")

    # verdict
    pkey = "identity_delta" if st.primary == "identity" else "concept_delta"
    prim = metrics.get(pkey, {})
    n_pairs = len(pairs)
    reasons = []
    if n_pairs < st.min_pairs:
        verdict = "INSUFFICIENT_SAMPLES"
        reasons.append(f"{n_pairs} pairs < minimum {st.min_pairs}")
    elif prim.get("status") != "RUN":
        verdict = "INSUFFICIENT_SAMPLES"
        reasons.append(f"primary endpoint {pkey} NOT RUN: {prim.get('reason')}")
    elif prim["ci95"][0] > 0:
        verdict = "EFFECTIVE_WITH_COSTS" if (guards_failed or flags) else "EFFECTIVE"
        reasons.append(f"{pkey} mean {prim['mean']:+.4f}, 95% CI [{prim['ci95'][0]:+.4f}, {prim['ci95'][1]:+.4f}]")
    else:
        verdict = "NO_MEASURABLE_EFFECT"
        reasons.append(f"{pkey} 95% CI [{prim['ci95'][0]:+.4f}, {prim['ci95'][1]:+.4f}] includes 0 or is below it")
    return {"verdict": verdict, "primary": pkey, "concept_embedder": cname, "n_pairs": n_pairs,
            "n_prompts": len({p.prompt_id for p in pairs}), "n_references": nref, "reasons": reasons,
            "guards_failed": guards_failed, "flags": flags, "notes": notes, "metrics": metrics,
            "not_run_embedders": nr, "settings": asdict(st), "caveats": list(CAVEATS)}


def to_markdown(rep: dict) -> str:
    L = [f"# LoRA A/B scorecard", "", f"**Verdict: {rep['verdict']}**", ""]
    L += [f"- {r}" for r in rep["reasons"]]
    L += ["", f"Pairs {rep['n_pairs']} over {rep['n_prompts']} prompts; references {rep['n_references']}; "
              f"primary `{rep['primary']}` (embedder {rep['concept_embedder']})."]
    for title, key in (("Flags", "flags"), ("Guards failed", "guards_failed"), ("Notes", "notes")):
        if rep[key]:
            L += ["", f"## {title}"] + [f"- {x}" for x in rep[key]]
    L += ["", "## Metrics", "", "| metric | status | mean | 95% CI | n | note |", "|---|---|---|---|---|---|"]
    for k, v in sorted(rep["metrics"].items()):
        if v.get("status") == "RUN" and "mean" in v:
            L.append(f"| {k} | RUN | {v['mean']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['n']} | "
                     f"{v.get('label', v.get('guard', ''))} |")
        else:
            extra = {kk: vv for kk, vv in v.items() if kk not in ("status", "reason")}
            L.append(f"| {k} | {v.get('status')} | | | | {v.get('reason', json.dumps(extra, default=str))} |")
    if rep["not_run_embedders"]:
        L += ["", "## Embedders NOT RUN"] + [f"- {k}: {v}" for k, v in rep["not_run_embedders"].items()]
    L += ["", "## Caveats"] + [f"- {c}" for c in rep["caveats"]]
    return "\n".join(L) + "\n"
