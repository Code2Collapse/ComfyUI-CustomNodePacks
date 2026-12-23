"""Latent Stats Normalizer (C2C) - EXPERIMENTAL, ledger L9.422 Q2 (owner sheet 2026-12-03).

A model-agnostic, pre-VAE latent drift clamp. Long video samplings can let a latent channel's mean or contrast
creep from frame to frame (a colour cast or brightness drift that grows over the clip). This node measures, per
frame and per latent channel, the spatial mean and standard deviation and pulls the frames whose statistics left a
tolerance band back to its edge. The band is centred on reference statistics: the first ``ref_frames`` frames of
the same latent (running stats) or a separate reference latent.

* The channel count C is read at run time (4 SD, 16 Wan/LTX, 24 H3, 128 ...); 4D [B,C,H,W] latents use the batch
  as the frame axis, 5D [B,C,T,H,W] latents use T.
* comfy ``NestedTensor`` latents (H3 audio+video) are handled through their ``tensors`` list; by default only the
  first stream (video) is normalised.
* strength 0 is an exact passthrough: the input dict object itself is returned.
* Inside the band nothing moves; spatial detail (deviation from the frame mean) is only rescaled, never replaced.

Clean-room Apache-2.0 implementation from the idea only (no code from the GPL MiniMax suite's colour anchor, which
is a sampling-time MODEL patch). The fp32 decode guard of the same sheet item is NOT duplicated here: VAE Decode
(C2C) ``force_fp32`` already decodes through a separate fp32 copy and never changes the user's VAE (measured gain of
fp32 alone: <= 0.17 dB, L7.41).

No image-quality claim: experimental until a real-model A/B (CPU synthetic A/B only, docs/evidence/L9.422/q2).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import torch

CATEGORY = "C2C/Latent"
EPS = 1e-6
REFERENCE_MODES = ["early_frames", "reference_latent"]
CORRECT_MODES = ["mean_and_std", "mean_only", "std_only"]
NESTED_MODES = ["first", "all"]


def _is_comfy_nested(x: Any) -> bool:
    return bool(getattr(x, "is_nested", False)) and isinstance(getattr(x, "tensors", None), list)


def _streams(x: Any) -> List[torch.Tensor]:
    if _is_comfy_nested(x):
        return list(x.tensors)
    if isinstance(x, torch.Tensor):
        if x.is_nested:
            raise ValueError("Latent Stats Normalizer: torch nested tensors are not supported; pass a plain latent "
                             "tensor or a ComfyUI NestedTensor latent.")
        return [x]
    raise ValueError(f"Latent Stats Normalizer: latent 'samples' must be a tensor, got {type(x).__name__}.")


def _to_frames(t: torch.Tensor) -> torch.Tensor:
    """[B,C,T,H,W] -> [B,T,C,H*W]; [B,C,H,W] -> [1,B,C,H*W] (batch = frame axis). float32."""
    t = t.float()
    if t.ndim == 5:
        b, c, f, h, w = t.shape
        return t.permute(0, 2, 1, 3, 4).reshape(b, f, c, h * w)
    b, c, h, w = t.shape
    return t.reshape(1, b, c, h * w)


def _from_frames(fr: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if like.ndim == 5:
        b, c, f, h, w = like.shape
        return fr.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4)
    return fr.reshape(like.shape)


def _reference_stats(fr: torch.Tensor, mode: str, ref_frames: int, reference: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per (batch, channel) reference mean/std, shaped [B',1,C,1] (B' = 1 or B)."""
    if mode == "reference_latent":
        if reference is None:
            raise ValueError("Latent Stats Normalizer: reference_mode is reference_latent but no reference is wired - "
                             "wire a reference LATENT or set reference_mode to early_frames.")
        ref = reference.get("samples") if isinstance(reference, dict) else reference
        ref_t = _streams(ref)[0]
        if ref_t.ndim not in (4, 5):
            raise ValueError(f"Latent Stats Normalizer: reference latent must be 4D or 5D, got {ref_t.ndim}D.")
        c = fr.shape[2]
        if int(ref_t.shape[1]) != c:
            raise ValueError(f"Latent Stats Normalizer: reference latent has {int(ref_t.shape[1])} channels but the "
                             f"latent has {c}; use a reference made by the same VAE.")
        r = ref_t.float().transpose(0, 1).reshape(c, -1)
        return r.mean(dim=1).view(1, 1, c, 1), r.std(dim=1, unbiased=False).view(1, 1, c, 1)
    n = max(1, min(int(ref_frames), fr.shape[1]))
    head = fr[:, :n]
    m = head.mean(dim=3, keepdim=True).mean(dim=1, keepdim=True)
    s = head.std(dim=3, unbiased=False, keepdim=True).mean(dim=1, keepdim=True)
    return m, s


def normalize_tensor(t: torch.Tensor, strength: float, mode: str, ref_frames: int, correct: str,
                     mean_tol: float, std_tol: float, reference: Any = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Normalise one 4D/5D latent tensor. Returns (new tensor in t's dtype/device, stats)."""
    fr = _to_frames(t)
    ref_m, ref_s = _reference_stats(fr, mode, ref_frames, reference)
    ref_s_safe = ref_s.clamp_min(EPS)
    m = fr.mean(dim=3, keepdim=True)
    s = fr.std(dim=3, unbiased=False, keepdim=True)
    lo, hi = ref_m - mean_tol * ref_s, ref_m + mean_tol * ref_s
    m_new = torch.maximum(torch.minimum(m, hi), lo) if correct != "std_only" else m
    if correct != "mean_only":
        ratio = (s / ref_s_safe).clamp(1.0 / (1.0 + std_tol), 1.0 + std_tol)
        s_new = torch.where(s < EPS, s, ratio * ref_s)
    else:
        s_new = s
    scale = torch.where(s < EPS, torch.ones_like(s), s_new / s.clamp_min(EPS))
    corrected = (fr - m) * scale + m_new
    out = fr + float(strength) * (corrected - fr)
    drift_before = ((m - ref_m).abs() / ref_s_safe)
    m_after = out.mean(dim=3, keepdim=True)
    drift_after = ((m_after - ref_m).abs() / ref_s_safe)
    moved = ((m_new != m) | (s_new != s)).flatten(2).any(dim=2)          # [B,T]
    stats = {
        "frames": int(fr.shape[1]),
        "frames_clamped": int(moved.any(dim=0).sum().item()),
        "max_mean_drift_before": round(float(drift_before.max().item()), 6),
        "max_mean_drift_after": round(float(drift_after.max().item()), 6),
    }
    return _from_frames(out, t).to(device=t.device, dtype=t.dtype), stats


class LatentStatsNormalizerC2C:
    """EXPERIMENTAL pre-VAE latent drift clamp (per-channel mean/std, any channel count, NestedTensor aware)."""

    CATEGORY = CATEGORY
    EXPERIMENTAL = True
    FUNCTION = "normalize"
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "report")
    OUTPUT_TOOLTIPS = (
        "The latent with drifting frames pulled back into the tolerance band (same shape, dtype and extra keys).",
        "JSON: channel count, frames, how many were clamped, worst mean drift before/after (in reference std units).",
    )
    DESCRIPTION = (
        "EXPERIMENTAL. Clamp per-channel latent mean/std drift before the VAE decode, for any model (4/16/24/... "
        "channels, image or video latents, H3 audio+video NestedTensor). Reference = the first frames or a "
        "reference latent. strength 0 = exact passthrough. No quality claim until a real A/B; for an fp32 decode "
        "use VAE Decode (C2C) with force_fp32."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "The latent to check, usually the sampler output before VAE decode."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "EXPERIMENTAL. How far clamped frames move to the band edge "
                                                  "(0 = exact passthrough, 1 = fully)."}),
                "reference_mode": (REFERENCE_MODES, {"default": "early_frames",
                                                     "tooltip": "early_frames: the first ref_frames frames set the "
                                                                "target statistics; reference_latent: the wired "
                                                                "reference latent does."}),
                "ref_frames": ("INT", {"default": 1, "min": 1, "max": 1024,
                                       "tooltip": "How many leading frames give the reference statistics (video: "
                                                  "latent frames; image batch: batch items)."}),
                "correct": (CORRECT_MODES, {"default": "mean_and_std",
                                            "tooltip": "Which statistic to clamp: the channel mean (colour/brightness "
                                                       "cast), the channel std (contrast), or both."}),
                "mean_tolerance": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 10.0, "step": 0.01,
                                             "tooltip": "Allowed channel-mean deviation from the reference, in units "
                                                        "of the reference channel std. Inside it nothing moves."}),
                "std_tolerance": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 10.0, "step": 0.01,
                                            "tooltip": "Allowed channel-std ratio band [1/(1+t), 1+t] around the "
                                                       "reference std."}),
            },
            "optional": {
                "reference": ("LATENT", {"tooltip": "Reference latent (same VAE, same channel count) for "
                                                    "reference_mode = reference_latent."}),
                "nested_streams": (NESTED_MODES, {"default": "first",
                                                  "tooltip": "For audio+video NestedTensor latents (H3): first = "
                                                             "normalise only the first (video) stream; all = every "
                                                             "4D/5D stream."}),
            },
        }

    def normalize(self, samples, strength=1.0, reference_mode="early_frames", ref_frames=1,
                  correct="mean_and_std", mean_tolerance=0.1, std_tolerance=0.1, reference=None,
                  nested_streams="first"):
        if float(strength) <= 0.0:
            rep = json.dumps({"passthrough": True, "experimental": True})
            return {"ui": {"report": [rep]}, "result": (samples, rep)}
        x = samples["samples"]
        nested = _is_comfy_nested(x)
        streams = _streams(x)
        if reference_mode not in REFERENCE_MODES:
            raise ValueError(f"Latent Stats Normalizer: unknown reference_mode {reference_mode!r}; "
                             f"use one of {REFERENCE_MODES}.")
        if correct not in CORRECT_MODES:
            raise ValueError(f"Latent Stats Normalizer: unknown correct mode {correct!r}; use one of {CORRECT_MODES}.")
        targets = range(len(streams)) if (nested and nested_streams == "all") else range(1)
        out_streams = list(streams)
        report: Dict[str, Any] = {"experimental": True, "channels": int(streams[0].shape[1]) if streams[0].ndim > 1
                                  else None, "shape": list(streams[0].shape), "nested": nested,
                                  "streams_normalized": 0, "streams": []}
        with torch.no_grad():
            for i in targets:
                t = streams[i]
                if t.ndim not in (4, 5):
                    report["streams"].append({"index": i, "skipped": f"{t.ndim}D stream passed through"})
                    continue
                new_t, st = normalize_tensor(t, float(strength), reference_mode, int(ref_frames), correct,
                                             float(mean_tolerance), float(std_tolerance), reference)
                out_streams[i] = new_t
                report["streams"].append({"index": i, "channels": int(t.shape[1]), **st})
                report["streams_normalized"] += 1
        first = next((s for s in report["streams"] if "frames" in s), None)
        if first is not None:
            report.update({k: first[k] for k in ("frames", "frames_clamped", "max_mean_drift_before",
                                                   "max_mean_drift_after")})
        new_samples = type(x)(out_streams) if nested else out_streams[0]
        out = dict(samples)
        out["samples"] = new_samples
        rep = json.dumps(report)
        return {"ui": {"report": [rep]}, "result": (out, rep)}   # ui: Neon drift chip


NODE_CLASS_MAPPINGS = {"LatentStatsNormalizerC2C": LatentStatsNormalizerC2C}
NODE_DISPLAY_NAME_MAPPINGS = {"LatentStatsNormalizerC2C": "Latent Stats Normalizer (C2C)"}
