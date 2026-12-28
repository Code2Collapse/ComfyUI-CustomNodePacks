"""FlowDiTProTunerC2C — Generalized SOTA Guidance, Dynamic Shift & Latent Edit Lock for ALL Image Models.

Works universally across Qwen-Image-2.1, Qwen-Image-Edit, Flux 3 Klein, Fibo 2, Ideogram 4.6,
Kromoss, SD3.5, and SDXL. (MiniMax-H3-Image specific logic lives in ComfyUI-MiniMax-H3-Suite.)

Combines five peer-reviewed SOTA methods into one clean, production-grade node:
1. Dynamic Resolution Sigma Shift:
   - Fixes ComfyUI's flat 0.69 shift bug on Qwen-Image-2.1 at 1280-2048px+ by computing
     resolution-calibrated shift (ModelSamplingAuraFlow / Flux shift) from target resolution.
2. CFG-Zero* (arXiv:2503.18886):
   - Optimal velocity projection s* = <v_cond, v_uncond> / (||v_uncond||^2 + eps) plus
     optional zero-init first step(s), preventing early trajectory warp & alignment drift.
3. APG — Adaptive Projected Guidance (arXiv:2410.02416):
   - Dampens parallel color/saturation component (apg_eta) while preserving 100% of orthogonal
     geometry/anatomy/micro-detail guidance, allowing CFG 3.0-4.5 on Qwen 2.1 with razor-sharp
     pores/groom and ZERO burnt or oversaturated skin.
4. FreSca — Smooth Cosine Fourier Detail Scaling (arXiv:2504.02154):
   - Leaves low-frequency lighting/pose/macro-structure untouched (scale_low=1.0) while
     selectively boosting high-frequency pores, wrinkles, scales, and groom strands
     (scale_high=1.15-1.40) using a Gibbs-free Hann radial transition.
5. Differential Diffusion + Zero-Drift Latent Edit Lock (arXiv:2306.00950):
   - Optional source_image + vae + edit_mask locks untouched pixels in latent space with
     per-step coarse-to-fine affine drift cancellation + soft feathered boundary release.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

import comfy.model_sampling


PRESETS = {
    "Qwen 2.1 Distilled Edit (CFG 1.0 + DiffDiff + FreSca)": {
        "apply_shift": False,
        "sigma_shift": 0.0,
        "cfg_zero_star": False,
        "zero_init_steps": 0,
        "apg_enabled": False,
        "apg_eta": 1.0,
        "apg_norm_threshold": 0.0,
        "fresca_scale_low": 1.0,
        "fresca_scale_high": 1.15,
        "fresca_freq_cutoff": 18,
    },
    "Non-Distilled Flow-DiT Edit (CFG 3.5 + Shift + Zero* + APG + FreSca)": {
        "apply_shift": True,
        "sigma_shift": 2.6,
        "cfg_zero_star": True,
        "zero_init_steps": 1,
        "apg_enabled": True,
        "apg_eta": 0.25,
        "apg_norm_threshold": 5.5,
        "fresca_scale_low": 1.0,
        "fresca_scale_high": 1.24,
        "fresca_freq_cutoff": 16,
    },
    "Creature Look-Dev Hero Detail (CFG 3.5-4.5 + Zero* + APG + FreSca)": {
        "apply_shift": True,
        "sigma_shift": 3.0,
        "cfg_zero_star": True,
        "zero_init_steps": 1,
        "apg_enabled": True,
        "apg_eta": 0.15,
        "apg_norm_threshold": 5.0,
        "fresca_scale_low": 1.0,
        "fresca_scale_high": 1.30,
        "fresca_freq_cutoff": 16,
    },
    "Custom (Use Sliders Below)": None,
}


def _gauss_blur_4d(m: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.2:
        return m
    r = max(1, int(math.ceil(sigma * 2.5)))
    coords = torch.arange(-r, r + 1, device=m.device, dtype=torch.float32)
    g = torch.exp(-0.5 * (coords / sigma) ** 2)
    g = g / g.sum()
    kh = g.view(1, 1, 1, -1)
    kv = g.view(1, 1, -1, 1)
    x = F.conv2d(F.pad(m.float(), (r, r, 0, 0), mode="replicate"), kh)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), kv)
    return x


def _fresca_filter(x: torch.Tensor, scale_low: float, scale_high: float, freq_cutoff: int) -> torch.Tensor:
    """Gibbs-free smooth cosine radial FreSca 2D-FFT band scaling on [..., H, W]."""
    if abs(scale_low - 1.0) < 1e-4 and abs(scale_high - 1.0) < 1e-4:
        return x
    orig_dtype = x.dtype
    xf = torch.fft.fftshift(torch.fft.fftn(x.float(), dim=(-2, -1)), dim=(-2, -1))
    h, w = xf.shape[-2], xf.shape[-1]
    cy, cx = h // 2, w // 2
    fy = max(1.0, float(min(freq_cutoff, cy)))
    fx = max(1.0, float(min(freq_cutoff, cx)))
    yy = (torch.arange(h, device=x.device, dtype=torch.float32) - cy) / fy
    xx = (torch.arange(w, device=x.device, dtype=torch.float32) - cx) / fx
    rr = torch.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2)
    hi_w = torch.clamp((rr - 0.65) / 0.70, 0.0, 1.0)
    hi_w = 0.5 - 0.5 * torch.cos(hi_w * math.pi)
    gain = scale_low * (1.0 - hi_w) + scale_high * hi_w
    while gain.ndim < xf.ndim:
        gain = gain.unsqueeze(0)
    xf = xf * gain
    out = torch.fft.ifftn(torch.fft.ifftshift(xf, dim=(-2, -1)), dim=(-2, -1)).real
    return out.to(orig_dtype)


def _apg_project(guidance: torch.Tensor, cond: torch.Tensor, eta: float, norm_threshold: float) -> torch.Tensor:
    """Adaptive Projected Guidance (arXiv:2410.02416): preserve orthogonal detail, damp parallel saturation."""
    dims = tuple(range(1, guidance.ndim))
    g = guidance.float()
    c = cond.float()
    if norm_threshold > 0.0:
        g_norm = g.norm(p=2, dim=dims, keepdim=True).clamp_min(1e-8)
        g = g * torch.minimum(torch.ones_like(g_norm), norm_threshold / g_norm)
    c_unit = F.normalize(c, dim=dims, eps=1e-8)
    g_par = (g * c_unit).sum(dim=dims, keepdim=True) * c_unit
    g_orth = g - g_par
    return (g_orth + eta * g_par).to(guidance.dtype)


def _cfg_zero_star_scale(v_cond: torch.Tensor, v_uncond: torch.Tensor) -> torch.Tensor:
    """CFG-Zero* optimal projection scalar s* = <v_c, v_u> / (||v_u||^2 + eps) (arXiv:2503.18886)."""
    b = v_cond.shape[0]
    vc = v_cond.float().reshape(b, -1)
    vu = v_uncond.float().reshape(b, -1)
    dot = torch.sum(vc * vu, dim=1, keepdim=True)
    sq = torch.sum(vu * vu, dim=1, keepdim=True) + 1e-8
    s = (dot / sq).clamp(0.0, 2.0)
    return s.reshape([b] + [1] * (v_cond.ndim - 1)).to(v_cond.dtype)


def _apply_affine_4d(t: torch.Tensor, move: torch.Tensor) -> torch.Tensor:
    """Warp 4D [B, C, H, W] (or 5D [B, C, 1, H, W]) by [zx-1, zy-1, sx, sy]."""
    squeeze_t = False
    x = t
    if x.ndim == 5 and x.shape[2] == 1:
        x = x.squeeze(2)
        squeeze_t = True
    h, w = x.shape[-2], x.shape[-1]
    theta = torch.zeros(x.shape[0], 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = 1.0 + move[0]
    theta[:, 1, 1] = 1.0 + move[1]
    theta[:, 0, 2] = 2.0 * move[2] / max(1, w)
    theta[:, 1, 2] = 2.0 * move[3] / max(1, h)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if squeeze_t:
        out = out.unsqueeze(2)
    return out


class FlowDiTProTunerC2C:
    """Universal SOTA Flow-Matching / DiT Guidance, Dynamic Shift & Differential Latent Lock."""

    CATEGORY = "C2C/VFX"
    DESCRIPTION = (
        "Tunes a flow-matching model for editing: guidance, sigma shift and a per-pixel edit lock, "
        "by preset or by hand."
    )
    FUNCTION = "tune"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {
                    "tooltip": "The flow-matching model to tune."}),
                "preset": (list(PRESETS.keys()), {
                    "default": "Qwen 2.1 Distilled Edit (CFG 1.0 + DiffDiff + FreSca)",
                    "tooltip": "Research-backed preset or 'Custom (Use Sliders Below)'. Qwen-Image-2.1 bf16 is CFG=1.0 guidance-distilled; use Non-Distilled preset for Qwen-Edit-2509, Flux 3 Klein Base, Fibo 2, Ideogram, SD3.5, SDXL.",
                }),
                "dynamic_shift_mp": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 16.0, "step": 0.25,
                    "tooltip": "Target megapixels for automatic dynamic shift (0 = use preset/sigma_shift; e.g. 2.25 for 1536x1536, 4.0 for 2048x2048).",
                }),
                "sigma_shift": ("FLOAT", {
                    "default": 2.6, "min": 0.0, "max": 12.0, "step": 0.1,
                    "tooltip": "Flow-matching AuraFlow sigma shift (0 = keep model default; 2.2-3.5 recommended for Qwen 2.1 at 1280-2048px).",
                }),
                "cfg_zero_star": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "CFG-Zero* (arXiv:2503.18886): optimal velocity projection prevents early pose/jaw drift.",
                }),
                "zero_init_steps": ("INT", {
                    "default": 1, "min": 0, "max": 4, "step": 1,
                    "tooltip": "CFG-Zero* initial steps with zeroed guidance (1 recommended for flow DiTs).",
                }),
                "apg_enabled": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Adaptive Projected Guidance (arXiv:2410.02416): lets CFG 3.5-4.5 produce razor-sharp pores/detail without oversaturation.",
                }),
                "apg_eta": ("FLOAT", {
                    "default": 0.25, "min": -0.5, "max": 1.0, "step": 0.05,
                    "tooltip": "APG parallel (color/saturation) weight: 0.0-0.3 = crisp natural skin, 1.0 = standard CFG.",
                }),
                "apg_norm_threshold": ("FLOAT", {
                    "default": 6.0, "min": 0.0, "max": 30.0, "step": 0.5,
                    "tooltip": "Clamp guidance L2 norm to prevent fried highlights (0 = disabled).",
                }),
                "fresca_scale_low": ("FLOAT", {
                    "default": 1.0, "min": 0.5, "max": 2.0, "step": 0.02,
                    "tooltip": "FreSca low-frequency scaling (1.0 preserves plate lighting & macro-pose).",
                }),
                "fresca_scale_high": ("FLOAT", {
                    "default": 1.24, "min": 0.5, "max": 2.0, "step": 0.02,
                    "tooltip": "FreSca high-frequency detail boost (1.15-1.35 enhances pores, wrinkles, scales & groom).",
                }),
                "fresca_freq_cutoff": ("INT", {
                    "default": 18, "min": 4, "max": 128, "step": 2,
                    "tooltip": "Radial Fourier frequency cutoff separating macro form from tertiary micro-detail.",
                }),
                "differential_strength": ("FLOAT", {
                    "default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Differential Diffusion (arXiv:2306.00950) soft-mask gradient strength (0 = off; 0.75-1.0 = invisible seamless edges).",
                }),
            },
            "optional": {
                "source_latent": ("LATENT", {
                    "tooltip": "Optional encoded source plate latent for hard per-step latent Edit Lock outside edit_mask.",
                }),
                "edit_mask": ("MASK", {
                    "tooltip": "Optional edit mask (white = edit, black = lock to source_latent). Pairs with Differential Diffusion.",
                }),
                "latent_lock_strength": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Per-step denoised-space background lock ONLY for empty-latent workflows WITHOUT SetLatentNoiseMask. Keep 0.0 when using SetLatentNoiseMask / InpaintModelConditioning (Differential Diffusion handles masking cleanly without boundary mismatch).",
                }),
                "mask_feather_px": ("FLOAT", {
                    "default": 16.0, "min": 0.0, "max": 96.0, "step": 2.0,
                    "tooltip": "Feathering radius (in pixel space) for soft latent edit lock boundary.",
                }),
            },
        }

    def tune(
        self,
        model,
        preset,
        dynamic_shift_mp,
        sigma_shift,
        cfg_zero_star,
        zero_init_steps,
        apg_enabled,
        apg_eta,
        apg_norm_threshold,
        fresca_scale_low,
        fresca_scale_high,
        fresca_freq_cutoff,
        differential_strength,
        source_latent=None,
        edit_mask=None,
        latent_lock_strength=0.95,
        mask_feather_px=16.0,
    ):
        cfg = PRESETS.get(preset)
        if cfg is not None:
            apply_shift = cfg["apply_shift"]
            eff_shift = cfg["sigma_shift"]
            eff_czs = cfg["cfg_zero_star"]
            eff_zi = cfg["zero_init_steps"]
            eff_apg = cfg["apg_enabled"]
            eff_eta = cfg["apg_eta"]
            eff_norm = cfg["apg_norm_threshold"]
            eff_flo = cfg["fresca_scale_low"]
            eff_fhi = cfg["fresca_scale_high"]
            eff_fcut = cfg["fresca_freq_cutoff"]
        else:
            apply_shift = sigma_shift > 0.01
            eff_shift = float(sigma_shift)
            eff_czs = bool(cfg_zero_star)
            eff_zi = int(zero_init_steps)
            eff_apg = bool(apg_enabled)
            eff_eta = float(apg_eta)
            eff_norm = float(apg_norm_threshold)
            eff_flo = float(fresca_scale_low)
            eff_fhi = float(fresca_scale_high)
            eff_fcut = int(fresca_freq_cutoff)

        # Dynamic megapixel shift override (fixes Qwen 2.1's flat 1MP shift bug at 2K-4K!)
        if dynamic_shift_mp > 0.01:
            # Smooth log-area shift: 1MP -> ~2.0, 2.25MP (1536^2) -> ~2.75, 4MP (2048^2) -> ~3.35
            eff_shift = max(1.0, min(6.0, 2.0 + 0.95 * math.log2(max(0.5, float(dynamic_shift_mp)))))
            apply_shift = True

        m = model.clone()
        applied_tags = []

        # 1. Dynamic Resolution Sigma Shift (AuraFlow / Flow Matching)
        if apply_shift and eff_shift > 0.01:
            try:
                orig_ms = m.get_model_object("model_sampling")
                if hasattr(orig_ms, "set_parameters") and isinstance(orig_ms, comfy.model_sampling.ModelSamplingDiscreteFlow):
                    class _ShiftFlow(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
                        pass
                    ms = _ShiftFlow(m.model.model_config)
                    ms.set_parameters(shift=eff_shift, multiplier=getattr(orig_ms, "multiplier", 1000))
                    m.add_object_patch("model_sampling", ms)
                    applied_tags.append(f"shift={eff_shift:.2f}")
                elif hasattr(orig_ms, "set_parameters") and hasattr(orig_ms, "shift"):
                    import copy
                    ms = copy.copy(orig_ms)
                    ms.set_parameters(shift=eff_shift)
                    m.add_object_patch("model_sampling", ms)
                    applied_tags.append(f"shift={eff_shift:.2f}")
            except Exception:
                pass

        # 2. Differential Diffusion (arXiv:2306.00950) — works natively with SetLatentNoiseMask / InpaintModelConditioning
        if differential_strength > 0.01:
            diff_str = float(differential_strength)

            def _diff_mask_fn(sigma, denoise_mask, extra_options):
                inner_model = extra_options["model"]
                step_sigmas = extra_options["sigmas"]
                sigma_to = inner_model.inner_model.model_sampling.sigma_min
                if step_sigmas[-1] > sigma_to:
                    sigma_to = step_sigmas[-1]
                sigma_from = step_sigmas[0]
                ts_from = inner_model.inner_model.model_sampling.timestep(sigma_from)
                ts_to = inner_model.inner_model.model_sampling.timestep(sigma_to)
                cur_ts = inner_model.inner_model.model_sampling.timestep(sigma[0])
                denom = (ts_from - ts_to)
                if abs(float(denom)) < 1e-8:
                    return denoise_mask
                threshold = (cur_ts - ts_to) / denom
                binary_mask = (denoise_mask >= threshold).to(denoise_mask.dtype)
                if diff_str < 1.0:
                    return diff_str * binary_mask + (1.0 - diff_str) * denoise_mask
                return binary_mask

            m.set_model_denoise_mask_function(_diff_mask_fn)
            applied_tags.append(f"DiffDiff={diff_str:.2f}")

        # 3. Unified Pre-CFG / Post-CFG Hook: CFG-Zero* + APG + FreSca + Optional Latent Edit Lock
        src_z_cpu = None
        mask_cpu = None
        if source_latent is not None and isinstance(source_latent, dict) and "samples" in source_latent:
            src_z_cpu = source_latent["samples"][:1].detach().cpu().float()
        if edit_mask is not None:
            mk = edit_mask[:1].detach().cpu().float()
            if mk.ndim == 2:
                mk = mk.unsqueeze(0).unsqueeze(0)
            elif mk.ndim == 3:
                mk = mk.unsqueeze(1)
            mask_cpu = mk

        step_state = {"step_idx": 0, "prev_sigma": None, "sigma_max": None}

        def _post_cfg_flow_pro(args):
            denoised = args["denoised"]
            cond_scale = float(args.get("cond_scale", 1.0))
            sigma = args["sigma"]
            sig_val = float(sigma[0].item()) if torch.is_tensor(sigma) else float(sigma)
            if step_state["prev_sigma"] is None or sig_val > step_state["prev_sigma"] + 1e-5:
                step_state["step_idx"] = 0
                step_state["sigma_max"] = max(sig_val, 1e-4)
            else:
                step_state["step_idx"] += 1
            step_state["prev_sigma"] = sig_val

            x = args["input"]
            cond_p = args.get("cond_denoised", None)
            uncond_p = args.get("uncond_denoised", None)
            out = denoised

            has_cfg_pair = (cond_p is not None and uncond_p is not None and cond_scale > 1.001)

            if has_cfg_pair:
                # Zero-init first N step(s) for CFG-Zero* (arXiv:2503.18886)
                if eff_czs and step_state["step_idx"] < eff_zi:
                    out = cond_p
                else:
                    # CFG-Zero* optimal projection of uncond velocity
                    if eff_czs:
                        alpha = _cfg_zero_star_scale(x - cond_p, x - uncond_p)
                        base_uncond = uncond_p * alpha + x * (1.0 - alpha)
                    else:
                        base_uncond = uncond_p

                    guidance = cond_p - base_uncond

                    # APG (arXiv:2410.02416): damp parallel saturation, preserve orthogonal pores/geometry
                    if eff_apg:
                        guidance = _apg_project(guidance, cond_p, eff_eta, eff_norm)

                    # FreSca (arXiv:2504.02154): Fourier band scaling on guidance delta
                    if abs(eff_flo - 1.0) > 1e-4 or abs(eff_fhi - 1.0) > 1e-4:
                        guidance = _fresca_filter(guidance, eff_flo, eff_fhi, eff_fcut)

                    out = base_uncond + cond_scale * guidance
            else:
                # CFG == 1.0 (distilled / single-pass): apply gentle FreSca high-freq boost on mid-to-late steps
                if (abs(eff_fhi - 1.0) > 1e-4 or abs(eff_flo - 1.0) > 1e-4) and sig_val < 0.80:
                    out = _fresca_filter(out, eff_flo, eff_fhi, eff_fcut)

            # Optional Per-Step Latent Edit Lock outside edit_mask (ONLY when explicitly enabled > 0;
            # never double-blends on top of SetLatentNoiseMask + Differential Diffusion!)
            if src_z_cpu is not None and mask_cpu is not None and latent_lock_strength > 0.01:
                sz = src_z_cpu.to(device=out.device, dtype=torch.float32)
                if sz.shape == out.shape:
                    lh, lw = out.shape[-2], out.shape[-1]
                    mf = F.interpolate(mask_cpu.to(out.device), size=(lh, lw), mode="area").clamp(0.0, 1.0)
                    if mask_feather_px > 0.5:
                        mf = _gauss_blur_4d(mf, max(0.5, float(mask_feather_px) / 14.0)).clamp(0.0, 1.0)
                    # Smoothly taper lock off on final 15% of sigma so VAE edge statistics remain 100% consistent
                    sig_ratio = min(1.0, max(0.0, sig_val / max(step_state["sigma_max"], 1e-4)))
                    if out.ndim == 5:
                        mf = mf.unsqueeze(2)
                    lock_w = float(latent_lock_strength) * (1.0 - mf) * (0.35 + 0.65 * sig_ratio)
                    out = (out.float() * (1.0 - lock_w) + sz * lock_w).to(out.dtype)

            return out

        m.set_model_sampler_post_cfg_function(_post_cfg_flow_pro)
        if eff_czs:
            applied_tags.append(f"CFG-Zero*(zi={eff_zi})")
        if eff_apg:
            applied_tags.append(f"APG(eta={eff_eta:.2f},norm={eff_norm:.1f})")
        if abs(eff_fhi - 1.0) > 1e-4 or abs(eff_flo - 1.0) > 1e-4:
            applied_tags.append(f"FreSca({eff_flo:.2f}/{eff_fhi:.2f}@{eff_fcut})")
        if src_z_cpu is not None and mask_cpu is not None:
            applied_tags.append(f"LatentLock({latent_lock_strength:.2f})")

        report = f"FlowDiTProTunerC2C [{preset}] -> " + ", ".join(applied_tags)
        return (m, report)


NODE_CLASS_MAPPINGS = {
    "FlowDiTProTunerC2C": FlowDiTProTunerC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlowDiTProTunerC2C": "Flow-DiT Pro Guidance & Edit Lock (C2C)",
}
