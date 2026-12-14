"""C2C Frequency-Energy CFG (experimental) - ledger L9.422, owner Q1 2026-12-03.

A model-agnostic MODEL patch that replaces ComfyUI's CFG combine with a frequency-decoupled, optionally
energy-preserving one. Self-contained (torch only) on purpose: WanNodeExperiments loads this file to register
its WNE_FreqEnergyCFG alias without a hard dependency on this pack.

Prediction space: the hook is ``sampler_post_cfg_function``, which receives ``cond_denoised`` and
``uncond_denoised`` - the x0 (denoised) predictions core has already converted from the model's native output
(eps for SD-style models, v / flow velocity for Wan, H3 and LTX via ``model_sampling.calculate_denoised``).
All maths below runs in x0 space, the space Frequency-Decoupled Guidance is defined in (arXiv 2506.19713,
Appendix D). For flow models x0 = x_t - sigma * v, so the guidance delta cond - uncond equals -sigma times the
velocity delta: the band split and band weights are therefore identical in v space and x0 space (linear, the
same scalar on both branches). Energy preservation is NOT space-invariant (x0 contains x_t); it is applied to
the x0 prediction, a choice the EP-CFG paper (arXiv 2412.09966) leaves open.

Maths (delta = cond - uncond, w = cond_scale, all per sample):
  1. optional temporal smoothing of delta along frames (5D latents only), Gaussian sigma_t.
  2. low = G_sigma * delta (spatial Gaussian, reflect-padded conv, or the same Gaussian as an FFT transfer
     function); high = delta - low  (so low + high == delta exactly - FDG eq. 5-6 with a one-level
     Laplacian split, psi linear and invertible).
  3. LF-CFG (arXiv 2506.21452, eq. 4-9): per spatial location r = ||low_t - low_{t-1}||_2 over channels for the
     cond and uncond low bands separately, threshold gamma = mean(r) + std(r), mask m = r < gamma ("redundant"),
     masked low-band contributions scaled by rho:  low' = rho*(m_c*low_c - m_u*low_u) + (1-m_c)*low_c -
     (1-m_u)*low_u.  The first step of a run has no previous step and uses low' = low (paper: plain CFG).
     The paper works on v; here on x0 (equivalent up to -sigma for the delta, but the change map r compares
     x0 bands across steps). rho = 1 switches it off.
  4. guided = uncond + w * (w_low * low' + w_high * high)   (w_low = w_high = 1 -> plain CFG; FDG uses
     absolute band scales, we use multipliers of the sampler's CFG so the sampler's cfg keeps its meaning).
  5. EP-CFG eq. 2: guided *= sqrt(E_cond / E_guided), E = sum x^2, either over the whole sample ("global",
     as in the paper) or per channel ("per_channel", our extension; C read at runtime: 16 Wan/LTX, 24 H3...).
     Robust variant eq. 3: only entries whose x^2 lies between its 45th and 55th percentile count.
     energy_strength blends rescaled and unrescaled (1 = the paper's form).

Multi-latent (core NestedTensor, e.g. LTX-AV video+audio): only tensors[0] (video) is guided this way; the
other parts keep core's plain CFG result untouched.

Status: IMPLEMENTED + UNIT TESTED on stubs. No real-model A/B has been run: judge it with the A/B metric lab.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

CATEGORY = "Code2Collapse/Sampling"
BAND_SPLITS = ["gaussian", "fft"]
ENERGY_MODES = ["off", "global", "per_channel"]


# --------------------------------------------------------------------------- helpers
def _is_nested(x) -> bool:
    return hasattr(x, "tensors") and isinstance(getattr(x, "tensors", None), list)


def _gauss_kernel(sigma: float, device, dtype) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    t = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def _blur_1d(x: torch.Tensor, dim: int, sigma: float) -> torch.Tensor:
    """Gaussian blur of ``x`` along ``dim`` (reflect padding, clamped to the axis length)."""
    n = x.shape[dim]
    if sigma <= 0 or n < 2:
        return x
    k = _gauss_kernel(sigma, x.device, torch.float32)
    radius = (k.numel() - 1) // 2
    xm = x.movedim(dim, -1)
    shp = xm.shape
    flat = xm.reshape(-1, 1, n).float()
    pad = min(radius, n - 1)
    if pad < radius:  # reflect cannot exceed n-1: shrink the kernel symmetrically
        k = k[radius - pad: radius + pad + 1]
        k = k / k.sum()
    flat = F.pad(flat, (pad, pad), mode="reflect")
    out = F.conv1d(flat, k.view(1, 1, -1))
    return out.reshape(shp).to(x.dtype).movedim(-1, dim)


def lowpass_spatial(x: torch.Tensor, sigma: float, method: str = "gaussian") -> torch.Tensor:
    """Spatial low band over the last two axes (H, W) of a 4D/5D latent."""
    if sigma <= 0:
        return torch.zeros_like(x)
    if method == "fft":
        h, w = x.shape[-2], x.shape[-1]
        fy = torch.fft.fftfreq(h, device=x.device).view(h, 1)
        fx = torch.fft.rfftfreq(w, device=x.device).view(1, -1)
        transfer = torch.exp(-2.0 * (math.pi ** 2) * (sigma ** 2) * (fy ** 2 + fx ** 2))  # Gaussian blur, circular
        spec = torch.fft.rfft2(x.float())
        return torch.fft.irfft2(spec * transfer, s=(h, w)).to(x.dtype)
    if method != "gaussian":
        raise ValueError(f"band_split must be one of {BAND_SPLITS}, got {method!r}")
    return _blur_1d(_blur_1d(x, -1, sigma), -2, sigma)


def split_bands(delta: torch.Tensor, sigma: float, method: str = "gaussian"):
    low = lowpass_spatial(delta, sigma, method)
    return low, delta - low


def smooth_temporal(x: torch.Tensor, sigma_t: float) -> torch.Tensor:
    """Gaussian along the frame axis of a 5D [B, C, T, H, W] latent; other ranks pass through."""
    if sigma_t <= 0 or x.ndim != 5:
        return x
    return _blur_1d(x, 2, sigma_t)


def _energy(x: torch.Tensor, per_channel: bool, robust: bool) -> torch.Tensor:
    """Sum of squares per sample [B,1,...] or per sample+channel [B,C,1,...]; robust = EP-CFG eq. 3 (45-55 %)."""
    sq = x.float() ** 2
    lead = 2 if per_channel else 1
    flat = sq.reshape(*sq.shape[:lead], -1)
    if robust:
        n = flat.shape[-1]
        lo_k = max(1, int(round(0.45 * n)))
        hi_k = max(lo_k, int(round(0.55 * n)))
        lo = flat.kthvalue(lo_k, dim=-1, keepdim=True).values
        hi = flat.kthvalue(hi_k, dim=-1, keepdim=True).values
        flat = flat * ((flat >= lo) & (flat <= hi))
    e = flat.sum(dim=-1)
    return e.reshape(*e.shape, *([1] * (x.ndim - lead)))


def energy_preserve(guided, cond, mode: str, robust: bool = False, strength: float = 1.0):
    if mode == "off" or strength <= 0:
        return guided
    if mode not in ENERGY_MODES:
        raise ValueError(f"energy_mode must be one of {ENERGY_MODES}, got {mode!r}")
    if guided.ndim < 3:
        raise ValueError(f"energy preservation needs a [B, C, ...] latent, got shape {tuple(guided.shape)}")
    per_ch = mode == "per_channel"
    e_c = _energy(cond, per_ch, robust)
    e_g = _energy(guided, per_ch, robust)
    scale = torch.sqrt(e_c / e_g.clamp_min(1e-12))
    scale = torch.where(e_g > 1e-12, scale, torch.ones_like(scale))
    rescaled = guided * scale.to(guided.dtype)
    return rescaled if strength >= 1 else strength * rescaled + (1.0 - strength) * guided


def drift_clamp(guided, ref, k: float):
    """EXPERIMENTAL latent drift clamp (L9.430, owner Q2): per sample and channel, shift ``guided`` so its mean
    stays within ``k`` standard deviations of the cond prediction's mean. k <= 0 = off (returned unchanged)."""
    if k <= 0 or guided.ndim < 3:
        return guided
    g = guided.float()
    c = ref.float()
    dims = list(range(2, g.ndim))
    mg = g.mean(dim=dims, keepdim=True)
    mc = c.mean(dim=dims, keepdim=True)
    lim = k * c.std(dim=dims, keepdim=True)
    shift = torch.maximum(torch.minimum(mg - mc, lim), -lim) - (mg - mc)
    return (g + shift).to(guided.dtype)


def _change_mask(cur: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """LF-CFG eq. 4-6: 1 where the low band changed little since the previous step (r < mean + std)."""
    r = torch.linalg.vector_norm((cur - prev).float(), dim=1, keepdim=True)  # over channels
    dims = list(range(1, r.ndim))
    gamma = r.mean(dim=dims, keepdim=True) + r.std(dim=dims, keepdim=True)
    return (r < gamma).to(cur.dtype)


class _LFState:
    """Previous-step cond/uncond low bands; reset when sigma rises (a new sampling run)."""

    def __init__(self):
        self.sigma = None
        self.prev = None  # (low_c, low_u)

    def step(self, sigma):
        try:
            s = float(sigma.flatten()[0]) if torch.is_tensor(sigma) else float(sigma)
        except Exception:  # noqa: BLE001
            s = None
        if s is None or self.sigma is None or s > self.sigma + 1e-9:
            self.prev = None
        self.sigma = s


def guide_video(cond, uncond, scale, *, w_low=1.0, w_high=1.0, sigma=2.0, band_split="gaussian",
                temporal_sigma=0.0, lf_rho=1.0, energy_mode="off", energy_robust=False, energy_strength=1.0,
                state: _LFState | None = None, drift_k=0.0):
    """The guided x0 for one plain (non-nested) latent. Pure function apart from ``state``."""
    delta = smooth_temporal(cond - uncond, temporal_sigma)
    low, high = split_bands(delta, sigma, band_split)
    if lf_rho != 1.0 and state is not None:
        low_c = lowpass_spatial(smooth_temporal(cond, temporal_sigma), sigma, band_split)
        low_u = lowpass_spatial(smooth_temporal(uncond, temporal_sigma), sigma, band_split)
        prev = state.prev
        if prev is not None and prev[0].shape == low_c.shape:
            m_c = _change_mask(low_c, prev[0])
            m_u = _change_mask(low_u, prev[1])
            low = lf_rho * (m_c * low_c - m_u * low_u) + (1 - m_c) * low_c - (1 - m_u) * low_u
        state.prev = (low_c.detach(), low_u.detach())
    guided = uncond + scale * (w_low * low + w_high * high)
    guided = energy_preserve(guided, cond, energy_mode, energy_robust, energy_strength)
    return drift_clamp(guided, cond, drift_k)


def is_identity(w_low, w_high, temporal_sigma, lf_rho, energy_mode, energy_strength, drift_k=0.0) -> bool:
    return (drift_k <= 0.0 and w_low == 1.0 and w_high == 1.0 and temporal_sigma == 0.0 and lf_rho == 1.0
            and (energy_mode == "off" or energy_strength == 0.0))


def make_post_cfg(**cfg):
    """Build the sampler_post_cfg_function; exposed for tests."""
    state = _LFState()
    identity = is_identity(cfg["w_low"], cfg["w_high"], cfg["temporal_sigma"], cfg["lf_rho"],
                           cfg["energy_mode"], cfg["energy_strength"], cfg.get("drift_k", 0.0))

    def post_cfg(args):
        denoised = args["denoised"]
        if identity:
            return denoised
        scale = float(args["cond_scale"])
        if math.isclose(scale, 1.0):
            return denoised  # core skipped the uncond pass: nothing to guide (WNE L9.123 N6 lesson)
        state.step(args.get("sigma"))
        cond, uncond = args["cond_denoised"], args["uncond_denoised"]
        if _is_nested(cond):
            if not _is_nested(uncond) or not _is_nested(denoised):
                return denoised
            video = guide_video(cond.tensors[0], uncond.tensors[0], scale, state=state, **cfg)
            out = type(denoised)([video] + list(denoised.tensors[1:]))
            return out
        if not torch.is_tensor(cond) or cond.ndim < 3:
            return denoised
        return guide_video(cond, uncond, scale, state=state, **cfg)

    return post_cfg


# --------------------------------------------------------------------------- node
class C2C_FreqEnergyCFG:
    DESCRIPTION = (
        "EXPERIMENTAL. Changes how the sampler mixes the prompt (cond) and negative (uncond) predictions. The "
        "difference between them is split into broad shapes (low frequencies) and fine detail (high "
        "frequencies), each pushed by its own amount; optionally the broad part that barely changes between "
        "steps is turned down (LF-CFG), and the result's energy is matched to the prompt prediction, overall or "
        "per latent channel (EP-CFG), to curb oversaturation at high CFG. Works on any native-sampler model "
        "(SD/SDXL/Flux/Wan/H3/LTX); on video+audio latents only the video part is changed. With the defaults it "
        "is exactly plain CFG. Benefit is NOT proven: compare against plain CFG with the A/B metric lab before "
        "relying on it. Papers: FDG 2506.19713, LF-CFG 2506.21452, EP-CFG 2412.09966."
    )
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("A copy of the model with the frequency/energy CFG patch; connect it to a native sampler.",)
    FUNCTION = "patch"
    CATEGORY = CATEGORY
    EXPERIMENTAL = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The diffusion model to patch (any model run by a native ComfyUI sampler)."}),
                "w_low": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01,
                                    "tooltip": "Multiplier on the sampler's CFG for broad shapes and colour. Below 1 "
                                               "calms oversaturation; 1 = plain CFG."}),
                "w_high": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01,
                                     "tooltip": "Multiplier on the sampler's CFG for fine detail. Above 1 sharpens "
                                                "prompt detail; 1 = plain CFG."}),
                "band_sigma": ("FLOAT", {"default": 2.0, "min": 0.25, "max": 32.0, "step": 0.25,
                                         "tooltip": "Where broad ends and fine begins, as a blur radius in latent "
                                                    "pixels. Larger = more counts as broad."}),
                "band_split": (BAND_SPLITS, {"default": "gaussian",
                                             "tooltip": "gaussian: blur with mirrored edges. fft: the same blur in "
                                                        "the frequency domain (edges wrap around)."}),
                "temporal_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 8.0, "step": 0.1,
                                             "tooltip": "Video only: smooth the guidance across frames by this many "
                                                        "frames to reduce flicker. 0 = off."}),
                "lf_rho": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                     "tooltip": "LF-CFG: weight for broad areas that barely changed since the last "
                                                "step (paper: 0.5). 1 = off."}),
                "energy_mode": (ENERGY_MODES, {"default": "off",
                                               "tooltip": "Match the result's energy to the prompt prediction: over "
                                                          "the whole latent (paper), per channel, or off."}),
                "energy_robust": ("BOOLEAN", {"default": False,
                                              "tooltip": "Measure energy only on mid-range values (45-55 %), the "
                                                         "paper's fix for speckles in flat areas."}),
                "energy_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                              "tooltip": "How much of the energy match to apply. 1 = the paper's form."}),
            },
            "optional": {
                "drift_clamp": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 8.0, "step": 0.05,
                                          "tooltip": "EXPERIMENTAL latent drift clamp: keep each latent channel's "
                                                     "average within this many standard deviations of the prompt "
                                                     "prediction's average, to curb colour/brightness drift at high "
                                                     "CFG. 0 = off (exactly the previous behaviour). Benefit not "
                                                     "proven; A/B it first."}),
            },
        }

    def patch(self, model, w_low, w_high, band_sigma, band_split, temporal_sigma, lf_rho, energy_mode,
              energy_robust, energy_strength, drift_clamp=0.0):
        if band_split not in BAND_SPLITS:
            raise ValueError(f"C2C Frequency-Energy CFG: band_split must be one of {BAND_SPLITS}, got {band_split!r}.")
        if energy_mode not in ENERGY_MODES:
            raise ValueError(f"C2C Frequency-Energy CFG: energy_mode must be one of {ENERGY_MODES}, got {energy_mode!r}.")
        if not hasattr(model, "set_model_sampler_post_cfg_function"):
            raise TypeError("C2C Frequency-Energy CFG needs a native ComfyUI MODEL (a ModelPatcher); this input "
                            "cannot take a CFG patch. Connect the output of a core model loader.")
        m = model.clone()
        m.set_model_sampler_post_cfg_function(make_post_cfg(
            w_low=float(w_low), w_high=float(w_high), sigma=float(band_sigma), band_split=band_split,
            temporal_sigma=float(temporal_sigma), lf_rho=float(lf_rho), energy_mode=energy_mode,
            energy_robust=bool(energy_robust), energy_strength=float(energy_strength), drift_k=float(drift_clamp)))
        return (m,)


NODE_CLASS_MAPPINGS = {"C2C_FreqEnergyCFG": C2C_FreqEnergyCFG}
NODE_DISPLAY_NAME_MAPPINGS = {"C2C_FreqEnergyCFG": "C2C Frequency-Energy CFG (experimental)"}
