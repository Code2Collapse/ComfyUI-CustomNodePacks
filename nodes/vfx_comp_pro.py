"""
VFX Compositing, Alpha Edge/Despill & Optical Lens Suite (C2C Pro) — 32-bit Float GPU, HDR-Safe.

Closes the highest-impact production VFX gaps vs NKD Basic/VFX Tools & Comfy-Pro-Alpha-Generator
with pure 32-bit float GPU execution, video-batch [B, H, W, 3] support, and protect_mask safety:
  1. VFXMergeProC2C         ("VFX Merge / Blend Pro (Nuke/NKD/C2C)")
  2. AlphaDespillEdgeProC2C ("Alpha Despill & Edge Extend Pro (C2C)")
  3. OpticalLensDistortC2C  ("Optical Lens Distort / Undistort (C2C)")
  4. OpticalDefocusProC2C   ("Optical Bokeh / Depth Defocus Pro (C2C)")
"""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from ._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import logging
import math
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

try:
    import c2c_rust_core as _c2c_rs
    _HAS_C2C_RUST = True
except Exception:
    _c2c_rs = None
    _HAS_C2C_RUST = False

try:
    from comfy import model_management as _mm
except Exception:
    _mm = None


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731

def _interrupt_check() -> None:
    """L9.607 X14: ComfyUI's cancel, checked once per chunk / frame (no-op outside ComfyUI)."""
    try:
        import comfy.model_management as mm
    except Exception:  # noqa: BLE001 - outside ComfyUI (tests / tools)
        return
    mm.throw_exception_if_processing_interrupted()


def _dev() -> torch.device:
    if _mm is not None:
        try:
            return _mm.get_torch_device()
        except Exception:
            pass
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _match_batch(x: torch.Tensor, b: int) -> torch.Tensor:
    if int(x.shape[0]) == b:
        return x
    if int(x.shape[0]) == 1:
        return x.expand(b, *x.shape[1:])
    if int(x.shape[0]) > b:
        return x[:b]
    pad = x[-1:].expand(b - int(x.shape[0]), *x.shape[1:])
    return torch.cat([x, pad], dim=0)


def _align_mask(mask: Optional[torch.Tensor], b: int, h: int, w: int, dev: torch.device) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    m = mask.detach().to(device=dev, dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 4:
        m = m[..., 0] if m.shape[-1] in (1, 3, 4) else m[:, 0]
    m = _match_batch(m, b)
    if int(m.shape[1]) != h or int(m.shape[2]) != w:
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
    return m.clamp(0.0, 1.0).unsqueeze(-1)


_LOG = logging.getLogger("c2c.vfx_comp")


def _say(node: str, unique_id, text: str, warn: bool = False) -> None:
    """One plain sentence about the run: to the log, and to the page as event ``c2c.node_note`` (these nodes have no
    text output)."""
    (_LOG.warning if warn else _LOG.info)("[%s] %s", node, text)
    if unique_id is None:
        return
    try:
        from server import PromptServer
        PromptServer.instance.send_sync("c2c.node_note", {
            "node": str(unique_id), "text": text, "level": "warn" if warn else "info"})
    except Exception:  # noqa: BLE001 - no server (tests, tools): the log line is enough
        pass


def _srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    """sRGB curve, continued above 1 and mirrored below 0."""
    a = x.abs()
    return torch.sign(x) * torch.where(a <= 0.04045, a / 12.92, ((a.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    a = x.abs()
    return torch.sign(x) * torch.where(a <= 0.0031308, a * 12.92, 1.055 * a.clamp(min=0.0031308) ** (1.0 / 2.4) - 0.055)


def _premult_srgb_to_linear(A: torch.Tensor, aA: torch.Tensor) -> torch.Tensor:
    """Premultiplied sRGB colour -> premultiplied linear colour: un-premultiply, decode, premultiply.

    Colour brighter than its alpha (glow, fire: alpha near 0) cannot go that way, because A / alpha explodes. There the
    part above the alpha is decoded as added light. Both rules meet at A = alpha, and give decode(A) at alpha 1.
    """
    a = A.abs()
    body = aA * _srgb_to_linear((a / aA.clamp(min=1e-5)).clamp(max=1.0))
    glow = aA + _srgb_to_linear(a) - _srgb_to_linear(aA)
    return torch.sign(A) * torch.where(a <= aA, body, glow)


# ── 1. VFXMergeProC2C (18 Nuke / Porter-Duff 32-bit float blend modes) ────────────────────────

MERGE_OPS = [
    "over", "under", "plus", "minus", "multiply", "screen", "divide",
    "max", "min", "difference", "average", "overlay", "soft_light",
    "hard_light", "color_dodge", "color_burn", "stencil", "mask",
]


class VFXMergeProC2C:
    CATEGORY = "C2C/Compositing"
    DESCRIPTION = "Combines a foreground and a background with Nuke's Merge operations in float precision."
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "background_B": ("IMAGE", {"tooltip": "Base plate (B pipe in Nuke)."}),
                "foreground_A": ("IMAGE", {"tooltip": "Foreground element (A pipe in Nuke)."}),
                "operation": (MERGE_OPS, {"default": "over",
                    "tooltip": "How the foreground is combined with the background, with the names Nuke's Merge "
                               "uses."}),
                "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Mixes the merged result with the background. 0 = background only, 1 = the full "
                               "merge."}),
                "fg_premultiplied": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "True if foreground_A is already premultiplied by alpha_A (Nuke 'over' uses A + B*(1-a)).",
                }),
                "preserve_hdr": ("BOOLEAN", {"default": True,
                    "tooltip": "On: values above 1 are kept. Off: the result is limited to 0..1."}),
            },
            "optional": {
                "alpha_A": ("MASK", {"tooltip": "Foreground matte (defaults to 1.0 if omitted)."}),
                "mask": ("MASK", {"tooltip": "Merge only inside mask."}),
                "protect_mask": ("MASK", {"tooltip": "Protected regions kept 100% locked to background_B."}),
                "edge_light_wrap": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Nuke-style interactive background bounce light-wrap spilling across the foreground matte edge.",
                }),
                "light_wrap_radius_px": ("FLOAT", {
                    "default": 16.0, "min": 2.0, "max": 96.0, "step": 2.0,
                    "tooltip": "Blur spread radius (px) for edge_light_wrap.",
                }),
                # L9.700: appended last, so saved widget values keep their places
                "negative_values": (["cut", "keep"], {"default": "cut",
                    "tooltip": "What happens to values below 0 in the merged area. cut = they become 0, as before. "
                               "keep = they stay, as in Nuke; use it for linear plates, where dark noise and "
                               "colours outside the gamut are below 0."}),
                "merge_space": (["as given", "linear light (sRGB in and out)"], {"default": "as given",
                    "tooltip": "as given = the numbers are merged as they come, as before; right for linear plates. "
                               "linear light = for ordinary display (sRGB) pictures: both are made linear, merged, "
                               "and turned back to sRGB, so soft edges are not too dark."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def execute(
        self,
        background_B: torch.Tensor,
        foreground_A: torch.Tensor,
        operation: str = "over",
        mix: float = 1.0,
        fg_premultiplied: bool = False,
        preserve_hdr: bool = True,
        alpha_A: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        protect_mask: Optional[torch.Tensor] = None,
        edge_light_wrap: float = 0.0,
        light_wrap_radius_px: float = 16.0,
        negative_values: str = "cut",
        merge_space: str = "as given",
        unique_id=None,
    ):
        keep_neg = str(negative_values) == "keep"
        linear = str(merge_space).startswith("linear light")
        n_low = n_high = 0
        dev = _dev()
        b = max(int(background_B.shape[0]), int(foreground_A.shape[0]))
        h, w = int(background_B.shape[1]), int(background_B.shape[2])
        out_chunks: List[torch.Tensor] = []

        for s in range(0, b, 16):
            _ic_check()  # L9.525: Stop button
            e = min(b, s + 16)
            bs = e - s
            B = _match_batch(background_B[..., :3], b)[s:e].detach().to(dev, dtype=torch.float32)
            A = _match_batch(foreground_A[..., :3], b)[s:e].detach().to(dev, dtype=torch.float32)
            if int(A.shape[1]) != h or int(A.shape[2]) != w:
                A = F.interpolate(A.movedim(-1, 1), size=(h, w), mode="bicubic", align_corners=False).movedim(1, -1)

            a_sl = _match_batch(alpha_A, b)[s:e] if (alpha_A is not None and alpha_A.ndim >= 3) else alpha_A
            aA = _align_mask(a_sl, bs, h, w, dev)
            if aA is None:
                aA = torch.ones((bs, h, w, 1), device=dev, dtype=torch.float32)

            B_in = B
            if linear:
                A = _premult_srgb_to_linear(A, aA) if fg_premultiplied else _srgb_to_linear(A)
                B = _srgb_to_linear(B)

            A_straight = A / aA.clamp(min=1e-5) if fg_premultiplied else A
            A_premult = A if fg_premultiplied else A * aA

            if operation == "over":
                res = A_premult + B * (1.0 - aA)
            elif operation == "under":
                # Nuke: A(1-b) + B, b = the BACKGROUND's alpha (L9.657: it used A's). A background without an alpha
                # channel is opaque, so A stays hidden behind it.
                aB = (_match_batch(background_B[..., 3:4], b)[s:e].detach().to(dev, dtype=torch.float32).clamp(0.0, 1.0)
                      if int(background_B.shape[-1]) >= 4 else torch.ones_like(aA))
                res = B + A_premult * (1.0 - aB)
            elif operation == "plus":
                res = B + A_premult
            elif operation == "minus":
                res = B - A_premult
            elif operation == "multiply":
                res = B * (1.0 - aA) + (A_straight * B) * aA
            elif operation == "screen":
                # Nuke: A + B - AB where both are in 0..1, else the larger (L9.657: HDR was clipped to 1)
                scr = 1.0 - (1.0 - A_straight.clamp(0.0, 1.0)) * (1.0 - B.clamp(0.0, 1.0))
                unit = (A_straight >= 0.0) & (A_straight <= 1.0) & (B >= 0.0) & (B <= 1.0)
                scr = torch.where(unit, scr, torch.maximum(A_straight, B))
                res = B * (1.0 - aA) + scr * aA
            elif operation == "divide":
                res = B * (1.0 - aA) + (B / A_straight.clamp(min=1e-5)) * aA
            elif operation == "max":
                res = torch.maximum(B, A_premult)
            elif operation == "min":
                res = B * (1.0 - aA) + torch.minimum(B, A_straight) * aA
            elif operation == "difference":
                res = B * (1.0 - aA) + (B - A_straight).abs() * aA
            elif operation == "average":
                res = B * (1.0 - aA) + 0.5 * (A_straight + B) * aA
            elif operation == "overlay":
                ov = torch.where(B < 0.5, 2.0 * A_straight * B, 1.0 - 2.0 * (1.0 - A_straight) * (1.0 - B))
                res = B * (1.0 - aA) + ov * aA
            elif operation == "soft_light":
                sl = (1.0 - 2.0 * A_straight) * (B * B) + 2.0 * A_straight * B
                res = B * (1.0 - aA) + sl * aA
            elif operation == "hard_light":
                hl = torch.where(A_straight < 0.5, 2.0 * A_straight * B, 1.0 - 2.0 * (1.0 - A_straight) * (1.0 - B))
                res = B * (1.0 - aA) + hl * aA
            elif operation == "color_dodge":
                cd = B / (1.0 - A_straight.clamp(0.0, 0.9999))
                res = B * (1.0 - aA) + cd * aA
            elif operation == "color_burn":
                cb = 1.0 - (1.0 - B) / A_straight.clamp(min=1e-4)
                res = B * (1.0 - aA) + cb * aA
            elif operation == "stencil":
                res = B * (1.0 - aA)
            elif operation == "mask":
                res = B * aA
            else:
                res = A_premult + B * (1.0 - aA)

            raw = res
            if not preserve_hdr:
                res = res.clamp(max=1.0) if keep_neg else res.clamp(0.0, 1.0)
            elif not keep_neg:
                res = res.clamp(min=0.0)

            wt = torch.full((bs, h, w, 1), float(max(0.0, min(1.0, mix))), device=dev, dtype=torch.float32)
            m_sl = _match_batch(mask, b)[s:e] if (mask is not None and mask.ndim >= 3) else mask
            p_sl = _match_batch(protect_mask, b)[s:e] if (protect_mask is not None and protect_mask.ndim >= 3) else protect_mask
            m_in = _align_mask(m_sl, bs, h, w, dev)
            if m_in is not None:
                wt = wt * m_in
            m_pr = _align_mask(p_sl, bs, h, w, dev)
            if m_pr is not None:
                wt = wt * (1.0 - m_pr)

            touched = wt[..., 0] > 0.0
            if not keep_neg:
                n_low += int(((raw < 0.0).any(-1) & touched).sum())
            if not preserve_hdr:
                n_high += int(((raw > 1.0).any(-1) & touched).sum())

            out = B * (1.0 - wt) + res * wt
            if float(edge_light_wrap) > 1e-4 and alpha_A is not None:
                rad_i = max(1, int(round(float(light_wrap_radius_px))))
                k_lw = rad_i * 2 + 1
                bg_out = (B * (1.0 - aA)).movedim(-1, 1)
                bg_blur = F.avg_pool2d(F.pad(bg_out, (rad_i, rad_i, rad_i, rad_i), mode="replicate"), k_lw, stride=1).movedim(1, -1)
                edge_b = (aA * (1.0 - aA) * 4.0).clamp(0.0, 1.0) * wt
                lw = float(edge_light_wrap)
                out = out + bg_blur * edge_b * (lw * 0.55)
                if not preserve_hdr:
                    out = out.clamp(max=1.0) if keep_neg else out.clamp(0.0, 1.0)
            if linear:
                # untouched pixels are copied: decode + encode would move them by a rounding step
                out = torch.where(wt > 0.0, _linear_to_srgb(out), B_in)
            out_chunks.append(out.cpu())

        cuts = []
        if n_low:
            cuts.append(f"{n_low} pixels below 0 were cut to 0 (negative_values = keep leaves them)")
        if n_high:
            cuts.append(f"{n_high} pixels above 1 were cut to 1 (preserve_hdr on leaves them)")
        if cuts:
            _say("VFX Merge", unique_id, "; ".join(cuts) + ".", warn=True)
        return (torch.cat(out_chunks, dim=0),)


# ── 2. AlphaDespillEdgeProC2C (32-bit float Despill + Nuke Edge Color Extend) ─────────────────

@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class AlphaDespillEdgeProC2C:
    CATEGORY = "C2C/Compositing"
    DESCRIPTION = "Removes green, blue or red screen spill and cleans the colour of the subject's edges."
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("clean_fg", "alpha", "comp_preview")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "The keyed plate."}),
                "alpha": ("MASK", {
                    "tooltip": "The matte of the subject: white = subject."}),
                "despill_mode": (["off", "green_screen", "blue_screen", "red_spill"], {"default": "green_screen",
                    "tooltip": "Colour of the screen whose spill is removed. off = no despill."}),
                "despill_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.02,
                    "tooltip": "How much of the spill is removed. 0 = none, 1 = the screen colour is limited to "
                               "the average of the other two channels."}),
                "luma_preserve": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05,
                                            "tooltip": "Restore lost luminance after despill so hair/skin edges don't darken."}),
                "edge_extend_px": ("INT", {
                    "default": 4, "min": 0, "max": 32, "step": 1,
                    "tooltip": "Nuke EdgeExtend: iteratively bleeds solid core foreground color into semi-transparent edges to kill halos.",
                }),
                "core_threshold": ("FLOAT", {"default": 0.85, "min": 0.1, "max": 0.99, "step": 0.01,
                    "tooltip": "Alpha above this counts as solid subject, whose colour is used to clean the "
                               "edges."}),
                "premult_output": ("BOOLEAN", {"default": False,
                    "tooltip": "On: the clean foreground is multiplied by the alpha. Leave off if the next node "
                               "does that."}),
            },
            "optional": {
                "background": ("IMAGE", {"tooltip": "Optional background for instant clean comp_preview output."}),
                "edge_choke_px": ("INT", {
                    "default": 0, "min": -16, "max": 16, "step": 1,
                    "tooltip": "Nuke EdgeChoke: contract (<0) or expand (>0) the alpha matte before edge extend & comp.",
                }),
                "use_rust_voronoi_extend": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Run despill + edge extend in the optional native c2c_rust_core when it is installed. "
                               "Since L9.607 the native kernel runs the same iterative edge extend as the Python path "
                               "(same result within float rounding); older native builds are ignored and the Python "
                               "path runs.",
                }),
            },
        }

    def execute(
        self,
        image: torch.Tensor,
        alpha: torch.Tensor,
        despill_mode: str = "green_screen",
        despill_strength: float = 0.85,
        luma_preserve: float = 0.75,
        edge_extend_px: int = 4,
        core_threshold: float = 0.85,
        premult_output: bool = False,
        background: Optional[torch.Tensor] = None,
        edge_choke_px: int = 0,
        use_rust_voronoi_extend: bool = True,
    ):
        dev = _dev()
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        fg_chunks, a_chunks, comp_chunks = [], [], []

        for s in range(0, b, 16):
            _interrupt_check()
            e = min(b, s + 16)
            bs = e - s
            x = image[s:e, ..., :3].detach().to(dev, dtype=torch.float32)
            a_sl = _match_batch(alpha, b)[s:e] if alpha.ndim >= 3 else alpha
            a = _align_mask(a_sl, bs, h, w, dev)
            assert a is not None

            if int(edge_choke_px) != 0:
                cr = abs(int(edge_choke_px))
                ck = 2 * cr + 1
                a_4d = a.movedim(-1, 1)
                if int(edge_choke_px) > 0:
                    a = F.max_pool2d(a_4d, ck, stride=1, padding=cr).movedim(1, -1)
                else:
                    a = (1.0 - F.max_pool2d(1.0 - a_4d, ck, stride=1, padding=cr)).movedim(1, -1)

            # Native despill + edge extend (L9.607 X10): edge_despill_extend_iter_batch_rs runs the Python algorithm
            # below step for step (same despill arithmetic, same replicate-padded 3x3 push, same reached-only band),
            # so the wheel no longer changes the render. The older single-pass Voronoi kernel
            # (edge_despill_extend_batch_rs) gave a different fringe and is not used any more: a wheel without the
            # iterative kernel takes the Python path.
            # X15: the native kernel needs 3 channels and an alpha of the same B,H,W - other shapes take Python.
            if (bool(use_rust_voronoi_extend) and _HAS_C2C_RUST
                    and hasattr(_c2c_rs, "edge_despill_extend_iter_batch_rs")
                    and x.ndim == 4 and int(x.shape[-1]) == 3 and tuple(a.shape[:3]) == tuple(x.shape[:3])):
                if despill_mode != "off" and despill_strength > 1e-4:
                    d_code = {"green_screen": 1, "blue_screen": 2}.get(despill_mode, 3)
                else:
                    d_code = 0
                x_np = np.ascontiguousarray(x.cpu().numpy(), dtype=np.float32)
                a_np = np.ascontiguousarray(a.squeeze(-1).cpu().numpy(), dtype=np.float32)
                x_rs = _c2c_rs.edge_despill_extend_iter_batch_rs(
                    x_np, a_np, int(d_code), float(despill_strength), float(luma_preserve),
                    bool(luma_preserve > 1e-4), max(0, int(edge_extend_px)), float(core_threshold),
                )
                x = torch.from_numpy(np.asarray(x_rs, dtype=np.float32)).to(dev)
            else:
                # 1. Color Despill (luma-preserving)
                if despill_mode != "off" and despill_strength > 1e-4:
                    r, g, bl = x[..., 0], x[..., 1], x[..., 2]
                    lum_before = 0.2126 * r + 0.7152 * g + 0.0722 * bl
                    if despill_mode == "green_screen":
                        limit = 0.5 * (r + bl)
                        spill = (g - limit).clamp(min=0.0) * float(despill_strength)
                        g2 = g - spill
                        desp = torch.stack((r, g2, bl), dim=-1)
                    elif despill_mode == "blue_screen":
                        limit = 0.5 * (r + g)
                        spill = (bl - limit).clamp(min=0.0) * float(despill_strength)
                        b2 = bl - spill
                        desp = torch.stack((r, g, b2), dim=-1)
                    else:
                        limit = 0.5 * (g + bl)
                        spill = (r - limit).clamp(min=0.0) * float(despill_strength)
                        r2 = r - spill
                        desp = torch.stack((r2, g, bl), dim=-1)
                    if luma_preserve > 1e-4:
                        lum_after = 0.2126 * desp[..., 0] + 0.7152 * desp[..., 1] + 0.0722 * desp[..., 2]
                        delta_l = (lum_before - lum_after).unsqueeze(-1) * float(luma_preserve)
                        desp = (desp + delta_l).clamp(min=0.0)
                    x = desp

                # 2. Nuke-style Iterative Edge Color Extend (normalized 3x3 push from solid core into fringe)
                iters = int(edge_extend_px)
                if iters > 0:
                    core_m = (a >= float(core_threshold)).float().movedim(-1, 1)  # [bs, 1, H, W]
                    rgb_w = x.movedim(-1, 1) * core_m
                    w_acc = core_m
                    k3 = torch.ones((1, 1, 3, 3), device=dev, dtype=torch.float32) / 9.0
                    k3_rgb = k3.expand(3, 1, 3, 3)
                    for _ in range(iters):
                        rgb_blur = F.conv2d(F.pad(rgb_w, (1, 1, 1, 1), mode="replicate"), k3_rgb, groups=3)
                        w_blur = F.conv2d(F.pad(w_acc, (1, 1, 1, 1), mode="replicate"), k3)
                        filled = rgb_blur / w_blur.clamp(min=1e-5)
                        has_new = (w_blur > 1e-4).float()
                        rgb_w = torch.where(w_acc > 0.5, rgb_w, filled * has_new)
                        w_acc = torch.where(w_acc > 0.5, w_acc, has_new)
                    extended = rgb_w.movedim(1, -1)
                    # X7: only pixels the extend reached take its colour; a fringe wider than edge_extend_px keeps
                    # its own colour (it was replaced by the unreached rgb_w = 0, a black halo).
                    reached = (w_acc > 0.5).float().movedim(1, -1)
                    edge_band = ((a > 1e-4) & (a < float(core_threshold))).float() * reached
                    x = x * (1.0 - edge_band) + extended * edge_band

            clean_fg = x * a if premult_output else x
            if background is not None:
                bg = _match_batch(background[..., :3], b)[s:e].detach().to(dev, dtype=torch.float32)
                if int(bg.shape[1]) != h or int(bg.shape[2]) != w:
                    bg = F.interpolate(bg.movedim(-1, 1), size=(h, w), mode="bicubic", align_corners=False).movedim(1, -1)
                comp = x * a + bg * (1.0 - a)
            else:
                comp = x * a

            fg_chunks.append(clean_fg.cpu())
            a_chunks.append(a.squeeze(-1).cpu())
            comp_chunks.append(comp.cpu())

        return (torch.cat(fg_chunks, dim=0), torch.cat(a_chunks, dim=0), torch.cat(comp_chunks, dim=0))


_LENS_MAX_STEPS = 12


def _lens_forward(x, y, k1, k2, p1, p2):
    """Brown-Conrady: where the node reads for the (height-normalised) position x, y."""
    r2 = x * x + y * y
    rad = 1.0 + k1 * r2 + k2 * (r2 * r2)
    return (x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y)


def _lens_first_fold(k1: float, k2: float) -> float:
    """r^2 where the radial curve r(1 + k1 r^2 + k2 r^4) stops growing; the picture folds over itself beyond it."""
    a, b = 5.0 * k2, 3.0 * k1                      # a t^2 + b t + 1 = 0, t = r^2
    if abs(a) < 1e-12:
        return -1.0 / b if b < 0.0 else math.inf
    disc = b * b - 4.0 * a
    if disc < 0.0:
        return math.inf
    roots = [(-b - math.sqrt(disc)) / (2.0 * a), (-b + math.sqrt(disc)) / (2.0 * a)]
    return min((t for t in roots if t > 0.0), default=math.inf)


def _lens_start(X: torch.Tensor, Y: torch.Tensor, k1: float, k2: float, fold: float):
    """First guess for _lens_inverse: the radial part alone, read backwards from a table that ends at the fold.

    Starting at (X, Y) itself is not enough: with k1 above 0 and k2 below 0 that point can lie behind the fold, and the
    steps then never come back (up to 37 % of the picture was called "no answer" although it has one)."""
    R = torch.hypot(X, Y)
    curve = lambda r: r * (1.0 + k1 * r * r + k2 * r ** 4)  # noqa: E731
    if math.isfinite(fold):
        end = math.sqrt(fold)
    else:
        end, top = 1.0, float(R.max())
        while curve(end) < top and end < 1e3:
            end *= 2.0
    s = torch.linspace(0.0, 1.0, 2048, device=X.device, dtype=X.dtype)
    r = end * (1.0 - (1.0 - s) ** 2)                # denser near the fold, where the curve is flat
    g = torch.cummax(curve(r), 0).values
    i = torch.searchsorted(g, R.contiguous()).clamp(1, len(g) - 1)
    f = ((R - g[i - 1]) / (g[i] - g[i - 1]).clamp(min=1e-12)).clamp(0.0, 1.0)
    q = (r[i - 1] + f * (r[i] - r[i - 1])) / R.clamp(min=1e-12)
    return X * q, Y * q


def _lens_inverse(X: torch.Tensor, Y: torch.Tensor, k1: float, k2: float, p1: float, p2: float, px: float):
    """Solve _lens_forward(u, v) = (X, Y) by Newton steps. ``px`` = pixels per unit. Returns u, v, solved.

    Solved = the last step was below .001 px, the equation holds within .01 px, and the point lies before the first
    fold (beyond it the lens formula has a second, wrong answer)."""
    fold = _lens_first_fold(k1, k2)
    us, vs, oks = [], [], []
    for X_, Y_ in zip(X.split(256), Y.split(256)):  # rows: a 4K frame needs about 100 MB this way, not 1.5 GB
        u, v = _lens_start(X_, Y_, k1, k2, fold)
        for _ in range(_LENS_MAX_STEPS):
            r2 = u * u + v * v
            rad = 1.0 + k1 * r2 + k2 * r2 * r2
            dr = 2.0 * k1 + 4.0 * k2 * r2
            fx, fy = _lens_forward(u, v, k1, k2, p1, p2)
            ex, ey = fx - X_, fy - Y_
            a = rad + u * u * dr + 2.0 * p1 * v + 6.0 * p2 * u
            b = u * v * dr + 2.0 * p1 * u + 2.0 * p2 * v
            d = rad + v * v * dr + 6.0 * p1 * v + 2.0 * p2 * u
            det = a * d - b * b
            du = ((d * ex - b * ey) / det).nan_to_num(0.5, 0.5, -0.5).clamp(-0.5, 0.5)
            dv = ((a * ey - b * ex) / det).nan_to_num(0.5, 0.5, -0.5).clamp(-0.5, 0.5)
            u, v = u - du, v - dv
            step = torch.hypot(du, dv) * px
            if float(step.max()) < 1e-3:
                break
        fx, fy = _lens_forward(u, v, k1, k2, p1, p2)
        us.append(u)
        vs.append(v)
        oks.append((step < 1e-3) & (torch.hypot(fx - X_, fy - Y_) * px < 1e-2) & (det > 0.0) & (u * u + v * v < fold))
    return torch.cat(us), torch.cat(vs), torch.cat(oks)


# ── 3. OpticalLensDistortC2C (32-bit float GPU Brown-Conrady Distort / Undistort) ────────────

class OpticalLensDistortC2C:
    CATEGORY = "C2C/VFX"
    DESCRIPTION = ("Adds or removes lens distortion and colour fringing, for a picture and its mask, and gives the "
                   "same warp as an ST map.")
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("image", "mask", "st_map")
    OUTPUT_TOOLTIPS = (
        "The warped picture.",
        "The mask, warped with the picture. Without a mask input it is white. With inverse_mode = exact it is black "
        "where the lens formula has no answer.",
        "The warp as an ST map (the same for every frame; one frame is enough to save): red = across, green = up or down, counted "
        "from pixel centres, 0..1 inside the picture. Save it as 32-bit float EXR; 16-bit half is too coarse. With "
        "colour fringing it holds the green channel's warp. -1 = the lens formula has no answer there.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "k1": ("FLOAT", {"default": 0.0, "min": -1.5, "max": 1.5, "step": 0.005,
                                 "tooltip": "Primary radial distortion (+ barrel, - pincushion)."}),
                "k2": ("FLOAT", {"default": 0.0, "min": -1.5, "max": 1.5, "step": 0.005,
                    "tooltip": "Second radial distortion term. It acts mostly near the picture's edges."}),
                "p1": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.002,
                                 "tooltip": "Tangential decentering X."}),
                "p2": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.002,
                                 "tooltip": "Tangential decentering Y."}),
                "scale": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.01,
                    "tooltip": "Zoom around the centre. Above 1 enlarges the picture, for example to hide empty "
                               "corners."}),
                "invert_undistort": ("BOOLEAN", {"default": False,
                                                 "tooltip": "Reverses a distortion added with the same values. How well "
                                                            "is set by inverse_mode."}),
                "border_mode": (["zeros", "border", "reflection"], {"default": "border",
                    "tooltip": "What fills areas outside the picture: zeros = black, border = the stretched "
                               "edge, reflection = a mirrored picture."}),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional mask that is distorted together with the picture."}),
                "chromatic_aberration_px": ("FLOAT", {
                    "default": 0.0, "min": -8.0, "max": 8.0, "step": 0.1,
                    "tooltip": "Cinema radial lateral chromatic aberration (shifts R outward & B inward in edge pixels).",
                }),
                # L9.700: appended last, so saved widget values keep their places
                "inverse_mode": (["sign flip", "exact"], {"default": "sign flip",
                    "tooltip": "Only used when invert_undistort is on. sign flip = the values are negated, as before; "
                               "quick but wrong by several pixels near the edges, and scale and colour fringing are "
                               "not undone. exact = the lens formula is solved for every pixel, scale and colour "
                               "fringing included. Where it has no answer the picture and the mask are black."}),
                "st_map_origin": (["top (NukeMax)", "bottom (Nuke)"], {"default": "top (NukeMax)",
                    "tooltip": "Only for the st_map output: where green starts at 0. top = for the NukeMax ST Map "
                               "node. bottom = for Nuke's STMap node."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def execute(
        self,
        image: torch.Tensor,
        k1: float = 0.0,
        k2: float = 0.0,
        p1: float = 0.0,
        p2: float = 0.0,
        scale: float = 1.0,
        invert_undistort: bool = False,
        border_mode: str = "border",
        mask: Optional[torch.Tensor] = None,
        chromatic_aberration_px: float = 0.0,
        inverse_mode: str = "sign flip",
        st_map_origin: str = "top (NukeMax)",
        unique_id=None,
    ):
        dev = _dev()
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        sgn = -1.0 if invert_undistort else 1.0
        K1, K2, P1, P2 = float(k1) * sgn, float(k2) * sgn, float(p1) * sgn, float(p2) * sgn

        ys = torch.linspace(-1.0, 1.0, h, device=dev, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, w, device=dev, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ar = w / float(h)
        xn = gx * ar / max(0.1, float(scale))
        yn = gy / max(0.1, float(scale))
        r2 = xn * xn + yn * yn
        rad = 1.0 + K1 * r2 + K2 * (r2 * r2)
        xd = xn * rad + 2.0 * P1 * xn * yn + P2 * (r2 + 2.0 * xn * xn)
        yd = yn * rad + P1 * (r2 + 2.0 * yn * yn) + 2.0 * P2 * xn * yn
        grid = torch.stack((xd / ar, yd), dim=-1).unsqueeze(0)  # [1, H, W, 2]

        has_ca = abs(float(chromatic_aberration_px)) > 1e-3
        ca = float(chromatic_aberration_px) * (2.0 / max(64.0, float(max(h, w)))) if has_ca else 0.0
        grid_r, grid_b = grid * (1.0 + ca), grid * (1.0 - ca)
        solved = None
        if invert_undistort and str(inverse_mode) == "exact":
            # The node reads at D(X / scale) * (1 +- fringe). So the way back is scale * D^-1(X / (1 +- fringe)).
            dt = torch.float32 if dev.type == "mps" else torch.float64
            X, Y = gx.to(dt) * ar, gy.to(dt)
            sc = max(0.1, float(scale))

            def back(f: float):
                _ic_check()
                u, v, ok = _lens_inverse(X / f, Y / f, float(k1), float(k2), float(p1), float(p2), h / 2.0)
                g = torch.stack((u * sc / ar, v * sc), dim=-1).to(torch.float32)
                return torch.where(ok[..., None], g, torch.zeros_like(g)).unsqueeze(0), ok

            grid, solved = back(1.0)
            if has_ca:
                grid_r, ok_r = back(1.0 + ca)
                grid_b, ok_b = back(1.0 - ca)
                solved = solved & ok_r & ok_b
            outside = solved & (grid[0].abs() > 1.0).any(-1)
            _say("Optical Lens", unique_id,
                 f"Exact inverse: {100.0 * float(solved.float().mean()):.1f} % of the picture solved"
                 f" ({100.0 * float(outside.float().mean()):.1f} % reads outside the source picture and shows"
                 f" border_mode = {border_mode}); {100.0 * float((~solved).float().mean()):.1f} % has no answer and is"
                 " black in the picture and the mask.", warn=not bool(solved.all()))

        img_chunks, m_chunks = [], []
        for s in range(0, b, 16):
            _ic_check()  # L9.525: Stop button
            e = min(b, s + 16)
            bs = e - s
            x = image[s:e, ..., :3].detach().to(dev, dtype=torch.float32).movedim(-1, 1)
            gb = grid.expand(bs, -1, -1, -1)
            if has_ca:
                gb_r = grid_r.expand(bs, -1, -1, -1)
                gb_b = grid_b.expand(bs, -1, -1, -1)
                wr = F.grid_sample(x[:, 0:1], gb_r, mode="bicubic", padding_mode=border_mode, align_corners=True)
                wg = F.grid_sample(x[:, 1:2], gb, mode="bicubic", padding_mode=border_mode, align_corners=True)
                wb = F.grid_sample(x[:, 2:3], gb_b, mode="bicubic", padding_mode=border_mode, align_corners=True)
                warped = torch.cat((wr, wg, wb), dim=1).movedim(1, -1)
            else:
                warped = F.grid_sample(x, gb, mode="bicubic", padding_mode=border_mode, align_corners=True).movedim(1, -1)
            if solved is not None:
                warped = torch.where(solved[None, ..., None], warped, torch.zeros_like(warped))
            img_chunks.append(warped.cpu())

            if mask is not None:
                m_sl = _match_batch(mask, b)[s:e] if mask.ndim >= 3 else mask
                m_t = _align_mask(m_sl, bs, h, w, dev).movedim(-1, 1)  # [bs, 1, H, W]
                mw = F.grid_sample(m_t, gb, mode="bilinear", padding_mode="zeros", align_corners=True).squeeze(1)
                if solved is not None:
                    mw = mw * solved[None]
                m_chunks.append(mw.clamp(0.0, 1.0).cpu())
            elif solved is not None:
                m_chunks.append(solved.float().cpu()[None].expand(bs, -1, -1).clone())
            else:
                m_chunks.append(torch.ones((bs, h, w), dtype=torch.float32))

        # The grid counts -1..1 from the first to the last pixel CENTRE; an ST map counts 0..1 from edge to edge.
        g = grid[0].double() if dev.type != "mps" else grid[0]
        su = ((g[..., 0] + 1.0) * 0.5 * (w - 1) + 0.5) / w
        sv = ((g[..., 1] + 1.0) * 0.5 * (h - 1) + 0.5) / h
        if str(st_map_origin).startswith("bottom"):
            sv = 1.0 - sv
        st = torch.stack((su, sv, torch.zeros_like(su)), dim=-1)
        if solved is not None:
            st[..., :2][~solved] = -1.0
        # One map, shown b times without a copy: auto-batching needs every output as long as its chunk of frames.
        st = st.float().cpu().unsqueeze(0).expand(b, -1, -1, -1)
        return (torch.cat(img_chunks, dim=0), torch.cat(m_chunks, dim=0), st)


# ── 4. OpticalDefocusProC2C (32-bit float GPU Optical Bokeh / Depth Defocus) ─────────────────

def _make_bokeh_kernel(radius: float, squeeze: float, dev: torch.device) -> torch.Tensor:
    r = max(1, int(math.ceil(radius)))
    rx = max(1, int(math.ceil(radius * squeeze)))
    ry = r
    ys = torch.arange(-ry, ry + 1, device=dev, dtype=torch.float32) / max(1.0, radius)
    xs = torch.arange(-rx, rx + 1, device=dev, dtype=torch.float32) / max(1.0, radius * squeeze)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    dist = torch.sqrt(gx * gx + gy * gy)
    # Soft-edged optical disc kernel
    kern = (1.0 - ((dist - 0.85) / 0.20).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    kern = kern / kern.sum().clamp(min=1e-6)
    return kern


_FFT_MIN_TAPS = 1600   # kernels from about 41 x 41; below, the spatial convolution is as fast (and stays untouched)


def _fast_len(n: int) -> int:
    """The next length whose only prime factors are 2, 3 and 5."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def _bokeh_conv(x: torch.Tensor, kern: torch.Tensor) -> torch.Tensor:
    """Depthwise 'valid' convolution of ``[N,C,H,W]`` with one kernel. L9.657: a large kernel on the CPU goes through a
    float64 FFT, one plane at a time (measured, r=48: 2.3 s -> 0.15 s per 4K frame; nearer to the exact sum than the
    float32 taps). The GPU, small kernels and non-finite frames (an FFT would spread NaN) keep the spatial path."""
    n, c, h, w = x.shape
    kh, kw = kern.shape
    if x.device.type != "cpu" or kh * kw < _FFT_MIN_TAPS or not bool(torch.isfinite(x).all()):
        return F.conv2d(x, kern.view(1, 1, kh, kw).expand(c, 1, kh, kw), groups=c)
    size = (_fast_len(h), _fast_len(w))                        # >= the input: the 'valid' part never wraps
    kf = torch.fft.rfft2(kern.flip(0, 1).to(torch.float64), s=size)
    out = torch.empty((n, c, h - kh + 1, w - kw + 1), dtype=x.dtype)
    lo, hi = x.amin(), x.amax()
    for i in range(n):
        _ic_check()
        for j in range(c):
            y = torch.fft.irfft2(torch.fft.rfft2(x[i, j].to(torch.float64), s=size) * kf, s=size)
            out[i, j] = y[kh - 1:h, kw - 1:w]
    # the kernel is a weighted average, so results stay inside the input's range (no -1e-16 on black)
    return out.clamp_(lo, hi)


class OpticalDefocusProC2C:
    CATEGORY = "C2C/VFX"
    DESCRIPTION = "Blurs like a lens out of focus, over the whole picture, by mask or by depth."
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "The picture or video frames to work on."}),
                "blur_radius": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 48.0, "step": 0.5,
                    "tooltip": "Radius of the blur disc in pixels. 0 = off."}),
                "anamorphic_squeeze": ("FLOAT", {"default": 1.0, "min": 0.4, "max": 2.0, "step": 0.05,
                                                 "tooltip": "< 1.0 gives vertical anamorphic oval bokeh."}),
                "specular_bloom": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.05,
                                             "tooltip": "Boosts bright HDR speculars (> 0.85) inside the bokeh disc."}),
                "focus_depth": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                          "tooltip": "Focal plane when depth_map is connected."}),
                "dof_range": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
                                        "tooltip": "In-focus zone width around focus_depth."}),
            },
            "optional": {
                "depth_map": ("IMAGE", {"tooltip": "Optional depth map for true Z-depth rack focus."}),
                "mask": ("MASK", {"tooltip": "Optional blur mask (1.0 = full defocus, 0.0 = sharp)."}),
                "protect_mask": ("MASK", {"tooltip": "Protected sharp foreground (0% blur)."}),
            },
        }

    def execute(
        self,
        image: torch.Tensor,
        blur_radius: float = 8.0,
        anamorphic_squeeze: float = 1.0,
        specular_bloom: float = 0.25,
        focus_depth: float = 0.5,
        dof_range: float = 0.15,
        depth_map: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        protect_mask: Optional[torch.Tensor] = None,
    ):
        if blur_radius <= 0.2:
            return (image,)
        dev = _dev()
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        kern = _make_bokeh_kernel(float(blur_radius), float(anamorphic_squeeze), dev)
        kh, kw = int(kern.shape[0]), int(kern.shape[1])
        py, px = kh // 2, kw // 2

        out_chunks: List[torch.Tensor] = []
        for s in range(0, b, 8):
            _ic_check()  # L9.525: Stop button
            e = min(b, s + 8)
            bs = e - s
            src = image[s:e, ..., :3].detach().to(dev, dtype=torch.float32)
            # Highlight-weighted optical bokeh
            if specular_bloom > 1e-4:
                lum = (0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]).unsqueeze(-1)
                boost = 1.0 + float(specular_bloom) * (lum - 0.85).clamp(min=0.0) * 4.0
                weighted = src * boost
                num = _bokeh_conv(F.pad(weighted.movedim(-1, 1), (px, px, py, py), mode="replicate"), kern)
                den = _bokeh_conv(F.pad(boost.movedim(-1, 1), (px, px, py, py), mode="replicate"), kern)
                blurred = (num / den.clamp(min=1e-5)).movedim(1, -1)
            else:
                blurred = _bokeh_conv(F.pad(src.movedim(-1, 1), (px, px, py, py), mode="replicate"), kern).movedim(1, -1)

            wt = torch.ones((bs, h, w, 1), device=dev, dtype=torch.float32)
            if depth_map is not None:
                dm = _match_batch(depth_map[..., :3], b)[s:e].detach().to(dev, dtype=torch.float32).mean(dim=-1, keepdim=True)
                if int(dm.shape[1]) != h or int(dm.shape[2]) != w:
                    dm = F.interpolate(dm.movedim(-1, 1), size=(h, w), mode="bilinear", align_corners=False).movedim(1, -1)
                coc = ((dm - float(focus_depth)).abs() - float(dof_range) * 0.5).clamp(min=0.0) / max(0.05, 1.0 - float(dof_range) * 0.5)
                wt = wt * coc.clamp(0.0, 1.0)

            m_sl = _match_batch(mask, b)[s:e] if (mask is not None and mask.ndim >= 3) else mask
            p_sl = _match_batch(protect_mask, b)[s:e] if (protect_mask is not None and protect_mask.ndim >= 3) else protect_mask
            m_in = _align_mask(m_sl, bs, h, w, dev)
            if m_in is not None:
                wt = wt * m_in
            m_pr = _align_mask(p_sl, bs, h, w, dev)
            if m_pr is not None:
                wt = wt * (1.0 - m_pr)

            out_chunks.append((src * (1.0 - wt) + blurred * wt).cpu())

        return (torch.cat(out_chunks, dim=0),)


NODE_CLASS_MAPPINGS = {
    "VFXMergeProC2C": VFXMergeProC2C,
    "AlphaDespillEdgeProC2C": AlphaDespillEdgeProC2C,
    "OpticalLensDistortC2C": OpticalLensDistortC2C,
    "OpticalDefocusProC2C": OpticalDefocusProC2C,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VFXMergeProC2C": "VFX Merge / Blend Pro (Nuke/NKD/C2C)",
    "AlphaDespillEdgeProC2C": "Alpha Despill & Edge Extend Pro (C2C)",
    "OpticalLensDistortC2C": "Optical Lens Distort / Undistort (C2C)",
    "OpticalDefocusProC2C": "Optical Bokeh / Depth Defocus Pro (C2C)",
}
