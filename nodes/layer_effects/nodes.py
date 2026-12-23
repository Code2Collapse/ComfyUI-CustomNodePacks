# PORTED FROM: https://github.com/chflame163/ComfyUI_LayerStyle (MIT)
# The eight layer effects, ported from ComfyUI_LayerStyle by chflame163
# (MIT, https://github.com/chflame163/ComfyUI_LayerStyle): drop_shadow*,
# inner_shadow*, outer_glow*, inner_glow*, stroke*, color_overlay*,
# gradient_overlay* and gradient_map.py.
#
# One node per effect, carrying the UNION of upstream's V1/V2/V3
# variants, rather than three nodes that differ by one widget. Four
# defects in the source are fixed here and each has a test:
#   * distance_x == distance_y == 0 raised UnboundLocalError
#   * a mask of a different size was replaced with solid white, turning
#     the shadow into a full-frame rectangle
#   * a missing mask returned a python list through an IMAGE socket
#   * RGBA was returned on an IMAGE socket, which is [B,H,W,3]
# The sign of distance_x/distance_y is also deliberately NOT upstream's:
# there, positive moved the shadow left. See the tooltips.
"""MEC Layer Effect nodes — torch-native, batch-correct."""
from __future__ import annotations

try:  # L9.525: Stop-button check (no-op without ComfyUI)
    from .._interrupt_check import check as _ic_check
except ImportError:  # imported stand-alone
    def _ic_check() -> None:
        return None

import torch

from .._is_changed_util import hash_args_and_kwargs
from ._blend import BLEND_MODE_NAMES, GLOW_BLEND_MODE_NAMES, solid_rgba
from ._ops import (
    align_batch,
    alpha_composite,
    build_report,
    chop_layer,
    clone_output,
    ensure_bhw4_image,
    ensure_bhw_mask,
    expand_mask,
    gradient_ramp_report,
    image_to_rgba,
    inner_band_footprint,
    linear_gradient_bhwc,
    make_transparent_background,
    parse_hex_color,
    paste_rgb_layer,
    resolve_layer_mask,
    rgba_to_rgb,
    shift_mask,
    step_color_hex,
    step_value,
    subtract_masks,
)
try:                                                       # A28 layout declarations (display only)
    from .._layout_decl import with_layout
except ImportError:  # loaded as a plain file (tests): the same module by path, never an absolute import
    try:
        import importlib.util as _c2c_ilu
        import os as _c2c_os
        _c2c_spec = _c2c_ilu.spec_from_file_location("c2c_layout_by_path", _c2c_os.path.join(
            _c2c_os.path.dirname(_c2c_os.path.abspath(__file__)), '..', '_layout_decl.py'))
        _c2c_mod = _c2c_ilu.module_from_spec(_c2c_spec)
        _c2c_spec.loader.exec_module(_c2c_mod)
        with_layout = _c2c_mod.with_layout
    except Exception:  # pragma: no cover - layout keys are display only: never take the node down
        def with_layout(spec, layout):
            return spec

_CATEGORY = "MEC/LayerEffects"

_DISSOLVE_SEED_TOOLTIP = (
    "Only used by the 'dissolve' blend mode. Upstream reseeds every frame, "
    "so a dissolve flickers through a sequence; a fixed seed here holds still."
)

_DISTANCE_X_TOOLTIP = (
    "Horizontal offset in pixels. Positive moves the shadow right — the opposite of "
    "the upstream LayerStyle node, which negated it."
)

_DISTANCE_Y_TOOLTIP = (
    "Vertical offset in pixels. Positive moves the shadow down — the opposite of "
    "the upstream LayerStyle node, which negated it."
)

_GROW_TOOLTIP = (
    "Expand the shadow before blurring. Positive spreads it past the subject edge; "
    "negative pulls it inside, which keeps a tight contact shadow from haloing."
)


def _dissolve_seed_widget() -> tuple:
    return ("INT", {"default": 0, "min": 0, "max": 0x7FFFFFFF, "step": 1,
                     "tooltip": _DISSOLVE_SEED_TOOLTIP})


def _compositing_sockets(*, bg_optional: bool = True) -> dict:
    req = {
        "layer_image": ("IMAGE", {"tooltip": "Foreground layer; alpha or layer_mask defines the effect region."}),
        "invert_mask": ("BOOLEAN", {"default": True,
                                    "tooltip": "Flip mask polarity when your matte is white-on-black."}),
        "blend_mode": (BLEND_MODE_NAMES, {"tooltip": "How the effect colour blends with the plate."}),
        "opacity": ("INT", {"default": 100, "min": 0, "max": 100, "step": 1,
                            "tooltip": "Effect strength after the blend mode is applied."}),
        "dissolve_seed": _dissolve_seed_widget(),
    }
    opt = {"layer_mask": ("MASK", {"tooltip": "Optional matte; overrides RGBA alpha when connected."})}
    if bg_optional:
        opt["background_image"] = ("IMAGE", {"tooltip": "Plate to composite onto; empty = transparent canvas."})
    else:
        req = {"background_image": ("IMAGE", {"tooltip": "Plate to composite onto."}), **req}
    return {"required": req, "optional": opt}


def _prepare_compositing(
    node_name: str,
    layer_image: torch.Tensor,
    background_image: torch.Tensor | None,
    layer_mask: torch.Tensor | None,
    invert_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str], int]:
    layer_image = ensure_bhw4_image(layer_image, node_name)
    layer_mask = ensure_bhw_mask(layer_mask, node_name)
    notes: list[str] = []
    if background_image is None:
        b, h, w, _ = layer_image.shape
        background_image = make_transparent_background(
            b, h, w, device=layer_image.device, dtype=layer_image.dtype,
        )
    else:
        background_image = ensure_bhw4_image(background_image, node_name)
    (background_image, layer_image, layer_mask), b = align_batch(
        [background_image, layer_image, layer_mask],
    )
    assert background_image is not None and layer_image is not None
    masks = resolve_layer_mask(layer_image, layer_mask, invert_mask, node_name=node_name, notes=notes)
    bg_rgba = image_to_rgba(background_image)
    layer_rgba = image_to_rgba(layer_image)
    return bg_rgba, layer_rgba, masks, notes, b


def _finish(
    rgba: torch.Tensor,
    effect_mask: torch.Tensor,
    node_name: str,
    notes: list[str],
    batch: int,
    extra: str = "",
) -> tuple[torch.Tensor, torch.Tensor, str]:
    rgb = clone_output(rgba_to_rgb(rgba))
    em = clone_output(effect_mask)
    rep = build_report(node_name + (f" {extra}" if extra else ""), batch, notes)
    return rgb, em, rep


class LayerEffectDropShadowMEC:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layer_image": ("IMAGE", {"tooltip": "Foreground layer whose alpha defines the cast shadow."}),
                "invert_mask": ("BOOLEAN", {"default": True,
                                            "tooltip": "Flip mask polarity when your matte is white-on-black."}),
                "blend_mode": (BLEND_MODE_NAMES,),
                "opacity": ("INT", {"default": 50, "min": 0, "max": 100, "step": 1}),
                "distance_x": ("INT", {"default": 25, "min": -9999, "max": 9999, "step": 1,
                                       "tooltip": _DISTANCE_X_TOOLTIP}),
                "distance_y": ("INT", {"default": 25, "min": -9999, "max": 9999, "step": 1,
                                       "tooltip": _DISTANCE_Y_TOOLTIP}),
                "grow": ("INT", {"default": 6, "min": -9999, "max": 9999, "step": 1, "tooltip": _GROW_TOOLTIP}),
                "blur": ("INT", {"default": 18, "min": 0, "max": 1000, "step": 1,
                                 "tooltip": "Gaussian blur radius on the shadow matte."}),
                "shadow_color": ("STRING", {"default": "#000000"}),
                "dissolve_seed": _dissolve_seed_widget(),
            },
            "optional": {
                "background_image": ("IMAGE", {"tooltip": "Plate; empty = transparent canvas (V3 union)."}),
                "layer_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "effect_mask", "report")
    FUNCTION = "execute"
    CATEGORY = _CATEGORY
    DESCRIPTION = "Cast an outer drop shadow; effect_mask is the shadow footprint."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    def execute(
        self,
        layer_image,
        invert_mask,
        blend_mode,
        opacity,
        distance_x,
        distance_y,
        grow,
        blur,
        shadow_color,
        dissolve_seed=0,
        background_image=None,
        layer_mask=None,
    ):
        with torch.no_grad():
            return self._run(
                layer_image, invert_mask, blend_mode, opacity,
                distance_x, distance_y, grow, blur, shadow_color,
                dissolve_seed, background_image, layer_mask,
            )

    def _run(self, layer_image, invert_mask, blend_mode, opacity,
             distance_x, distance_y, grow, blur, shadow_color,
             dissolve_seed, background_image, layer_mask):
        name = "Layer Effect: Drop Shadow (MEC)"
        bg, layer, masks, notes, b = _prepare_compositing(
            name, layer_image, background_image, layer_mask, invert_mask,
        )
        sr, sg, sb = parse_hex_color(shadow_color)
        out_frames = []
        effect_frames = []
        for i in range(b):
            _ic_check()  # L9.525: Stop button
            n: list[str] = []
            m = masks[i : i + 1]
            shifted = shift_mask(m, int(distance_x), int(distance_y))
            shadow_m = expand_mask(shifted, grow, blur, n)
            notes.extend(n)
            h, w = m.shape[-2], m.shape[-1]
            shadow_rgba = solid_rgba(
                1, h, w, (sr, sg, sb), 1.0,
                device=bg.device, dtype=bg.dtype,
            )
            canvas = bg[i : i + 1].clone()
            blended = chop_layer(
                canvas, shadow_rgba, blend_mode, opacity,
                dissolve_seed=dissolve_seed, batch_index=i,
            )
            canvas = alpha_composite(canvas, blended, shadow_m)
            canvas = alpha_composite(canvas, layer[i : i + 1], m)
            out_frames.append(canvas)
            effect_frames.append(subtract_masks(shadow_m, m))
        rgba = torch.cat(out_frames, dim=0)
        effect = torch.cat(effect_frames, dim=0).squeeze(1) if effect_frames[0].dim() == 4 else torch.cat(effect_frames, dim=0)
        if effect.dim() == 4:
            effect = effect.squeeze(1)
        return _finish(rgba, effect, name, notes, b)


class LayerEffectInnerShadowMEC(LayerEffectDropShadowMEC):
    DESCRIPTION = "Inner shadow along the layer edge; effect_mask is the shadow footprint."

    @classmethod
    def INPUT_TYPES(cls):
        import copy
        t = copy.deepcopy(LayerEffectDropShadowMEC.INPUT_TYPES())
        t["required"]["distance_x"][1]["default"] = 5
        t["required"]["distance_y"][1]["default"] = 5
        t["required"]["grow"][1]["default"] = 2
        t["required"]["blur"][1]["default"] = 15
        t["required"]["blur"][1]["max"] = 1000
        return t

    def _run(self, layer_image, invert_mask, blend_mode, opacity,
             distance_x, distance_y, grow, blur, shadow_color,
             dissolve_seed, background_image, layer_mask):
        name = "Layer Effect: Inner Shadow (MEC)"
        bg, layer, masks, notes, b = _prepare_compositing(
            name, layer_image, background_image, layer_mask, invert_mask,
        )
        sr, sg, sb = parse_hex_color(shadow_color)
        out_frames = []
        effect_frames = []
        for i in range(b):
            _ic_check()  # L9.525: Stop button
            n: list[str] = []
            m = masks[i : i + 1]
            # audit 2026-11-27: shift the INVERTED matte (LayerStyle / Photoshop) - shifting the matte itself shaded
            # almost the whole interior instead of the edge band facing the light.
            shifted = shift_mask(1.0 - m, int(distance_x), int(distance_y))
            shadow_m = expand_mask(shifted, grow, blur, n)
            inner_m = (m * shadow_m).clamp(0, 1)
            notes.extend(n)
            h, w = m.shape[-2], m.shape[-1]
            shadow_rgba = solid_rgba(1, h, w, (sr, sg, sb), 1.0, device=bg.device, dtype=bg.dtype)
            layer_slice = layer[i : i + 1].clone()
            blended = chop_layer(
                layer_slice, shadow_rgba, blend_mode, opacity,
                dissolve_seed=dissolve_seed, batch_index=i,
            )
            comp = alpha_composite(layer_slice, blended, inner_m)
            bg_slice = rgba_to_rgb(bg[i : i + 1])
            layer_rgb = rgba_to_rgb(comp)
            final_rgb = paste_rgb_layer(bg_slice, layer_rgb, m.squeeze(0))
            alpha = m.unsqueeze(-1)
            final = torch.cat([final_rgb, alpha], dim=-1)
            out_frames.append(final)
            effect_frames.append((m * shadow_m).clamp(0.0, 1.0).clone())
        rgba = torch.cat(out_frames, dim=0)
        effect = torch.cat(effect_frames, dim=0).squeeze(1)
        return _finish(rgba, effect, name, notes, b)


class LayerEffectOuterGlowMEC:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layer_image": ("IMAGE",),
                "invert_mask": ("BOOLEAN", {"default": True}),
                "blend_mode": (GLOW_BLEND_MODE_NAMES,),
                "opacity": ("INT", {"default": 100, "min": 0, "max": 100, "step": 1}),
                "brightness": ("INT", {"default": 5, "min": 2, "max": 20, "step": 1,
                                       "tooltip": "Number of glow passes from core to edge."}),
                "glow_range": ("INT", {"default": 48, "min": -9999, "max": 9999, "step": 1,
                                       "tooltip": "Initial spread for the outer glow; clamped to frame size."}),
                "blur": ("INT", {"default": 25, "min": 0, "max": 9999, "step": 1}),
                "light_color": ("STRING", {"default": "#FFBF30"}),
                "glow_color": ("STRING", {"default": "#FE0000"}),
                "dissolve_seed": _dissolve_seed_widget(),
            },
            "optional": {
                "background_image": ("IMAGE",),
                "layer_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "effect_mask", "report")
    FUNCTION = "execute"
    CATEGORY = _CATEGORY
    DESCRIPTION = "Outer glow halo; effect_mask is the glow footprint."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    def execute(self, layer_image, invert_mask, blend_mode, opacity, brightness,
                glow_range, blur, light_color, glow_color, dissolve_seed=0,
                background_image=None, layer_mask=None):
        with torch.no_grad():
            return self._glow(
                layer_image, invert_mask, blend_mode, opacity, brightness,
                glow_range, blur, light_color, glow_color, dissolve_seed,
                background_image, layer_mask, inner=False,
            )

    def _glow(self, layer_image, invert_mask, blend_mode, opacity, brightness,
              glow_range, blur, light_color, glow_color, dissolve_seed,
              background_image, layer_mask, *, inner: bool):
        name = "Layer Effect: Inner Glow (MEC)" if inner else "Layer Effect: Outer Glow (MEC)"
        bg, layer, masks, notes, b = _prepare_compositing(
            name, layer_image, background_image, layer_mask, invert_mask,
        )
        blur_factor = float(blur) / 20.0
        out_frames = []
        effect_frames = []
        for i in range(b):
            n: list[str] = []
            m = masks[i : i + 1]
            h, w = m.shape[-2], m.shape[-1]
            grow = int(glow_range)
            canvas = rgba_to_rgb(bg[i : i + 1]).clone()
            layer_work = rgba_to_rgb(layer[i : i + 1]).clone()
            painted = torch.zeros_like(m)
            for step in range(int(brightness)):
                step_blur = int(grow * blur_factor)
                color_hex = step_color_hex(glow_color, light_color, int(brightness), step + 1)
                cr, cg, cb = parse_hex_color(color_hex)
                step_notes: list[str] = []
                if inner:
                    eroded = expand_mask(
                        m, -grow, step_blur, step_notes, grow_label="glow_range",
                    )
                    gmask = (1.0 - eroded).clamp(0, 1)
                    step_footprint = inner_band_footprint(
                        m, grow, step_blur, step_notes, grow_label="glow_range",
                    )
                else:
                    expanded = expand_mask(
                        m, grow, step_blur, step_notes, grow_label="glow_range",
                    )
                    gmask = expanded
                    step_footprint = subtract_masks(expanded, m)
                painted = torch.maximum(painted, step_footprint)
                notes.extend(step_notes)
                color_rgba = solid_rgba(1, h, w, (cr, cg, cb), 1.0, device=bg.device, dtype=bg.dtype)
                op = int(step_value(1, opacity, int(brightness), step + 1))
                target = canvas if not inner else layer_work
                target_rgba = torch.cat([target, torch.ones((*target.shape[:-1], 1), device=target.device, dtype=target.dtype)], dim=-1)
                blended = chop_layer(
                    target_rgba, color_rgba, blend_mode, op,
                    dissolve_seed=dissolve_seed, batch_index=i * 100 + step,
                )
                if inner:
                    layer_work = paste_rgb_layer(layer_work, rgba_to_rgb(blended), gmask.squeeze(0))
                else:
                    canvas = paste_rgb_layer(canvas, rgba_to_rgb(blended), gmask.squeeze(0))
                grow = grow - int(glow_range / int(brightness))
            if inner:
                canvas = paste_rgb_layer(layer_work, rgba_to_rgb(bg[i : i + 1]), (1.0 - m).squeeze(0))
                final = torch.cat([canvas, m.unsqueeze(-1)], dim=-1)
            else:
                canvas = paste_rgb_layer(canvas, rgba_to_rgb(layer[i : i + 1]), m.squeeze(0))
                final = torch.cat([canvas, torch.ones((*canvas.shape[:-1], 1), device=canvas.device, dtype=canvas.dtype)], dim=-1)
            out_frames.append(final)
            effect_frames.append(painted)
        rgba = torch.cat(out_frames, dim=0)
        effect = torch.cat(effect_frames, dim=0).squeeze(1)
        return _finish(rgba, effect, name, notes, b)


class LayerEffectInnerGlowMEC(LayerEffectOuterGlowMEC):
    DESCRIPTION = "Inner glow inside the layer edge; effect_mask is the glow footprint."

    def execute(self, layer_image, invert_mask, blend_mode, opacity, brightness,
                glow_range, blur, light_color, glow_color, dissolve_seed=0,
                background_image=None, layer_mask=None):
        with torch.no_grad():
            return self._glow(
                layer_image, invert_mask, blend_mode, opacity, brightness,
                glow_range, blur, light_color, glow_color, dissolve_seed,
                background_image, layer_mask, inner=True,
            )


class LayerEffectStrokeMEC:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layer_image": ("IMAGE",),
                "invert_mask": ("BOOLEAN", {"default": True}),
                "blend_mode": (BLEND_MODE_NAMES,),
                "opacity": ("INT", {"default": 100, "min": 0, "max": 100, "step": 1}),
                "stroke_grow": ("INT", {"default": 0, "min": -999, "max": 999, "step": 1}),
                "stroke_width": ("INT", {"default": 8, "min": 0, "max": 999, "step": 1}),
                "blur": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
                "stroke_color": ("STRING", {"default": "#FF0000"}),
                "dissolve_seed": _dissolve_seed_widget(),
            },
            "optional": {"background_image": ("IMAGE",), "layer_mask": ("MASK",)},
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "effect_mask", "report")
    FUNCTION = "execute"
    CATEGORY = _CATEGORY
    DESCRIPTION = "Outer stroke ring; effect_mask is the stroke band."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    def execute(self, layer_image, invert_mask, blend_mode, opacity, stroke_grow,
                stroke_width, blur, stroke_color, dissolve_seed=0,
                background_image=None, layer_mask=None):
        with torch.no_grad():
            name = "Layer Effect: Stroke (MEC)"
            bg, layer, masks, notes, b = _prepare_compositing(
                name, layer_image, background_image, layer_mask, invert_mask,
            )
            sr, sg, sb = parse_hex_color(stroke_color)
            grow_offset = int(stroke_width / 2)
            inner_stroke = int(stroke_grow) - grow_offset
            outer_stroke = inner_stroke + int(stroke_width)
            out_frames = []
            effect_frames = []
            for i in range(b):
                _ic_check()  # L9.525: Stop button
                n: list[str] = []
                m = masks[i : i + 1]
                inner_m = expand_mask(m, inner_stroke, blur, n, grow_label="stroke_grow")
                outer_m = expand_mask(m, outer_stroke, blur, n, grow_label="stroke_grow")
                ring = subtract_masks(outer_m, inner_m)
                notes.extend(n)
                h, w = m.shape[-2], m.shape[-1]
                stroke_rgba = solid_rgba(1, h, w, (sr, sg, sb), 1.0, device=bg.device, dtype=bg.dtype)
                layer_slice = torch.cat([
                    rgba_to_rgb(layer[i : i + 1]),
                    torch.ones((1, h, w, 1), device=bg.device, dtype=bg.dtype),
                ], dim=-1)
                blended = chop_layer(
                    layer_slice, stroke_rgba, blend_mode, opacity,
                    dissolve_seed=dissolve_seed, batch_index=i,
                )
                canvas = rgba_to_rgb(bg[i : i + 1]).clone()
                canvas = paste_rgb_layer(canvas, rgba_to_rgb(layer[i : i + 1]), m.squeeze(0))
                canvas = paste_rgb_layer(canvas, rgba_to_rgb(blended), ring.squeeze(0))
                final = torch.cat([canvas, torch.ones((1, h, w, 1), device=bg.device, dtype=bg.dtype)], dim=-1)
                out_frames.append(final)
                effect_frames.append(ring)
            rgba = torch.cat(out_frames, dim=0)
            effect = torch.cat(effect_frames, dim=0).squeeze(1)
            return _finish(rgba, effect, name, notes, b)


class LayerEffectColorOverlayMEC:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layer_image": ("IMAGE",),
                "invert_mask": ("BOOLEAN", {"default": True}),
                "blend_mode": (BLEND_MODE_NAMES,),
                "opacity": ("INT", {"default": 100, "min": 0, "max": 100, "step": 1}),
                "color": ("STRING", {"default": "#FFBF30"}),
                "dissolve_seed": _dissolve_seed_widget(),
            },
            "optional": {"background_image": ("IMAGE",), "layer_mask": ("MASK",)},
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "effect_mask", "report")
    FUNCTION = "execute"
    CATEGORY = _CATEGORY
    DESCRIPTION = (
        "Solid colour over the layer; effect_mask is the resolved layer mask "
        "(after invert and resize), not a separate halo."
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    def execute(self, layer_image, invert_mask, blend_mode, opacity, color,
                dissolve_seed=0, background_image=None, layer_mask=None):
        with torch.no_grad():
            name = "Layer Effect: Color Overlay (MEC)"
            bg, layer, masks, notes, b = _prepare_compositing(
                name, layer_image, background_image, layer_mask, invert_mask,
            )
            cr, cg, cb = parse_hex_color(color)
            out_frames = []
            for i in range(b):
                m = masks[i : i + 1]
                h, w = m.shape[-2], m.shape[-1]
                overlay = solid_rgba(1, h, w, (cr, cg, cb), 1.0, device=bg.device, dtype=bg.dtype)
                layer_slice = torch.cat([
                    rgba_to_rgb(layer[i : i + 1]),
                    torch.ones((1, h, w, 1), device=bg.device, dtype=bg.dtype),
                ], dim=-1)
                comp = chop_layer(
                    layer_slice, overlay, blend_mode, opacity,
                    dissolve_seed=dissolve_seed, batch_index=i,
                )
                canvas = rgba_to_rgb(bg[i : i + 1]).clone()
                canvas = paste_rgb_layer(canvas, rgba_to_rgb(comp), m.squeeze(0))
                final = torch.cat([canvas, torch.ones((1, h, w, 1), device=bg.device, dtype=bg.dtype)], dim=-1)
                out_frames.append(final)
            rgba = torch.cat(out_frames, dim=0)
            return _finish(rgba, masks, name, notes, b)


class LayerEffectGradientOverlayMEC:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layer_image": ("IMAGE",),
                "invert_mask": ("BOOLEAN", {"default": True}),
                "blend_mode": (BLEND_MODE_NAMES,),
                "opacity": ("INT", {"default": 100, "min": 0, "max": 100, "step": 1}),
                "start_color": ("STRING", {"default": "#FFBF30"}),
                "start_alpha": ("INT", {"default": 255, "min": 0, "max": 255, "step": 1}),
                "end_color": ("STRING", {"default": "#FE0000"}),
                "end_alpha": ("INT", {"default": 255, "min": 0, "max": 255, "step": 1}),
                "angle": ("INT", {"default": 0, "min": -180, "max": 180, "step": 1}),
                "dissolve_seed": _dissolve_seed_widget(),
            },
            "optional": {"background_image": ("IMAGE",), "layer_mask": ("MASK",)},
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "effect_mask", "report")
    FUNCTION = "execute"
    CATEGORY = _CATEGORY
    DESCRIPTION = (
        "Linear gradient over the layer; effect_mask is the resolved layer mask. "
        "Ramp details appear in report for front-end display."
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    def execute(
        self, layer_image, invert_mask, blend_mode, opacity,
        start_color, start_alpha, end_color, end_alpha, angle,
        dissolve_seed=0, background_image=None, layer_mask=None,
    ):
        with torch.no_grad():
            name = "Layer Effect: Gradient Overlay (MEC)"
            bg, layer, masks, notes, b = _prepare_compositing(
                name, layer_image, background_image, layer_mask, invert_mask,
            )
            sr, sg, sb = parse_hex_color(start_color)
            er, eg, eb = parse_hex_color(end_color)
            sa = float(start_alpha) / 255.0
            ea = float(end_alpha) / 255.0
            h, w = layer.shape[1], layer.shape[2]
            ramp_desc = gradient_ramp_report(
                start_color, end_color, start_alpha=start_alpha,
                end_alpha=end_alpha, angle=angle,
            )
            notes.append(ramp_desc)
            grad = linear_gradient_bhwc(
                1, h, w, (sr, sg, sb), (er, eg, eb), sa, ea, float(angle),
                device=layer.device, dtype=layer.dtype,
            )
            alpha_grad = linear_gradient_bhwc(
                1, h, w, (sa, sa, sa), (ea, ea, ea), 1.0, 1.0, float(angle),
                device=layer.device, dtype=layer.dtype,
            )
            comp_alpha = (1.0 - alpha_grad[..., 3:4]).squeeze(-1)
            out_frames = []
            for i in range(b):
                m = masks[i : i + 1]
                layer_slice = torch.cat([
                    rgba_to_rgb(layer[i : i + 1]),
                    torch.ones((1, h, w, 1), device=bg.device, dtype=bg.dtype),
                ], dim=-1)
                comp = chop_layer(
                    layer_slice, grad, blend_mode, opacity,
                    dissolve_seed=dissolve_seed, batch_index=i,
                )
                if start_alpha < 255 or end_alpha < 255:
                    comp_rgb = rgba_to_rgb(comp)
                    layer_rgb = rgba_to_rgb(layer[i : i + 1])
                    comp_rgb = comp_rgb * (1.0 - comp_alpha.unsqueeze(-1)) + layer_rgb * comp_alpha.unsqueeze(-1)
                    comp = torch.cat([comp_rgb, torch.ones((1, h, w, 1), device=bg.device, dtype=bg.dtype)], dim=-1)
                canvas = rgba_to_rgb(bg[i : i + 1]).clone()
                canvas = paste_rgb_layer(canvas, rgba_to_rgb(comp), m.squeeze(0))
                final = torch.cat([canvas, torch.ones((1, h, w, 1), device=bg.device, dtype=bg.dtype)], dim=-1)
                out_frames.append(final)
            rgba = torch.cat(out_frames, dim=0)
            return _finish(rgba, masks, name, notes, b)


class LayerEffectGradientMapMEC:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Source image to remap by luminance."}),
                "start_color": ("STRING", {"default": "#015A52"}),
                "mid_color": ("STRING", {"default": "#02AF9F"}),
                "end_color": ("STRING", {"default": "#7FFFEC"}),
                "mid_point": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01}),
                "opacity": ("INT", {"default": 100, "min": 0, "max": 100, "step": 1}),
            },
            "optional": {"layer_mask": ("MASK",)},
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "effect_mask", "report")
    FUNCTION = "execute"
    CATEGORY = _CATEGORY
    DESCRIPTION = (
        "Remap luminance through a three-stop gradient; effect_mask is the resolved "
        "layer mask when connected, otherwise full frame. Ramp in report for front-end."
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    def execute(self, image, start_color, mid_color, end_color, mid_point, opacity, layer_mask=None):
        with torch.no_grad():
            name = "Layer Effect: Gradient Map (MEC)"
            image = ensure_bhw4_image(image, name)
            layer_mask = ensure_bhw_mask(layer_mask, name)
            notes: list[str] = []
            ramp_desc = gradient_ramp_report(
                start_color, end_color, mid_color=mid_color, mid_point=mid_point,
            )
            notes.append(ramp_desc)
            b, h, w, _ = image.shape
            if layer_mask is not None:
                (layer_mask,), _ = align_batch([layer_mask])
                fake_layer = image
                mask = resolve_layer_mask(
                    fake_layer, layer_mask, invert_mask=False,
                    node_name=name, notes=notes,
                )
            else:
                mask = torch.ones((b, h, w), device=image.device, dtype=image.dtype)
            sr, sg, sb = parse_hex_color(start_color)
            mr, mg, mb = parse_hex_color(mid_color)
            er, eg, eb = parse_hex_color(end_color)
            # audit 2026-11-27: a gradient map REPLACES the colour with the ramp colour of the pixel's luma. It used to
            # blend mapped x luma + image x (1 - luma) (dark pixels kept their own colour) through a 256-step LUT.
            luma = (
                image[..., 0] * 0.299 + image[..., 1] * 0.587 + image[..., 2] * 0.114
            ).clamp(0, 1).unsqueeze(-1)
            mp = float(mid_point)
            c0 = torch.tensor([sr, sg, sb], device=image.device, dtype=image.dtype)
            c1 = torch.tensor([mr, mg, mb], device=image.device, dtype=image.dtype)
            c2 = torch.tensor([er, eg, eb], device=image.device, dtype=image.dtype)
            t_lo = (luma / mp).clamp(0, 1) if mp > 0 else torch.ones_like(luma)
            t_hi = ((luma - mp) / (1.0 - mp)).clamp(0, 1) if mp < 1 else torch.zeros_like(luma)
            mapped = torch.where(luma <= mp, c0 + (c1 - c0) * t_lo, c1 + (c2 - c1) * t_hi)
            mixed = mapped
            op = float(opacity) / 100.0
            out_rgb = image[..., :3] * (1.0 - op) + mixed * op
            out_rgb = out_rgb * mask.unsqueeze(-1) + image[..., :3] * (1.0 - mask.unsqueeze(-1))
            final = torch.cat([
                out_rgb,
                torch.ones((b, h, w, 1), device=image.device, dtype=image.dtype),
            ], dim=-1)
            return _finish(final, mask, name, notes, b)


# ── Layer Effects: the eight effects above in one node (L7.65 P13) ──────────────────────────────────────────────
#
# The classes above are the effect engines; only LayerEffectsMEC is registered. Each effect is switched on with its
# own boolean and carries its own controls under a prefix. Enabled effects run in `order`: each one takes the previous
# result as both its layer and its background, with the original matte - exactly what chaining the old single-effect
# nodes did, so one enabled effect gives the old node's result bit for bit (saved workflows of the eight old nodes
# migrate here with only their effect on).

# key, engine, the engine's own parameters (beyond the shared layer / matte / seed / background)
_EFFECTS = (
    ("drop_shadow", LayerEffectDropShadowMEC,
     ("blend_mode", "opacity", "distance_x", "distance_y", "grow", "blur", "shadow_color")),
    ("outer_glow", LayerEffectOuterGlowMEC,
     ("blend_mode", "opacity", "brightness", "glow_range", "blur", "light_color", "glow_color")),
    ("gradient_map", LayerEffectGradientMapMEC,
     ("start_color", "mid_color", "end_color", "mid_point", "opacity")),
    ("gradient_overlay", LayerEffectGradientOverlayMEC,
     ("blend_mode", "opacity", "start_color", "start_alpha", "end_color", "end_alpha", "angle")),
    ("color_overlay", LayerEffectColorOverlayMEC, ("blend_mode", "opacity", "color")),
    ("inner_glow", LayerEffectInnerGlowMEC,
     ("blend_mode", "opacity", "brightness", "glow_range", "blur", "light_color", "glow_color")),
    ("inner_shadow", LayerEffectInnerShadowMEC,
     ("blend_mode", "opacity", "distance_x", "distance_y", "grow", "blur", "shadow_color")),
    ("stroke", LayerEffectStrokeMEC, ("blend_mode", "opacity", "stroke_grow", "stroke_width", "blur", "stroke_color")),
)
# Photoshop's stacking, applied bottom-up: what sits behind the layer, then the adjustment and overlays, inner effects,
# and the stroke on top.
DEFAULT_ORDER = ", ".join(key for key, _cls, _p in _EFFECTS)
_LABEL = {"drop_shadow": "Drop shadow", "outer_glow": "Outer glow", "gradient_map": "Gradient map",
          "gradient_overlay": "Gradient overlay", "color_overlay": "Colour overlay", "inner_glow": "Inner glow",
          "inner_shadow": "Inner shadow", "stroke": "Stroke"}


def effect_widget_name(key: str, param: str) -> str:
    """drop_shadow + shadow_color -> drop_shadow_color, outer_glow + glow_range -> outer_glow_range,
    stroke + stroke_width -> stroke_width, color_overlay + color -> color_overlay_color."""
    last = key.rsplit("_", 1)[-1]
    if param.startswith(last + "_"):
        return key + param[len(last):]
    return f"{key}_{param}"


def _engine_spec(cls) -> dict:
    spec = cls.INPUT_TYPES()
    return {**(spec.get("required") or {}), **(spec.get("optional") or {})}


def _layer_effects_layout() -> dict:
    """A28 (docs/audit/A28/PARAM_CNP_B.md, LayerEffectsMEC): each effect's controls show while its switch is on (was
    the c2c_mode_widgets.js rule); order and dissolve_seed sit in the "Order" section, dissolve_seed only while a
    switched-on effect blends with "dissolve" (the only reader of the seed). Display only."""
    layout = {"order": {"c2c_section": "Order"},
              "dissolve_seed": {"c2c_section": "Order", "c2c_show_if_any": [
                  {key: [True], f"{key}_blend_mode": ["dissolve"]}
                  for key, _engine, params in _EFFECTS if "blend_mode" in params]}}
    for key, _engine, params in _EFFECTS:
        for p in params:
            layout[effect_widget_name(key, p)] = {"c2c_show_if": {key: [True]}}
    return layout


class LayerEffectsMEC:
    """Layer Effects: drop shadow, outer glow, gradient map, gradient overlay, colour overlay, inner glow, inner
    shadow and stroke on one layer, each switched on separately, applied in the order you set."""

    @classmethod
    def INPUT_TYPES(cls):
        import copy

        required = {
            "layer_image": ("IMAGE", {"tooltip": "Foreground layer; its alpha or layer_mask defines where the effects "
                                                 "go."}),
            "invert_mask": ("BOOLEAN", {"default": True,
                                        "tooltip": "Flip mask polarity when your matte is white-on-black."}),
            "order": ("STRING", {"default": DEFAULT_ORDER,
                                 "tooltip": "The order the switched-on effects are applied in, comma separated; each "
                                            "is applied to the result of the one before. An effect that is on but not "
                                            "listed runs after the listed ones, in the default order."}),
            "dissolve_seed": _dissolve_seed_widget(),
        }
        for key, engine, params in _EFFECTS:
            label = _LABEL[key]
            required[key] = ("BOOLEAN", {"default": key == "drop_shadow", "label_on": "on", "label_off": "off",
                                         "tooltip": f"{label}: switch it on to show and use its controls."})
            spec = _engine_spec(engine)
            for p in params:
                s = copy.deepcopy(spec[p])
                opts = dict(s[1]) if len(s) > 1 else {}
                tip = opts.get("tooltip", "")
                opts["tooltip"] = f"{label}: {tip}" if tip else label
                required[effect_widget_name(key, p)] = (s[0], opts)
        return with_layout({
            "required": required,
            "optional": {
                "background_image": ("IMAGE", {"tooltip": "Plate to composite onto; empty = transparent canvas."}),
                "layer_mask": ("MASK", {"tooltip": "Optional matte; overrides the layer's alpha when connected."}),
            },
        }, _layer_effects_layout())

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "effect_mask", "report")
    OUTPUT_TOOLTIPS = (
        "The layer with its effects, over the background.",
        "Where the effects landed: the union of every switched-on effect's footprint.",
        "One line per effect applied, with anything worth knowing (clamped sizes, resized masks).",
    )
    FUNCTION = "execute"
    CATEGORY = _CATEGORY
    DESCRIPTION = (
        "Photoshop-style layer effects in one node: drop shadow, outer glow, gradient map, gradient overlay, colour "
        "overlay, inner glow, inner shadow and stroke. Switch each on and set its controls; they are applied in the "
        "order you list, each on the result of the one before."
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @staticmethod
    def sequence(order: str, enabled: list[str]) -> list[str]:
        known = [key for key, _c, _p in _EFFECTS]
        listed = [s.strip() for s in str(order or "").replace(";", ",").split(",") if s.strip()]
        unknown = [s for s in listed if s not in known]
        if unknown:
            raise ValueError(f"Layer Effects: unknown effect(s) in order: {', '.join(unknown)}. "
                             f"Use names from: {', '.join(known)}.")
        seq = [k for k in dict.fromkeys(listed) if k in enabled]
        return seq + [k for k in known if k in enabled and k not in seq]

    def execute(self, layer_image, invert_mask, order=DEFAULT_ORDER, dissolve_seed=0, background_image=None,
                layer_mask=None, **kw):
        engines = {key: (engine, params) for key, engine, params in _EFFECTS}
        enabled = [key for key, _e, _p in _EFFECTS if kw.get(key, key == "drop_shadow")]
        seq = self.sequence(order, enabled)
        if not seq:                                        # nothing on: the layer over the background, unchanged
            img, em, rep = LayerEffectColorOverlayMEC().execute(
                layer_image, invert_mask, "normal", 0,
                "#000000", dissolve_seed=dissolve_seed, background_image=background_image, layer_mask=layer_mask)
            return img, em, "Layer Effects: no effect switched on - the layer over the background."
        matte = None
        if len(seq) > 1:                                   # the effects after the first share the original matte
            try:
                with torch.no_grad():
                    _bg, _layer, matte, _notes, _b = _prepare_compositing(
                        "Layer Effects", layer_image, background_image, layer_mask, invert_mask)
            except ValueError:
                if seq[0] != "gradient_map":               # gradient map alone needs no matte (full frame)
                    raise
                b, h, w = layer_image.shape[0], layer_image.shape[1], layer_image.shape[2]
                matte = torch.ones((b, h, w), device=layer_image.device, dtype=layer_image.dtype)
        cur_layer, cur_bg, cur_mask, cur_invert = layer_image, background_image, layer_mask, invert_mask
        effect_mask, reports = None, []
        for key in seq:
            engine, params = engines[key]
            args = {p: kw[effect_widget_name(key, p)] for p in params if effect_widget_name(key, p) in kw}
            if key == "gradient_map":
                img, em, rep = engine().execute(image=cur_layer, layer_mask=cur_mask, **args)
            else:
                img, em, rep = engine().execute(layer_image=cur_layer, invert_mask=cur_invert,
                                                dissolve_seed=dissolve_seed, background_image=cur_bg,
                                                layer_mask=cur_mask, **args)
            # the next effect works on this result, with the original matte (already resolved, so not inverted again)
            cur_layer, cur_bg, cur_mask, cur_invert = img, img, matte, False
            effect_mask = em if effect_mask is None else torch.maximum(effect_mask, em)
            reports.append(rep)
        return img, effect_mask, "\n".join(reports)


NODE_CLASS_MAPPINGS = {
    "LayerEffectsMEC": LayerEffectsMEC,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LayerEffectsMEC": "Layer Effects (C2C)",
}
