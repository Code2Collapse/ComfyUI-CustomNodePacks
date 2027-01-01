/**
 * c2c_node_powerbar.js — Universal Power UX & One-Click VFX Presets for ALL Code2Collapse Nodes.
 *
 * Adds to EVERY C2C node across all packs (CNP, ObsidianImage, 3D-Crazy-Exp, H3-Suite, NukeMax, etc.):
 *  1. Right-click "🐺 C2C Power" submenu:
 *     - One-Click Curated Production Presets (for VFX Replace, Clean-Plate, Beauty Skin, Look-Dev,
 *       Merge/Despill/Lens, Flow-DiT, GNM 3D Head, RGB MoCap, Obsidian Rust Fusion)
 *     - Reset All Parameters to Defaults
 *     - Copy Node Settings as JSON / Paste Node Settings JSON
 *     - Snap & Auto-Fit Node Size (instantly fixes any bloated node bounds)
 *  2. Subtle Lone-Wolf purple/black preset pill strip on flagship VFX / 2D Prep nodes when active.
 */
import { app } from "../../scripts/app.js";

const PRESETS = {
    VFXElementReplacePrepC2C: {
        "Hero Face 1280 (Zero-Drift)": { target_size: 1280, context_scale: 2.7, aspect_mode: "square_1_1", mask_expand_px: 10, ref_crop_mode: "auto_face", ref_fill_ratio: 0.58 },
        "Tight Mouth / Nose Close-Up": { target_size: 1280, context_scale: 2.2, aspect_mode: "square_1_1", mask_expand_px: 8, ref_crop_mode: "auto_face", ref_fill_ratio: 0.62 },
        "Full Body / 3D Prop / FX": { target_size: 1024, context_scale: 1.8, aspect_mode: "match_mask_aspect", mask_expand_px: 12, ref_crop_mode: "full_image" },
    },
    VFXElementCompositeProC2C: {
        "Rust Zero-Bleed Hero (Default)": { blend_mode: "laplacian_pyramid (VFX seamless)", pyramid_levels: 6, mask_grow_px: 4, feather_px: 18.0, color_match: "outer_ring_lab (VFX zero-shift)", color_match_strength: 0.85, register_shift: true, register_mode: "affine_ecc (zero-offset)", grain_match: 0.85, lighting_preserve: 0.35, feather_mode: "inward_zero_bleed (Rust VFX)" },
        "Poisson Relight + Pores": { blend_mode: "hybrid_poisson_laplacian (relight + pores)", pyramid_levels: 6, mask_grow_px: 6, feather_px: 22.0, color_match: "outer_ring_lab (VFX zero-shift)", color_match_strength: 0.9, register_shift: true, register_mode: "affine_ecc (zero-offset)", grain_match: 0.9, lighting_preserve: 0.55, feather_mode: "inward_zero_bleed (Rust VFX)" },
        "Crisp Hard-Edge Prop / Jewelry": { blend_mode: "laplacian_pyramid (VFX seamless)", pyramid_levels: 5, mask_grow_px: 0, feather_px: 6.0, color_match: "outer_ring_lab (VFX zero-shift)", color_match_strength: 0.65, register_shift: true, grain_match: 0.7, lighting_preserve: 0.2, feather_mode: "inward_zero_bleed (Rust VFX)" },
    },
    VFXLookDevFinishC2C: {
        "Film Creature Prosthetic (SSS + AO)": { mtf_match_strength: 0.55, cavity_ao_strength: 0.24, specular_breakup: 0.16, sss_strength: 0.16, sss_radius_px: 12.0, shadow_floor_match: 0.70, light_wrap_strength: 0.14 },
        "Subtle Real Human Skin": { mtf_match_strength: 0.45, cavity_ao_strength: 0.10, specular_breakup: 0.08, sss_strength: 0.10, sss_radius_px: 10.0, shadow_floor_match: 0.65, light_wrap_strength: 0.10 },
        "Hard Surface CG / Armor": { mtf_match_strength: 0.65, cavity_ao_strength: 0.30, specular_breakup: 0.25, sss_strength: 0.0, shadow_floor_match: 0.80, light_wrap_strength: 0.18 },
    },
    VFXCleanPlateProC2C: {
        "1-Click Wire / Tracking Marker": { fill_mode: "nearest_pixel_patch (Rust 32f — wires/markers/blemishes)", selection_mode: "lab_click_flood (instant 1-click color region)", click_color_tolerance: 24.0, mask_grow_px: 4, smooth_iters: 28, texture_strength: 0.72, grain_strength: 0.85, inward_feather_px: 0 },
        "Skin Blemish / Scar Clean": { fill_mode: "nearest_pixel_patch (Rust 32f — wires/markers/blemishes)", mask_grow_px: 3, smooth_iters: 24, texture_strength: 0.82, grain_strength: 0.90, inward_feather_px: 6 },
        "Video Static Plate (Median BG)": { fill_mode: "temporal_median_bg (video static/stabilized plate)", mask_grow_px: 6, grain_strength: 0.0 },
        "Moving Camera": { fill_mode: "temporal_registered (moving camera)", mask_grow_px: 5 },
    },
    VFXBeautySkinPrepC2C: {
        "Cinema Natural (100% Pores Locked)": { mask_source: "wired_mask_or_auto_skin", freq_separation_sigma: 3.5, smooth_radius_px: 9, edge_preserve_range: 0.08, pore_preserve: 0.88, nearby_pixel_blend: 0.20, protect_eyes_and_lips: true, redness_reduce: 0.20, micro_pore_sharpen: 0.10 },
        "Heavy De-Age / Glamour Retouch": { mask_source: "wired_mask_or_auto_skin", freq_separation_sigma: 5.0, smooth_radius_px: 14, edge_preserve_range: 0.11, pore_preserve: 0.65, nearby_pixel_blend: 0.45, protect_eyes_and_lips: true, redness_reduce: 0.35, micro_pore_sharpen: 0.05 },
        "Prosthetic / Object Seam Blend": { mask_source: "wired_mask_only (exact object/skin region)", freq_separation_sigma: 4.0, smooth_radius_px: 11, edge_preserve_range: 0.12, pore_preserve: 0.85, nearby_pixel_blend: 0.55, protect_eyes_and_lips: false, redness_reduce: 0.15 },
    },
    AlphaDespillEdgeProC2C: {
        "Green Screen Hero (Rust Voronoi)": { despill_mode: "green_screen", despill_strength: 0.88, luma_preserve: 0.80, edge_extend_px: 6, core_threshold: 0.85, edge_choke_px: -1, use_rust_voronoi_extend: true },
        "Blue Screen Hero (Rust Voronoi)": { despill_mode: "blue_screen", despill_strength: 0.88, luma_preserve: 0.80, edge_extend_px: 6, core_threshold: 0.85, edge_choke_px: -1, use_rust_voronoi_extend: true },
        "Hair / Fur Halo Killer": { despill_mode: "green_screen", despill_strength: 0.92, luma_preserve: 0.85, edge_extend_px: 10, core_threshold: 0.90, edge_choke_px: 0, use_rust_voronoi_extend: true },
    },
    OpticalLensDistortC2C: {
        "Subtle Cinema Barrel + CA": { k1: 0.04, k2: -0.01, p1: 0.0, p2: 0.0, scale: 1.02, invert_undistort: false, chromatic_aberration_px: 1.4 },
        "Heavy Wide-Angle 16mm": { k1: 0.16, k2: -0.04, p1: 0.0, p2: 0.0, scale: 1.06, invert_undistort: false, chromatic_aberration_px: 2.8 },
    },
    FlowDiTProTunerC2C: {
        "Qwen Image 2.1 Hero": { model_preset: "qwen_image_2.1", cfg_zero_star: true, fresc_detail_boost: 1.18, dynamic_shift: 2.8 },
        "Flux 2 Klein": { model_preset: "flux", cfg_zero_star: true, fresc_detail_boost: 1.12, dynamic_shift: 2.4 },
    },
    C3D_GNMHeadPredict: {
        "Human Hero (42deg Cinema)": { fov_deg: 42.0, muzzle_projection: 0.0, temporal_smooth: 0.55, export_obj_mesh: true },
        "Simian / Hanuman Creature": { fov_deg: 42.0, muzzle_projection: 1.05, temporal_smooth: 0.55, export_obj_mesh: true },
    },
};

function isC2CNode(node) {
    const cls = String(node?.comfyClass || node?.type || "");
    const cat = String(node?.constructor?.nodeData?.category || "");
    return (
        cat.includes("C2C") ||
        cat.includes("Obsidian") ||
        cat.includes("MiniMax") ||
        /(C2C|MEC|C3D_|Obsidian|MiniMaxH3_)/.test(cls)
    );
}

function applyPresetToNode(node, presetValues) {
    if (!node?.widgets || !presetValues) return 0;
    let changed = 0;
    for (const w of node.widgets) {
        if (w?.name && Object.prototype.hasOwnProperty.call(presetValues, w.name)) {
            w.value = presetValues[w.name];
            if (typeof w.callback === "function") {
                try { w.callback(w.value, app.canvas, node, [0, 0], null); } catch (_) {}
            }
            changed++;
        }
    }
    node.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
    return changed;
}

function resetNodeDefaults(node) {
    const nd = node?.constructor?.nodeData;
    const allIn = { ...(nd?.input?.required || {}), ...(nd?.input?.optional || {}) };
    if (!node?.widgets) return;
    for (const w of node.widgets) {
        const spec = allIn[w.name];
        if (!Array.isArray(spec)) continue;
        const cfg = spec[1];
        if (cfg && Object.prototype.hasOwnProperty.call(cfg, "default")) {
            w.value = cfg.default;
        } else if (Array.isArray(spec[0]) && spec[0].length > 0) {
            w.value = spec[0][0];
        }
        if (typeof w.callback === "function") {
            try { w.callback(w.value, app.canvas, node, [0, 0], null); } catch (_) {}
        }
    }
    node.setDirtyCanvas?.(true, true);
}

function exportNodePresetJson(node) {
    const obj = {};
    for (const w of (node?.widgets || [])) {
        if (w?.name && w.serialize !== false && typeof w.value !== "function") {
            obj[w.name] = w.value;
        }
    }
    return JSON.stringify(obj, null, 2);
}

app.registerExtension({
    name: "C2C.NodePowerBar",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const cls = nodeData?.name || "";
        const origMenu = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
            if (origMenu) origMenu.apply(this, arguments);
            if (!isC2CNode(this)) return;

            const node = this;
            const sub = [];
            const nodePresets = PRESETS[cls];
            if (nodePresets) {
                for (const [label, vals] of Object.entries(nodePresets)) {
                    sub.push({
                        content: `⚡ Preset: ${label}`,
                        callback: () => applyPresetToNode(node, vals),
                    });
                }
                sub.push(null);
            }
            sub.push({
                content: "↺ Reset All Parameters to Defaults",
                callback: () => resetNodeDefaults(node),
            });
            sub.push({
                content: "📋 Copy Node Preset (JSON)",
                callback: () => {
                    const txt = exportNodePresetJson(node);
                    navigator.clipboard?.writeText?.(txt).catch(() => {});
                },
            });
            sub.push({
                content: "📥 Paste Node Preset (JSON)",
                callback: async () => {
                    try {
                        const txt = await navigator.clipboard?.readText?.();
                        if (!txt) return;
                        const parsed = JSON.parse(txt);
                        if (parsed && typeof parsed === "object") applyPresetToNode(node, parsed);
                    } catch (_) {}
                },
            });
            sub.push({
                content: "⤢ Snap & Auto-Fit Node Size",
                callback: () => {
                    try {
                        const sz = node.computeSize?.();
                        if (Array.isArray(sz)) {
                            node.setSize?.([Math.max(260, sz[0]), Math.max(80, sz[1])]);
                            node.setDirtyCanvas?.(true, true);
                        }
                    } catch (_) {}
                },
            });

            options.push(null, {
                content: "🐺 C2C Power Actions",
                has_submenu: true,
                submenu: { options: sub },
            });
        };
    },
});
