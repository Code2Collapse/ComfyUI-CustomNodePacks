/**
 * c2c_widget_cards.js — puts the shared widget card (js/c2c_ui/widget_card.js) on C2C nodes and the "?" help badge on
 * every C2C node of every pack (L9.423 / L9.426 Phase 0.2, owner decisions 2026-12-03).
 *
 * Cards (pilot set, one shape each; the rest of the packs follow per ledger):
 *   NumberLerpMEC        simple utility: a / b / t / curve, timing behind "More" (rows shown by `when`)
 *   VideoComparerC2C     settings rows above the viewer; which rows show is the A28 layout engine's call
 *   ImageMaskEditorC2C   the "Finish" options every mode shares (frame mode, grow, feather, threshold, invert)
 *   MaskOpsMEC           many modes: every widget row; mask_visibility.js stays the one visibility owner
 * Visibility owners keep deciding (js/_widget_visibility.js routes their setWidgetVisible to the card row), so a
 * card never fights c2c_mode_widgets / _c2c_node_layout / mask_visibility over a widget.
 *
 * Help: classic renderer = a "?" in the title bar (click opens the card); both renderers = node context menu
 * "About this node"; Nodes 2.0 has the "?" in the header of the nodes with a card. Content: the node's DESCRIPTION + tooltips (buildHelp).
 *
 * Setting: C2C › Appearance › Widget cards (c2c.ui.widgetCards, default on). Off = classic widgets back (live on the
 * open graph; any node created later follows the setting). The "?" badge follows c2c.ui.helpBadge.
 * Nothing here is saved: the card widget is serialize=false, open "More" folds live in node.properties.c2c_card_open.
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { mountWidgetCard, autoRows, openHelpCard, closeHelpCard, drawHelpBadge, hitsBadge, showBadge } from "./c2c_ui/index.js";
import { setWidgetVisible, vueFitNodeHeight, vueNodesActive, vueSyncNodeWidgets } from "./_widget_visibility.js";
import { stripeFor } from "./_c2c_brand.js";
import { reportFailure as __c2cReport } from "./_c2c_report.js";
import { findNodeAnywhere, linkOf } from "./_subgraph_walk.js";

const SETTING = "c2c.ui.widgetCards";
const BADGE_SETTING = "c2c.ui.helpBadge";
const C2C_PACKS = [
    "ComfyUI-CustomNodePacks", "ComfyUI-WanNodeExperiments", "ComfyUI-NukeMaxNodes", "ComfyUI-MiniMaxSuite",
    "ComfyUI-WanAnimatePreprocessV2", "ComfyUI-LTX-Enhanced", "ComfyUI-OmniScale", "ComfyUI-GLM_Image",
    "ComfyUI-WanAnimalPreprocessor", "ComfyUI-MiniMax-H3-Suite", "ComfyUI-NukeNodePack", "ComfyUI-WanAnimalPreprocess",
    "ComfyUI-H2Vault", "ComfyUI-MAGI2", "ComfyUI-ObsidianImage", "ComfyUI-3d-Crazy-Exp",
].map((p) => p.toLowerCase());

/** The pack folder of a definition ("custom_nodes.ComfyUI-X.nodes" -> "comfyui-x"), or null when not a C2C pack. */
export function c2cFolder(nodeData) {
    const mod = String(nodeData?.python_module || "").toLowerCase();
    const m = mod.match(/^custom_nodes\.([^.]+)/);
    if (!m) return null;
    const f = m[1].replace(/@.*$/, "");
    return C2C_PACKS.includes(f) ? f : null;
}

const notNormalised = (v) => String(v) !== "normalised t";

/** Pilot card configs: node type -> (nodeData) => rows. Ids, inputs, outputs and defaults are never changed. */
export const CARDS = {
    NumberLerpMEC: (d) => [
        { widget: "a", label: "From (a)" },
        { widget: "b", label: "To (b)" },
        { widget: "t", label: "Amount (t)", hint: true },
        // the lerp panel (js/c2c_lerp_panel.js) has the curve chips: no second copy in the card; the widget stays
        { widget: "curve", kind: "hidden" },
        { group: "more", label: "Keyframes & time" },
        { widget: "keyframes", label: "Keyframes", placeholder: "e.g. 0:0, 0.5:1, 1:0" },
        { widget: "time_mode", label: "Time mode" },
        { widget: "time", label: "Time", when: (v) => notNormalised(v.time_mode) },
        { widget: "duration", label: "Duration", when: (v) => notNormalised(v.time_mode) },
        { widget: "loop", label: "Loop", when: (v) => notNormalised(v.time_mode) },
    ],
    VideoComparerC2C: (d) => autoRows(d, {
        units: { preview_fps: "fps", frame_index: "f", b_offset: "f" },
        labels: { file_a: "File A", file_b: "File B", file_c: "File C", file_d: "File D", preview_fps: "Preview fps",
            b_offset: "B offset", label_a: "Label A", label_b: "Label B", label_c: "Label C", label_d: "Label D",
            align_b: "Align B", save_name: "Save name" },
        ...(hasSectionLayout(d) ? {} : {
            more: ["label_a", "label_b", "label_c", "label_d", "file_c", "file_d", "b_offset", "preview_fps", "metrics"],
            moreLabel: "More",
        }),
    }),
    ImageMaskEditorC2C: (d) => [
        { section: "Finish" },
        ...autoRows(d, {
            only: ["frame_mode", "grow", "feather", "threshold", "invert"],
            units: { grow: "px", feather: "px" },
            hints: ["grow"],
        }),
    ],
    MaskOpsMEC: (d) => autoRows(d, { units: { sam_box_crop_pad: "" }, labels: { sam_model_name: "SAM model" } }),  // a share of the box, not px
    MaskRefineMEC: (d) => autoRows(d, {
        units: { grow_frames: "f", smooth_frames: "f", feather_sigma: "px", uncertainty_band_px: "px", anchor_grow_px: "px" },
    }).map((r) => (r.widget === "clean_preset" ? { ...r, kind: "hidden" } : r)),
    FluidShotEncoderMEC: (d) => {
        const rows = autoRows(d, {
            units: { pad_to_multiple: "px", max_px_per_frame: "px" },
            labels: { pad_to_multiple: "Pad to multiple" },
        });
        const padIdx = rows.findIndex((r) => r.widget === "pad_to_multiple");
        const gridIdx = rows.findIndex((r) => r.widget === "frame_grid");
        if (padIdx >= 0 && gridIdx >= 0 && padIdx !== gridIdx + 1) {
            const [padRow] = rows.splice(padIdx, 1);
            const targetIdx = rows.findIndex((r) => r.widget === "frame_grid") + 1;
            rows.splice(targetIdx, 0, padRow);
        }
        return rows;
    },
    FluidShotDecoderMEC: (d) => {
        const rows = autoRows(d, {
            units: { shutter_angle: "°" },
            labels: { count_change: "If count changed" },
        });
        const ccIdx = rows.findIndex((r) => r.widget === "count_change");
        if (ccIdx >= 0) {
            const [ccRow] = rows.splice(ccIdx, 1);
            ccRow.when = (v) => v.allow_approximate !== false;
            const aaIdx = rows.findIndex((r) => r.widget === "allow_approximate");
            rows.splice(aaIdx >= 0 ? aaIdx + 1 : rows.length, 0, ccRow);
        }
        return rows;
    },
    FilmGrainMEC: (d) => {
        const all = autoRows(d, {
            units: { stock_strength: "×", frame_offset: "f", auto_amount: "×", auto_size: "×", auto_color: "×" },
            labels: { stock_strength: "Look strength" },
        }).filter((r) => r.widget !== undefined);
        const byName = new Map(all.map((r) => [r.widget, { ...r }]));
        const take = (names, group = null) => {
            const out = [];
            for (const n of names) {
                const r = byName.get(n);
                if (!r) continue;
                byName.delete(n);
                delete r.group;
                if (group) r.group = group;
                out.push(r);
            }
            return out;
        };
        const rows = take(["stock", "stock_strength", "amount", "size", "roughness", "color", "animate", "seed", "preview"]);
        const addGroup = (group, label, names) => {
            const items = take(names, group);
            if (items.length) rows.push({ group, label }, ...items);
        };
        addGroup("video", "Video", ["seed_mode", "frame_offset"]);
        addGroup("hdr", "HDR", ["grain_space"]);
        addGroup("auto", "Auto", ["auto", "auto_amount", "auto_size", "auto_color"]);
        const extra = [...byName.values()].map((r) => ({ ...r, group: "more" }));
        if (extra.length) rows.push({ group: "more", label: "More" }, ...extra);
        return rows;
    },
    SAMMaskGeneratorMEC: (d) => {
        const rows = autoRows(d, { labels: { sam_model_name: "SAM model" } });
        const i = rows.findIndex((r) => r.widget === "sam_model_name");
        if (i > 0) {
            const [sam] = rows.splice(i, 1);
            delete sam.group;
            rows.unshift(sam);
        }
        return rows;
    },
    VFXElementReplacePrepC2C: (d) => autoRows(d, {
        units: { target_size: "px", mask_expand_px: "px", control_mask_dilate_px: "px" },
        more: ["control_mask_dilate_px", "ref_fill_ratio", "control_guide_mode"],
        moreLabel: "Advanced Prep & Control Guide",
    }),
    VFXElementCompositeProC2C: (d) => autoRows(d, {
        units: { mask_grow_px: "px", feather_px: "px", max_shift_px: "px" },
        labels: { preserve_hdr: "Keep HDR light" },
        more: ["pyramid_levels", "max_shift_px", "micro_detail_boost", "register_mode", "lighting_preserve", "feather_mode"],
        moreLabel: "Registration, Lighting & Rust Feather",
    }),
    VFXLookDevFinishC2C: (d) => autoRows(d, {
        units: { sss_radius_px: "px", light_wrap_radius_px: "px" },
        more: ["sss_radius_px", "light_wrap_radius_px", "sss_tint_r", "sss_tint_g", "sss_tint_b"],
        moreLabel: "SSS Scatter & Light-Wrap Tuning",
    }),
    VFXCleanPlateProC2C: (d) => autoRows(d, {
        units: { click_max_radius_px: "px", mask_grow_px: "px", inward_feather_px: "px", source_frames: "f" },
        labels: { plate_motion: "Moving camera", ignore_match_error: "Ignore match error" },
        more: ["click_color_tolerance", "click_max_radius_px", "smooth_iters", "inward_feather_px", "ignore_match_error"],
        moreLabel: "Click Flood & Diffusion Tuning",
    }),
    VFXBeautySkinPrepC2C: (d) => autoRows(d, {
        units: { smooth_radius_px: "px", inward_feather_px: "px" },
        more: ["edge_preserve_range", "inward_feather_px", "redness_reduce", "micro_pore_sharpen"],
        moreLabel: "Color Correction & Micro-Pores",
    }),
    VFXMergeProC2C: (d) => autoRows(d, {
        units: { light_wrap_radius_px: "px" },
        labels: { negative_values: "Below 0", merge_space: "Merge in" },
        more: ["fg_premultiplied", "edge_light_wrap", "light_wrap_radius_px"],
        moreLabel: "HDR & Interactive Light-Wrap",
    }),
    AlphaDespillEdgeProC2C: (d) => autoRows(d, {
        units: { edge_extend_px: "px", edge_choke_px: "px" },
        more: ["core_threshold", "premult_output", "edge_choke_px", "use_rust_voronoi_extend"],
        moreLabel: "Choke & Rust Voronoi Extend",
    }),
    OpticalLensDistortC2C: (d) => autoRows(d, {
        units: { chromatic_aberration_px: "px" },
        more: ["p1", "p2", "border_mode", "chromatic_aberration_px"],
        moreLabel: "Decentering & Chromatic Aberration",
    }),
    LoadVideoC2C: (d) => autoRows(d, {
        units: { force_rate: "fps", custom_width: "px", custom_height: "px", frame_load_cap: "f",
            skip_first_frames: "f", seconds_cap: "s", handle_frames: "f", handle_target: "f", sequence_fps: "fps" },
        ...(hasSectionLayout(d) ? {} : {
            more: ["crop_x", "crop_y", "crop_w", "crop_h", "decoder", "seconds_cap", "divisible_by",
                "audio_when_missing", "handles", "handle_frames", "handle_target", "handle_side", "handle_grid",
                "handle_custom_step", "handle_custom_plus", "colorspace_in", "working_space", "name_prefix",
                "name_suffix", "extra_handles", "location", "path", "source_mode", "sequence_fps", "frame_range",
                "reverse", "frame_offset", "missing_frames", "edge_policy", "exr_layer", "exr_window", "exr_alpha", "par_mode"],
            moreLabel: "Advanced & Sequence",
        }),
    }),
    SaveVideoC2C: (d) => autoRows(d, {
        units: { fps: "fps", gop: "f", bitrate_kbps: "kbps", trim_frames: "f", review_slate_frames: "f", tile_size: "px" },
    }),
    GNMFaceGuideC2C: (d) => {
        const rows = autoRows(d, {
            units: { grow: "%", edge_softness: "%", lip_seal: "%", fit_width: "px", mouth_delay: "f" },
        });
        const rampIdx = rows.findIndex((r) => r.widget === "mouth_delay_frames");
        const delayIdx = rows.findIndex((r) => r.widget === "mouth_delay");
        if (rampIdx >= 0 && delayIdx >= 0 && rampIdx !== delayIdx + 1) {
            const [rampRow] = rows.splice(rampIdx, 1);
            const targetIdx = rows.findIndex((r) => r.widget === "mouth_delay") + 1;
            rows.splice(targetIdx, 0, rampRow);
        }
        return rows;
    },
    // L9.589 C2C Image & Fast-Mask Suite — unified AusBoss-beating studio DOM (zero duplicate widgets!)
    LoadImageC2C: (d) => autoRows(d, {
        units: { crop_x: "px", crop_y: "px", crop_w: "px", crop_h: "px", rotate_deg: "°", pad_left: "px", pad_right: "px", pad_top: "px", pad_bottom: "px" },
        more: ["transform_mode", "keep_hdr_float", "custom_path", "invert_alpha",
            "crop_x", "crop_y", "crop_w", "crop_h", "rotate_deg",
            "pad_left", "pad_right", "pad_top", "pad_bottom", "fill_mode", "fill_color", "divisible_by"],
        moreLabel: "Transform, Pad & HDR",
    }),
    // SaveImageC2C and ImageResizeC2C own 100% bespoke single-card studios in c2c_image_suite.mjs (zero double card!)
    SaveImageC2C: () => null,
    ImageResizeC2C: () => null,
    ImageCropRotatePadC2C: (d) => autoRows(d, {
        units: { crop_x: "px", crop_y: "px", crop_w: "px", crop_h: "px", rotate_deg: "°", pad_left: "px", pad_right: "px", pad_top: "px", pad_bottom: "px" },
        more: ["crop_x", "crop_y", "crop_w", "crop_h", "rotate_deg",
            "pad_left", "pad_right", "pad_top", "pad_bottom", "fill_mode", "fill_color", "divisible_by", "clamp"],
        moreLabel: "Exact Coordinates",
    }),
    // L9.589 Waves 2-4
    RealignToSourceC2C: (d) => autoRows(d, {
        units: { max_shift_px: "px", downscale_width: "px" },
    }),
    KeepDetailC2C: (d) => autoRows(d, {
        units: { radius: "px" },
    }),
    ColorMatchC2C: (d) => autoRows(d, {
        units: { spatial_radius_px: "px" },
        more: ["luma_strength", "chroma_strength", "temporal_smooth", "spatial_radius_px", "reference_mode", "apply_to_mask_only", "preserve_highlights", "clamp"],
        moreLabel: "Advanced Grading & Temporal",
    }),
    ImageToolboxC2C: (d) => autoRows(d, {
        units: { exposure_ev: "EV", rotate_90: "°", batch_split_at: "f" },
        more: ["lift", "gain", "sharpen", "denoise", "flip", "rotate_90", "batch_split_at", "clamp"],
        moreLabel: "Detail & Transform",
    }),
    EditLockC2C: (d) => autoRows(d, {
        units: { feather_px: "px" },
    }),
    EditLockRestoreC2C: (d) => autoRows(d, {
        units: { feather_px: "px" },
    }),
    LaMaInpaintC2C: (d) => autoRows(d, {
        units: { mask_grow_px: "px", feather_px: "px", tile_size: "px" },
    }),
    MaskByNameC2C: (d) => autoRows(d, {
        units: { expand_px: "px", feather_px: "px" },
        more: ["min_presence"],
        moreLabel: "Advanced",
    }),
    MaskByTouchC2C: (d) => autoRows(d, {
        units: { expand_px: "px", feather_px: "px" },
        more: ["points_json", "boxes_json", "expand_px", "feather_px", "fill_holes", "invert", "bg_mode"],
        moreLabel: "Matte Refine & Raw JSON",
    }),
    LatentMaskOpsC2C: (d) => autoRows(d, {
        units: {
            despeckle_px: "px", close_gaps_px: "px", temporal_expand: "f", temporal_smooth: "f",
            expand_px: "px", feather_px: "px", bead_feather_px: "px", custom_spatial_stride: "px", custom_temporal_stride: "f",
        },
        more: [
            "black_point", "white_point", "despeckle_px", "fill_holes", "close_gaps_px",
            "temporal_expand", "temporal_smooth", "edge_low", "edge_high",
            "min_denoise", "max_denoise", "custom_spatial_stride", "custom_temporal_stride", "bead_feather_px",
        ],
        moreLabel: "Advanced Mask, Denoise & Stride",
    }),
    // MiniMax H3 Suite — daily-driver VFX control, scheduling, and finishing nodes
    MiniMaxH3_SwapControl: (d) => autoRows(d, {
        units: { width: "px", height: "px", line_width: "px", face_line_width: "px", mask_feather: "px" },
        more: ["line_width", "face_line_width", "drive_jaw", "drive_mouth", "mask_pad", "mask_feather",
            "person_index", "jaw_drop_margin"],
        moreLabel: "Drawing & Mask",
    }),
    MiniMaxH3_MaskAwareControlNet: (d) => autoRows(d, {
        more: ["affect_text_rows"],
        moreLabel: "Advanced",
    }),
    MiniMaxH3_LegalScheduler: (d) => autoRows(d, {
        more: ["denoise_ladder", "trained_steps", "video_only"],
        moreLabel: "Turbo & Audio",
    }),
    MiniMaxH3_MaskToLatentSpace: (d) => autoRows(d, {
        units: { grow_spatial: "tok", grow_temporal: "tok" },
    }),
    MiniMaxH3_PlateRestore: (d) => autoRows(d, {
        units: { feather_px: "px", erode_px: "px", dilate_px: "px" },
    }),
    MiniMaxH3_DetailMatch: (d) => autoRows(d, {}),
    MiniMaxH3_LatentColorAnchor: (d) => autoRows(d, {}),
    MiniMaxH3_IdentityFusion: (d) => autoRows(d, {}),
    MiniMaxH3_ImageAndReferenceToVideo: (d) => autoRows(d, {
        units: { width: "px", height: "px", length: "f" },
    }),
    // Hero high-input VFX nodes across H3-Suite, NukeNodePack, WanAnimatePreprocessV2
    PoseAndFaceDetectionV2: (d) => autoRows(d, {
        more: listSecondaryInputs(d, ["width", "height", "detect_body", "detect_hand", "detect_face",
            "include_face", "face_crop_scale", "confidence_threshold"]),
        moreLabel: "Detector & Refinement",
    }),
    ReLight: (d) => autoRows(d, {
        more: listSecondaryInputs(d, ["light_type", "intensity", "color", "elevation", "azimuth", "softness", "ambient"]),
        moreLabel: "Light Rig & Shading",
    }),
    Transform: (d) => autoRows(d, {
        units: { rotate: "°", translate_x: "px", translate_y: "px", center_x: "px", center_y: "px" },
    }),
    CornerPin: (d) => autoRows(d, {
        more: listSecondaryInputs(d, ["to1_x", "to1_y", "to2_x", "to2_y", "to3_x", "to3_y", "to4_x", "to4_y"]),
        moreLabel: "From Pins & Filter",
    }),
    MiniMaxH3_H3PromptWriter: (d) => autoRows(d, {
        more: listSecondaryInputs(d, ["subject", "action", "camera", "lighting", "style", "mood"]),
        moreLabel: "Cinematic & Audio Details",
    }),
    MiniMaxH3_OpenRegen: (d) => autoRows(d, {
        more: listSecondaryInputs(d, ["mode", "steps", "cfg", "denoise", "seed", "strength"]),
        moreLabel: "Regen Controls",
    }),
    MiniMaxH3_V2VWindows: (d) => autoRows(d, {
        units: { window_frames: "f", overlap_frames: "f" },
        more: listSecondaryInputs(d, ["window_frames", "overlap_frames", "blend_mode", "seed"]),
        moreLabel: "Window Schedule",
    }),
    MiniMaxH3_RemakeConditioning: (d) => autoRows(d, {
        units: { width: "px", height: "px", short_edge: "px", ref_short_edge: "px", length: "f", frames: "f", keyframe_index: "f" },
        more: ["stage2_method"],
        moreLabel: "2-stage upscale (experimental)",
    }),
    MiniMaxH3_RemakeReplace: (d) => autoRows(d, {
        units: { width: "px", height: "px", short_edge: "px", ref_short_edge: "px", length: "f", frames: "f", keyframe_index: "f" },
    }),
    MiniMaxH3_BidirectionalJoin: (d) => autoRows(d, {}),
};

const WIDGET_TYPES = new Set(["INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"]);
const SECTION_WIDGETS = new Set(["_c2c_sections", "_c2c_layout_sections"]);

/** True when a node type already owns a collapsible section bar / visibility owner (_c2c_sections / _c2c_layout_sections / c2c_section).
 *  Cards STILL mount on these nodes to give them the Nightcall DOM UI, but omit their own duplicate "More" fold so
 *  the node's single section bar / visibility owner drives which card rows are visible (zero double-folding). */
export function hasSectionLayout(nodeData, node = null) {
    const name = nodeData?.name || (node ? typeOf(node) : "");
    if (node?.widgets?.some((w) => SECTION_WIDGETS.has(w?.name))) return true;
    if (name && globalThis.__c2cVisibilityOwners?.has?.(name)) return true;
    const inp = nodeData?.input || {};
    for (const part of ["required", "optional"]) {
        for (const spec of Object.values(inp[part] || {})) {
            const o = Array.isArray(spec) && spec[1] && typeof spec[1] === "object" ? spec[1] : null;
            if (o?.c2c_section) return true;
        }
    }
    return false;
}

function inputSpecEntries(nodeData) {
    const inp = nodeData?.input || {};
    const out = [];
    for (const part of ["required", "optional"]) {
        for (const [name, spec] of Object.entries(inp[part] || {})) {
            if (!Array.isArray(spec)) continue;
            const t = spec[0];
            const opts = (spec[1] && typeof spec[1] === "object") ? spec[1] : {};
            if (opts.forceInput) continue;
            const isWidget = Array.isArray(t) || WIDGET_TYPES.has(String(t || "").toUpperCase());
            if (isWidget) out.push([name, opts, part]);
        }
    }
    return out;
}

function listSecondaryInputs(nodeData, primaryNames) {
    const keep = new Set(primaryNames);
    return inputSpecEntries(nodeData).map(([n]) => n).filter((n) => !keep.has(n));
}

/** Universal auto-card builder for ANY C2C/H3/Nuke/Wan/LTX/GLM node without a bespoke CARDS entry.
 *  - When the node already has a native section layout / visibility owner (SaveVideoC2C, FolderVersionIncrementer,
 *    MaskOpsMEC, etc.), renders all rows flat without a second fold so only the node's section chips fold them.
 *  - Otherwise caps visible primary rows at 6 when a node has > 8 widgets behind a single "More" disclosure. */
export function buildUniversalRows(nodeData, node = null) {
    const entries = inputSpecEntries(nodeData);
    if (!entries.length) return null;
    if (hasSectionLayout(nodeData, node)) {
        return autoRows(nodeData, { labels: { sam_model_name: "SAM model" } });
    }
    let more = [];
    let moreLabel = "More";
    if (entries.length > 8) {
        more = entries.slice(6).map(([n]) => n);
        moreLabel = "More";
    }
    return autoRows(nodeData, { more, moreLabel, labels: { sam_model_name: "SAM model" } });
}

const getSetting = (id, dflt) => {
    try { const v = app.ui?.settings?.getSettingValue?.(id); return v === undefined || v === null ? dflt : v; }
    catch (_e) { return dflt; }
};
const cardsOn = () => getSetting(SETTING, true) !== false;
const badgeOn = () => getSetting(BADGE_SETTING, true) !== false;

let HELP_NODE = null;          // weak in effect: cleared when the card closes or its node is removed
function helpFor(node) {
    const d = node?.constructor?.nodeData;
    if (!d) return;
    HELP_NODE = node;
    openHelpCard(d, { node, accent: stripeFor(c2cFolder(d) || ""), title: node.title, onClose: () => { HELP_NODE = null; } });
}
function closeHelpCardFor(node) {
    if (HELP_NODE && HELP_NODE === node) { closeHelpCard(); HELP_NODE = null; }
}

function helpButton(node) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "c2c-card__help";
    b.textContent = "?";
    b.title = "About this node (help)";
    b.setAttribute("aria-label", "About this node");
    Object.assign(b.style, {
        position: "absolute", right: "38px", top: "50%", transform: "translateY(-50%)",
        width: "18px", height: "18px", borderRadius: "9px", padding: "0", cursor: "pointer",
        border: "1px solid var(--c2c-node-stripe, currentColor)", background: "transparent",
        color: "inherit", fontSize: "11px", fontWeight: "600", lineHeight: "1",
    });
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.addEventListener("click", (e) => { e.stopPropagation(); helpFor(node); });
    return b;
}

/** Nodes 2.0: the "?" sits in the node's header, left of the wolf badge, as the classic title bar has it. In the card
 *  it covered the first row's control. The frontend builds a new header each time it mounts the node (subgraph, undo),
 *  and the card gets its size again at that moment. */
function keepHelpInHeader(node, state) {
    const root = state.element;
    if (!root || typeof ResizeObserver === "undefined") return;
    const button = helpButton(node);
    const place = () => {
        const header = node.__c2cCard === state && badgeOn() ? root.closest(".lg-node")?.querySelector(".lg-node-header") : null;
        if (!header) { button.remove(); return; }
        if (button.parentElement === header) return;
        for (const old of header.querySelectorAll(".c2c-card__help")) old.remove();
        header.append(button);
    };
    state.placeHelp = place;
    const ro = new ResizeObserver(place);
    ro.observe(root);
    const origDispose = state.dispose;
    state.dispose = () => {
        try { ro.disconnect(); } catch (_e) { /* ignore */ }
        try { button.remove(); } catch (_e) { /* ignore */ }
        origDispose?.();
    };
}

function fitNode(node, opts) {
    vueSyncNodeWidgets(node);
    vueFitNodeHeight(node, opts);
}

/** Mount the card on one node (no-op when off, unknown type, or already mounted). */
/** The node's type. fe 1.53 fires the `nodeCreated` hook INSIDE the constructor, before LiteGraph.createNode sets
 *  node.type (measured live L9.423: every pilot showed card null), so the definition's name is the reliable key. */
export const typeOf = (node) => node?.type || node?.constructor?.nodeData?.name || node?.constructor?.comfyClass || "";

function ensureLiveBar(node, state) {
    const root = state?.element;
    if (!root) return null;
    let bar = root.querySelector(".c2c-card__live");
    if (!bar) {
        bar = document.createElement("div");
        bar.className = "c2c-card__live";
        bar.hidden = true;
        bar.innerHTML = `<span class="c2c-card__live-dot"></span><span class="c2c-card__live-text"></span><span class="c2c-card__live-bar"><span class="c2c-card__live-fill"></span></span>`;
        root.appendChild(bar);
    }
    return bar;
}

function setNodeLiveStatus(node, mode, text, pct = null) {
    const st = node?.__c2cCard;
    if (!st) return;
    const bar = ensureLiveBar(node, st);
    if (!bar) return;
    const wasHidden = bar.hidden;
    bar.hidden = false;
    bar.classList.remove("is-run", "is-ok", "is-err");
    if (mode) bar.classList.add(mode);
    const label = bar.querySelector(".c2c-card__live-text");
    if (label) label.textContent = text;
    const fill = bar.querySelector(".c2c-card__live-fill");
    const track = bar.querySelector(".c2c-card__live-bar");
    if (track && fill) {
        if (pct === null || pct === undefined) {
            track.style.display = "none";
        } else {
            track.style.display = "";
            fill.style.width = `${Math.max(0, Math.min(100, Math.round(pct)))}%`;
        }
    }
    if (wasHidden) st.refreshSoon?.();
}

function setNodeNote(node, text, level = "info", onClick = null) {
    const st = node?.__c2cCard;
    if (!st) return;
    const root = st.el;
    if (!root) return;
    let note = root.querySelector(".c2c-card__note");
    if (!text) {
        if (note && !note.hidden) {
            note.hidden = true;
            st.refreshSoon?.();
        }
        return;
    }
    let created = false;
    if (!note) {
        created = true;
        note = document.createElement("div");
        note.className = "c2c-card__note";
        note.style.cssText = "font-size:11px;line-height:1.3;padding:4px 7px;margin-top:4px;border-radius:4px;border:1px solid var(--cu-edge);background:var(--cu-panel);color:var(--cu-ink-soft);word-break:break-word;";
        root.appendChild(note);
    }
    const wasHidden = note.hidden;
    const prevText = note.textContent || "";
    note.hidden = false;
    note.textContent = text;
    if (level === "warn") {
        note.style.borderColor = "color-mix(in srgb, var(--cu-warn) 55%, var(--cu-edge))";
        note.style.color = "var(--cu-warn)";
    } else {
        note.style.borderColor = "var(--cu-edge)";
        note.style.color = "var(--cu-ink-soft)";
    }
    note.style.cursor = typeof onClick === "function" ? "pointer" : "";
    note.onclick = typeof onClick === "function" ? (e) => { e.stopPropagation(); onClick(); } : null;
    if (created || wasHidden || prevText.length !== text.length) st.refreshSoon?.();
}

const NODE_RUN_START = new Map();
let LIVE_WIRED = false;
function wireLiveExecutionEvents() {
    if (LIVE_WIRED || !api?.addEventListener) return;
    LIVE_WIRED = true;
    const findNode = (id) => {
        if (id == null) return null;
        const hit = findNodeAnywhere(id)?.node;
        if (hit) return hit;
        if (String(id).includes(":")) return null;
        return allNodes().find((n) => String(n.id) === String(id)) || null;
    };
    api.addEventListener("executing", (ev) => {
        const id = ev?.detail;
        const now = performance.now();
        for (const [prevId, t0] of [...NODE_RUN_START.entries()]) {
            if (String(prevId) !== String(id)) {
                const prevNode = findNode(prevId);
                if (prevNode) {
                    const ms = now - t0;
                    const txt = ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
                    setNodeLiveStatus(prevNode, "is-ok", `Done · ${txt}`, null);
                }
                NODE_RUN_START.delete(prevId);
            }
        }
        if (id != null) {
            NODE_RUN_START.set(String(id), now);
            const node = findNode(id);
            if (node) {
                setNodeLiveStatus(node, "is-run", "Running…", 5);
                setNodeNote(node, "", "info", null);
            }
        }
    });
    api.addEventListener("progress", (ev) => {
        const d = ev?.detail;
        if (!d || !d.max) return;
        const node = findNode(d.node);
        if (node) {
            const pct = (Number(d.value || 0) / Number(d.max)) * 100;
            setNodeLiveStatus(node, "is-run", `${d.value}/${d.max} (${Math.round(pct)}%)`, pct);
        }
    });
    api.addEventListener("execution_error", (ev) => {
        const d = ev?.detail;
        const node = findNode(d?.node_id);
        if (node) {
            NODE_RUN_START.delete(String(d?.node_id));
            setNodeLiveStatus(node, "is-err", "Error — check console", null);
        }
    });
    // L9.527 (CONTRACT O): live autobatch chunk-adapter + OOM recovery telemetry
    api.addEventListener("c2c.autobatch.decision", (ev) => {
        const d = ev?.detail;
        if (!d) return;
        const node = findNode(d.node);
        if (!node) return;
        if (d.strategy === "chunked-adapter") {
            const oom = Number(d.oom_retries || 0);
            const sec = Number.isFinite(Number(d.seconds)) ? ` · ${Number(d.seconds).toFixed(2)}s` : "";
            const oomTxt = oom > 0 ? ` · ${oom} OOM retry${oom > 1 ? "s" : ""}` : "";
            setNodeLiveStatus(node, "is-ok", `AutoBatch ${d.frames}f (${d.chunks}×${d.chunk_size}${oomTxt})${sec}`, null);
        } else if (d.strategy === "original" && d.reason) {
            setNodeLiveStatus(node, "is-ok", `AutoBatch: ${d.reason}`, null);
        }
    });
    // n55: per-node note & HDR range warnings
    api.addEventListener("c2c.node_note", (ev) => {
        const d = ev?.detail;
        if (!d) return;
        const node = findNode(d.node);
        if (!node) return;
        setNodeNote(node, d.text || "", d.level === "warn" ? "warn" : "info", null);
    });
    api.addEventListener("c2c.hdr_range", (ev) => {
        const d = ev?.detail;
        if (!d) return;
        const node = findNode(d.node);
        if (!node) return;
        const cut = Number(d.cut_pixels || 0);
        const text = String(d.text || "");
        if (!cut && !text) {
            setNodeNote(node, "", "info", null);
            return;
        }
        const phdr = Boolean(d.preserve_hdr);
        if (!phdr && cut > 0) {
            const canClick = d.type !== "ProPainterMEC" || ["temporal", "remove"].includes(String(node.widgets?.find((w) => w.name === "mode")?.value || ""));
            const onClick = canClick ? () => {
                const w = node.widgets?.find((x) => x.name === "preserve_hdr");
                if (w) {
                    w.value = true;
                    w.callback?.(true, app.canvas, node);
                    node.setDirtyCanvas?.(true, true);
                }
            } : null;
            setNodeNote(node, text, "warn", onClick);
            return;
        }
        if (phdr && d.type === "VFXElementCompositeProC2C") {
            setNodeNote(node, text, text ? "warn" : "info", null);
            return;
        }
        if (phdr && d.type === "ProPainterMEC") {
            const isWarn = text.startsWith("preserve_hdr has no effect in mode=") || text.includes("NaN or infinite");
            setNodeNote(node, text, isWarn ? "warn" : "info", null);
            return;
        }
        setNodeNote(node, text, "info", null);
    });
}

/** Query GET /c2c/autobatch/status (CONTRACT O) and show active chunk adapters + recent OOM recoveries. */
export async function showAutobatchStatus() {
    try {
        const r = await api.fetchApi("/c2c/autobatch/status");
        const j = await r.json();
        const adapters = j?.adapters?.chunk_adapters || {};
        const decisions = Array.isArray(j?.adapters?.decisions) ? j.adapters.decisions : [];
        const names = Object.entries(adapters).map(([k, v]) => `${k} (${v?.validated === true ? "ok" : v?.validated === false ? "fail" : "ready"})`);
        const oomTotal = decisions.reduce((s, d) => s + Number(d?.oom_retries || 0), 0);
        const msg = `Chunk adapters (${names.length}): ${names.join(", ") || "none"}\nRecent decisions: ${decisions.length} · Total OOM recoveries: ${oomTotal}`;
        app.extensionManager?.toast?.add?.({ severity: "info", summary: "C2C AutoBatch Telemetry", detail: msg, life: 7000 });
    } catch (_e) { /* ignore */ }
}

/** Pre-flight graph check for common VFX / H3 footguns (right-click any C2C node -> Pre-flight check). */
export function runPreflightCheck() {
    const issues = [];
    const infos = [];
    const nodes = allNodes();
    for (const n of nodes) {
        if (n.mode === 2 || n.mode === 4) continue; // muted or bypassed
        const t = typeOf(n);
        if (t === "MiniMaxH3_SwapControl") {
            const style = n.widgets?.find((w) => w.name === "render_style")?.value;
            const jaw = n.widgets?.find((w) => w.name === "drive_jaw")?.value;
            if (style === "swap_lines" && jaw !== false) {
                infos.push(`[#${n.id} ${n.title}] render_style='swap_lines' (legacy compat) with drive_jaw=True — valid choice; switch to 'openpose_dots' if you see a jawline wire.`);
            }
        }
        if (t === "NKDSigmasCurve") {
            const hasH3 = nodes.some((m) => String(typeOf(m)).startsWith("MiniMaxH3"));
            if (hasH3) {
                issues.push(`[#${n.id} ${n.title}] NKDSigmasCurve outputs an unshifted linear curve — H3 requires shift=12 (use BasicScheduler 'simple').`);
            }
        }
        if (t === "SetLatentNoiseMask") {
            const maskIn = n.inputs?.find((i) => i.name === "mask");
            const g = n.graph || app.graph;
            const link = maskIn?.link != null ? linkOf(g, maskIn.link) : null;
            const src = link ? (g?.getNodeById?.(link.origin_id) || nodes.find((m) => m.graph === g && m.id === link.origin_id)) : null;
            if (src && /Feather|Blur/i.test(typeOf(src))) {
                issues.push(`[#${n.id} SetLatentNoiseMask] wired from feathered mask (#${src.id} ${typeOf(src)}). MiniMax H3 requires a hard binary 0/1 latent mask.`);
            }
        }
    }
    const lines = [
        ...issues.map((s) => `• ${s}`),
        ...infos.map((s) => `ℹ ${s}`),
    ];
    const severity = issues.length ? "warn" : (infos.length ? "info" : "success");
    const msg = lines.length
        ? `C2C Pre-Flight Check (${issues.length} warning(s), ${infos.length} info):\n\n` + lines.join("\n")
        : "C2C Pre-Flight Check: all clear (no H3/VFX wiring issues found).";
    try { app.extensionManager?.toast?.add?.({ severity, summary: "C2C Pre-Flight", detail: msg, life: 7000 }); }
    catch (_e) { /* toast unavailable */ }
    if (!app.extensionManager?.toast?.add && typeof console !== "undefined") console.info(msg);
    return issues;
}

/** Strip redundant V3 Autogrow dot prefixes on display-only slot labels (e.g. `masks.mask_0` -> `mask 0`,
 *  `masks.mask` -> `mask`) without touching `slot.name` so saved workflows and API prompts stay 100% intact. */
function cleanAutogrowSlotLabels(node) {
    if (!node?.inputs?.length) return;
    for (const inp of node.inputs) {
        if (!inp || typeof inp.name !== "string" || !inp.name.includes(".")) continue;
        if (inp.label && inp.label !== inp.name) continue;
        const dot = inp.name.indexOf(".");
        const suffix = inp.name.slice(dot + 1);
        if (!suffix) continue;
        inp.label = suffix.replace(/_/g, " ");
    }
}

export function mountCard(node) {
    cleanAutogrowSlotLabels(node);
    if (!cardsOn() || !node || node.__c2cCard || node.__c2cCardGone) return null;
    const d = node.constructor?.nodeData;
    if (!d || !c2cFolder(d)) return null;
    const make = CARDS[typeOf(node)];
    const rows = make ? make(d) : buildUniversalRows(d, node);
    if (!rows || !rows.length) return null;
    try {
        wireLiveExecutionEvents();
        const state = mountWidgetCard(node, {
            rows, nodeData: d, accent: stripeFor(c2cFolder(d) || ""), fit: fitNode,
            minWidth: typeOf(node) === "NumberLerpMEC" ? 260 : 300,
        });
        if (state) keepHelpInHeader(node, state);
        if (state && vueNodesActive()) {
            vueSyncNodeWidgets(node);
            if (!node.__c2cFromWorkflow) vueFitNodeHeight(node);
            else if (!node.__c2cPlayer && state.managed.length >= 10) vueFitNodeHeight(node, { healBloatedOnly: true });
        }
        try { node.__c2cOnRelayout?.(); } catch (_e) { /* cosmetic */ }
        return state;
    } catch (err) {
        __c2cReport("c2c_widget_cards", err);
        return null;
    }
}

/** Take the card off and give the classic widgets back, honouring what the node's visibility owner wants. */
export function unmountCard(node) {
    const st = node?.__c2cCard;
    if (!st) return;
    const managed = [...st.managed];
    st.dispose();
    for (const w of managed) {
        const want = w.__c2cWanted !== false;
        w.__c2cWanted = undefined;
        setWidgetVisible(w, want);
    }
    try { node.__c2cOnRelayout?.(); } catch (_e) { /* cosmetic */ }
    try {
        if (vueNodesActive()) fitNode(node);
        else node.setSize([node.size[0], node.computeSize()[1]]);
    } catch (_e) { /* cosmetic */ }
    node.setDirtyCanvas?.(true, true);
}

function allNodes() {
    const out = new Set();
    const walk = (g) => {
        for (const n of g?._nodes || g?.nodes || []) out.add(n);
        for (const sg of g?.subgraphs?.values?.() || []) walk(sg);
    };
    walk(app.graph);
    walk(app.canvas?.graph);
    return [...out];
}

function onCardsSetting(v) {
    try {
        for (const n of allNodes()) {
            const d = n?.constructor?.nodeData;
            if (!d || !c2cFolder(d)) continue;
            if (v === false) unmountCard(n); else mountCard(n);
        }
    } catch (err) { __c2cReport("c2c_widget_cards", err); }
}

function installHelpBadge(nodeType) {
    const P = nodeType.prototype;
    if (P.__c2cHelpBadge) return;
    P.__c2cHelpBadge = true;
    const accent = stripeFor(c2cFolder(nodeType.nodeData) || "");
    const ownFg = P.onDrawForeground;
    P.onDrawForeground = function (ctx) {
        const r = ownFg?.apply(this, arguments);
        try {
            if (badgeOn() && !vueNodesActive()) {
                drawHelpBadge(ctx, this, { accent, scale: app.canvas?.ds?.scale ?? 1 });
            }
        } catch (_e) { /* cosmetic */ }
        return r;
    };
    const ownDown = P.onMouseDown;
    P.onMouseDown = function (e, pos, canvas) {
        try {
            const th = globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
            if (badgeOn() && !vueNodesActive() && showBadge(this.size?.[0] ?? 0, this.flags?.collapsed)
                && hitsBadge(pos, this.size[0], th)) {
                helpFor(this);
                return true;                     // consumed: no node drag / title edit
            }
        } catch (_e) { /* fall through */ }
        return ownDown?.apply(this, arguments);
    };
    const ownMenu = P.getExtraMenuOptions;
    P.getExtraMenuOptions = function (canvas, options) {
        const r = ownMenu?.apply(this, arguments);
        try {
            const node = this;
            options?.push?.(
                { content: "About this node (C2C help)", callback: () => helpFor(node) },
                { content: "C2C Pre-Flight Check (graph guard)", callback: () => runPreflightCheck() },
                { content: "C2C AutoBatch Telemetry (chunk adapters)", callback: () => showAutobatchStatus() },
            );
        } catch (_e) { /* ignore */ }
        return r;
    };
}

app.registerExtension({
    name: "C2C.WidgetCards",
    settings: [
        {
            id: SETTING,
            name: "C2C › Appearance › Widget cards",
            category: ["C2C", "Appearance", SETTING],
            tooltip: "Compact settings cards on C2C nodes: drag a number to scrub it (Shift = fine), double-click any "
                + "value to type it (sums like 1024*1.5 work), More folds secondary settings. Off = the classic "
                + "ComfyUI widget rows. Saved workflows are the same either way.",
            type: "boolean",
            defaultValue: true,
            onChange: (v) => onCardsSetting(v),
        },
        {
            id: BADGE_SETTING,
            name: "C2C › Appearance › Help badge (?) on node titles",
            category: ["C2C", "Appearance", BADGE_SETTING],
            tooltip: "A small ? in the title bar of every C2C node opens a help card built from the node's own "
                + "description and tooltips. The node menu always has 'About this node'.",
            type: "boolean",
            defaultValue: true,
            onChange: () => {
                try {
                    app.graph?.setDirtyCanvas?.(true, true);
                    for (const n of allNodes()) n.__c2cCard?.placeHelp?.();
                } catch (_e) { /* ignore */ }
            },
        },
    ],
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!c2cFolder(nodeData)) return;
        try { installHelpBadge(nodeType); } catch (err) { __c2cReport("c2c_widget_cards", err); }
        if (CARDS[nodeData?.name] || inputSpecEntries(nodeData).length > 0) {
            installCardLifecycle(nodeType);
        }
    },
});

/**
 * Mount after the node exists (microtask after onNodeCreated: every extension's onNodeCreated has run, so the viewer /
 * panels exist and the card lands after the last saved widget; a loaded node is configured by then). Release on
 * onRemoved (both renderers, also a subgraph convert's old instance); a node that is added back gets a new card.
 */
export function installCardLifecycle(nodeType) {
    const P = nodeType.prototype;
    if (P.__c2cCardLifecycle) return;
    P.__c2cCardLifecycle = true;
    const ownCreated = P.onNodeCreated;
    P.onNodeCreated = function (...a) {
        const r = ownCreated?.apply(this, a);
        const node = this;
        queueMicrotask(() => { if (node.graph) mountCard(node); });
        return r;
    };
    const ownConfigure = P.onConfigure;
    P.onConfigure = function (...a) {
        this.__c2cFromWorkflow = true;
        const savedH = Number(a[0]?.size?.[1]);
        if (savedH > 0) {
            this.__c2cSavedH = savedH;
            clearTimeout(this.__c2cSavedHTimer);
            this.__c2cSavedHTimer = setTimeout(() => { delete this.__c2cSavedH; delete this.__c2cSavedHTimer; }, 2500);
        }
        return ownConfigure?.apply(this, a);
    };
    const ownAdded = P.onAdded;
    P.onAdded = function (...a) {
        const r = ownAdded?.apply(this, a);
        const node = this;
        node.__c2cCardGone = false;
        if (!node.__c2cCard) queueMicrotask(() => { if (node.graph) mountCard(node); });
        return r;
    };
    const ownConn = P.onConnectionsChange;
    P.onConnectionsChange = function (...a) {
        const r = ownConn?.apply(this, a);
        try { cleanAutogrowSlotLabels(this); } catch (_e) { /* cosmetic */ }
        return r;
    };
    const ownRemoved = P.onRemoved;
    P.onRemoved = function (...a) {
        const r = ownRemoved?.apply(this, a);
        try { releaseCard(this); } catch (err) { __c2cReport("c2c_widget_cards", err); }
        return r;
    };
}

/** Free everything a card holds for a removed node: listeners, socket accessors, chained callbacks, the element. */
export function releaseCard(node) {
    node.__c2cCardGone = true;
    closeHelpCardFor(node);
    const st = node?.__c2cCard;
    if (st) st.dispose();
}
