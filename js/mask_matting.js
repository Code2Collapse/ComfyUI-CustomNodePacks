/**
 * MaskMattingMEC — dynamic widget visibility.
 *
 * Hides / shows widgets based on the selected segmenter + matter + input_mode
 * so the node panel stays uncluttered. Widgets are hidden by setting their
 * type to "hidden" (LiteGraph respects this) and width to 0; restoring is
 * symmetric. The original type is cached on the widget under
 * ``__mec_origType``.
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    clearSavedNodeHeight,
    rememberSavedNodeHeight,
    resolveSavedNodeHeight,
    vueFitNodeHeight,
    vueNodesActive,
    vueSyncNodeWidgets,
} from "./_widget_visibility.js";
import { ensureC2CKit } from "./_c2c_ui_kit.js";
import { afterRender, rebindNode, tagDomWidget } from "./_vue_dom_rebind.js";
import { createViewer } from "./c2c_viewer/viewer.js";
import { executionIdOf } from "./c2c_viewer/transport.js";
import { openEditor, registerWindowEditor, addOpenEditorButton, createWindowViewState, createTrackHealthStrip } from "./c2c_ui/editor.js";
import { button, section, selectRow, sliderRow, toggleRow } from "./c2c_ui/components.js";

// L7.73: the live matte while the node runs (nodes/mask_matting/_live_preview.py). The server names the executing
// node by its execution id ("12" or "7:12" inside a subgraph); the viewer of the node with that id draws it, and the
// next "executing" event (another node, or the end of the run) hands the frame back to the normal result.
const LIVE_EVENT = "c2c.mask_matting.live";
const liveNodes = new Set();          // nodes with a mounted viewer
const showingLive = new Map();        // node -> execution id it is showing live

function liveNodeFor(d) {
    const ids = [d?.node, d?.display_node].filter((v) => v != null && v !== "").map(String);
    if (!ids.length) return null;
    const root = app.rootGraph ?? app.graph;
    for (const node of liveNodes) {
        if (!node.graph || !node.__c2cViewer) continue;
        const id = executionIdOf(root, node);
        if (id && ids.includes(id)) return { node, id };
    }
    return null;
}

function onLive(d) {
    const hit = liveNodeFor(d);
    if (!hit) return;
    showingLive.set(hit.node, hit.id);
    hit.node.__c2cViewer.showLive(d);
}

function endLive(runningId = null) {
    for (const [node, id] of [...showingLive]) {
        if (runningId != null && String(runningId) === id) continue;
        showingLive.delete(node);
        try { node.__c2cViewer?.clearLive(); } catch (_e) { /* the viewer may be gone */ }
    }
}

if (!globalThis.__c2cMaskLiveListeners) {
    globalThis.__c2cMaskLiveListeners = true;
    api.addEventListener(LIVE_EVENT, (e) => { try { onLive(e.detail); } catch (err) { console.warn("[C2C] live matte:", err); } });
    api.addEventListener("executing", (e) => {
        if (!showingLive.size) return;
        const d = e.detail;
        endLive(d && typeof d === "object" ? d.node : d);
    });
    for (const t of ["execution_error", "execution_interrupted", "execution_success"]) {
        api.addEventListener(t, () => { if (showingLive.size) endLive(); });
    }
}

// Maps each widget to a predicate (segmenter,matter,mode,supports,vals) -> bool.
// ``vals`` is a flat {widgetName: value} snapshot, allowing toggle-gated widgets.
const PREDICATES = {
    // pos_points / neg_points / text_prompt are forceInput slots now (no widgets) —
    // not hidden via JS anymore. Keep entries removed so we don't try to
    // toggle non-existent widgets.

    tracking_direction:   (s, m, mode, sup) => sup.has("video") && (mode === "auto" || mode === "video"),
    frame_annotation:     (s, m, mode, sup) => sup.has("video") && (mode === "auto" || mode === "video"),
    object_id:            (s, m, mode, sup) => sup.has("video") && (mode === "auto" || mode === "video"),
    max_frames_to_track:  (s, m, mode, sup) => sup.has("video") && (mode === "auto" || mode === "video"),
    memory_size:          (s, m, mode, sup) => sup.has("video") && (mode === "auto" || mode === "video"),
    start_frame:          (s, m, mode, sup) => sup.has("video") && (mode === "auto" || mode === "video"),
    end_frame:            (s, m, mode, sup) => sup.has("video") && (mode === "auto" || mode === "video"),
    individual_objects:   (s, m, mode, sup) => sup.has("video"),

    // Manual trimap knobs are hidden when subject_preset != "custom"
    // (preset auto-fills dilate/erode/edge) AND when no matter is selected.
    trimap_dilate:        (s, m, mode, sup, v) => m && m !== "none" && (v.subject_preset === "custom"),
    trimap_erode:         (s, m, mode, sup, v) => m && m !== "none" && (v.subject_preset === "custom"),
    edge_radius:          (s, m, mode, sup, v) => m && m !== "none" && (v.subject_preset === "custom"),
    subject_preset:       (s, m) => m && m !== "none",
    matter_model:         (s, m) => m && m !== "none",

    // L9.530 a/b/c + Pre-Key Nuke Grade (analysis-only)
    trimap_band_px:       (s, m, mode, sup, v) => !!v.refine_mode && v.refine_mode !== "off",
    smooth_strength:      (s, m, mode, sup, v) => !!v.temporal_smooth && v.temporal_smooth !== "off",
    fg_despill_strength:  (s, m, mode, sup, v) => !!v.fg_decontam && v.fg_decontam !== "off",
    pre_lift:             (s, m, mode, sup, v) => v.pre_grade_mode === "manual" || v.pre_grade_mode === "auto_plus_manual",
    pre_gamma:            (s, m, mode, sup, v) => v.pre_grade_mode === "manual" || v.pre_grade_mode === "auto_plus_manual",
    pre_gain:             (s, m, mode, sup, v) => v.pre_grade_mode === "manual" || v.pre_grade_mode === "auto_plus_manual",
    pre_saturation:       (s, m, mode, sup, v) => v.pre_grade_mode === "manual" || v.pre_grade_mode === "auto_plus_manual",
    // CONTRACT Z (L9.536): interface/hairline band
    interface_feather_px: (s, m, mode, sup, v) => Number(v.interface_band_px || 0) > 0,

    // post_refine dependents
    refine_radius:        (s, m, mode, sup, v) => v.post_refine && v.post_refine !== "none",
    refine_iterations:    (s, m, mode, sup, v) => v.post_refine === "crf" || v.post_refine === "crf+guided",

    // despill dependents
    despill_strength:     (s, m, mode, sup, v) => v.despill && v.despill !== "off",
    preserve_skin:        (s, m, mode, sup, v) => v.despill && v.despill !== "off",

    // lightwrap dependents
    lightwrap_radius:     (s, m, mode, sup, v) => Number(v.lightwrap_strength || 0) > 0,

    // luma-key dependents
    luma_mode:            (s, m, mode, sup, v) => !!v.enable_luma_key,
    luma_low:             (s, m, mode, sup, v) => !!v.enable_luma_key && v.luma_mode === "custom",
    luma_high:            (s, m, mode, sup, v) => !!v.enable_luma_key && v.luma_mode === "custom",
    luma_gamma:           (s, m, mode, sup, v) => !!v.enable_luma_key,
    luma_falloff:         (s, m, mode, sup, v) => !!v.enable_luma_key,
    luma_invert:          (s, m, mode, sup, v) => !!v.enable_luma_key,
    luma_mix:             (s, m, mode, sup, v) => !!v.enable_luma_key,

    // advanced trimap dependents
    trimap_inner_scale:   (s, m, mode, sup, v) => !!v.enable_advanced_trimap,
    trimap_outer_scale:   (s, m, mode, sup, v) => !!v.enable_advanced_trimap,
    trimap_smooth:        (s, m, mode, sup, v) => !!v.enable_advanced_trimap,
    trimap_threshold:     (s, m, mode, sup, v) => !!v.enable_advanced_trimap,

    // auto-quality dependents
    quality_mode:         (s, m, mode, sup, v) => !!v.auto_quality,

    // diagnose dependents
    diag_ring_width:           (s, m, mode, sup, v) => !!v.enable_diagnose,
    diag_blur_threshold:       (s, m, mode, sup, v) => !!v.enable_diagnose,
    diag_brightness_threshold: (s, m, mode, sup, v) => !!v.enable_diagnose,

    // robust propagation dependents — only relevant in video mode too
    robust_propagation:          (s, m, mode, sup) => sup.has("video"),
    robust_confidence_threshold: (s, m, mode, sup, v) => !!v.robust_propagation && sup.has("video"),
    robust_reanchor_method:      (s, m, mode, sup, v) => !!v.robust_propagation && sup.has("video"),
    robust_blend_alpha:          (s, m, mode, sup, v) => !!v.robust_propagation && sup.has("video") && (v.robust_reanchor_method === "blend"),
};

// Coarse capability table mirrors segmenters/*.SUPPORTS_MODES on the Python side.
// Keep in sync if you wire new backends.
const SEGMENTER_MODES = {
    "sam2.1":         new Set(["points", "bbox", "auto", "video"]),
    "sam3":           new Set(["points", "bbox", "text", "video", "auto"]),
    "sam3.1":         new Set(["points", "bbox", "text", "video", "auto"]),
    "sec":            new Set(["points", "bbox", "video", "auto"]),
    "grounding-dino": new Set(["text"]),
    "birefnet":       new Set(["auto"]),
    "rmbg":           new Set(["auto"]),
    "videomama":      new Set(["text", "video"]),
    "inspyrenet":     new Set(["auto"]),
    "cutie":          new Set(["points", "bbox", "video"]),
    "dis":            new Set(["auto"]),
    "xmem":           new Set(["points", "bbox", "video"]),
    "person-mask":    new Set(["auto"]),
    "locate_anything": new Set(["text", "auto"]),
    // L9.429 wave 2 + wave 3
    "birefnet_hr":    new Set(["auto"]),
    "lucida":         new Set(["auto"]),
    "feynobg":        new Set(["auto"]),
    "finegrain_box":  new Set(["bbox", "auto"]),
    "multimatte":     new Set(["bbox", "text", "auto"]),
    "rmbg3":          new Set(["auto"]),
    "vrmbg3":         new Set(["auto"]),
};

/** L9.429: _visibility.TOGGLES switches outside the fixed trigger list below; changing one refreshes the model lists /
 *  status here like any other trigger (the folding itself is mask_visibility.js's, which watches them - L9.443). */
const TOGGLE_SWITCHES = ["sam_box_crop", "band_fusion", "refine_mode", "exclude_text", "finish_mode", "temporal_smooth", "pre_grade_mode", "fg_decontam", "interface_band_px", "colour_band_matte", "auto_clean_plate"];

// Map the user-facing segmenter / matter name to its folder_paths key.
// Mirrors *.MODELS_KEY on the Python side.
const SEGMENTER_TO_KEY = {
    "sam2.1":         "sam2",
    "sam3":           "sam3",
    "sam3.1":         "sam3.1",
    "sec":            "sec",
    "grounding-dino": "grounding-dino",
    "birefnet":       "birefnet",
    "rmbg":           "rmbg",
    "videomama":      "videomama",
    "inspyrenet":     "inspyrenet",
    "cutie":          "cutie",
    "dis":            "dis",
    "xmem":           "xmem",
    "person-mask":    "person-mask",
    "locate_anything": "locate_anything",
    // L9.429 wave 2 + wave 3
    "birefnet_hr":    "birefnet_hr",
    "lucida":         "lucida",
    "feynobg":        "feynobg",
    "finegrain_box":  "finegrain",
    "multimatte":     "multimatte",
};
const MATTER_TO_KEY = {
    "vitmatte":   "vitmatte",
    "rvm":        "rvm",
    "matanyone":  "matanyone",
    "matanyone2": "matanyone",
    "bgmattingv2":"bgmattingv2",
    "birefnet_hr":"birefnet_hr",
    "lucida":     "lucida",
    "feynobg":    "feynobg",
    "multimatte": "multimatte",
};

// Filter a flat dropdown list (sam2/foo.pt, [preset:sam3] x.safetensors, ...)
// down to entries that belong to ``backendKey``. ``(auto)`` is always kept.
function filterChoicesForBackend(allChoices, backendKey) {
    if (!backendKey) return allChoices.slice();
    const out = [];
    const localPrefix  = `${backendKey}/`;
    const presetPrefix = `[preset:${backendKey}] `;
    for (const c of allChoices) {
        if (c === "(auto)") { out.push(c); continue; }
        if (c.startsWith(localPrefix) || c.startsWith(presetPrefix)) out.push(c);
    }
    if (!out.includes("(auto)")) out.unshift("(auto)");
    return out;
}

// Apply the filtered list to a combo widget. Caches the original full
// list on widget.__mec_allChoices so we can re-filter on every change.
function applyFilteredChoices(widget, allChoices, backendKey) {
    if (!widget) return;
    if (!widget.__mec_allChoices) widget.__mec_allChoices = allChoices.slice();
    const filtered = filterChoicesForBackend(widget.__mec_allChoices, backendKey);
    if (widget.options) widget.options.values = filtered;
    // Keep the user's selection if it's still in the filtered list,
    // otherwise snap to the first installed weight (or "(auto)").
    if (!filtered.includes(widget.value)) {
        // Prefer a real local weight over (auto) so we don't leave the
        // user staring at an empty selection when files exist.
        const realPick = filtered.find(c => c !== "(auto)" && !c.startsWith("[preset:"));
        widget.value = realPick || filtered[0] || "(auto)";
        widget.callback?.(widget.value);
    }
}

function stripBadge(s) {
    return (s || "").split("  [")[0].trim();
}

function setHidden(widget, hide) {
    if (!widget) return;
    if (widget.__mec_origComputeSize === undefined && !("__mec_origSaved" in widget)) {
        widget.__mec_origSaved = true;
        widget.__mec_origComputeSize = widget.computeSize;
        widget.__mec_origComputeLayoutSize = widget.computeLayoutSize;
        widget.__mec_origDraw = widget.draw;
    }
    if (hide) {
        // Preserve widget.type so Convert-to-Input & GetNode/SetNode stay available on MaskOpsMEC!
        widget.hidden = true;
        widget.options = widget.options || {};
        widget.options.hidden = true;
        widget.computeSize = () => [0, -4];
        widget.computeLayoutSize = () => ({ minWidth: 0, minHeight: 0 });
        widget.draw = () => {};
    } else {
        widget.hidden = false;
        if (widget.options) widget.options.hidden = false;
        if (widget.__mec_origComputeSize === undefined) delete widget.computeSize;
        else widget.computeSize = widget.__mec_origComputeSize;
        if (widget.__mec_origComputeLayoutSize === undefined) delete widget.computeLayoutSize;
        else widget.computeLayoutSize = widget.__mec_origComputeLayoutSize;
        if (widget.__mec_origDraw === undefined) delete widget.draw;
        else widget.draw = widget.__mec_origDraw;
    }
    // Multiline STRING widgets (text_prompt, pos_points, neg_points) and
    // any other DOM-backed widget mount their own <textarea>/<div> that
    // LiteGraph positions independently of the canvas widget list.
    const el = widget.element;
    if (el) {
        el.hidden = !!hide;
        el.style.display = hide ? "none" : "";
        const wrap = el.parentElement;
        if (wrap?.classList?.contains("dom-widget")) {
            wrap.style.display = hide ? "none" : "";
        }
    }
}

/** The server-driven folding (mask_visibility.js, spec from _visibility.py)
 *  is the authority when it is installed: two systems hiding the same widgets
 *  undo each other, depending on which callback ran last. The PREDICATES
 *  table below is kept only as the fallback for an install without it. */
function serverFoldingActive() {
    try { return (app.extensions || []).some((e) => e?.name === "C2C.MaskOps.Visibility"); }
    catch (_e) { return false; }
}

/** Objects in the scene_prompts JSON, 0 when it is empty, -1 when not JSON. */
function sceneObjectCount(raw) {
    if (!raw || !String(raw).trim()) return 0;
    try {
        const d = JSON.parse(raw);
        return Array.isArray(d?.objects) ? d.objects.filter((o) => o?.enabled !== false).length : 0;
    } catch (_e) { return -1; }
}

function refreshVisibility(node, opts = {}) {
    const widgetMap = {};
    for (const w of node.widgets || []) widgetMap[w.name] = w;
    const segWidget   = widgetMap.segmenter;
    const matWidget   = widgetMap.matter;
    if (!segWidget || !matWidget) return;
    const onyx = String(widgetMap.pipeline?.value || "") === "onyx";
    // ONYX always tracks with SAM 3.1, whatever the (folded) segmenter says.
    const seg  = onyx ? "sam3.1" : stripBadge(segWidget.value);
    const mat  = stripBadge(matWidget.value);
    const modeW = widgetMap.input_mode;
    const mode = modeW ? String(modeW.value || "auto").toLowerCase() : "auto";
    const sup  = onyx ? new Set(["points", "bbox", "text", "video", "auto"])
                      : (SEGMENTER_MODES[seg] || new Set(["auto"]));

    // Per-backend filtered model dropdowns. The Python side ships ONE big
    // list (sam2/..., sam3/..., [preset:sam2] ..., etc.); here we keep
    // only the entries whose backend matches the current segmenter /
    // matter so the user never sees "vitmatte" weights when picking SAM2.
    const segKey = SEGMENTER_TO_KEY[seg] || seg;
    const matKey = (mat && mat !== "none") ? (MATTER_TO_KEY[mat] || mat) : "";
    const modelW = widgetMap.model;
    const matterModelW = widgetMap.matter_model;
    if (modelW)  applyFilteredChoices(modelW,        modelW.options?.values        || [], segKey);
    if (matterModelW) applyFilteredChoices(matterModelW, matterModelW.options?.values || [], matKey);
    // Hide matter_model entirely when matter == none.
    if (!matKey) setHidden(matterModelW, true);

    const ownFolding = !serverFoldingActive();
    for (const [name, pred] of Object.entries(PREDICATES)) {
        if (!ownFolding) break;
        const w = widgetMap[name];
        if (!w) continue;
        // Build a flat snapshot of widget values so predicates can
        // gate on sibling toggles (enable_luma_key, robust_propagation, …).
        const vals = {};
        for (const ww of node.widgets || []) vals[ww.name] = ww.value;
        const visible = !!pred(seg, mat, mode, sup, vals);
        setHidden(w, !visible);
    }

    // Live status header: at-a-glance pipeline summary + a warning when the
    // selected backend has NO local weights (the combo silently falls back
    // to showing only "(auto)" in that case — easy to miss in a 30+ param
    // node). Reuses the filtered lists applyFilteredChoices already built
    // above, so this costs nothing extra to compute.
    if (node._mecStatusPill) {
        const visibleCount = (node.widgets || [])
            .filter(w => !String(w.type).includes("hidden") && w.name !== "mec_status_header").length;
        const matLabel = (mat && mat !== "none") ? mat : "no matte";
        if (onyx) {
            const n = sceneObjectCount(widgetMap.scene_prompts?.value);
            const objects = n < 0 ? "scene JSON invalid"
                : n === 0 ? "1 object (prompt sockets)" : `${n} object${n === 1 ? "" : "s"}`;
            node._mecStatusPill.textContent = `SAM 3.1 video → ${matLabel} · ${objects} · ${visibleCount} params`;
        } else {
            node._mecStatusPill.textContent =
                `${seg || "?"} → ${matLabel} · ${mode} · ${visibleCount} params`;
        }
        node._mecStatusPill.title = node._mecStatusPill.textContent;
    }
    if (node._mecPipeBtns) {
        for (const [val, btn] of node._mecPipeBtns) {
            const on = (val === "onyx") === onyx;
            btn.setAttribute("aria-pressed", on ? "true" : "false");
            btn.style.background = on ? "color-mix(in srgb, var(--cu-accent) 30%, transparent)" : "transparent";
            btn.style.color = on ? "var(--cu-ink)" : "var(--cu-ink-dim)";
        }
    }
    if (node._mecWarnPill) {
        // "auto"/"auto_best" are meta cascade-selectors, not concrete
        // backends — they route across whatever IS available at runtime, so
        // their model dropdown is legitimately "(auto)"-only. Only warn for
        // an actual named backend (present in *_TO_KEY) with no weights.
        const segIsConcrete = Object.prototype.hasOwnProperty.call(SEGMENTER_TO_KEY, seg);
        const allModelChoices = modelW?.__mec_allChoices || modelW?.options?.values || [];
        const onyxNoLocal = onyx && !allModelChoices.some((c) => c.startsWith("sam3.1/") || c.startsWith("sam3/"));
        const matIsConcrete = !!mat && mat !== "none" && Object.prototype.hasOwnProperty.call(MATTER_TO_KEY, mat);
        const segChoices = modelW?.options?.values || [];
        const matChoices = matterModelW?.options?.values || [];
        const segMissing = segIsConcrete && segChoices.length > 0 && segChoices.every(c => c === "(auto)");
        const matMissing = matIsConcrete && matChoices.length > 0 && matChoices.every(c => c === "(auto)");
        if (onyxNoLocal) {
            const auto = !!widgetMap.auto_download?.value;
            node._mecWarnPill.textContent = auto ? "↓ SAM 3.1" : "⚠ SAM 3.1";
            node._mecWarnPill.title = auto
                ? "No SAM 3.1 checkpoint in models/sam3.1 yet - it downloads on the first run."
                : "No SAM 3.1 checkpoint in models/sam3.1. Tick auto_download, or place the weights there.";
            node._mecWarnPill.style.display = "inline-flex";
        } else if (segMissing || matMissing) {
            const missing = [segMissing && seg, matMissing && mat].filter(Boolean);
            node._mecWarnPill.textContent = `⚠ ${missing.join(", ")}`;
            node._mecWarnPill.title = `No local weights for ${missing.join(" and ")} - the dropdown only offers (auto).`;
            node._mecWarnPill.style.display = "inline-flex";
        } else {
            node._mecWarnPill.style.display = "none";
        }
    }

    vueSyncNodeWidgets(node);
    if (vueNodesActive()) {
        const heal = opts?.healBloatedOnly || node.__c2cFromWorkflow;
        vueFitNodeHeight(node, heal ? { healBloatedOnly: true } : undefined);   // Nodes 2.0: the content height (core folds the advanced rows computeSize counts)
    } else {
        const sz = node.computeSize();
        // 30+ visible params: LiteGraph's title-derived default width (~253px)
        // truncates almost every label. 340px fits the longest label + value.
        const wantH = resolveSavedNodeHeight(node, sz[1]);
        node.setSize([Math.max(node.size[0], sz[0], 340), wantH]);
    }
    node.setDirtyCanvas(true, true);
}

/** The node grows to its content height (the viewer's height follows the plate's aspect). */
function fitHeight(node) {
    vueSyncNodeWidgets(node);
    if (vueNodesActive()) {
        vueFitNodeHeight(node, node.__c2cFromWorkflow ? { healBloatedOnly: true } : undefined);
    } else {
        const sz = node.computeSize();
        const wantH = resolveSavedNodeHeight(node, sz[1]);
        node.setSize([Math.max(node.size[0], sz[0]), wantH]);
    }
    node.setDirtyCanvas(true, true);
}

const VIEWER_MIN_W = 460;

/**
 * L7.114 (owner A14): the Matte viewer at the top of the node (js/c2c_viewer/viewer.js). A non-serialised DOM widget,
 * so saved widgets_values keep their order (frontend 1.53 skips serialize:false widgets on save and restore, as with
 * the status strip this replaces). The selection lives in the node's own `picks` widget, hidden while the viewer is
 * on. "All settings" closed folds every regular control (mask_visibility.js asks node.__c2cViewerFold); the widgets
 * stay real and saved.
 */
function mountViewer(node) {
    const picksW = () => (node.widgets || []).find((w) => w.name === "picks");
    const v = createViewer(node, {
        app, api,
        getPicks: () => String(picksW()?.value ?? ""),
        setPicks: (json) => {
            const w = picksW();
            if (!w || w.value === json) return;
            w.value = json;
            w.callback?.(json);
            node.setDirtyCanvas?.(true, true);
        },
        getBackend: () => String((node.widgets || []).find((w) => w.name === "backend")?.value ?? ""),
        onAdvanced: () => {
            // Owner requirement (2026-12-15): keep ALL settings inside the Studio Window, never exploding onto the node.
            if (node.properties) node.properties.c2c_viewer_advanced = false;
            node.__c2cReapplyVisibility?.();
            setTimeout(() => refreshVisibility(node), 0);
            if (typeof node.__c2cStudioSetStep === "function") {
                node.__c2cStudioSetStep("all");
            } else {
                openMaskOpsWindow(node, "all");
            }
        },
        onLayout: () => requestAnimationFrame(() => fitHeight(node)),
    });
    const nodeWidth = () => node.size?.[0] || VIEWER_MIN_W;
    const widget = node.addDOMWidget("c2c_viewer", "div", v.root, {
        serialize: false,
        margin: 4,
        getMinHeight: () => v.heightFor(nodeWidth()) + 8,
        getMaxHeight: () => v.heightFor(nodeWidth()) + 8,
    });
    widget.serialize = false;
    // the node's ACTUAL width: node.computeSize() passes its own minimum width here (measured 255 px on a 460 px
    // node), which sized the view for a narrow node and clipped the bottom rows (live check 2026-10-29)
    widget.computeSize = (w) => [w, v.heightFor(Math.max(w || 0, nodeWidth())) + 8];
    widget.computeLayoutSize = undefined;
    tagDomWidget(widget);              // Nodes 2.0 inside a new subgraph shows a stale copy; _vue_dom_rebind swaps ours in
    const i = node.widgets.indexOf(widget);
    if (i > 0) { node.widgets.splice(i, 1); node.widgets.unshift(widget); }
    node.__c2cViewer = v;
    node.__c2cViewerWidget = widget;
    // Studio Window button directly in the viewer header so users can pop out into Floating / Fullscreen / Peek mode
    const head = v.root?.querySelector?.(".c2cv-head");
    if (head && !head.querySelector(".c2cv-popout")) {
        const popBtn = button("Window", {
            title: "Open Mask + Matting in a resizable / fullscreen Studio Window (Alt+Shift+J)",
            onClick: (e) => { e?.stopPropagation?.(); openMaskOpsWindow(node); },
        });
        popBtn.classList.add("c2cv-popout");
        popBtn.style.flex = "none";
        head.appendChild(popBtn);
    }
    liveNodes.add(node);               // L7.73
    node.__c2cViewerFold = (name) => !node.properties?.c2c_viewer_advanced && name !== "picks";
    if ((node.size?.[0] || 0) < VIEWER_MIN_W) node.setSize([VIEWER_MIN_W, node.size[1]]);
    const backendW = (node.widgets || []).find((w) => w.name === "backend");
    if (backendW) {
        const orig = backendW.callback;
        backendW.callback = function (...a) { const r = orig?.apply(this, a); v.syncFromWidget(); return r; };
    }
    // Removal is not always deletion ("Convert to subgraph" removes the node and adds the SAME node inside): only
    // release the viewer when the node is still in no graph a moment later.
    let teardown = null;
    const origRemoved = node.onRemoved;
    node.onRemoved = function (...a) {
        if (teardown) clearTimeout(teardown);
        teardown = setTimeout(() => {
            teardown = null;
            if (!node.graph) {
                try { node.__c2cActiveStudio?.close?.(); } catch (_e) { /* ignore */ }
                liveNodes.delete(node); showingLive.delete(node); v.destroy();
            }
        }, 2000);
        return origRemoved?.apply(this, a);
    };
    const origAdded = node.onAdded;
    node.onAdded = function (...a) {
        const r = origAdded?.apply(this, a);
        if (teardown) { clearTimeout(teardown); teardown = null; }
        afterRender(() => rebindNode(node));
        return r;
    };
    return v;
}

app.registerExtension({
    name: "MEC.MaskMatting.DynamicWidgets",
    async beforeRegisterNodeDef(nodeType, nodeData, _appRef) {
        if (nodeData?.name !== "MaskOpsMEC") return;
        // kill switch C2C_VIEWER=0: the server marks the picks option, the node keeps its plain widgets
        const picksSpec = nodeData?.input?.optional?.picks;
        const viewerOn = !!picksSpec && picksSpec?.[1]?.c2c_viewer !== false;

        const _origIsWidgetVisible = nodeType.prototype.isWidgetVisible;
        nodeType.prototype.isWidgetVisible = function (widget) {
            if (widget?.__mec_origType === "hidden" || widget?.type === "hidden") return false;
            return _origIsWidgetVisible ? _origIsWidgetVisible.call(this, widget) : true;
        };

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            const node = this;
            if (!node.properties) node.properties = {};
            node.properties.c2c_pipeline_v = 1;
            if (viewerOn) {
                try { mountViewer(node); } catch (e) { console.warn("[C2C] Matte viewer failed to mount:", e); }
            }

            // Compact DOM status header — this node is a flat wall of 30+
            // native widgets (14 segmenter backends x 4 matting backends,
            // each with its own conditional sub-params); a one-line live
            // summary + a missing-weights warning gives at-a-glance context
            // that the native combo/slider rows can't.
            ensureC2CKit();
            if (node.__c2cViewer) {        // the viewer replaces the status strip
                hookTriggers(node);
                setTimeout(() => refreshVisibility(node), 0);
                setTimeout(() => refreshVisibility(node), 400);
                return r;
            }
            addOpenEditorButton(node, "Open Studio Window");
            const statusEl = document.createElement("div");
            statusEl.className = "c2ck";
            statusEl.style.cssText =
                "display:flex; align-items:center; gap:6px; flex-wrap:nowrap; overflow:hidden; " +
                "padding:0 2px; height:100%; box-sizing:border-box;";
            // Pipeline switch. The `pipeline` widget has to stay at the END of
            // the inputs (saved workflows are positional), which puts the
            // most important choice at the bottom of a tall node - so the
            // strip at the top carries it too.
            const seg = document.createElement("div");
            seg.setAttribute("role", "group");
            seg.setAttribute("aria-label", "Pipeline");
            seg.style.cssText = "display:inline-flex; flex:none; border:1px solid " +
                "color-mix(in srgb, var(--cu-accent) 45%, transparent); border-radius:5px; overflow:hidden;";
            const pipeBtns = [];
            for (const [val, label, tip] of [
                ["onyx", "ONYX", "One SAM 3.1 tracking session for the clip, up to 16 objects, tiled ViTMatte at full resolution."],
                ["cascade (legacy)", "Cascade", "The previous multi-backend auto_best path."],
            ]) {
                const btn = document.createElement("button");
                btn.type = "button";
                btn.textContent = label;
                btn.title = tip;
                btn.style.cssText = "font:600 11px/1 system-ui,sans-serif; letter-spacing:.04em; " +
                    "padding:4px 8px; border:0; cursor:pointer; background:transparent; color:var(--cu-ink-dim);";
                btn.addEventListener("pointerdown", (e) => e.stopPropagation());
                btn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    const w = (node.widgets || []).find((x) => x.name === "pipeline");
                    if (!w || w.value === val) return;
                    w.value = val;
                    w.callback?.(val);
                    node.setDirtyCanvas?.(true, true);
                });
                seg.appendChild(btn);
                pipeBtns.push([val, btn]);
            }
            node._mecPipeBtns = pipeBtns;
            const statusPill = document.createElement("span");
            statusPill.className = "c2ck-pill on";
            statusPill.style.cssText = "font-size:11px; white-space:nowrap; overflow:hidden; " +
                "text-overflow:ellipsis; min-width:0; flex:1 1 auto;";
            statusPill.textContent = "…";
            const warnPill = document.createElement("span");
            warnPill.className = "c2ck-pill off";
            warnPill.style.cssText = "font-size:11px; display:none; flex:none; white-space:nowrap;";
            statusEl.append(seg, statusPill, warnPill);
            // ComfyUI insets a DOM widget by `margin` (default 10) on every
            // side: a 22 px slot left the pill 2 px, so it spilled over the
            // first parameter row. 3 px margin in a 28 px slot fits it.
            const statusWidget = node.addDOMWidget("mec_status_header", "STATUS", statusEl, {
                serialize: false,
                margin: 3,
                getHeight: () => 28,
                getMinHeight: () => 28,
            });
            statusWidget.serialize = false;   // agy review: the option alone is not read by the serializer -> one
                                              // saved slot per load shifted every Mask + Matting value
            statusWidget.computeSize = () => [node.size?.[0] || 340, 28];
            // Move it to the front of the widget list so it reads as a
            // header above the parameter rows, not a footer beneath them.
            const _si = node.widgets.indexOf(statusWidget);
            if (_si > 0) { node.widgets.splice(_si, 1); node.widgets.unshift(statusWidget); }
            node._mecStatusPill = statusPill;
            node._mecWarnPill = warnPill;

            hookTriggers(node);
            // Initial pass after the next tick (widgets fully populated), and
            // again once the folding spec has arrived from the server.
            setTimeout(() => refreshVisibility(node), 0);
            setTimeout(() => refreshVisibility(node), 400);
            return r;
        };
        function hookTriggers(node) {
            // Hook each control widget so any change refreshes visibility.
            const triggers = [
                "pipeline", "scene_prompts", "auto_download",
                "segmenter", "matter", "input_mode", "subject_preset",
                "enable_luma_key", "luma_mode",
                "enable_advanced_trimap",
                "enable_diagnose",
                "despill", "post_refine",
                "lightwrap_strength",
                "auto_quality",
                "robust_propagation", "robust_reanchor_method",
                "edge_mode",                          // L9.429 live: a _visibility.TOGGLES switch missing here
                ...TOGGLE_SWITCHES,
            ];
            for (const w of node.widgets || []) {
                if (!triggers.includes(w.name)) continue;
                const orig = w.callback;
                w.callback = function (...args) {
                    const out = orig?.apply(this, args);
                    // Explicit user widget change: allow auto-fit again.
                    clearSavedNodeHeight(node);
                    // Deferred, after the server-driven folding in the same chain, so the size fit sees the final
                    // widget set. (L9.443: the re-fold this wrapper ran for band_fusion / sam_box_crop on the first
                    // node after a page load is gone - mask_visibility.js now watches the spec's switches once the
                    // spec arrives, for every node.)
                    setTimeout(() => refreshVisibility(node), 0);
                    return out;
                };
            }
        }
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            rememberSavedNodeHeight(this, info);
            this.__c2cFromWorkflow = true;
            const r = onConfigure?.apply(this, arguments);
            if (!(info?.properties && "c2c_pipeline_v" in info.properties)) {
                const pipeW = (this.widgets || []).find((w) => w.name === "pipeline");
                if (pipeW) pipeW.value = "cascade (legacy)";
            }
            if (!this.properties) this.properties = {};
            this.properties.c2c_pipeline_v = 1;
            this.__c2cViewer?.syncFromWidget();          // the saved selection (markers; masks need a new Find)
            setTimeout(() => refreshVisibility(this, { healBloatedOnly: true }), 0);
            setTimeout(() => refreshVisibility(this, { healBloatedOnly: true }), 400);
            return r;
        };
    },
});

function openMaskOpsWindow(node, initialStep = null) {
    const getW = (name) => (node.widgets || []).find((w) => w.name === name);
    const setW = (name, val) => {
        const w = getW(name);
        if (!w || w.value === val) return;
        w.value = val;
        w.callback?.(val);
        node.setDirtyCanvas?.(true, true);
    };

    const centre = document.createElement("div");
    centre.style.cssText = "display:flex; flex-direction:column; width:100%; height:100%; padding:8px; box-sizing:border-box; min-height:0;";

    // Move ONLY the inner .c2cv panel (never the outer .c2cv-host DOM widget element):
    // Nodes 2.0 re-mounts widget.element back into the node on every update/run, which yanked host out of the Studio Window.
    let viewerRoot = node.__c2cViewer?.panel || node.__c2cViewer?.root?.querySelector?.(".c2cv") || node.__c2cViewer?.root || null;
    let origParent = viewerRoot?.parentNode || null;
    let origNext = viewerRoot?.nextSibling || null;
    let placeholder = null;
    let popBtn = null;

    if (viewerRoot && origParent) {
        placeholder = document.createElement("div");
        placeholder.style.cssText = "display:flex; align-items:center; justify-content:center; height:120px; color:var(--cu-ink-dim); font-size:12px; border:1px dashed var(--cu-edge-strong); border-radius:6px;";
        placeholder.textContent = "Mask + Matting Studio Window is open…";
        origParent.insertBefore(placeholder, origNext);
        popBtn = viewerRoot.querySelector(".c2cv-popout");
        if (popBtn) popBtn.style.display = "none";
        viewerRoot.style.height = "auto";
        viewerRoot.style.flex = "1 1 0";
        viewerRoot.style.minHeight = "0";
        centre.appendChild(viewerRoot);
    } else {
        const empty = document.createElement("div");
        empty.style.cssText = "display:flex; align-items:center; justify-content:center; height:100%; color:var(--cu-ink-dim); font-size:13px; text-align:center; padding:24px;";
        empty.textContent = "Adjust Mask + Matting settings in the side panel. Enable the Matte Viewer (C2C_VIEWER=1) for live plate scrubbing and click-prompting.";
        centre.appendChild(empty);
    }

    const right = document.createElement("div");
    // L9.530 d (CONTRACT N): live Track Health strip under the viewer
    const healthWrap = document.createElement("div");
    healthWrap.style.cssText = "display:flex; flex-direction:column; gap:4px; padding:6px 10px; border-top:1px solid var(--cu-edge); background:var(--cu-sunken); flex:none;";
    const healthHdr = document.createElement("div");
    healthHdr.style.cssText = "display:flex; align-items:center; justify-content:space-between; gap:8px; font:600 11px var(--cu-font-mono); color:var(--cu-ink-soft);";
    const healthStatus = document.createElement("span");
    healthStatus.textContent = "Track Health: no run yet";
    // L9.552 selectable metric pills (Track IoU / Edge Align / Colour Sep) — only shown when real data has those arrays
    let activeHealthMetric = "iou";
    let lastHealthData = null;
    const healthMetricBar = document.createElement("div");
    healthMetricBar.style.cssText = "display:inline-flex; gap:3px; align-items:center;";
    healthMetricBar.hidden = true;
    const metricBtns = new Map();
    const repaintHealthStrip = () => {
        if (!lastHealthData) return;
        healthStrip.update({
            area_per_frame: lastHealthData.area_per_frame || [],
            iou_to_prev: lastHealthData.iou_to_prev || [],
            edge_align: lastHealthData.edge_align || [],
            colour_sep: lastHealthData.colour_sep || [],
            metric: activeHealthMetric,
        });
        healthStrip.setCurrentFrame(selectedHealthFrame);
        for (const [k, b] of metricBtns) {
            const on = k === activeHealthMetric;
            b.setAttribute("aria-pressed", String(on));
            b.style.background = on ? "var(--cu-accent)" : "transparent";
            b.style.color = on ? "var(--cu-on-accent)" : "var(--cu-ink-soft)";
        }
    };
    for (const [key, label, tip] of [
        ["iou", "Track", "Frame-to-frame continuity (IoU + area jumps)"],
        ["edge_align", "Edge", "L9.552 edge alignment to image gradients (green >= 1.5, amber >= 1.0, red < 1.0)"],
        ["colour_sep", "ColSep", "L9.552 FG/BG colour separation across outline (green >= 1.5, amber >= 0.7, red < 0.7)"],
    ]) {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = label;
        b.title = tip;
        b.style.cssText = "padding:1px 6px; border-radius:4px; border:1px solid var(--cu-edge-strong); font:600 11px var(--cu-font-mono); cursor:pointer; background:transparent; color:var(--cu-ink-soft);";
        b.addEventListener("click", () => { activeHealthMetric = key; repaintHealthStrip(); });
        metricBtns.set(key, b);
        healthMetricBar.appendChild(b);
    }
    let selectedHealthFrame = Number(node.__c2cViewer?.getFrame?.() ?? getW("frame_annotation")?.value ?? 0);
    const bleedPreviewBtn = document.createElement("button");
    bleedPreviewBtn.type = "button";
    bleedPreviewBtn.hidden = true;
    bleedPreviewBtn.style.cssText = "padding:2px 8px; border-radius:5px; border:1px solid rgba(255,42,85,.6); background:rgba(255,42,85,.14); color:var(--cu-series-4); font:600 11px var(--cu-font-mono); cursor:pointer;";
    let currentBleedPreview = null;
    bleedPreviewBtn.addEventListener("click", () => {
        if (!currentBleedPreview) return;
        const f = Number(currentBleedPreview.frame);
        if (Number.isFinite(f)) {
            try { node.__c2cViewer?.setFrame?.(f); } catch (_e) { /* ignore */ }
        }
        if (currentBleedPreview.filename) {
            const qs = new URLSearchParams({
                filename: String(currentBleedPreview.filename),
                subfolder: String(currentBleedPreview.subfolder || "c2c_viewer/maskops_bleed"),
                type: String(currentBleedPreview.type || "temp"),
                t: String(Date.now()),
            });
            const overlay = document.createElement("div");
            overlay.style.cssText = "position:fixed;inset:0;z-index:10090;background:rgba(4,3,9,.9);backdrop-filter:blur(6px);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:24px;";
            const im = document.createElement("img");
            im.src = api.apiURL(`/view?${qs}`);
            im.style.cssText = "max-width:92vw;max-height:82vh;object-fit:contain;border-radius:8px;border:1px solid rgba(255,42,85,.55);";
            const cap = document.createElement("div");
            cap.style.cssText = "color:var(--cu-ink);font:600 11px var(--cu-font-mono);background:var(--cu-panel);padding:5px 12px;border-radius:6px;border:1px solid rgba(255,42,85,.45);";
            cap.textContent = `Worst Protect Bleed · Frame ${currentBleedPreview.frame ?? "?"} (click anywhere or Esc to close)`;
            const dismiss = () => { window.removeEventListener("keydown", onK, true); overlay.remove(); };
            const onK = (ev) => { if (ev.key === "Escape") { ev.stopPropagation(); dismiss(); } };
            overlay.addEventListener("click", dismiss);
            window.addEventListener("keydown", onK, true);
            overlay.append(im, cap);
            document.body.appendChild(overlay);
        }
    });
    const addAnchorFromBarBtn = button(`+ Anchor @ Frame ${selectedHealthFrame}`, {
        onClick: () => addAnchorAt(selectedHealthFrame),
    });
    const healthLeft = document.createElement("div");
    healthLeft.style.cssText = "display:flex; align-items:center; gap:8px; min-width:0; flex-wrap:wrap;";
    healthLeft.append(healthStatus, healthMetricBar, bleedPreviewBtn);
    healthHdr.append(healthLeft, addAnchorFromBarBtn);
    const healthStrip = createTrackHealthStrip({
        onSeek: (f) => {
            selectedHealthFrame = f;
            addAnchorFromBarBtn.textContent = `+ Anchor @ Frame ${f}`;
            if (!hasViewerPicks()) setW("frame_annotation", f);
            try { node.__c2cViewer?.setFrame?.(f); } catch (_e) { /* ignore */ }
            healthStrip.setCurrentFrame(f);
            ed?.setStatus?.(`Selected frame ${f} — click '+ Anchor @ Frame ${f}' to add keyframe here`);
        },
    });
    // Sync viewer timeline scrubs -> Track Health + Anchor buttons + Anchor Frame slider!
    let anchorFrameSliderInput = null;
    let anchorFrameSliderNum = null;
    let refreshPicksInfo = () => {};
    const syncFrameFromViewer = (f, count) => {
        selectedHealthFrame = Math.max(0, Math.round(Number(f) || 0));
        addAnchorFromBarBtn.textContent = `+ Anchor @ Frame ${selectedHealthFrame}`;
        healthStrip.setCurrentFrame(selectedHealthFrame);
        if (anchorFrameSliderInput && count > 1) {
            anchorFrameSliderInput.max = String(count - 1);
            if (anchorFrameSliderNum) anchorFrameSliderNum.max = String(count - 1);
        }
    };
    const offViewerFrame = node.__c2cViewer?.onFrameChange?.(syncFrameFromViewer) || null;
    const offViewerSelection = node.__c2cViewer?.onSelectionChange?.(() => {
        try { renderAnchors(); } catch (_e) { /* ignore */ }
        try { renderExcludeLayers(); } catch (_e) { /* ignore */ }
        try { refreshPicksInfo(); } catch (_e) { /* ignore */ }
    }) || null;
    const offViewerPlate = node.__c2cViewer?.onPlateLoad?.((p) => {
        const count = Number(p?.count || 0);
        if (anchorFrameSliderInput && count > 1) {
            anchorFrameSliderInput.max = String(count - 1);
            if (anchorFrameSliderNum) anchorFrameSliderNum.max = String(count - 1);
        }
        // Reset stale Track Health when a new plate loads before any render runs for it
        if (!node.__c2cViewer?.getResultMeta?.()) {
            node.__c2cTrackHealthReady = false;
            lastHealthData = null;
            healthMetricBar.hidden = true;
            healthStrip.update({ area_per_frame: [], iou_to_prev: [] });
            healthStatus.textContent = count > 0
                ? `Track Health: no run yet (${count}f plate)`
                : "Track Health: no run yet";
        }
    }) || null;
    healthWrap.append(healthHdr, healthStrip.el);
    // L9.547 P0CUT contract telemetry strip: Seed IoU, Cut Tracking guards, start_frame_window & seed_edits_skipped
    const p0cutRow = document.createElement("div");
    p0cutRow.style.cssText = "display:flex; flex-wrap:wrap; align-items:center; gap:6px; font:600 11px var(--cu-font-mono); color:var(--cu-ink-soft);";
    p0cutRow.hidden = true;
    const renderP0CutTelemetry = (rawInfo) => {
        p0cutRow.replaceChildren();
        let parsed = null;
        try { parsed = typeof rawInfo === "string" ? JSON.parse(rawInfo) : rawInfo; } catch (_e) { parsed = null; }
        const qc = parsed?.qc;
        const onyx = parsed?.onyx;
        if (!qc && !onyx?.seed_edits_skipped && !onyx?.start_frame_window?.note) {
            p0cutRow.hidden = true;
            return;
        }
        const mkPill = (text, color, title) => {
            const s = document.createElement("span");
            s.style.cssText = `display:inline-flex; align-items:center; gap:4px; padding:1px 7px; border-radius:9px; border:1px solid ${color}; color:${color}; background:color-mix(in srgb, ${color} 10%, transparent);`;
            s.textContent = text;
            if (title) s.title = title;
            return s;
        };
        if (qc && typeof qc.seed_iou === "number") {
            const pct = Math.round(qc.seed_iou * 100);
            const enforced = Array.isArray(qc.seeds) && qc.seeds.some((s) => s?.enforced);
            const col = qc.seed_collapse ? "var(--cu-danger)" : (enforced ? "var(--cu-warn)" : "var(--cu-ok)");
            const lbl = qc.seed_collapse ? `Seed Collapse (${pct}% · enforced)` : `Seed IoU ${pct}%${enforced ? " (enforced)" : ""}`;
            const tip = `P0CUT seed fidelity vs Frame-0 hero mask (min ${Math.round((qc.seed_iou_min ?? 0.7) * 100)}%).`
                + (Array.isArray(qc.seeds) ? "\n" + qc.seeds.map((s) => `obj ${s.obj_id} @ F${s.frame}: ${Math.round((s.seed_iou ?? 0) * 100)}%${s.enforced ? " [enforced]" : ""}`).join("\n") : "");
            p0cutRow.appendChild(mkPill(lbl, col, tip));
        }
        const cuts = qc?.cut_tracking || onyx?.cut_tracking;
        if (Array.isArray(cuts) && cuts.length) {
            const localOnly = cuts.filter((c) => c?.local_only).length;
            const rejFrames = cuts.reduce((acc, c) => acc + (Array.isArray(c?.rejected) ? c.rejected.length : 0), 0);
            const col = localOnly ? "var(--cu-warn)" : "var(--cu-accent)";
            const lbl = `Cuts: ${cuts.length} tracked${localOnly ? ` · ${localOnly} local-only` : ""}${rejFrames ? ` · ${rejFrames} guarded` : ""}`;
            const tip = cuts.map((c) =>
                `obj ${c.obj_id} (cuts [${(c.cuts || []).join(",")}]): seed ${c.seed_area}px, ${c.tracked_frames}f`
                + (c.local_only ? " [LOCAL-ONLY]" : "")
                + (c.rejected?.length ? ` [guarded: ${c.rejected.map((r) => `F${r[0]}:${r[1]}`).join(", ")}]` : "")
            ).join("\n");
            p0cutRow.appendChild(mkPill(lbl, col, tip));
        }
        if (onyx?.start_frame_window?.note) {
            p0cutRow.appendChild(mkPill(`Window: F${onyx.start_frame_window.start_frame}+`, "var(--cu-warn)", onyx.start_frame_window.note));
        }
        if (onyx?.seed_edits_skipped) {
            p0cutRow.appendChild(mkPill("Seed edits skipped (fallback)", "var(--cu-warn)", String(onyx.seed_edits_skipped)));
        }
        const widened = onyx?.keyframes_widened;
        if (Array.isArray(widened) && widened.length) {
            const pc = (v) => (Number.isFinite(v) ? `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%` : "?");
            const lbl = `KF widened: ${widened.map((w) => `F${w.frame} ${pc(w.seed_share)}→${pc(w.widened_share)}`).join(", ")}`;
            const tip = "A keyframe with one keep point and no box would have shrunk the object to that part: it was widened with the tracked box.\n"
                + widened.map((w) => `object ${w.object} @ F${w.frame}: seed ${pc(w.seed_share)} → ${pc(w.widened_share)}${w.cut_parts ? `, ${w.cut_parts} cut part(s) carved out` : ""}`).join("\n")
                + "\nAdd a box or more keep points on that frame to control it exactly.";
            p0cutRow.appendChild(mkPill(lbl, "var(--c2c-blue)", tip));
        }
        const usedKfs = onyx?.keyframes_used || onyx?.anchors_used;
        if (Array.isArray(usedKfs) && usedKfs.length) {
            p0cutRow.appendChild(mkPill(`Keyframes: ${usedKfs.map((f) => `F${f}`).join(", ")}`, "var(--cu-accent)",
                "Keyframes/anchors that re-prompted SAM 3.1 during this run."));
        }
        p0cutRow.hidden = p0cutRow.childElementCount === 0;
    };
    healthWrap.appendChild(p0cutRow);
    centre.appendChild(healthWrap);

    const loadTrackHealth = async ({ fromRun = false } = {}) => {
        if (node?.id == null) return;
        const plateCount = Number(node.__c2cViewer?.getFrameCount?.() || 0);
        const resMeta = node.__c2cViewer?.getResultMeta?.() || null;
        if (fromRun) node.__c2cTrackHealthReady = true;
        // Never paint stale server-cached bars from a previous shot before this node has actually run!
        if (!fromRun && !node.__c2cTrackHealthReady && !resMeta) {
            lastHealthData = null;
            healthMetricBar.hidden = true;
            healthStrip.update({ area_per_frame: [], iou_to_prev: [] });
            healthStatus.textContent = plateCount > 0
                ? `Track Health: no run yet (${plateCount}f plate)`
                : "Track Health: no run yet";
            return;
        }
        try {
            const root = app.rootGraph ?? app.graph;
            const execId = (root && executionIdOf(root, node)) || String(node.id);
            const resp = await api.fetchApi(`/c2c/maskops/track_health?id=${encodeURIComponent(execId)}`);
            const d = await resp.json();
            if (!resp.ok || !Array.isArray(d?.area_per_frame) || !d.area_per_frame.length) {
                lastHealthData = null;
                healthMetricBar.hidden = true;
                healthStrip.update({ area_per_frame: [], iou_to_prev: [] });
                healthStatus.textContent = plateCount > 0
                    ? `Track Health: no run yet (${plateCount}f plate)`
                    : (d?.error || "Track Health: no run yet");
                return;
            }
            const gotN = d.area_per_frame.length;
            const expectedMatch = (plateCount > 0 && gotN === plateCount)
                || (resMeta && gotN === resMeta.count);
            if (!fromRun && plateCount > 0 && !expectedMatch) {
                lastHealthData = null;
                healthMetricBar.hidden = true;
                healthStrip.update({ area_per_frame: [], iou_to_prev: [] });
                healthStatus.textContent = `Track Health: no run yet for this ${plateCount}f shot`;
                return;
            }
            lastHealthData = d;
            const hasExtra = (Array.isArray(d.edge_align) && d.edge_align.length > 0)
                || (Array.isArray(d.colour_sep) && d.colour_sep.length > 0);
            healthMetricBar.hidden = !hasExtra;
            if (!hasExtra) activeHealthMetric = "iou";
            repaintHealthStrip();
            const bad = (d.iou_to_prev || []).filter((v, i) => i > 0 && Number(v) < 0.65).length;
            const anch = Array.isArray(d.anchors) && d.anchors.length ? ` · anchors: [${d.anchors.join(",")}]` : "";
            const shotNote = plateCount > 0 && gotN < plateCount ? ` / ${plateCount}f` : "";
            const avg = (arr) => {
                const xs = (arr || []).map(Number).filter((v) => Number.isFinite(v) && v > 0);
                return xs.length ? (xs.reduce((a, b) => a + b, 0) / xs.length).toFixed(2) : null;
            };
            const eaAvg = avg(d.edge_align);
            const csAvg = avg(d.colour_sep);
            const bleedArr = Array.isArray(d.bleed_pct_per_frame) ? d.bleed_pct_per_frame.map(Number).filter(Number.isFinite) : [];
            const bleedMax = bleedArr.length ? Math.max(...bleedArr) : null;
            const bboxArr = Array.isArray(d.bbox_ratio_per_frame) ? d.bbox_ratio_per_frame.map(Number).filter(Number.isFinite) : [];
            const bboxAvg = bboxArr.length ? (bboxArr.reduce((a, b) => a + b, 0) / bboxArr.length) : null;
            const qNote = `${eaAvg ? ` · edge ${eaAvg}` : ""}${csAvg ? ` · sep ${csAvg}` : ""}`
                + `${bleedMax != null ? ` · bleed ${bleedMax.toFixed(1)}%` : ""}`
                + `${bboxAvg != null ? ` · bbox ${(bboxAvg * 100).toFixed(0)}%` : ""}`;
            healthStatus.textContent = `Track Health: ${gotN}f${shotNote} · ${bad} jump(s)${qNote}${anch}`;
            currentBleedPreview = d.bleed_preview && d.bleed_preview.filename ? d.bleed_preview : null;
            if (currentBleedPreview) {
                bleedPreviewBtn.textContent = `Bleed F${currentBleedPreview.frame ?? "?"}${bleedMax != null ? ` (${bleedMax.toFixed(1)}%)` : ""}`;
                bleedPreviewBtn.title = "Jump to worst Protect bleed frame and inspect overlay";
                bleedPreviewBtn.hidden = false;
            } else {
                bleedPreviewBtn.hidden = true;
            }
        } catch (_e) { /* ignore */ }
    };

    // Multi-keyframe anchor list helper:
    // - When viewer picks are active (or no external_mask is wired), anchors live as real picks v2 keyframes
    //   (objects[i].keyframes["N"] = { points, boxes }) so SAM 3.1 actually re-seeds on frame N!
    // - Legacy `anchors` JSON with `mask_frame` is ONLY written when an `external_mask` input is wired and picks is empty.
    const anchorsW = getW("anchors");
    const hasViewerPicks = () => !!String(getW("picks")?.value || "").trim();
    const hasExternalMask = () => !!(node.inputs || []).find((i) => i?.name === "external_mask")?.link != null;
    const usePicksKeyframes = () => hasViewerPicks() || !hasExternalMask();
    const parseAnchors = () => {
        try {
            const raw = String(anchorsW?.value || "").trim();
            if (!raw) return [];
            const arr = JSON.parse(raw);
            return Array.isArray(arr) ? arr : [];
        } catch (_e) { return []; }
    };
    let anchorChipsWrap = null;
    const renderAnchors = () => {
        if (!anchorChipsWrap) return;
        anchorChipsWrap.replaceChildren();
        if (usePicksKeyframes()) {
            const kf = node.__c2cViewer?.getKeyframes?.() || { seed: null, keyframes: [] };
            if (kf.seed != null) {
                const seedChip = document.createElement("button");
                seedChip.type = "button";
                seedChip.textContent = `F${kf.seed} (seed)`;
                seedChip.title = `Primary pick/seed frame (F${kf.seed}). Click to jump here.`;
                seedChip.style.cssText = "padding:2px 7px; border-radius:5px; border:1px solid var(--cu-accent); background:color-mix(in srgb,var(--cu-accent) 24%,var(--cu-ground)); color:var(--cu-ink); font:600 11px var(--cu-font-mono); cursor:pointer;";
                seedChip.addEventListener("click", () => { try { node.__c2cViewer?.setFrame?.(kf.seed); } catch (_e) { /* ignore */ } });
                anchorChipsWrap.appendChild(seedChip);
            }
            for (const frameNum of kf.keyframes || []) {
                const chip = document.createElement("button");
                chip.type = "button";
                chip.textContent = `KF ${frameNum} ×`;
                chip.title = `Keyframe anchor at frame ${frameNum} (picks v2). Click to remove.`;
                chip.style.cssText = "padding:2px 7px; border-radius:5px; border:1px solid var(--cu-warn); background:color-mix(in srgb,var(--cu-warn) 18%,var(--cu-ground)); color:var(--cu-ink); font:600 11px var(--cu-font-mono); cursor:pointer;";
                chip.addEventListener("click", () => {
                    node.__c2cViewer?.removeKeyframeAnchor?.(frameNum);
                    renderAnchors();
                    ed?.setDirty(true);
                });
                anchorChipsWrap.appendChild(chip);
            }
            if (!(kf.keyframes || []).length) {
                const hint = document.createElement("span");
                hint.style.cssText = "font-size:11px; color:var(--cu-ink-dim);";
                hint.textContent = kf.seed != null
                    ? "Scrub to a drifted frame & click '+ Anchor' to add a keyframe."
                    : "Pick a subject first, then add keyframe anchors on drifted frames.";
                anchorChipsWrap.appendChild(hint);
            }
            return;
        }
        const list = parseAnchors();
        if (!list.length) {
            const empty = document.createElement("span");
            empty.style.cssText = "font-size:11px; color:var(--cu-ink-dim);";
            empty.textContent = "No external-mask re-anchors set.";
            anchorChipsWrap.appendChild(empty);
            return;
        }
        for (let idx = 0; idx < list.length; idx++) {
            const item = list[idx];
            const chip = document.createElement("button");
            chip.type = "button";
            chip.textContent = `F${item.frame ?? item.mask_frame ?? 0} ×`;
            chip.title = "Click to remove this external-mask re-anchor";
            chip.style.cssText = "padding:2px 7px; border-radius:5px; border:1px solid var(--cu-accent); background:color-mix(in srgb,var(--cu-accent) 18%,var(--cu-ground)); color:var(--cu-ink); font:600 11px var(--cu-font-mono); cursor:pointer;";
            chip.addEventListener("click", () => {
                const next = parseAnchors().filter((_, j) => j !== idx);
                setW("anchors", next.length ? JSON.stringify(next) : "");
                renderAnchors();
                ed?.setDirty(true);
            });
            anchorChipsWrap.appendChild(chip);
        }
    };
    const addAnchorAt = async (frameNum) => {
        const curViewerFrame = node.__c2cViewer?.getFrame?.();
        const f = Math.max(0, Math.round(Number(frameNum ?? curViewerFrame) || 0));
        if (f > 0 && String(getW("tracking_direction")?.value || "") === "forward") {
            setW("tracking_direction", "bidirectional");
        }
        if (usePicksKeyframes()) {
            // Never write bogus mask_frame anchors when viewer picks are active or external_mask is unwired!
            if (anchorsW && parseAnchors().some((x) => "mask_frame" in (x || {}) && !x.points && !x.boxes)) {
                setW("anchors", "");
            }
            const res = await node.__c2cViewer?.addKeyframeAnchor?.(f);
            if (anchorFrameSliderInput) anchorFrameSliderInput.value = String(f);
            if (anchorFrameSliderNum) anchorFrameSliderNum.value = String(f);
            renderAnchors();
            if (res?.mode === "auto_from_result") {
                ed?.setStatus?.(`Keyframe anchor added at frame ${f} (centre + point from matte, bidirectional — Alt-click/drag to cut)`);
                ed?.setDirty(true);
            } else if (res?.mode === "await_click") {
                ed?.setStatus?.(`Frame ${f}: click the subject in the viewer (left=keep, right=cut) to seed keyframe ${f}`);
            } else if (res?.mode === "seed") {
                ed?.setStatus?.(`Frame ${f} is already the primary seed frame`);
            } else {
                ed?.setStatus?.(`Frame ${f}: pick the subject first`);
            }
            return;
        }
        // Legacy external_mask path (no viewer picks)
        setW("frame_annotation", f);
        try { node.__c2cViewer?.setFrame?.(f); } catch (_e) { /* ignore */ }
        if (anchorFrameSliderInput) anchorFrameSliderInput.value = String(f);
        if (anchorFrameSliderNum) anchorFrameSliderNum.value = String(f);
        if (anchorsW) {
            const list = parseAnchors().filter((x) => Number(x?.frame ?? x?.mask_frame) !== f);
            list.push({ frame: f, mask_frame: f });
            list.sort((a, b) => Number(a.frame ?? a.mask_frame ?? 0) - Number(b.frame ?? b.mask_frame ?? 0));
            setW("anchors", JSON.stringify(list));
            renderAnchors();
            ed?.setStatus?.(`External-mask anchor added at frame ${f} (${list.length} total)`);
        } else {
            ed?.setStatus?.(`Anchor frame set to ${f}`);
        }
        ed?.setDirty(true);
    };

    const viewState = createWindowViewState(node, { activeStep: "target", windowMode: "floating" });
    const savedView = viewState.read();

    right.style.cssText = "display:flex; flex-direction:column; gap:10px;";

    let ed = null;

    const mkSelect = (label, wName) => {
        const w = getW(wName);
        if (!w) return null;
        const vals = Array.isArray(w.options?.values) ? w.options.values : [String(w.value ?? "")];
        return selectRow(label, {
            options: vals.map((v) => ({ value: String(v), label: String(v) })),
            value: String(w.value ?? vals[0] ?? ""),
            onChange: (v) => { setW(wName, v); ed?.setDirty(true); },
        });
    };

    const mkSlider = (label, wName, fallbackMin, fallbackMax, fallbackStep) => {
        const w = getW(wName);
        if (!w) return null;
        const min = w.options?.min ?? fallbackMin;
        const max = w.options?.max ?? fallbackMax;
        const step = w.options?.step ?? fallbackStep;
        return sliderRow(label, {
            min, max, step, value: Number(w.value ?? min),
            onChange: (v) => { setW(wName, step >= 1 ? Math.round(v) : v); ed?.setDirty(true); },
        });
    };

    const mkToggle = (label, wName) => {
        const w = getW(wName);
        if (!w) return null;
        return toggleRow(label, {
            value: !!w.value,
            onChange: (v) => { setW(wName, !!v); ed?.setDirty(true); },
        });
    };

    const mkText = (label, wName, placeholder = "") => {
        const w = getW(wName);
        if (!w) return null;
        const wrap = document.createElement("div");
        wrap.className = "c2c-ui-row";
        const lbl = document.createElement("span");
        lbl.className = "c2c-ui-row__label";
        lbl.textContent = label;
        const inp = document.createElement("input");
        inp.type = "text";
        inp.value = String(w.value ?? "");
        inp.placeholder = placeholder;
        inp.style.cssText = "flex:1; min-width:0; padding:4px 7px; border-radius:5px; border:1px solid var(--cu-edge); background:var(--cu-ground); color:var(--cu-ink); font:11.5px var(--cu-font-mono);";
        inp.addEventListener("change", () => { setW(wName, inp.value); ed?.setDirty(true); });
        wrap.append(lbl, inp);
        return wrap;
    };

    // Quick VFX workflow presets. Each preset first resets EVERY key any preset touches back to the node's own default,
    // then applies its overrides, so the result never depends on which preset was clicked before.
    const PRESET_KEYS = ["precision", "matter", "edge_mode", "edge_threshold", "edge_feather", "finish_mode", "hard_edge_band",
        "colour_band_matte", "enable_diagnose", "auto_quality", "despill", "temporal_stabilise", "subject_preset"];
    const nodeDefault = (name) => {
        try {
            const d = node.constructor?.nodeData?.input;
            const spec = d?.required?.[name] ?? d?.optional?.[name];
            const opt = spec?.[1];
            if (opt && Object.prototype.hasOwnProperty.call(opt, "default")) return opt.default;
            if (Array.isArray(spec?.[0]) && spec[0].length) return spec[0][0];
        } catch (_e) { /* fall through */ }
        return undefined;
    };
    const PRESETS = {
        h3_binary: {
            label: "H3 Hard Binary",
            set: { matter: "none", edge_mode: "hard", edge_feather: 0, finish_mode: "hard_binary",
                hard_edge_band: true, enable_diagnose: false, auto_quality: false },
            note: "strict 0/1 edge, 2 px hard band, no matter",
        },
        hair_comp: {
            label: "Hair & Soft Comp",
            set: () => {
                const vals = Array.isArray(getW("matter")?.options?.values) ? getW("matter").options.values : [];
                const pick = vals.find((v) => /vitmatte|birefnet|matanyone/i.test(String(v))) || "auto";
                return { matter: pick, edge_mode: "soft", finish_mode: "soft_alpha", despill: "auto",
                    temporal_stabilise: true, enable_diagnose: false, auto_quality: false };
            },
            note: "matter + soft alpha, auto despill, temporal stabilise",
        },
        fast_roto: {
            label: "Fast Clean Roto",
            set: { matter: "none", temporal_stabilise: true, finish_mode: "feathered_blend", edge_feather: 2,
                enable_diagnose: false, auto_quality: false },
            note: "no matter, 2 px feather, temporal stabilise",
        },
        patch_roto: {
            label: "CoTracker3 Patch",
            set: { sapiens_pipeline: "cotracker3_patch", matter: "none", finish_mode: "feathered_blend",
                edge_feather: 2, enable_diagnose: false, auto_quality: false },
            note: "CoTracker3 dense point tracker for Brush / Pen spline sub-regions (zero ornament bleed)",
        },
    };
    const applyPreset = (kind) => {
        const p = PRESETS[kind];
        if (!p) return;
        const overrides = typeof p.set === "function" ? p.set() : p.set;
        const reset = [];
        for (const key of PRESET_KEYS) {
            if (Object.prototype.hasOwnProperty.call(overrides, key)) continue;
            const def = nodeDefault(key);
            if (def === undefined) continue;
            if (getW(key) && getW(key).value !== def) reset.push(key);
            setW(key, def);
        }
        for (const [k, v] of Object.entries(overrides)) setW(k, v);
        ed?.setStatus?.(`Preset applied: ${p.label} (${p.note})${reset.length ? ` · reset to defaults: ${reset.join(", ")}` : ""}`);
        ed?.setDirty(true);
    };

    const presetBar = document.createElement("div");
    presetBar.style.cssText = "display:grid; grid-template-columns:repeat(2,1fr); gap:4px;";
    presetBar.append(
        button("H3 Binary", { onClick: () => applyPreset("h3_binary") }),
        button("Hair Comp", { onClick: () => applyPreset("hair_comp") }),
        button("Fast Roto", { onClick: () => applyPreset("fast_roto") }),
        button("Patch Roto (CT3)", { onClick: () => applyPreset("patch_roto") }),
    );
    right.appendChild(section("Quick VFX Presets", presetBar));

    // 4-Step Pipeline Tabs + All Settings inside window (Sapiens2 promoted to its own top-level tab!)
    const STEPS = [
        { id: "target",   label: "1 Target" },
        { id: "sapiens",  label: "2 Sapiens2" },
        { id: "protect",  label: "3 Protect" },
        { id: "finish",   label: "4 Matte/Out" },
        { id: "all",      label: "All" },
    ];
    let activeStep = STEPS.some((s) => s.id === initialStep)
        ? initialStep
        : (STEPS.some((s) => s.id === savedView.activeStep) ? savedView.activeStep : "target");

    const tabBar = document.createElement("div");
    tabBar.style.cssText = "display:grid; grid-template-columns:repeat(5,1fr); gap:3px; padding:3px; border-radius:6px; background:var(--cu-ground); border:1px solid var(--cu-edge);";
    const tabBtns = new Map();
    const panels = new Map();

    const stepContainer = document.createElement("div");
    stepContainer.style.cssText = "display:flex; flex-direction:column; gap:10px;";

    // Collapsible Lone-Wolf drawer helper so power-user knobs stay 1 click away without cluttering the 4 steps
    const mkDrawer = (title, ...children) => {
        const items = children.filter(Boolean);
        if (!items.length) return null;
        const det = document.createElement("details");
        det.style.cssText = "border:1px solid var(--cu-edge); border-radius:6px; background:var(--cu-sunken); padding:5px 8px;";
        const sum = document.createElement("summary");
        sum.textContent = title;
        sum.style.cssText = "cursor:pointer; user-select:none; font:600 11px/1.3 var(--cu-font-ui,sans-serif); letter-spacing:.04em; text-transform:uppercase; color:var(--cu-ink-soft); list-style:none;";
        const body = document.createElement("div");
        body.style.cssText = "display:flex; flex-direction:column; gap:7px; margin-top:8px;";
        body.append(...items);
        det.append(sum, body);
        return det;
    };

    // Step 1: Target (Include) — Simple-first layout
    const pTarget = document.createElement("div");
    pTarget.style.cssText = "display:flex; flex-direction:column; gap:10px;";
    const pickTip = document.createElement("div");
    pickTip.style.cssText = "font-size:11px; line-height:1.4; color:var(--cu-ink-soft); padding:6px 8px; border-radius:5px; background:var(--cu-ground); border-left:2px solid var(--cu-accent);";
    pickTip.textContent = "Tip: Pick (W) = SAM whole object. For a small skin patch / forearm / area between beads, paint with Brush (B) or Pen (N) and pick 'Patch Roto (CT3)' (CoTracker3) or use 2 Sapiens2!";
    const targetPipeRow = mkSelect("Track / Pipeline Mode", "sapiens_pipeline");
    const plateMaxF = Math.max(1, (node.__c2cViewer?.getFrameCount?.() || 1001) - 1);
    const anchorFrameRow = sliderRow("Anchor Frame", {
        min: 0, max: plateMaxF, step: 1,
        value: Number(getW("frame_annotation")?.value ?? selectedHealthFrame ?? 0),
        onChange: (v) => {
            const f = Math.max(0, Math.round(Number(v) || 0));
            selectedHealthFrame = f;
            addAnchorFromBarBtn.textContent = `+ Anchor @ Frame ${f}`;
            if (!hasViewerPicks()) {
                setW("frame_annotation", f);
                if (f > 0 && String(getW("tracking_direction")?.value || "") === "forward") {
                    setW("tracking_direction", "bidirectional");
                }
            }
            try { node.__c2cViewer?.setFrame?.(f); } catch (_e) { /* ignore */ }
            healthStrip.setCurrentFrame(f);
            ed?.setDirty(true);
        },
    });
    anchorFrameSliderInput = anchorFrameRow?.querySelector?.('input[type="range"]') || null;
    anchorFrameSliderNum = anchorFrameRow?.querySelector?.('input[type="number"]') || null;
    pTarget.appendChild(section("1. What to Mask (Target)",
        targetPipeRow,
        mkText("Target Prompt", "text_prompt", "e.g. skin, face, chest, person"),
        anchorFrameRow,
        pickTip,
    ));
    const picksW = getW("picks");
    if (picksW) {
        const info = document.createElement("div");
        info.style.cssText = "font-size:11px; color:var(--cu-ink-soft); line-height:1.4;";
        const picksStats = () => {
            try {
                const d = JSON.parse(String(picksW.value || ""));
                let pos = 0, neg = 0;
                const tally = (m) => { for (const q of m?.points || []) { if (q.label === 0) neg += 1; else pos += 1; } };
                for (const o of d?.objects || []) { tally(o); for (const m of Object.values(o.keyframes || {})) tally(m); }
                neg += (d?.cut || []).length + (d?.excluded || []).length;
                pos += d?.subject ? 1 : 0;
                pos += (d?.add || []).length;
                return { pos, neg };
            } catch (_e) { return { pos: 0, neg: 0 }; }
        };
        refreshPicksInfo = () => {
            const has = !!String(picksW.value || "").trim();
            if (!has) { info.textContent = "No viewer picks — using Target Prompt or wired inputs."; return; }
            const { pos, neg } = picksStats();
            info.textContent = "Viewer picks active (overrides wired point/box/text).";
            if (neg >= 6 && neg >= pos * 0.5) {
                info.textContent += ` (${neg} take-away − cuts tracked on every frame vs ${pos} keep +; add + points if any wanted area is missing.)`;
            }
        };
        refreshPicksInfo();
        const clearBtn = button("Clear Viewer Picks", {
            block: true,
            onClick: () => {
                if (!clearBtn.__armed) {
                    clearBtn.__armed = true;
                    clearBtn.lastChild.textContent = "Sure? Click again to remove all picks";
                    setTimeout(() => { clearBtn.__armed = false; clearBtn.lastChild.textContent = "Clear Viewer Picks"; }, 3500);
                    return;
                }
                clearBtn.__armed = false;
                clearBtn.lastChild.textContent = "Clear Viewer Picks";
                setW("picks", "");
                node.__c2cViewer?.syncFromWidget?.();
                refreshPicksInfo();
                ed?.setDirty(true);
            },
        });
        pTarget.appendChild(section("Selection Source", info, clearBtn));
    }

    // Step 1: Dark-Shot Pre-Key Grade (Analysis-Only) with live Before/After Split Preview on the viewer canvas!
    const pgModeRow = mkSelect("Pre-Grade Mode", "pre_grade_mode");
    const pgLiftRow = mkSlider("Lift (Shadows)", "pre_lift", -0.5, 0.5, 0.01);
    const pgGammaRow = mkSlider("Gamma (Midtones)", "pre_gamma", 0.2, 4.0, 0.05);
    const pgGainRow = mkSlider("Gain (Highlights)", "pre_gain", 0.2, 4.0, 0.05);
    const pgSatRow = mkSlider("Saturation", "pre_saturation", 0.0, 3.0, 0.05);
    let pgPreviewEnabled = false;
    let pgSplitVal = 50;
    const pushPreGradeToViewer = () => {
        const mode = String(getW("pre_grade_mode")?.value || "off");
        try {
            node.__c2cViewer?.setPreGradePreview?.({
                enabled: pgPreviewEnabled && mode !== "off",
                split: pgSplitVal / 100,
                mode,
                lift: Number(getW("pre_lift")?.value ?? 0),
                gamma: Number(getW("pre_gamma")?.value ?? 1),
                gain: Number(getW("pre_gain")?.value ?? 1),
                saturation: Number(getW("pre_saturation")?.value ?? 1),
            });
        } catch (_e) { /* ignore */ }
    };
    const pgSplitToggle = toggleRow("Before / After Split", {
        value: pgPreviewEnabled,
        onChange: (v) => {
            pgPreviewEnabled = !!v;
            if (pgSplitSlider) pgSplitSlider.hidden = !pgPreviewEnabled || String(getW("pre_grade_mode")?.value || "off") === "off";
            pushPreGradeToViewer();
        },
    });
    const pgSplitSlider = sliderRow("Split Wipe (%)", {
        min: 0, max: 100, step: 1, value: pgSplitVal,
        onChange: (v) => { pgSplitVal = Math.round(Number(v) || 0); pushPreGradeToViewer(); },
    });
    const pgNote = document.createElement("div");
    pgNote.style.cssText = "font-size:11px; color:var(--cu-ink-dim); line-height:1.35;";
    pgNote.textContent = "Analysis-only: feeds SAM & matter for dark/flat shots; output plate stays untouched.";
    const syncPgVis = () => {
        const m = String(getW("pre_grade_mode")?.value || "off");
        const active = m !== "off";
        const showManual = m === "manual" || m === "auto_plus_manual";
        for (const row of [pgLiftRow, pgGammaRow, pgGainRow, pgSatRow]) {
            if (row) row.hidden = !showManual;
        }
        if (pgSplitToggle) pgSplitToggle.hidden = !active;
        if (pgSplitSlider) pgSplitSlider.hidden = !active || !pgPreviewEnabled;
        pushPreGradeToViewer();
    };
    if (pgModeRow) {
        const sel = pgModeRow.querySelector("select");
        if (sel) sel.addEventListener("change", () => {
            if (String(sel.value) !== "off" && !pgPreviewEnabled) {
                const sw = pgSplitToggle?.querySelector?.('[role="switch"]');
                if (sw && sw.getAttribute("aria-checked") !== "true") sw.click();
                else pgPreviewEnabled = true;
            }
            syncPgVis();
        });
    }
    for (const row of [pgLiftRow, pgGammaRow, pgGainRow, pgSatRow]) {
        for (const inp of row?.querySelectorAll?.("input") || []) {
            inp.addEventListener("input", pushPreGradeToViewer);
            inp.addEventListener("change", pushPreGradeToViewer);
        }
    }
    syncPgVis();
    if (pgModeRow) {
        pTarget.appendChild(section("Pre-Key Grade (Dark Shot Lift)",
            pgModeRow, pgSplitToggle, pgSplitSlider, pgLiftRow, pgGammaRow, pgGainRow, pgSatRow, pgNote,
        ));
    }

    let anchorsSection = null;
    if (anchorsW) {
        anchorChipsWrap = document.createElement("div");
        anchorChipsWrap.style.cssText = "display:flex; flex-wrap:wrap; gap:4px; min-height:22px; align-items:center;";
        renderAnchors();
        const anchorBtns = document.createElement("div");
        anchorBtns.style.cssText = "display:grid; grid-template-columns:1fr auto; gap:4px;";
        anchorBtns.append(
            button("+ Add Anchor (Current)", { onClick: () => addAnchorAt(node.__c2cViewer?.getFrame?.() ?? selectedHealthFrame) }),
            button("Clear", {
                onClick: () => {
                    if (usePicksKeyframes()) {
                        const kf = node.__c2cViewer?.getKeyframes?.()?.keyframes || [];
                        for (const f of kf) node.__c2cViewer?.removeKeyframeAnchor?.(f);
                    }
                    setW("anchors", "");
                    renderAnchors();
                    ed?.setDirty(true);
                },
            }),
        );
        anchorsSection = section("Multi-Keyframe Re-Anchors", anchorChipsWrap, anchorBtns);
    }
    const pipelineRow = mkSelect("Pipeline", "pipeline");
    const segmenterRow = mkSelect("Segmenter", "segmenter");
    const advTargetDrawer = mkDrawer("Engine & Tracking Options ▸",
        pipelineRow,
        segmenterRow,
        mkText("Object Indices", "object_indices", "e.g. 0 or 0,1"),
        mkSelect("Direction", "tracking_direction"),
        mkSelect("Auto Anchor", "anchor_frame_auto"),
        mkSelect("Paint-Once Propagate", "propagate_mode"),
        anchorsSection,
    );
    if (advTargetDrawer) pTarget.appendChild(advTargetDrawer);

    // Step 2: Protect / Exclude (− Subtract ornaments, face, hands, etc.)
    const pProtect = document.createElement("div");
    pProtect.style.cssText = "display:flex; flex-direction:column; gap:10px;";
    const secWarn = document.createElement("div");
    secWarn.style.cssText = "display:flex; flex-direction:column; gap:6px; padding:7px 9px; border-radius:6px; border:1px solid rgba(217,169,98,.65); background:rgba(217,169,98,.12); color:var(--cu-warn); font-size:11px; line-height:1.35;";
    const secWarnTxt = document.createElement("span");
    secWarnTxt.textContent = "SeC-4B needs a point/box and cannot run Protect from text alone. Wire exclude_mask or switch Segmenter to SAM 3.1.";
    const switchSamBtn = button("Switch Segmenter to SAM 3.1", {
        onClick: () => {
            const segW = getW("segmenter");
            const vals = Array.isArray(segW?.options?.values) ? segW.options.values : [];
            const pick = vals.find((v) => String(v).startsWith("sam3.1")) || vals.find((v) => String(v).startsWith("sam3")) || "sam3.1";
            setW("segmenter", pick);
            syncSecWarn();
            ed?.setDirty(true);
            ed?.setStatus?.(`Switched segmenter to ${pick} for text-based Protect pass`);
        },
    });
    secWarn.append(secWarnTxt, switchSamBtn);
    const syncSecWarn = () => {
        const pipe = String(getW("pipeline")?.value || "onyx").toLowerCase();
        const seg = String(getW("segmenter")?.value || "").toLowerCase();
        secWarn.hidden = pipe === "onyx" || !seg.startsWith("sec");
    };
    syncSecWarn();

    const protectEssential = [
        secWarn,
        mkText("Protect / Subtract", "exclude_text", "e.g. necklace, ornaments, jewelry, hands"),
        mkSelect("Combine Mode", "exclude_mode"),
        mkSlider("Cutout Expand (px)", "exclude_expand", -128, 128, 1),
    ].filter(Boolean);
    if (protectEssential.length > 1) {
        pProtect.appendChild(section("2. Keep / Subtract Out (−)", ...protectEssential));
    }
    // Visible Exclude / Cutout Layers panel (lists every Alt-click CUT, − Object, and Neg Box with jump + remove)
    const excludeListWrap = document.createElement("div");
    excludeListWrap.style.cssText = "display:flex; flex-direction:column; gap:4px; max-height:160px; overflow-y:auto;";
    const renderExcludeLayers = () => {
        excludeListWrap.replaceChildren();
        const items = node.__c2cViewer?.getExcludeEntries?.() || [];
        if (!items.length) {
            const empty = document.createElement("div");
            empty.style.cssText = "font-size:11px; color:var(--cu-ink-dim); line-height:1.35;";
            empty.textContent = "No cutout boxes or (−) objects yet. Use Alt-click (Pick W), Neg Box (Box R), Color K Alt-click, or '+ − Object'.";
            excludeListWrap.appendChild(empty);
            return;
        }
        for (const item of items) {
            const row = document.createElement("div");
            row.style.cssText = "display:flex; align-items:center; gap:6px; padding:3px 6px; border-radius:5px; border:1px solid var(--cu-edge); background:var(--cu-ground); font:11px var(--cu-font-mono);";
            const dot = document.createElement("span");
            dot.style.cssText = `width:8px; height:8px; border-radius:50%; flex:none; background:${item.color || (item.kind === "cut" ? "var(--cu-warn)" : "var(--cu-danger)")};`;
            const lbl = document.createElement("button");
            lbl.type = "button";
            lbl.style.cssText = "flex:1; min-width:0; text-align:left; background:transparent; border:0; color:var(--cu-ink); font:inherit; cursor:pointer; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; padding:0;";
            lbl.textContent = `${item.label} · F${item.frame}`;
            lbl.title = `${item.detail}${item.box ? ` · box [${item.box.map((v) => v.toFixed(2)).join(", ")}]` : ""} — click to jump to frame ${item.frame}`;
            lbl.addEventListener("click", () => { try { node.__c2cViewer?.setFrame?.(item.frame); } catch (_e) { /* ignore */ } });
            const tag = document.createElement("span");
            tag.style.cssText = "font-size:11px; color:var(--cu-ink-dim); flex:none;";
            tag.textContent = item.detail;
            const del = document.createElement("button");
            del.type = "button";
            del.textContent = "×";
            del.title = `Remove ${item.label}`;
            del.style.cssText = "border:0; background:transparent; color:var(--cu-danger); font:700 12px/1 sans-serif; cursor:pointer; padding:0 3px; flex:none;";
            del.addEventListener("click", () => {
                node.__c2cViewer?.removeExclude?.(item);
                renderExcludeLayers();
                ed?.setDirty(true);
            });
            row.append(dot, lbl, tag, del);
            excludeListWrap.appendChild(row);
        }
    };
    const excludeActions = document.createElement("div");
    excludeActions.style.cssText = "display:grid; grid-template-columns:1fr 1fr; gap:4px;";
    excludeActions.append(
        button("+ Neg Box (R)", {
            onClick: () => {
                node.__c2cViewer?.setTool?.("box");
                ed?.setStatus?.("Box R active — Alt-drag or right-drag on the viewer to draw an Exclude box");
            },
        }),
        button("+ − Object", {
            onClick: () => {
                node.__c2cViewer?.addNegObject?.();
                renderExcludeLayers();
                ed?.setDirty(true);
            },
        }),
    );
    renderExcludeLayers();
    pProtect.appendChild(section("Exclude Layer & Cutout Boxes", excludeListWrap, excludeActions));
    const ibBandRow = mkSlider("Hairline Band (px)", "interface_band_px", 0, 128, 1);
    const ibFeatherRow = mkSlider("Band Feather (px)", "interface_feather_px", 0, 64, 0.5);
    const syncIbVis = () => {
        const px = Number(getW("interface_band_px")?.value || 0);
        if (ibFeatherRow) ibFeatherRow.hidden = px <= 0;
    };
    if (ibBandRow) {
        const inp = ibBandRow.querySelector("input");
        if (inp) inp.addEventListener("input", syncIbVis);
    }
    syncIbVis();
    const protectAdvDrawer = mkDrawer("Protect Fine-Tune & Hairline Band ▸",
        mkText("Exclude Indices", "exclude_indices", "e.g. 0,1,2"),
        mkSlider("Detect Thresh", "exclude_threshold", 0.05, 0.95, 0.05),
        mkToggle("Fill Holes", "exclude_fill_holes"),
        ibBandRow,
        ibFeatherRow,
    );
    if (protectAdvDrawer) pProtect.appendChild(protectAdvDrawer);

    // Step 3: Edge Matting & Temporal
    const pMatting = document.createElement("div");
    pMatting.style.cssText = "display:flex; flex-direction:column; gap:10px;";
    const refineRow = mkSelect("Temporal Refine (EXP)", "refine_mode");
    const bandRow = mkSlider("Trimap Band (px)", "trimap_band_px", 1, 256, 1);
    const tsRow = mkSelect("Temporal Smooth (EXP)", "temporal_smooth");
    const tsStrengthRow = mkSlider("Smooth Strength", "smooth_strength", 0, 1, 0.05);
    const fgRow = mkSelect("Clean FG (EXP)", "fg_decontam");
    const fgStrengthRow = mkSlider("FG Despill Strength", "fg_despill_strength", 0, 1, 0.05);
    const syncMattingExpVis = () => {
        if (bandRow) bandRow.hidden = String(getW("refine_mode")?.value || "off") === "off";
        if (tsStrengthRow) tsStrengthRow.hidden = String(getW("temporal_smooth")?.value || "off") === "off";
        if (fgStrengthRow) fgStrengthRow.hidden = String(getW("fg_decontam")?.value || "off") === "off";
    };
    for (const r of [refineRow, tsRow, fgRow]) {
        const sel = r?.querySelector?.("select");
        if (sel) sel.addEventListener("change", syncMattingExpVis);
    }
    syncMattingExpVis();
    const trInfo = document.createElement("div");
    trInfo.style.cssText = "font-size:11px; color:var(--cu-ink-dim); line-height:1.35;";
    const tsInfo = document.createElement("div");
    tsInfo.style.cssText = "font-size:11px; color:var(--cu-ink-dim); line-height:1.35;";
    const fgInfo = document.createElement("div");
    fgInfo.style.cssText = "font-size:11px; color:var(--cu-ink-dim); line-height:1.35;";
    const lastInfoRaw = node.__c2cLastInfo || node.properties?.c2c_last_info;
    try {
        const parsed = typeof lastInfoRaw === "string" ? JSON.parse(lastInfoRaw) : lastInfoRaw;
        const tr = parsed?.temporal_refine;
        if (tr?.skipped) trInfo.textContent = `Temporal Refine: skipped (${tr.skipped})`;
        else if (tr?.frames) trInfo.textContent = `Temporal Refine: ${tr.frames} frames (${tr.matter}, band ${tr.band_px}px · EXP)`;
        const ts = parsed?.temporal_smooth;
        if (ts?.skipped) tsInfo.textContent = `Temporal Smooth (EXP): skipped (${ts.skipped})`;
        else if (ts?.frames_blended != null) tsInfo.textContent = `Temporal Smooth (EXP): ${ts.frames_blended} frames blended (${ts.flow || "DIS"}, strength ${ts.strength})`;
        const fg = parsed?.fg_decontam;
        if (fg?.mode && fg.mode !== "off") fgInfo.textContent = `Clean FG (EXP): ${fg.mode}${fg.backing ? ` (${fg.backing})` : ""} · strength ${fg.despill_strength ?? 1}`;
    } catch (_e) { /* ignore */ }
    const subjectPresetRow = mkSelect("Subject Preset", "subject_preset");
    const autoQualityRow = mkToggle("Auto Quality", "auto_quality");
    const syncPipelineGatedRows = () => {
        const isOnyx = String(getW("pipeline")?.value || "onyx").toLowerCase() === "onyx";
        if (segmenterRow) segmenterRow.hidden = isOnyx;
        if (subjectPresetRow) subjectPresetRow.hidden = isOnyx;
        if (autoQualityRow) autoQualityRow.hidden = isOnyx;
        syncSecWarn();
    };
    pipelineRow?.querySelector?.("select")?.addEventListener("change", syncPipelineGatedRows);
    pMatting.appendChild(section("3. Edge Refinement (Matting)",
        mkSelect("Matter Engine", "matter"),
        mkSelect("Precision", "precision"),
        subjectPresetRow,
        mkToggle("Hard Edge Band (2px ONYX)", "hard_edge_band"),
        (() => {
            const wrap = document.createElement("div");
            wrap.style.cssText = "display:flex; flex-direction:column; gap:6px;";
            const row = mkToggle("Colour band (experimental)", "colour_band_matte");
            if (row) row.title = "ONYX only. Uses each part's mean colour inside the tracked edge band to recover motion-blur alpha: C = a·F + (1−a)·B. "
                + "Synthetic motion blur: edge error −10…35 %. On shots where skin touches beads or similar-coloured parts it can speckle the edge, so it stays OFF by default. A/B it on your shot.";
            if (row) wrap.appendChild(row);

            // L9.602: Global band strength + per-part colour-cluster chips
            const partsBox = document.createElement("div");
            partsBox.style.cssText = "display:flex; flex-direction:column; gap:5px; padding:6px 8px; border-radius:6px; background:var(--cu-sunken); border:1px solid var(--cu-edge);";
            const strengthRow = mkSlider("Band Strength", "colour_band_strength", 0, 1, 0.05);
            if (strengthRow) partsBox.appendChild(strengthRow);

            const hdr = document.createElement("div");
            hdr.style.cssText = "display:flex; align-items:center; justify-content:space-between; gap:6px; font:600 11px/1 system-ui,sans-serif; color:var(--cu-ink-soft); text-transform:uppercase; letter-spacing:.08em;";
            const titleEl = document.createElement("span");
            titleEl.textContent = "Edge Colour Parts";
            const btnGrp = document.createElement("div");
            btnGrp.style.cssText = "display:flex; gap:4px;";
            const mkSmallBtn = (txt, fn) => {
                const b = document.createElement("button");
                b.type = "button";
                b.textContent = txt;
                b.style.cssText = "height:19px; padding:0 6px; border-radius:4px; border:1px solid var(--cu-edge-strong); background:var(--cu-raised); color:var(--cu-ink); font:600 11px/1 system-ui,sans-serif; cursor:pointer;";
                b.onclick = fn;
                return b;
            };
            const chipsHost = document.createElement("div");
            chipsHost.style.cssText = "display:flex; flex-direction:column; gap:4px;";

            let lastParts = [];
            const writePartsWidget = () => {
                const w = getW("colour_parts");
                if (!w) return;
                const payload = lastParts.length
                    ? JSON.stringify({ parts: lastParts.map((p) => ({ id: p.id, enabled: Boolean(p.enabled), strength: Number(p.strength ?? 1) })) })
                    : "";
                w.value = payload;
                try { w.callback?.(payload, app.canvas, node); } catch (_e) { /* ignore */ }
                node.setDirtyCanvas?.(true, true);
            };

            const renderParts = (parts, note) => {
                chipsHost.textContent = "";
                if (!parts || !parts.length) {
                    const empty = document.createElement("div");
                    empty.style.cssText = "font:11px/1.35 system-ui,sans-serif; color:var(--cu-ink-dim);";
                    empty.textContent = note || "Run once with Colour band ON to detect edge colour clusters (skin, hair, beads…).";
                    chipsHost.appendChild(empty);
                    return;
                }
                for (const p of parts) {
                    const item = document.createElement("div");
                    item.style.cssText = "display:flex; align-items:center; gap:6px; padding:4px 6px; border-radius:5px; background:var(--cu-panel); border:1px solid var(--cu-edge);";
                    const [r, g, b] = Array.isArray(p.mean_rgb) ? p.mean_rgb : [0.6, 0.4, 0.9];
                    const rgb = `rgb(${Math.round(Math.max(0, Math.min(1, r)) * 255)},${Math.round(Math.max(0, Math.min(1, g)) * 255)},${Math.round(Math.max(0, Math.min(1, b)) * 255)})`;
                    const tog = document.createElement("button");
                    tog.type = "button";
                    const paintTog = () => {
                        tog.style.cssText = `display:inline-flex; align-items:center; gap:5px; height:20px; padding:0 7px; border-radius:4px; cursor:pointer; font:600 11px/1 ui-monospace,monospace; `
                            + (p.enabled
                                ? "border:1px solid var(--cu-accent); background:rgba(225, 29, 72,.26); color:var(--cu-ink);"
                                : "border:1px solid var(--cu-edge); background:var(--cu-ground); color:var(--cu-ink-dim); opacity:.7;");
                    };
                    const sw = document.createElement("span");
                    sw.style.cssText = `width:9px; height:9px; border-radius:50%; background:${rgb}; border:1px solid rgba(255,255,255,.35); flex:none;`;
                    const lbl = document.createElement("span");
                    const pct = Math.round((Number(p.area_frac) || 0) * 100);
                    lbl.textContent = `${p.label || `part ${p.id}`} ${pct}%`;
                    tog.append(sw, lbl);
                    paintTog();
                    tog.onclick = () => { p.enabled = !p.enabled; paintTog(); writePartsWidget(); };

                    const rng = document.createElement("input");
                    rng.type = "range"; rng.min = "0"; rng.max = "1"; rng.step = "0.05";
                    rng.value = String(p.strength ?? 1);
                    rng.style.cssText = "flex:1 1 60px; accent-color:var(--cu-accent); cursor:pointer;";
                    const valEl = document.createElement("span");
                    valEl.style.cssText = "min-width:28px; text-align:right; font:600 11px/1 ui-monospace,monospace; color:var(--cu-ink-soft);";
                    valEl.textContent = Number(p.strength ?? 1).toFixed(2);
                    rng.oninput = () => {
                        p.strength = Number(rng.value);
                        valEl.textContent = p.strength.toFixed(2);
                        writePartsWidget();
                    };
                    item.append(tog, rng, valEl);
                    chipsHost.appendChild(item);
                }
            };

            const loadParts = async () => {
                if (node?.id == null) return;
                try {
                    const resp = await api.fetchApi(`/c2c/maskops/colour_parts?id=${encodeURIComponent(String(node.id))}`);
                    if (!resp.ok) {
                        lastParts = [];
                        renderParts([], resp.status === 404 ? "Run once with Colour band ON to inspect edge colour parts." : `Unavailable (HTTP ${resp.status}).`);
                        return;
                    }
                    const data = await resp.json();
                    lastParts = Array.isArray(data?.parts) ? data.parts.map((x) => ({ ...x })) : [];
                    renderParts(lastParts, data?.parts_note);
                } catch (_e) { /* offline */ }
            };

            btnGrp.append(
                mkSmallBtn("↻ Refresh", loadParts),
                mkSmallBtn("Reset", () => {
                    for (const p of lastParts) { p.enabled = true; p.strength = 1.0; }
                    renderParts(lastParts);
                    const w = getW("colour_parts");
                    if (w) { w.value = ""; try { w.callback?.("", app.canvas, node); } catch (_e) { /* */ } }
                    node.setDirtyCanvas?.(true, true);
                }),
            );
            hdr.append(titleEl, btnGrp);
            partsBox.append(hdr, chipsHost);
            wrap.appendChild(partsBox);

            const syncPartsVis = () => {
                const on = Boolean(getW("colour_band_matte")?.value);
                partsBox.hidden = !on;
                if (on && !lastParts.length) loadParts();
            };
            row?.querySelector?.("input")?.addEventListener("change", syncPartsVis);
            const onExec = (ev) => {
                if (!wrap.isConnected) { api.removeEventListener?.("executed", onExec); return; }
                const nid = ev?.detail?.display_node ?? ev?.detail?.node;
                if (nid != null && String(nid) === String(node?.id) && Boolean(getW("colour_band_matte")?.value)) {
                    loadParts();
                }
            };
            api.addEventListener("executed", onExec);
            syncPartsVis();
            return wrap;
        })(),
        mkToggle("Temporal Stabilise", "temporal_stabilise"),
        mkToggle("Frame Diagnostics", "enable_diagnose"),
        mkSelect("Despill", "despill"),
    ));
    const mattingExpDrawer = mkDrawer("Experimental Temporal & Clean FG ▸",
        refineRow,
        bandRow,
        trInfo.textContent ? trInfo : null,
        tsRow,
        tsStrengthRow,
        tsInfo.textContent ? tsInfo : null,
        fgRow,
        fgStrengthRow,
        fgInfo.textContent ? fgInfo : null,
        autoQualityRow,
        mkToggle("Auto Download", "auto_download"),
    );
    if (mattingExpDrawer) pMatting.appendChild(mattingExpDrawer);
    syncPipelineGatedRows();

    // Step 4: Output Finish, Anti-Bleed (S3), Anti-Speck (S2) & Directional Extend
    const pFinish = document.createElement("div");
    pFinish.style.cssText = "display:flex; flex-direction:column; gap:10px;";
    const antibleedRows = [
        mkSelect("Temporal Median", "temporal_median"),
        mkSlider("Edge Snap", "edge_snap", 0, 1, 0.05),
        mkSlider("Chroma Guard", "chroma_guard", 0, 1, 0.05),
    ].filter(Boolean);
    if (antibleedRows.length) {
        pFinish.appendChild(section("Anti-Bleed (Zero-Flicker / Edge Snap)", ...antibleedRows));
    }
    const cleanupRows = [
        mkSlider("Min Blob (px)", "min_blob_px", 0, 10000, 10),
        mkSlider("Keep Largest N", "keep_largest_n", 0, 16, 1),
        mkSlider("Fill Holes (px)", "max_hole_px", 0, 10000, 10),
    ].filter(Boolean);
    if (cleanupRows.length) {
        pFinish.appendChild(section("Anti-Speck & Cleanup (Zero-Blob)", ...cleanupRows));
    }
    const finishEssential = [
        mkSelect("Finish Mode", "finish_mode"),
        mkSelect("Edge Mode", "edge_mode"),
        mkSlider("Threshold", "edge_threshold", 0, 1, 0.01),
        mkSlider("Feather (px)", "edge_feather", 0, 64, 0.5),
        mkSlider("Comp Expand", "comp_mask_expand", -128, 128, 1),
        mkSlider("Comp Feather", "comp_mask_feather", 0, 64, 0.5),
    ].filter(Boolean);
    if (finishEssential.length) {
        pFinish.appendChild(section("4. Output Style & Comp Mask", ...finishEssential));
    }
    const finishAdvDrawer = mkDrawer("Directional Extend & Output Mode ▸",
        mkSelect("Output Mode", "output_mode"),
        mkSlider("Extend Left", "extend_left", -128, 256, 1),
        mkSlider("Extend Right", "extend_right", -128, 256, 1),
        mkSlider("Extend Up", "extend_up", -128, 256, 1),
        mkSlider("Extend Down", "extend_down", -128, 256, 1),
    );
    if (finishAdvDrawer) pFinish.appendChild(finishAdvDrawer);
    // Step 2: Dedicated Sapiens2 Body-Part Modifier Tab (promoted out of collapsed drawer!)
    const pSapiens = document.createElement("div");
    pSapiens.style.cssText = "display:flex; flex-direction:column; gap:10px;";
    const sapPartRow = mkSelect("Sapiens2 Model", "part_layers");
    const sapPipelineRow = mkSelect("Pipeline Mode", "sapiens_pipeline");
    const sapOpRow = mkSelect("Body-Part Operation", "sapiens_op");
    const sapSelectRow = mkText("Part Select", "part_select", "Click chips below or type e.g. @skin, -@clothes");
    const sapPickerBox = document.createElement("div");
    sapPickerBox.style.cssText = "display:flex; flex-direction:column; gap:6px; padding:6px 8px; border-radius:6px; background:var(--cu-ground); border:1px solid var(--cu-edge);";
    const sapGroupsWrap = document.createElement("div");
    sapGroupsWrap.style.cssText = "display:flex; flex-wrap:wrap; gap:4px;";
    const sapHint = document.createElement("div");
    sapHint.style.cssText = "font-size:11px; color:var(--cu-ink-soft);";
    sapHint.textContent = "Click chip = include (+) · Alt-click / Right-click = exclude (−)";

    const parseSelectTokens = () => String(getW("part_select")?.value || "").split(",").map((s) => s.trim()).filter(Boolean);
    const writeSelectTokens = (toks) => {
        const next = toks.join(", ");
        setW("part_select", next);
        const inp = sapSelectRow?.querySelector?.("input");
        if (inp && inp.value !== next) inp.value = next;
    };
    const toggleSapToken = (name, exclude = false) => {
        const toks = parseSelectTokens();
        const key = name.replace(/^-/, "").toLowerCase();
        const wanted = exclude ? `-${name.replace(/^-/, "")}` : name.replace(/^-/, "");
        const idx = toks.findIndex((t) => t.replace(/^-/, "").toLowerCase() === key);
        if (idx >= 0) {
            if (toks[idx].toLowerCase() === wanted.toLowerCase()) toks.splice(idx, 1);
            else toks[idx] = wanted;
        } else {
            toks.push(wanted);
        }
        writeSelectTokens(toks);
        refreshSapChips();
    };
    const chipEls = [];
    const makeSapChip = (label, token, colorHex = null, pctText = "") => {
        const b = document.createElement("button");
        b.type = "button";
        b.dataset.tok = token;
        b.style.cssText = "display:inline-flex; align-items:center; gap:4px; padding:2px 6px; border-radius:4px; font-size:11px; cursor:pointer; border:1px solid rgba(251, 113, 133,0.3); background:rgba(20,16,32,0.9); color:var(--cu-ink);";
        if (colorHex) {
            const dot = document.createElement("span");
            dot.style.cssText = `width:8px; height:8px; border-radius:50%; background:${colorHex}; flex:0 0 auto;`;
            b.appendChild(dot);
        }
        const txt = document.createElement("span");
        txt.textContent = pctText ? `${label} ${pctText}` : label;
        b.appendChild(txt);
        b.onclick = (e) => toggleSapToken(token, e.altKey);
        b.oncontextmenu = (e) => { e.preventDefault(); toggleSapToken(token, true); };
        chipEls.push(b);
        return b;
    };
    for (const grp of ["@skin", "@head", "@mouth", "@hands", "@arms", "@legs", "@clothes", "@body"]) {
        sapGroupsWrap.appendChild(makeSapChip(grp, grp));
    }
    const refreshSapChips = () => {
        const toks = parseSelectTokens();
        const map = new Map();
        for (const t of toks) {
            const neg = t.startsWith("-");
            map.set(t.replace(/^-/, "").toLowerCase(), neg ? "neg" : "pos");
        }
        for (const b of chipEls) {
            const st = map.get(String(b.dataset.tok || "").toLowerCase());
            if (st === "pos") {
                b.style.borderColor = "var(--cu-accent)";
                b.style.background = "rgba(251, 113, 133,0.28)";
                b.style.color = "var(--cu-ink)";
            } else if (st === "neg") {
                b.style.borderColor = "var(--cu-danger)";
                b.style.background = "rgba(255,42,75,0.24)";
                b.style.color = "var(--cu-series-4)";
            } else {
                b.style.borderColor = "rgba(251, 113, 133,0.28)";
                b.style.background = "rgba(20,16,32,0.9)";
                b.style.color = "var(--cu-ink)";
            }
        }
    };
    sapSelectRow?.querySelector?.("input")?.addEventListener?.("input", refreshSapChips);

    const sapPreviewBtn = button("Preview Sapiens2 Parts (1f)", {
        onClick: async () => {
            const cvs = centre?.querySelector?.("canvas");
            let pngB64 = null;
            try {
                if (cvs && cvs.width > 0 && cvs.height > 0) {
                    pngB64 = cvs.toDataURL("image/png").split(",")[1];
                }
            } catch (_e) { /* ignore tainted */ }
            if (!pngB64) {
                sapPreviewStatus.textContent = "Load a plate frame in the viewer first.";
                return;
            }
            sapPreviewBtn.disabled = true;
            sapPreviewStatus.textContent = "Running Sapiens2 on current frame…";
            try {
                const model = String(getW("part_layers")?.value || "sapiens2-0.4b");
                const resp = await api.fetchApi("/c2c/mask_matting/sapiens_preview", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        image: { png_base64: pngB64 },
                        model: model === "off" ? "sapiens2-0.4b" : model,
                        part_select: String(getW("part_select")?.value || ""),
                        auto_download: Boolean(getW("auto_download")?.value),
                        keep_model_loaded: getW("keep_model_loaded")?.value !== false,
                    }),
                });
                const j = await resp.json();
                if (!resp.ok || !j?.ok) {
                    sapPreviewStatus.textContent = j?.error || `HTTP ${resp.status}`;
                    return;
                }
                sapPreviewImg.src = `data:image/png;base64,${j.png_base64}`;
                sapPreviewImg.hidden = false;
                sapDetectedWrap.innerHTML = "";
                for (const p of (j.parts || [])) {
                    sapDetectedWrap.appendChild(makeSapChip(p.name, p.name, p.color, `${p.pct}%`));
                }
                refreshSapChips();
                sapPreviewStatus.textContent = `Detected ${(j.parts || []).length} parts (${j.model}) in ${j.ms} ms`;
            } catch (err) {
                sapPreviewStatus.textContent = `Preview error: ${err?.message || err}`;
            } finally {
                sapPreviewBtn.disabled = false;
            }
        },
    });
    const sapPreviewStatus = document.createElement("div");
    sapPreviewStatus.style.cssText = "font-size:11px; color:var(--cu-ink-soft);";
    const sapPreviewImg = document.createElement("img");
    sapPreviewImg.hidden = true;
    sapPreviewImg.style.cssText = "width:100%; max-height:220px; object-fit:contain; border-radius:5px; border:1px solid var(--cu-edge-strong); background:var(--cu-ground);";
    const sapDetectedWrap = document.createElement("div");
    sapDetectedWrap.style.cssText = "display:flex; flex-wrap:wrap; gap:4px;";
    sapPickerBox.append(sapGroupsWrap, sapHint, sapPreviewBtn, sapPreviewStatus, sapPreviewImg, sapDetectedWrap);
    refreshSapChips();

    const sapApplyRow = mkSelect("Part Apply", "part_apply");
    const sapGeoRow = mkSelect("Geometry Layers", "geometry_layers");
    const sapGeoModelRow = mkSelect("Geometry Model", "geometry_model");
    const sapCryptoRow = mkText("Cryptomatte / Geo EXR", "cryptomatte_path", "optional output subfolder/prefix");
    const syncSapiensVis = () => {
        const plOn = String(getW("part_layers")?.value || "off").toLowerCase() !== "off";
        const glOn = String(getW("geometry_layers")?.value || "off").toLowerCase() !== "off";
        if (sapPipelineRow) sapPipelineRow.hidden = !plOn;
        if (sapOpRow) sapOpRow.hidden = !plOn;
        if (sapSelectRow) sapSelectRow.hidden = !plOn;
        sapPickerBox.hidden = !plOn;
        if (sapApplyRow) sapApplyRow.hidden = !plOn;
        if (sapGeoModelRow) sapGeoModelRow.hidden = !glOn;
        if (sapCryptoRow) sapCryptoRow.hidden = !plOn && !glOn;
    };
    for (const r of [sapPartRow, sapGeoRow]) {
        const sel = r?.querySelector?.("select");
        if (sel) sel.addEventListener("change", syncSapiensVis);
    }
    syncSapiensVis();
    pSapiens.appendChild(section("2. Sapiens2 Body Parts (Add / Keep / Subtract)",
        sapPartRow, sapPipelineRow, sapOpRow, sapSelectRow, sapPickerBox, sapApplyRow,
    ));
    pSapiens.appendChild(section("Sapiens2 Geometry & Cryptomatte EXR",
        sapGeoRow, sapGeoModelRow, sapCryptoRow,
    ));
    // Combine Matte + Finish cleanly into Step 4 (Matte/Out)
    pFinish.prepend(pMatting);

    // Step 5: All Settings (searchable full widget list inside the window, never dumped onto the node)
    const pAll = document.createElement("div");
    pAll.style.cssText = "display:flex; flex-direction:column; gap:8px;";
    const allFilter = document.createElement("input");
    allFilter.type = "text";
    allFilter.placeholder = "Filter all Mask + Matting settings…";
    allFilter.style.cssText = "width:100%; padding:5px 8px; border-radius:5px; border:1px solid var(--cu-edge); background:var(--cu-ground); color:var(--cu-ink); font:11.5px var(--cu-font-ui,sans-serif); box-sizing:border-box;";
    const allList = document.createElement("div");
    allList.style.cssText = "display:flex; flex-direction:column; gap:6px;";
    const allRows = [];
    const SKIP_ALL = new Set(["c2c_viewer", "c2c_status", "picks", "anchors", "scene_prompts"]);
    for (const w of node.widgets || []) {
        if (!w || !w.name || SKIP_ALL.has(w.name) || w.type === "button") continue;
        const label = w.name.replace(/_/g, " ");
        let row = null;
        if (Array.isArray(w.options?.values) && w.options.values.length) {
            row = mkSelect(label, w.name);
        } else if (typeof w.value === "boolean" || w.type === "toggle") {
            row = mkToggle(label, w.name);
        } else if (typeof w.value === "number" || w.type === "number") {
            const mn = Number.isFinite(w.options?.min) ? w.options.min : 0;
            const mx = Number.isFinite(w.options?.max) ? w.options.max : 100;
            const stp = Number.isFinite(w.options?.step) ? (w.options.step > 10 ? 1 : w.options.step / (w.type === "number" && w.options.step >= 1 ? 1 : 10)) : (Number.isInteger(w.value) ? 1 : 0.05);
            row = mkSlider(label, w.name, mn, mx, Math.max(0.001, stp));
        } else if (typeof w.value === "string") {
            row = mkText(label, w.name, "");
        }
        if (row) {
            allRows.push({ key: `${w.name} ${label}`.toLowerCase(), row });
            allList.appendChild(row);
        }
    }
    allFilter.addEventListener("input", () => {
        const q = allFilter.value.trim().toLowerCase();
        for (const item of allRows) item.row.hidden = !!q && !item.key.includes(q);
    });
    pAll.appendChild(section("All Settings (Inside Window)", allFilter, allList));

    panels.set("target", pTarget);
    panels.set("sapiens", pSapiens);
    panels.set("protect", pProtect);
    panels.set("finish", pFinish);
    panels.set("all", pAll);

    const setStep = (id) => {
        activeStep = id;
        viewState.write({ activeStep: id });
        for (const [k, b] of tabBtns) {
            const on = k === id;
            b.setAttribute("aria-pressed", String(on));
            b.style.background = on ? "var(--cu-accent)" : "transparent";
            b.style.color = on ? "var(--cu-on-accent)" : "var(--cu-ink-soft)";
        }
        for (const [k, p] of panels) p.hidden = k !== id;
    };
    node.__c2cStudioSetStep = setStep;

    for (const s of STEPS) {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = s.label;
        b.style.cssText = "border:0; border-radius:4px; padding:4px 3px; cursor:pointer; font:600 11px/1.2 var(--cu-font-ui); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; transition:background .12s,color .12s;";
        b.addEventListener("click", () => setStep(s.id));
        tabBar.appendChild(b);
        tabBtns.set(s.id, b);
    }

    stepContainer.append(pTarget, pSapiens, pProtect, pFinish, pAll);
    right.append(tabBar, stepContainer);
    setStep(activeStep);

    const redock = () => {
        if (viewerRoot && origParent) {
            if (popBtn) popBtn.style.display = "";
            viewerRoot.style.height = "";
            viewerRoot.style.flex = "";
            viewerRoot.style.minHeight = "";
            if (placeholder && placeholder.parentNode === origParent) {
                origParent.insertBefore(viewerRoot, placeholder);
                placeholder.remove();
            } else {
                origParent.appendChild(viewerRoot);
            }
            requestAnimationFrame(() => fitHeight(node));
        }
    };

    ed = openEditor({
        title: `${node.title || "Mask + Matting"} — 4-Step VFX Studio`,
        node,
        centre,
        right,
        windowMode: savedView.windowMode || "floating",
        hints: ["1-4 Steps: Target → Protect − → Matting → Finish", "Click Track Health cell to jump & re-anchor", "F: Fullscreen", "Esc: Close"],
        onResize: () => {
            try { window.dispatchEvent(new Event("resize")); } catch (_e) { /* ignore */ }
        },
        onSave: () => {
            refreshVisibility(node);
            return true;
        },
        onClose: () => {
            delete node.__c2cStudioSetStep;
            delete node.__c2cActiveStudio;
            try { node.__c2cViewer?.setPreGradePreview?.({ enabled: false }); } catch (_e) { /* ignore */ }
            api.removeEventListener("executed", onWinExecuted);
            try { offViewerFrame?.(); } catch (_e) { /* ignore */ }
            try { offViewerSelection?.(); } catch (_e) { /* ignore */ }
            try { offViewerPlate?.(); } catch (_e) { /* ignore */ }
            try { offViewerResult?.(); } catch (_e) { /* ignore */ }
            try {
                const isFull = ed?.el?.classList?.contains("c2c-ui-editor--fullscreen");
                viewState.write({ windowMode: isFull ? "fullscreen" : "floating", activeStep });
            } catch (_e) { /* ignore */ }
            redock();
            refreshVisibility(node);
        },
    });
    node.__c2cActiveStudio = ed;
    const onWinExecuted = (ev) => {
        const d = ev?.detail;
        if (!d) return;
        const root = app.rootGraph ?? app.graph;
        const execId = (root && executionIdOf(root, node)) || String(node.id);
        if (String(d.node) !== String(execId) && String(d.node) !== String(node.id)) return;
        const outInfo = d.output?.info?.[0] ?? d.output?.c2c_info?.[0];
        if (outInfo) {
            node.__c2cLastInfo = outInfo;
            renderP0CutTelemetry(outInfo);
        }
        loadTrackHealth({ fromRun: true });
    };
    api.addEventListener("executed", onWinExecuted);
    const offViewerResult = node.__c2cViewer?.onResult?.(() => {
        loadTrackHealth({ fromRun: true });
    }) || null;
    renderP0CutTelemetry(node.__c2cLastInfo || node.properties?.c2c_last_info);
    loadTrackHealth({ fromRun: false });
}

registerWindowEditor("MaskOpsMEC", openMaskOpsWindow);
