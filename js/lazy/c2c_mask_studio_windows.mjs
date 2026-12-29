let __c2cLazyExtDef = null;
/**
 * c2c_mask_studio_windows.js — Unified Floating / Resizable / Fullscreen / Peek Studio Window
 * wrapper for all interactive masking nodes in ComfyUI-CustomNodePacks.
 *
 * Gives every inline DOM masking editor (PointsMaskEditor, SplineMaskEditorMEC,
 * SplineMaskTrackerMEC, SamMultiMaskPickerMEC, MaskRefineMEC, MaskTemporalMEC, plus Alt+Shift+J
 * registration for MECAdvancedPaintCanvas) a one-click "Open Studio Window" button and Alt+Shift+J
 * shortcut using the shared C2C editor shell (c2c_ui/editor.js).
 *
 * When opened, the node's live interactive DOM canvas is cleanly reparented into the Studio Window
 * (zero duplicate state, 100% live widgets/canvases), expands to fill the resizable/fullscreen
 * viewport, and seamlessly re-docks back onto the node on Save or Close.
 *
 * License: Apache-2.0
 */
import { app } from "../../../scripts/app.js";
import { openEditor, registerWindowEditor, addOpenEditorButton, createWindowViewState } from "../c2c_ui/editor.js";
import { section, selectRow, sliderRow, toggleRow } from "../c2c_ui/components.js";

const EXT_NAME = "C2C.MaskStudioWindows";

const POPOUT_SPECS = {
    PointsMaskEditor: {
        title: "Points & BBox Mask Editor — Studio",
        widgetNames: ["points_editor"],
        controls: ["output_mode", "point_radius", "invert_mask"],
    },
    SplineMaskEditorMEC: {
        title: "Spline Mask Editor — Studio",
        widgetNames: ["spline_editor"],
        controls: ["feather", "invert", "fill_mode", "smoothing"],
    },
    SplineMaskTrackerMEC: {
        title: "Spline Mask Tracker — Studio",
        widgetNames: ["tracker_editor"],
        controls: ["tracking_method", "feather", "invert"],
    },
    SamMultiMaskPickerMEC: {
        title: "SAM Multi-Mask Picker — Studio",
        widgetNames: ["mask_picker_display"],
        controls: ["selection_mode", "mask_index", "invert_mask"],
    },
    MaskRefineMEC: {
        title: "Mask Refiner QC — Studio",
        widgetNames: ["c2c_viewer"],
        controls: ["edge_mode", "edge_threshold", "edge_feather", "fill_holes", "despill"],
    },
    MaskTemporalMEC: {
        title: "Mask Temporal QC — Studio",
        widgetNames: ["c2c_viewer"],
        controls: ["window_size", "method", "edge_preserve", "flicker_threshold"],
    },
};

function findDomElement(node, widgetNames) {
    if (node.__c2cViewer?.panel) return { widget: null, el: node.__c2cViewer.panel };
    for (const name of widgetNames) {
        const w = (node.widgets || []).find((x) => x?.name === name);
        if (w?.element) {
            const inner = w.element.querySelector?.(":scope > .c2cv") || w.element;
            return { widget: w, el: inner };
        }
    }
    if (node.__c2cViewer?.root) return { widget: null, el: node.__c2cViewer.root.querySelector?.(".c2cv") || node.__c2cViewer.root };
    return null;
}

function buildQuickSidebar(node, controlNames, getEditor) {
    const right = document.createElement("div");
    right.style.cssText = "display:flex; flex-direction:column; gap:12px;";
    const getW = (name) => (node.widgets || []).find((w) => w?.name === name);
    const setW = (name, val) => {
        const w = getW(name);
        if (!w || w.value === val) return;
        w.value = val;
        w.callback?.(val);
        node.setDirtyCanvas?.(true, true);
        getEditor()?.setDirty(true);
    };

    const children = [];
    let added = 0;
    const names = controlNames.length ? controlNames : [];
    const seen = new Set();

    // First include curated controls, then any compact combo/number/toggle widgets on the node (up to 10 total)
    const candidates = [
        ...names.map((n) => getW(n)).filter(Boolean),
        ...(node.widgets || []).filter((w) =>
            w && w.name && !w.name.startsWith("c2c_") && w.serialize !== false
            && ["combo", "number", "slider", "toggle"].includes(String(w.type || "").toLowerCase())
            && !String(w.type || "").includes("hidden")
        ),
    ];

    for (const w of candidates) {
        if (seen.has(w.name) || added >= 10) continue;
        seen.add(w.name);
        const t = String(w.type || "").toLowerCase();
        const label = w.label || w.name.replace(/_/g, " ");
        if (t === "combo" && Array.isArray(w.options?.values)) {
            children.push(selectRow(label, {
                options: w.options.values.map((v) => ({ value: String(v), label: String(v) })),
                value: String(w.value ?? w.options.values[0] ?? ""),
                onChange: (v) => setW(w.name, v),
            }));
            added += 1;
        } else if (t === "toggle") {
            children.push(toggleRow(label, {
                value: !!w.value,
                onChange: (v) => setW(w.name, !!v),
            }));
            added += 1;
        } else if (t === "number" || t === "slider") {
            const min = Number.isFinite(w.options?.min) ? w.options.min : 0;
            const max = Number.isFinite(w.options?.max) ? w.options.max : 100;
            const rawStep = w.options?.step ? Number(w.options.step) : 1;
            const step = rawStep > 0 ? (rawStep >= 10 ? rawStep / 10 : rawStep) : 1;
            children.push(sliderRow(label, {
                min, max, step, value: Number(w.value ?? min),
                onChange: (v) => setW(w.name, Number.isInteger(step) ? Math.round(v) : v),
            }));
            added += 1;
        }
    }
    if (!added) return null;
    right.appendChild(section("Node Controls", ...children));
    return right;
}

function openPopoutStudio(node, spec) {
    const found = findDomElement(node, spec.widgetNames);
    const centre = document.createElement("div");
    centre.style.cssText = "display:flex; flex-direction:column; width:100%; height:100%; padding:10px; box-sizing:border-box; min-height:0; overflow:auto;";

    let el = found?.el || null;
    let origParent = el?.parentNode || null;
    let origNext = el?.nextSibling || null;
    let origCss = el ? el.style.cssText : "";
    let placeholder = null;

    if (el && origParent) {
        placeholder = document.createElement("div");
        placeholder.style.cssText = "display:flex; align-items:center; justify-content:center; min-height:110px; color:var(--cu-ink-dim); font-size:12px; border:1px dashed var(--cu-edge-strong); border-radius:6px;";
        placeholder.textContent = "Editing in C2C Studio Window…";
        origParent.insertBefore(placeholder, origNext);
        el.style.width = "100%";
        el.style.height = "100%";
        el.style.flex = "1 1 auto";
        el.style.minHeight = "0";
        centre.appendChild(el);
    } else {
        const msg = document.createElement("div");
        msg.style.cssText = "display:flex; align-items:center; justify-content:center; height:100%; color:var(--cu-ink-dim); font-size:13px; text-align:center; padding:24px;";
        msg.textContent = "Connect an image/mask and run once to load frames into the interactive canvas.";
        centre.appendChild(msg);
    }

    let ed = null;
    const right = buildQuickSidebar(node, spec.controls || [], () => ed);

    const redock = () => {
        if (el && origParent) {
            el.style.cssText = origCss;
            if (placeholder && placeholder.parentNode === origParent) {
                origParent.insertBefore(el, placeholder);
                placeholder.remove();
            } else {
                origParent.appendChild(el);
            }
            requestAnimationFrame(() => {
                try { window.dispatchEvent(new Event("resize")); } catch (_e) { /* ignore */ }
                try { node.setDirtyCanvas?.(true, true); } catch (_e) { /* ignore */ }
            });
        }
    };

    const viewState = createWindowViewState(node, { windowMode: "floating" });
    const savedView = viewState.read();

    ed = openEditor({
        title: `${node.title || spec.title}`,
        node,
        centre,
        right: right || undefined,
        windowMode: savedView.windowMode || "floating",
        hints: ["F: Fullscreen", "P: Peek", "Window: drag & resize", "Esc: close"],
        onResize: () => {
            try { window.dispatchEvent(new Event("resize")); } catch (_e) { /* ignore */ }
        },
        onSave: () => true,
        onClose: () => {
            try {
                const isFull = ed?.el?.classList?.contains("c2c-ui-editor--fullscreen");
                viewState.write({ windowMode: isFull ? "fullscreen" : "floating" });
            } catch (_e) { /* ignore */ }
            redock();
        },
    });
    requestAnimationFrame(() => {
        try { window.dispatchEvent(new Event("resize")); } catch (_e) { /* ignore */ }
    });
}

for (const [nodeType, spec] of Object.entries(POPOUT_SPECS)) {
    registerWindowEditor(nodeType, (node) => openPopoutStudio(node, spec));
}

// Also wire Alt+Shift+J for MECAdvancedPaintCanvas (which already opens its own C2C editor button)
registerWindowEditor("MECAdvancedPaintCanvas", (node) => {
    const btn = (node.widgets || []).find((w) => w?.type === "button" && /paint|canvas|editor/i.test(String(w.name || w.label || "")));
    if (btn?.callback) btn.callback();
});

if (!(app.extensions || []).some((e) => e?.name === EXT_NAME)) {
    (__c2cLazyExtDef = {
        name: EXT_NAME,
        nodeCreated(node) {
            const cls = node?.comfyClass || node?.type;
            if (!cls || !POPOUT_SPECS[cls]) return;
            // Defer one tick so the node's own inline DOM widget mounts first
            setTimeout(() => {
                if (!node.graph && !node.widgets) return;
                addOpenEditorButton(node, "Open Studio Window");
                node.setDirtyCanvas?.(true, true);
            }, 60);
        },
    });
}
export const extensionDef = __c2cLazyExtDef;
