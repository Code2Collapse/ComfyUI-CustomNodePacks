/**
 * The Matte viewer panel on Mask + Matting (L7.114, owner A14; design docs/design/matte_viewer.md).
 *
 * Plate -> Subject -> Render on the node itself:
 *  - Load plate: the nodes feeding the image input + the Plate Proxy helper -> proxy frames to scrub.
 *  - Find: words on the current frame -> every object found, tinted, one hit map each (Detect helper, ComfyUI's own
 *    SAM 3). Click = subject (the others found are excluded), Shift-click = add a part, Alt-click = cut a part,
 *    Ctrl-click = remove the nearest marker. A click with nothing found asks Detect about the point itself.
 *  - Render: a preview chunk from the pick frame (N frames, node.properties), then the full shot. The Matte node runs
 *    with the selection in `picks`; the Viewer Result helper sends back proxies + QC numbers.
 *  - Result: wipe between plate and result, comp / alpha / checker / overlay, scrub, QC badges.
 *
 * The selection is the node's `picks` widget (serialised; the panel itself is not). Canvas colours are literal values
 * read from the --cu tokens: a var() in a canvas fillStyle paints black. No polling while idle; the transport polls
 * /history only while a helper job is pending (transport.js).
 *
 * QC mode (L7.124, opts.mode = "qc"; Mask Refiner and Mask Track): no Subject step and no helper prompts. The node's
 * own run sends the Result payload (ui "c2c_viewer", nodes/c2c_viewer/result.py node_payload); the panel shows
 * Plate -> Render: the plate and the node's matte, scrubbable, with the same views, wipe and QC chips. Without
 * opts.mode the viewer is the Mask + Matting one, unchanged.
 *
 * This module takes ComfyUI's `app` and `api` as arguments (mask_matting.js passes them), so it has no import that
 * depends on where the pack is installed.
 *
 * License: Apache-2.0
 */

import { button, ensureStyles, pillBar } from "../c2c_ui/index.js";
import { canvasBackingScale, onZoomChange } from "../c2c_ui/nodes2.js";
import { timeline } from "../c2c_ui/timeline.js";
import { missingModelHint } from "../c2c_ui/status_core.js";
import { tintCanvas } from "../c2c_ui/overlay.js";
import {
    DEFAULT_PREVIEW_FRAMES, INSPECT_SOLOS, QC_NAMES, addPart, alphaAreaShare, applyInspectRGBA, applyPreGradeRGBA,
    clampGainEv, clickSubject, colorKeyMask, colourAgreementInfo, cutPart, decodeMaskRle, emptySelection, encodeMaskRle,
    fitRect, frameLabel, fromPicks, hitTest, interiorPoint, maskFromRGBA, maskIoU, maskTightBox, matteDiff,
    measurePlateLuma, nameLabColor, nearestFrame, nextSolo, previewRange, previousSample, qcLevel, qcMarkers,
    qcSummary, qcTooltip, qcValueText, removeNearest, selectionMask, stepper, zoomOneToOne,
} from "./core.js";
import { SnapshotHistory } from "../c2c_ui/history_core.js";
import { BRUSH_SIZE, brushKey, brushReach, moveAdjust, startAdjust, steppedBrushSize, steppedSoft } from "../c2c_ui/brush_core.js";
import {
    addMark, addObject, boxToPlate, editKey, fitView, fromPicksV2, handleAt, hasSelection, listExcludeEntries,
    listKeyframes, lookMatte, makeStroke, marksOn, panBy, pressAction, proxySize, removeExcludeEntry, removeKeyframe,
    removeNearestMark, removeObject, resizeBox, sampleBezierSpline, serialisePicks, setActive, setBox, strokeRadius, togglePolarity,
    toolKey, viewRect, withMarks, zoomAt, keyframeNote, keyframesOutside, scanCandidates, scanSummary, scanText,
} from "./tools_core.js";
import { claimUndo } from "../lazy/c2c_undo_scope.mjs";
import { HELPERS, createRunner, executionIdOf, findNodeId, helperPrompt, viewUrl } from "./transport.js";

export const MATTE_CLASS = "MaskOpsMEC";
const PROP_PREVIEW = "c2c_viewer_preview_frames";
const PROP_ADVANCED = "c2c_viewer_advanced";
const IMAGE_CACHE = 48;                      // decoded proxy images kept per viewer (plate + result each)
const MISSING_PREFIX = "MISSING: ";

// fixed rows (px): head, scrub, ruler, find, actions, status, tools, qc, settings, toolbox (L9.428), object chips
const ROWS = [24, 24, 14, 26, 28, 16, 24, 22, 24, 26, 22];
const GAP = 6;
const PAD = 4;
const FIXED = ROWS.reduce((a, b) => a + b, 0) + GAP * ROWS.length + PAD * 2 + 2;   // + the view's 1 px border
// QC mode (L7.124) shows head, scrub, ruler, status, tools and qc only
const QC_ROWS = [0, 1, 2, 5, 6, 7];
const FIXED_QC = QC_ROWS.reduce((a, i) => a + ROWS[i], 0) + GAP * QC_ROWS.length + PAD * 2 + 2;
const VIEW_MIN = 140;
const VIEW_MAX = 360;

const STYLE_ID = "c2c-viewer-v1";
const CSS = `
.c2cv { display:flex; flex-direction:column; gap:${GAP}px; padding:${PAD}px; height:100%; box-sizing:border-box;
  min-width:0; min-height:0; overflow-y:auto; overflow-x:hidden; user-select:none; }
.c2cv-host { display:flex; flex-direction:column; height:100%; min-width:0; box-sizing:border-box; }
.c2cv-host > .c2cv { flex:1 1 auto; min-height:0; }
.c2cv-head { display:flex; align-items:center; gap:6px; height:${ROWS[0]}px; min-width:0; flex:none; }
.c2cv-steps { display:flex; gap:4px; flex:none; }
.c2cv-step { display:inline-flex; align-items:center; gap:4px; height:20px; padding:0 8px; border-radius:10px;
  font:inherit; font-size:11px; border:1px solid var(--cu-edge-strong); color:var(--cu-ink-dim); white-space:nowrap;
  background:transparent; margin:0; }
.c2cv-step:hover:not(:disabled) { border-color:var(--cu-accent-hover); }
.c2cv-step--done { color:var(--cu-ink-soft); }
.c2cv-step--current { border-color:var(--cu-accent); color:var(--cu-ink);
  background:color-mix(in srgb, var(--cu-accent) 22%, transparent); }
.c2cv-select { flex:1 1 auto; min-width:0; height:22px; border-radius:5px; border:1px solid var(--cu-edge-strong);
  background:var(--cu-sunken); color:var(--cu-ink); font:inherit; font-size:11px; padding:0 4px; }
.c2cv-select--missing { border-color:var(--cu-warn); color:var(--cu-warn); }
.c2cv-view { position:relative; flex:1 1 0; min-height:${VIEW_MIN}px; border-radius:6px; overflow:hidden;
  background:var(--cu-sunken); border:1px solid var(--cu-edge); }
.c2cv-view canvas { position:absolute; inset:0; width:100%; height:100%; display:block; outline:none; cursor:crosshair; }
.c2cv-view canvas:focus-visible { box-shadow:inset 0 0 0 1px var(--cu-accent); }
.c2cv-msg { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; text-align:center;
  padding:16px; color:var(--cu-ink-soft); font-size:12px; line-height:1.45; pointer-events:none; }
.c2cv-msg--badge { inset:auto 8px 8px auto; align-items:center; justify-content:flex-end; padding:5px 10px; border-radius:10px;
  max-width:58%; text-align:right; font-size:11px; line-height:1.35; background:color-mix(in srgb, var(--cu-ground) 82%, transparent);
  border:1px solid var(--cu-edge-strong); }
.c2cv-tag { position:absolute; left:6px; top:6px; font-size:11px; padding:2px 7px; border-radius:8px;
  background:color-mix(in srgb, var(--cu-ground) 78%, transparent); color:var(--cu-ink-soft); pointer-events:none;
  white-space:nowrap; max-width:calc(100% - 12px); overflow:hidden; text-overflow:ellipsis; }
/* L9.415: compact view-only inspect HUD (gain EV / channel solo / 1:1 & step zoom / 4x pixel loupe) */
.c2cv-inspect { position:absolute; right:6px; top:6px; z-index:4; display:flex; align-items:center; gap:2px;
  padding:2px 4px; border-radius:8px; background:color-mix(in srgb, var(--cu-ground) 82%, transparent);
  border:1px solid var(--cu-edge-strong); font:600 11px/1 ui-monospace,SFMono-Regular,Menlo,monospace; }
.c2cv-insp-btn { height:18px; min-width:18px; padding:0 5px; margin:0; border-radius:4px; cursor:pointer;
  border:1px solid transparent; background:transparent; color:var(--cu-ink-soft); font:inherit;
  display:inline-flex; align-items:center; justify-content:center; white-space:nowrap; }
.c2cv-insp-btn:hover { background:color-mix(in srgb, var(--cu-edge-strong) 55%, transparent); color:var(--cu-ink); }
.c2cv-insp-btn.is-active { border-color:var(--cu-accent); color:var(--cu-on-accent);
  background:color-mix(in srgb, var(--cu-accent) 28%, transparent); }
.c2cv-insp-sep { width:1px; height:12px; background:var(--cu-edge-strong); margin:0 1px; flex:none; }
/* L9.390: the shared c2c_ui timeline, sized to the old scrub + gap + ruler rows so FIXED stays exact */
.c2cv .c2c-ui-tl { gap:${GAP}px; flex:none; }
.c2cv .c2c-ui-tl__row { height:${ROWS[1]}px; }
.c2cv .c2c-ui-tl__ruler { height:${ROWS[2]}px; }
.c2cv-icon { width:26px; height:22px; padding:0 !important; flex:none; }
.c2cv-row { display:flex; gap:4px; align-items:center; flex:none; min-width:0; }
.c2cv-input { flex:1 1 auto; min-width:0; height:24px; box-sizing:border-box; border-radius:5px;
  border:1px solid var(--cu-edge-strong); background:var(--cu-sunken); color:var(--cu-ink); padding:0 8px;
  font:inherit; font-size:12px; user-select:text; }
.c2cv-input:focus { outline:none; border-color:var(--cu-accent); }
.c2cv-input:disabled { opacity:.55; }
.c2cv-frame { flex:none; width:58px; text-align:center; padding:0 4px; }
.c2cv-n { flex:none; width:46px; text-align:center; padding:0 2px; }
.c2cv .c2c-ui-btn { height:24px; padding:0 10px; font-size:11.5px; white-space:nowrap; }
.c2cv-actions .c2c-ui-btn { height:28px; }
.c2cv-primary { flex:2 1 0; min-width:0; }
.c2cv-secondary { flex:1 1 0; min-width:0; }
.c2cv-status { height:${ROWS[5]}px; flex:none; font-size:11px; line-height:${ROWS[5]}px; white-space:nowrap;
  overflow:hidden; text-overflow:ellipsis; color:var(--cu-ink-soft); }
.c2cv-status--warn { color:var(--cu-warn); }
.c2cv-status--danger { color:var(--cu-danger); }
.c2cv-status--ok { color:var(--cu-ok); }
.c2cv-tools .c2c-ui-pillbar { flex:none; }
.c2cv-tools .c2c-ui-pill { font-size:11px; padding:2px 6px; }
.c2cv-dim { color:var(--cu-ink-dim); font-size:11px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  min-width:0; }
.c2cv-chip { display:inline-flex; align-items:center; gap:5px; height:20px; padding:0 8px; border-radius:10px;
  border:1px solid var(--cu-edge-strong); font-size:11px; color:var(--cu-ink-soft); white-space:nowrap; flex:none; }
.c2cv-dot { width:7px; height:7px; border-radius:50%; background:var(--cu-ink-dim); }
.c2cv-chip--action:focus-visible { outline:none; box-shadow:0 0 0 1px var(--cu-accent); }
/* L9.398 M: in a narrow node the metric chips shrink with an ellipsis; the overall chip keeps its size */
.c2cv-row > .c2cv-chip { flex:0 1 auto; min-width:0; }
.c2cv-row > .c2cv-chip--action { flex:none; }
.c2cv-chip > span:last-child { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-width:0; }
.c2cv-chip > .c2cv-dot { flex:none; }
.c2cv-dot--green { background:var(--cu-ok); }
.c2cv-dot--amber { background:var(--cu-warn); }
.c2cv-dot--red { background:var(--cu-danger); }
.c2cv-spacer { flex:1 1 auto; }
.c2cv [hidden] { display:none !important; }
/* L9.428 wave 1: the tool palette, brush readout, live look and the object chips */
.c2cv-toolbox .c2c-ui-pill { font-size:11px; padding:2px 5px; white-space:nowrap; }
/* single-line content-sized tool bar: never wraps onto 2 rows */
.c2cv-toolbox .c2c-ui-pillbar { display:inline-flex !important; flex-wrap:nowrap !important; gap:2px; align-items:center; }
.c2cv-toolbox .c2cv-row { gap:2px; }
.c2cv-toolbox .c2c-ui-btn { padding:0 5px; font-size:11px; }
.c2cv-toolbox .c2cv-icon { width:22px; }
.c2cv-pen-bar { position:absolute; bottom:8px; left:8px; z-index:4; display:flex; align-items:center; gap:4px; padding:3px 6px; border-radius:6px; background:rgba(10,7,18,0.88); border:1px solid var(--cu-edge); font-size:11px; color:var(--cu-ink); }
.c2cv-pen-bar[hidden] { display:none; }
.c2cv-pen-bar button { padding:2px 7px; border-radius:4px; border:1px solid var(--cu-edge); background:var(--cu-sunken); color:var(--cu-ink); font-size:11px; cursor:pointer; }
.c2cv-pen-bar button.is-add { background:rgba(251, 113, 133,0.28); border-color:var(--cu-accent); color:var(--cu-ink); }
.c2cv-pen-bar button.is-cut { background:rgba(239,68,68,0.28); border-color:var(--cu-danger); color:var(--cu-ink); }
.c2cv-pen-bar button.is-ok { background:rgba(225, 29, 72,0.45); border-color:var(--cu-accent); color:var(--cu-on-accent); font-weight:600; }
/* the brush readout sits on the frame (top right), so the six tool pills keep their full labels at any tool */
.c2cv-tag--brush { left:auto; right:6px; max-width:45%; }
.c2cv-objchip { cursor:pointer; gap:3px; padding:0 4px 0 8px; background:transparent; font:inherit; margin:0; }
.c2cv-objchip--active { border-color:var(--cu-accent); color:var(--cu-ink);
  background:color-mix(in srgb, var(--cu-accent) 18%, transparent); }
.c2cv-objchip:focus-visible { outline:none; box-shadow:0 0 0 1px var(--cu-accent); }
.c2cv-pol { display:inline-flex; align-items:center; justify-content:center; width:16px; height:16px;
  border-radius:8px; border:1px solid var(--cu-edge-strong); font-size:11px; line-height:1; padding:0; margin:0;
  background:transparent; color:inherit; cursor:pointer; }
.c2cv-pol--pos { color:var(--cu-ok); } .c2cv-pol--neg { color:var(--cu-danger); }
.c2cv-x { border:0; background:transparent; color:var(--cu-ink-dim); cursor:pointer; padding:0 2px; font:inherit; }
.c2cv-chips { overflow:hidden; }
.c2cv-range { width:48px; flex:0 1 48px; min-width:28px; accent-color:var(--cu-accent); }
`;

function ensureViewerStyles() {
    ensureStyles();
    if (document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = CSS;
    document.head.appendChild(s);
}

function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
}

/** Stop the graph from reading pointer / key events meant for the panel (dragging the node, shortcuts). */
function keepEvents(root) {
    for (const t of ["pointerdown", "mousedown", "dblclick", "contextmenu"]) {
        root.addEventListener(t, (e) => e.stopPropagation());
    }
    root.addEventListener("keydown", (e) => {
        if (e.target?.tagName === "INPUT" || e.target?.tagName === "SELECT") e.stopPropagation();
    });
}

/** A literal colour for a canvas (resolves var() chains through the computed style; never paints black). */
function tokens(root) {
    const cs = getComputedStyle(root);
    const get = (name, fallback) => (cs.getPropertyValue(name) || "").trim() || fallback;
    return {
        accent: get("--cu-accent", "rgb(180, 148, 255)"), danger: get("--cu-danger", "rgb(242, 122, 146)"), ok: get("--cu-ok", "rgb(127, 224, 171)"),
        warn: get("--cu-warn", "rgb(243, 210, 136)"), ink: get("--cu-ink", "rgb(232, 230, 247)"), dim: get("--cu-ink-dim", "rgb(149, 147, 196)"),
        ground: get("--cu-ground", "rgb(7, 8, 26)"), sunken: get("--cu-sunken", "rgb(12, 13, 35)"),
        edge: get("--cu-edge-strong", "rgb(59, 58, 104)"),
        series: [1, 2, 3, 4, 5, 6].map((i) => get(`--cu-series-${i}`, "rgb(118, 220, 203)")),
    };
}

// L9.394: rgbOf + tintCanvas moved to c2c_ui/overlay.js (same code)

/** Small LRU of decoded images by URL. */
function imageCache(limit, onLoad) {
    const map = new Map();
    return {
        get(url) {
            if (!url) return null;
            let e = map.get(url);
            if (e) { map.delete(url); map.set(url, e); return e.ready ? e.img : null; }
            const img = new Image();
            e = { img, ready: false };
            img.onload = () => { e.ready = true; onLoad?.(); };
            img.onerror = () => { map.delete(url); };
            img.src = url;
            map.set(url, e);
            while (map.size > limit) map.delete(map.keys().next().value);
            return null;
        },
        clear() { map.clear(); },
    };
}

function loadImage(url) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error("A viewer image could not be loaded (the temp file is gone). Run the step again."));
        img.src = url;
    });
}

/** A Detect object's PNG -> {mask, w, h, count}. */
async function hitMapOf(url, w, h) {
    const img = await loadImage(url);
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(img, 0, 0, w, h);
    const mask = maskFromRGBA(g.getImageData(0, 0, w, h).data, w, h);
    let count = 0;
    for (let i = 0; i < mask.length; i += 1) count += mask[i];
    return { mask, w, h, count };
}

/** The Detect helper's model slot, fetched once per page for every viewer; Load plate fetches it again, so a
 *  checkpoint placed while ComfyUI runs shows up (after R). */
let _detectInfo = null;
function detectInfo(api, refresh = false) {
    if (!_detectInfo || refresh) {
        _detectInfo = (async () => {
            try {
                const r = await api.fetchApi(`/object_info/${HELPERS.detect}`);
                const spec = (await r.json())?.[HELPERS.detect]?.input?.required?.model;
                return { models: Array.isArray(spec?.[0]) ? spec[0] : [], missing: spec?.[1]?.c2c_missing || null };
            } catch (_e) {
                _detectInfo = null;                      // try again next time
                return { models: [], missing: null };
            }
        })();
    }
    return _detectInfo;
}

function humanError(e) {
    const raw = String(e?.message || e || "");
    if (!raw) return "Something went wrong.";
    if (/CUDA out of memory|OutOfMemory/i.test(raw)) return "Not enough GPU memory. Lower the resolution or the preview length.";
    if (/ModuleNotFoundError/i.test(raw)) return "A required Python package is missing (see the ComfyUI console).";
    const line = raw.split("\n").find((l) => l.trim()) || raw;
    return line.length > 400 ? line.slice(0, 400) + "…" : line;
}

/**
 * Build the viewer for one Mask + Matting node.
 *  opts.app, opts.api        ComfyUI's app and api
 *  opts.getPicks()/setPicks(json)   the node's picks widget
 *  opts.getBackend()         the node's backend widget value
 *  opts.onAdvanced(open)     the "All settings" switch (mask_matting.js folds the regular widgets)
 *  opts.onLayout()           the panel wants a new height (the plate's aspect changed)
 *  opts.mode                 "qc" (L7.124): Plate -> Render only, fed by showResult(payload); omitted = Mask + Matting
 *  opts.emptyText            QC mode: the message before the first run
 * Returns {root, heightFor(width), syncFromWidget(), destroy(), showResult(payload), showLive(event), clearLive(), live}
 * (showLive / clearLive: L7.73, the live matte while Mask + Matting runs; fed by mask_matting.js).
 */
export function createViewer(node, opts) {
    ensureViewerStyles();
    const { app, api } = opts;
    const qcMode = opts.mode === "qc";
    const runner = createRunner(api);
    const autoRunner = createRunner(api);        // background runner for auto-preview: NEVER sets st.busy or blocks clicks
    let autoPreviewGen = 0;
    let busyEndedAt = 0;                         // 350ms Cancel-to-Action guard so a late Cancel click never starts a render
    let coolTimer = null;
    function cancelAutoPreview() {
        autoPreviewGen += 1;
        if (autoRunner.busy) { try { autoRunner.cancel(); } catch (_e) { /* ignore */ } }
    }

    const st = {
        plate: null, frame: 0, objects: [], detFrame: null, sel: null, text: "", model: "", models: [], missing: null,
        tab: "pick", result: null, resultStale: false, previewDone: false, view: "comp", wipe: 1, busy: false,
        wrapper: "", selVer: 0, peek: false,
        // L9.428 wave 1: tool, view (pan / zoom), brush, live look, undo
        tool: "pick", vw: fitView(), brush: { size: 40, soft: 50 }, look: { grow: 0, feather: 0, invert: false },
        // L9.415: view-only inspect controls (display EV gain, channel solo, 4x pixel loupe)
        inspect: { gainEv: 0, solo: "rgb", loupe: false, cursor: null },
        colorTol: 10, colorContiguous: true, lumaInfo: null, seedIoU: null, frameArea: null,
        keyframeMode: null,
        colorRegions: new Map(),
        preGrade: { enabled: false, split: 0.5, mode: "off", lift: 0, gamma: 1, gain: 1, saturation: 1 },
        lastSel: null,
    };
    const history = new SnapshotHistory(80);

    // ── DOM ─────────────────────────────────────────────────────────────────────────────────────────────────────
    const root = el("div", "c2c-ui c2cv");          // c2c-ui: the --cu tokens and the primitives' styles live there
    keepEvents(root);
    // What the frontend mounts. Nodes 2.0 puts the widget element back into the node on every update, which pulled the
    // viewer out of the fullscreen overlay and left a blank page; the host stays in the node and only `root` moves.
    const host = el("div", "c2cv-host");
    host.append(root);

    const head = el("div", "c2cv-head");
    const steps = el("div", "c2cv-steps");
    const modelSel = el("select", "c2cv-select");
    modelSel.title = "SAM checkpoint for Find and clicks (ComfyUI's own SAM 3), strongest first.";
    head.append(steps, modelSel);

    const view = el("div", "c2cv-view");
    const canvas = el("canvas");
    canvas.tabIndex = 0;
    claimUndo(canvas);   // L9.428: Ctrl+Z / Ctrl+Y here undo the viewer's marks, never the graph (core tracker = capture phase)
    canvas.setAttribute("aria-label", "Plate frame. Click the subject; Shift-click adds a part, Alt-click cuts one, Ctrl-click removes the nearest marker.");
    const msg = el("div", "c2cv-msg");
    const tag = el("div", "c2cv-tag");
    tag.hidden = true;
    // L9.415: compact floating inspect bar (channel solo, display EV gain, zoom +/-/1:1, 4x pixel loupe)
    const SOLO_LABEL = { rgb: "RGB", r: "R", g: "G", b: "B", a: "A", luma: "Y" };
    const inspectBar = el("div", "c2cv-inspect");
    inspectBar.setAttribute("role", "toolbar");
    inspectBar.setAttribute("aria-label", "Viewer inspect controls (view only)");
    keepEvents(inspectBar);
    const mkInspBtn = (txt, title, onClick) => {
        const b = el("button", "c2cv-insp-btn", txt);
        b.type = "button";
        b.title = title;
        b.addEventListener("click", (e) => { e.stopPropagation(); onClick(e); });
        return b;
    };
    const setInspect = (patch = {}) => {
        if ("gainEv" in patch) st.inspect.gainEv = clampGainEv(patch.gainEv);
        if ("solo" in patch && INSPECT_SOLOS.includes(patch.solo)) st.inspect.solo = patch.solo;
        if ("loupe" in patch) st.inspect.loupe = Boolean(patch.loupe);
        syncInspectBar();
        updateTag();
        draw();
    };
    const toggleOneToOne = () => {
        if (!st.plate) return;
        const { cw, ch } = boxSize();
        const target = zoomOneToOne(cw, ch, st.plate.width, st.plate.height, st.vw);
        const already = Math.abs((st.vw?.zoom || 1) - target.zoom) / Math.max(1e-4, target.zoom) < 0.04;
        st.vw = already ? fitView() : target;
        syncInspectBar();
        updateTag();
        draw();
    };
    const stepZoomCenter = (factor) => {
        if (!st.plate) return;
        const { cw, ch } = boxSize();
        st.vw = zoomAt(st.vw, factor, cw, ch, st.plate.width, st.plate.height, cw * 0.5, ch * 0.5);
        syncInspectBar();
        updateTag();
        draw();
    };
    const soloBtn = mkInspBtn("RGB", "Channel solo (click to cycle RGB/R/G/B/A/Luma, right-click = RGB; Shift+R/G/B/A/Y)", () => {
        setInspect({ solo: nextSolo(st.inspect.solo) });
    });
    soloBtn.addEventListener("contextmenu", (e) => { e.preventDefault(); e.stopPropagation(); setInspect({ solo: "rgb" }); });
    const gainDownBtn = mkInspBtn("−", "Decrease viewer exposure by 0.5 EV (view only; Shift+Down)", () => {
        setInspect({ gainEv: st.inspect.gainEv - 0.5 });
    });
    const gainValBtn = mkInspBtn("0 EV", "Viewer exposure gain in stops (click to reset to 0 EV; view only)", () => {
        setInspect({ gainEv: 0 });
    });
    const gainUpBtn = mkInspBtn("+", "Increase viewer exposure by 0.5 EV (view only; Shift+Up)", () => {
        setInspect({ gainEv: st.inspect.gainEv + 0.5 });
    });
    const zoomOutBtn = mkInspBtn("−", "Zoom out (-)", () => stepZoomCenter(1 / 1.5));
    const zoom11Btn = mkInspBtn("1:1", "Toggle 1:1 native pixel zoom / Fit (1)", () => toggleOneToOne());
    const zoomInBtn = mkInspBtn("+", "Zoom in (+)", () => stepZoomCenter(1.5));
    const loupeBtn = mkInspBtn("Loupe", "Toggle 4x nearest-neighbour pixel loupe at cursor (L)", () => {
        setInspect({ loupe: !st.inspect.loupe });
    });
    inspectBar.append(
        soloBtn, el("span", "c2cv-insp-sep"),
        gainDownBtn, gainValBtn, gainUpBtn, el("span", "c2cv-insp-sep"),
        zoomOutBtn, zoom11Btn, zoomInBtn, el("span", "c2cv-insp-sep"),
        loupeBtn,
    );
    function syncInspectBar() {
        const { gainEv, solo, loupe } = st.inspect;
        soloBtn.textContent = SOLO_LABEL[solo] || "RGB";
        soloBtn.classList.toggle("is-active", solo !== "rgb");
        soloBtn.setAttribute("aria-pressed", String(solo !== "rgb"));
        const evTxt = gainEv === 0 ? "0 EV" : `${gainEv > 0 ? "+" : ""}${gainEv.toFixed(1).replace(/\.0$/, "")} EV`;
        gainValBtn.textContent = evTxt;
        gainValBtn.classList.toggle("is-active", gainEv !== 0);
        let is11 = false;
        if (st.plate) {
            const { cw, ch } = boxSize();
            const target = zoomOneToOne(cw, ch, st.plate.width, st.plate.height, st.vw);
            is11 = Math.abs((st.vw?.zoom || 1) - target.zoom) / Math.max(1e-4, target.zoom) < 0.04;
        }
        zoom11Btn.classList.toggle("is-active", is11);
        zoom11Btn.setAttribute("aria-pressed", String(is11));
        loupeBtn.classList.toggle("is-active", loupe);
        loupeBtn.setAttribute("aria-pressed", String(loupe));
    }
    view.append(canvas, msg, tag, inspectBar);

    // L9.390: the shared timeline (step buttons, slider, frame / timecode box, clickable ruler, Home / End keys)
    const tl = timeline({ label: "Plate frames", onSeek: (f) => setFrame(f), paintExtra: paintRulerExtra });

    const findRow = el("div", "c2cv-row");
    findRow.style.height = `${ROWS[3]}px`;
    const findBox = el("input", "c2cv-input");
    findBox.type = "text";
    findBox.placeholder = "What to find: person, dog";
    findBox.setAttribute("aria-label", "What to find, comma-separated");
    const findBtn = button("Find", { onClick: () => find() });
    findBtn.title = "Find every match on this frame (Enter)";
    // L9.429 wave 3 (owner 2026-12-04): Scan runs Detect once, on this click only - no hover scanning
    const scanBtn = button("Scan", { onClick: () => scanFrame() });
    scanBtn.title = "Scan frame: look for everyday things (people, faces, hair, hands, clothing, bags, animals, vehicles, furniture, plants, signs) on this frame and show them as candidates to click. Runs only when pressed - about one Find per word.";
    const clearBtn = button("Clear", { onClick: () => clearResults() });
    clearBtn.title = "Clear the Find / Scan results (candidates and text). Your picks are NOT touched - use Reset picks for those.";
    const resetBtn = button("Reset picks", { onClick: () => resetPicks() });
    resetBtn.title = "Remove every pick mark (asks for a second click; Ctrl+Z restores them)";
    findRow.append(findBox, findBtn, scanBtn, clearBtn, resetBtn);

    const actions = el("div", "c2cv-row c2cv-actions");
    actions.style.height = `${ROWS[4]}px`;
    const primary = button("Load plate", { primary: true, onClick: () => runAction(primaryAction) });
    primary.classList.add("c2cv-primary");
    const secondary = button("Render full shot", { onClick: () => runAction(secondaryAction) });
    secondary.classList.add("c2cv-secondary");
    const nBox = el("input", "c2cv-input c2cv-n");
    nBox.type = "number";
    nBox.min = "1";
    nBox.max = "999";
    nBox.title = "Frames in the preview chunk (from the pick frame)";
    nBox.setAttribute("aria-label", "Preview frames");
    actions.append(primary, secondary, nBox);

    const status = el("div", "c2cv-status");

    const tools = el("div", "c2cv-row c2cv-tools");
    tools.style.height = `${ROWS[6]}px`;
    const tabBar = pillBar([{ value: "pick", label: "Pick" }, { value: "result", label: "Result" }],
        { value: "pick", onChange: (v) => { st.tab = v; update(); } });
    const viewBar = pillBar(["comp", "alpha", "checker", "overlay", "diff"].map((v) => ({ value: v, label: v[0].toUpperCase() + v.slice(1) })),
        { value: "comp", onChange: (v) => { st.view = v; draw(); } });
    viewBar.title = "Comp: the cut-out on the ground. Alpha: the matte. Checker: the cut-out on a checkerboard. Overlay: the matte tinted on the plate. Diff: this frame's matte against the frame before it - green gained, red lost, grey unchanged (pops and flicker show as shapes). Drag on the frame to wipe to the plate.";
    const resultInfo = el("span", "c2cv-dim");
    tools.append(tabBar, viewBar, resultInfo);

    const qcRow = el("div", "c2cv-row");
    qcRow.style.height = `${ROWS[7]}px`;
    const qcChips = {};
    for (const name of Object.keys(QC_NAMES)) {
        const chip = el("span", "c2cv-chip");
        const dot = el("span", "c2cv-dot");
        const label = el("span", "", `${QC_NAMES[name]} n/a`);
        chip.append(dot, label);
        qcChips[name] = { chip, dot, label };
        qcRow.append(chip);
    }
    // L9.398 M: the overall verdict, visible at any node width (the frames label ellipsises); click = worst frame
    const overall = { chip: el("span", "c2cv-chip c2cv-chip--action"), dot: el("span", "c2cv-dot"), label: el("span", "") };
    overall.chip.append(overall.dot, overall.label);
    overall.chip.hidden = true;
    overall.chip.tabIndex = 0;
    overall.chip.setAttribute("role", "button");
    const goWorst = () => { if (overall.worst != null) { setFrame(overall.worst); tl.focus(); } };
    overall.chip.addEventListener("click", goWorst);
    overall.chip.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); goWorst(); } });
    qcRow.prepend(overall.chip);                       // first: it must never be the one that is clipped
    // Real matte area share of the frame (e.g. "Area 12.4%"), computed per-frame from rendered alpha
    const areaChip = { chip: el("span", "c2cv-chip"), dot: el("span", "c2cv-dot"), label: el("span", "", "Area n/a") };
    areaChip.chip.append(areaChip.dot, areaChip.label);
    areaChip.chip.title = "Real share of the frame covered by the matte on the shown frame (alpha > 0.5).";
    overall.chip.after(areaChip.chip);
    function showAreaShare(share) {
        if (share == null || !Number.isFinite(share) || !st.result || (st.tab !== "result" && !qcMode)) {
            areaChip.dot.className = "c2cv-dot";
            areaChip.label.textContent = "Area n/a";
            areaChip.chip.title = "Real share of the frame covered by the matte (shown after a render).";
            return;
        }
        const pct = share * 100;
        const txt = pct < 0.05 && pct > 0 ? "<0.1%" : `${pct.toFixed(pct >= 10 ? 1 : 2)}%`;
        const lvl = share <= 1e-5 ? "red" : share >= 0.92 ? "amber" : "green";
        areaChip.dot.className = `c2cv-dot c2cv-dot--${lvl}`;
        areaChip.label.textContent = `Area ${txt}`;
        areaChip.chip.title = `Frame ${st.frame}: matte covers ${txt} of the full frame (alpha > 0.5).`;
    }
    // Seed-frame collapse guard: compares Frame-0 rendered alpha against Pick's hero_mask (catches SAM collapse)
    const seedChip = { chip: el("span", "c2cv-chip c2cv-chip--action"), dot: el("span", "c2cv-dot"), label: el("span", "") };
    seedChip.chip.append(seedChip.dot, seedChip.label);
    seedChip.chip.hidden = true;
    seedChip.chip.tabIndex = 0;
    seedChip.chip.setAttribute("role", "button");
    seedChip.chip.addEventListener("click", () => { if (st.sel?.frame != null) { setFrame(st.sel.frame); tl.focus(); } });
    qcRow.append(seedChip.chip);
    function showSeedIoU(iou) {
        if (iou == null || !Number.isFinite(iou) || st.tab !== "result" || !st.result) { seedChip.chip.hidden = true; return; }
        const pct = Math.round(iou * 100);
        const lvl = pct >= 75 ? "green" : pct >= 50 ? "amber" : "red";
        seedChip.chip.hidden = false;
        seedChip.dot.className = `c2cv-dot c2cv-dot--${lvl}`;
        seedChip.label.textContent = pct < 50 ? `COLLAPSE ${pct}%` : `Seed ${pct}%`;
        seedChip.chip.title = pct < 50
            ? `Seed-frame collapse detected (${pct}% IoU vs Pick preview). Your cuts or negative points collapsed SAM on frame ${st.sel?.frame ?? 0}.`
            : `Rendered seed frame matches Pick preview at ${pct}% IoU.`;
    }
    // Dark-shot exposure meter + 1-click analysis-only Auto-Lift
    const expChip = { chip: el("span", "c2cv-chip c2cv-chip--action"), dot: el("span", "c2cv-dot c2cv-dot--amber"), label: el("span", "") };
    expChip.chip.append(expChip.dot, expChip.label);
    expChip.chip.hidden = true;
    expChip.chip.tabIndex = 0;
    expChip.chip.setAttribute("role", "button");
    const applyAutoLift = () => {
        const l = st.lumaInfo;
        if (!l) return;
        const setW = (name, val) => {
            const w = node?.widgets?.find((x) => x?.name === name);
            if (!w) return;
            w.value = val;
            try { w.callback?.(val); } catch (_e) { /* cosmetic */ }
        };
        setW("pre_grade_mode", "manual");
        setW("pre_gamma", l.suggestedGamma);
        setW("pre_gain", l.suggestedGain);
        setPreGradePreview({ enabled: true, mode: "manual", gamma: l.suggestedGamma, gain: l.suggestedGain });
        node?.__c2cCard?.refreshSoon?.();
        node?.setDirtyCanvas?.(true, true);
        setStatus(`Analysis-only Auto-Lift applied (gamma ${l.suggestedGamma}, gain ${l.suggestedGain}) — Before/After split active; output plate untouched.`, "ok");
    };
    expChip.chip.addEventListener("click", applyAutoLift);
    expChip.chip.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); applyAutoLift(); } });
    qcRow.append(expChip.chip);
    // L9.552: neutral colour-agreement chip ("Colour fit 0.23", info-only; amber outline + click-to-jump on outlier)
    const colourFitChip = { chip: el("span", "c2cv-chip"), dot: el("span", "c2cv-dot"), label: el("span", ""), outlierFrame: null };
    colourFitChip.chip.append(colourFitChip.dot, colourFitChip.label);
    colourFitChip.chip.hidden = true;
    colourFitChip.chip.addEventListener("click", () => {
        if (colourFitChip.outlierFrame != null) { setFrame(colourFitChip.outlierFrame); tl.focus(); }
    });
    qcRow.append(colourFitChip.chip);
    function showColourAgreement(q, on) {
        const info = on ? colourAgreementInfo(q?.colour_agreement) : null;
        colourFitChip.chip.hidden = !info;
        if (!info) { colourFitChip.outlierFrame = null; return; }
        colourFitChip.dot.className = "c2cv-dot";
        colourFitChip.label.textContent = info.text;
        colourFitChip.chip.title = info.title;
        colourFitChip.outlierFrame = info.outlierFrame;
        colourFitChip.chip.style.borderColor = info.outlierFrame != null ? "var(--cu-warn)" : "";
        colourFitChip.chip.style.cursor = info.outlierFrame != null ? "pointer" : "default";
    }
    function showExposure(l) {
        if (!l?.darkShot) { expChip.chip.hidden = true; return; }
        expChip.chip.hidden = false;
        expChip.label.textContent = `Dark ${Math.round(l.p50 * 100)}% · Auto-Lift`;
        expChip.chip.title = `Dark shot detected (median luma ${Math.round(l.p50 * 100)}%, p95 ${Math.round(l.p95 * 100)}%). Click to apply analysis-only gamma ${l.suggestedGamma} + gain ${l.suggestedGain} for cleaner SAM & matte edges (output plate unchanged).`;
    }
    function showOverall(q, on) {
        const sum = qcSummary(q);
        overall.chip.hidden = !on || !sum.chip;
        if (overall.chip.hidden) return;
        overall.dot.className = `c2cv-dot c2cv-dot--${sum.level}`;
        overall.label.textContent = sum.chip;
        overall.chip.title = sum.title;
        overall.worst = sum.worst;
        overall.chip.style.cursor = sum.worst != null ? "pointer" : "default";
    }

    const advRow = el("div", "c2cv-row");
    advRow.style.height = `${ROWS[8]}px`;
    const advLabel = el("span", "c2cv-dim", "");
    const advBtn = button("All settings ▸", { onClick: () => setAdvanced(!advancedOpen()) });
    advBtn.title = "Show every setting of the node (they stay saved either way)";
    advRow.append(advLabel, el("span", "c2cv-spacer"), advBtn);

    // L9.428 wave 1: the tool palette (pick tab) / the live look (result tab), and the object chips
    const toolbox = el("div", "c2cv-row c2cv-toolbox");
    toolbox.style.height = `${ROWS[9]}px`;
    const TOOL_TIPS = {
        pick: "Pick (W): click the subject; Shift-click adds a part, Alt-click cuts one, Ctrl-click removes a marker; drag = find along the stroke",
        point: "Point (P): left click = keep (+), right click = take away (-), Alt-click removes the nearest point",
        box: "Box (R): drag = keep box, right-drag or Alt-drag = take-away box; drag a corner to resize",
        brush: "Brush (B): paint the matte exactly. [ ] size, Shift+[ ] softness, Alt+right-drag sets both, right button or Ctrl erases",
        erase: "Erase (E): erase from the matte. [ ] size, Shift+[ ] softness, right button or Ctrl paints",
        lasso: "Lasso (L): draw a closed shape - left adds it, right (or Ctrl) takes it away",
        pen: "Pen (N): Photoshop Bezier spline — click for corner, drag for smooth curve; Alt-click or right-click starts Subtract (−); click first point or Enter to close, Backspace removes last point, Esc cancels",
        color: "Color (K): click any colour (skin, cloth, ornament) to segment by CIELAB ΔE; Alt-click or right-click cuts that colour; [ ] tolerance, Shift+[ ] flood/global",
    };
    const toolBar = pillBar([["pick", "Pick"], ["point", "Point"], ["box", "Box"], ["brush", "Brush"],
        ["erase", "Erase"], ["lasso", "Lasso"], ["pen", "Pen"], ["color", "Color"]].map(([value, label]) => ({ value, label })),
    { value: "pick", onChange: (v) => setTool(v) });
    for (const b of toolBar.querySelectorAll(".c2c-ui-pill")) b.title = TOOL_TIPS[b.dataset.value] || "";
    const brushInfo = el("div", "c2cv-tag c2cv-tag--brush");
    brushInfo.hidden = true;
    view.append(brushInfo);
    // Nuke-style live pixel HUD (XY · linear RGB · Zoom%) at bottom-right of canvas
    const nukeHud = el("div", "c2cv-tag");
    nukeHud.style.cssText = "top:auto; bottom:8px; left:auto; right:8px; font-family:monospace; font-size:11px; padding:2px 6px; background:rgba(5,4,10,0.82); border:1px solid var(--cu-edge); pointer-events:none;";
    nukeHud.hidden = true;
    view.append(nukeHud);
    let _pixCache = { frame: -1, w: 0, h: 0, data: null };
    function updateNukeHud(e) {
        if (!st.plate) { nukeHud.hidden = true; return; }
        const pt = platePoint(e);
        if (!pt || !pt.inside) { nukeHud.hidden = true; return; }
        const px = Math.min(st.plate.width - 1, Math.max(0, Math.floor(pt.x * st.plate.width)));
        const py = Math.min(st.plate.height - 1, Math.max(0, Math.floor(pt.y * st.plate.height)));
        const zPct = Math.round((st.vw?.zoom || 1) * 100);
        const img = plateImageAt(st.frame);
        let rgbTxt = "";
        if (img) {
            const iw = img.naturalWidth || img.width || 0;
            const ih = img.naturalHeight || img.height || 0;
            if (iw && ih) {
                if (_pixCache.frame !== st.frame || _pixCache.w !== iw || _pixCache.h !== ih) {
                    try {
                        const oc = document.createElement("canvas");
                        oc.width = iw; oc.height = ih;
                        const og = oc.getContext("2d", { willReadFrequently: true });
                        og.drawImage(img, 0, 0, iw, ih);
                        _pixCache = { frame: st.frame, w: iw, h: ih, data: og.getImageData(0, 0, iw, ih).data };
                    } catch (_e) { _pixCache = { frame: st.frame, w: 0, h: 0, data: null }; }
                }
                if (_pixCache.data) {
                    const sx = Math.min(_pixCache.w - 1, Math.max(0, Math.floor(pt.x * _pixCache.w)));
                    const sy = Math.min(_pixCache.h - 1, Math.max(0, Math.floor(pt.y * _pixCache.h)));
                    const o = (sy * _pixCache.w + sx) * 4;
                    const r = (_pixCache.data[o] / 255).toFixed(2);
                    const gr = (_pixCache.data[o + 1] / 255).toFixed(2);
                    const b = (_pixCache.data[o + 2] / 255).toFixed(2);
                    rgbTxt = ` · R ${r} G ${gr} B ${b}`;
                }
            }
        }
        nukeHud.textContent = `X:${px} Y:${py}${rgbTxt} · ${zPct}%`;
        nukeHud.hidden = false;
    }
    // Floating Photoshop-style Pen control bar (Add/Cut toggle + Finish + Undo Pt + Cancel)
    const penBar = el("div", "c2cv-pen-bar");
    penBar.hidden = true;
    let penDefaultMode = "paint";
    const penModeBtn = document.createElement("button");
    penModeBtn.type = "button";
    const penFinishBtn = document.createElement("button");
    penFinishBtn.type = "button";
    penFinishBtn.textContent = "Finish (Enter)";
    penFinishBtn.className = "is-ok";
    const penPopBtn = document.createElement("button");
    penPopBtn.type = "button";
    penPopBtn.textContent = "Undo Pt (⌫)";
    const penCancelBtn = document.createElement("button");
    penCancelBtn.type = "button";
    penCancelBtn.textContent = "Cancel (Esc)";
    const syncPenBar = () => {
        const show = st.tab === "pick" && st.tool === "pen" && !qcMode;
        penBar.hidden = !show;
        if (!show) return;
        const mode = pen ? pen.mode : penDefaultMode;
        const isCut = mode === "erase";
        penModeBtn.textContent = isCut ? "− Subtract (X)" : "+ Add (X)";
        penModeBtn.className = isCut ? "is-cut" : "is-add";
        const cnt = pen?.nodes?.length || 0;
        penFinishBtn.hidden = cnt < 3;
        penPopBtn.hidden = cnt < 1;
        penCancelBtn.hidden = cnt < 1;
    };
    penModeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const next = (pen ? pen.mode : penDefaultMode) === "erase" ? "paint" : "erase";
        penDefaultMode = next;
        if (pen) pen.mode = next;
        syncPenBar();
        updateBrushInfo();
        draw();
    });
    penFinishBtn.addEventListener("click", (e) => { e.stopPropagation(); commitPenSpline(); syncPenBar(); updateBrushInfo(); });
    penPopBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (pen?.nodes?.length) {
            pen.nodes.pop();
            if (!pen.nodes.length) pen = null;
            syncPenBar(); updateBrushInfo(); draw();
        }
    });
    penCancelBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        pen = null;
        syncPenBar(); updateBrushInfo();
        setStatus("Pen spline cancelled.");
        draw();
    });
    penBar.append(penModeBtn, penFinishBtn, penPopBtn, penCancelBtn);
    view.append(penBar);
    // Floating Color K control bar: +Add / −Cut / +New Obj + live ΔE slider + Flood/Global + Chroma mode
    const colorBar = el("div", "c2cv-pen-bar");
    colorBar.hidden = true;
    let colorAction = "add"; // "add" | "cut" | "new"
    let colorSpaceMode = "exact"; // "exact" (L*1.35 separates fair vs dark skin) | "lab" (1.0) | "chroma" (0.35)
    let lastColorClick = null; // { nx, ny, frame, baseMask, baseW, baseH, action }
    const colModeBtn = document.createElement("button");
    colModeBtn.type = "button";
    const colTolLbl = document.createElement("span");
    colTolLbl.style.cssText = "font-size:11px; color:var(--cu-ink); min-width:40px;";
    const colTolSlider = document.createElement("input");
    colTolSlider.type = "range";
    colTolSlider.min = "2"; colTolSlider.max = "36"; colTolSlider.step = "0.5";
    colTolSlider.style.cssText = "width:76px; accent-color:var(--cu-accent); cursor:pointer;";
    const colFloodBtn = document.createElement("button");
    colFloodBtn.type = "button";
    const colChromaBtn = document.createElement("button");
    colChromaBtn.type = "button";
    const syncColorBar = () => {
        const show = st.tab === "pick" && st.tool === "color" && !qcMode;
        colorBar.hidden = !show;
        if (!show) return;
        colModeBtn.textContent = colorAction === "cut" ? "− Cut" : colorAction === "new" ? "+ New Obj" : "+ Add";
        colModeBtn.className = colorAction === "cut" ? "is-cut" : "is-add";
        colTolSlider.value = String(st.colorTol);
        colTolLbl.textContent = `ΔE ${st.colorTol}`;
        colFloodBtn.textContent = st.colorContiguous ? "Flood" : "Global";
        colFloodBtn.className = st.colorContiguous ? "is-add" : "";
        colChromaBtn.textContent = colorSpaceMode === "exact" ? "Exact" : colorSpaceMode === "chroma" ? "Chroma" : "L*a*b*";
        colChromaBtn.className = colorSpaceMode === "exact" || colorSpaceMode === "chroma" ? "is-add" : "";
    };
    colModeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        colorAction = colorAction === "add" ? "cut" : colorAction === "cut" ? "new" : "add";
        syncColorBar(); updateBrushInfo();
    });
    const reRunLastColor = () => {
        if (!lastColorClick || lastColorClick.frame !== st.frame) return;
        onColorPick(lastColorClick.nx, lastColorClick.ny, lastColorClick.action === "cut", {
            liveAdjust: true, forcedAction: lastColorClick.action,
        });
    };
    colTolSlider.addEventListener("input", (e) => {
        e.stopPropagation();
        st.colorTol = Math.min(48, Math.max(2, Number(colTolSlider.value) || 10));
        syncColorBar(); updateBrushInfo(); reRunLastColor();
    });
    colFloodBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        st.colorContiguous = !st.colorContiguous;
        syncColorBar(); updateBrushInfo(); reRunLastColor();
    });
    colChromaBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        colorSpaceMode = colorSpaceMode === "exact" ? "lab" : colorSpaceMode === "lab" ? "chroma" : "exact";
        syncColorBar(); updateBrushInfo(); reRunLastColor();
    });
    colorBar.append(colModeBtn, colTolLbl, colTolSlider, colFloodBtn, colChromaBtn);
    view.append(colorBar);
    const undoBtn = button("↶", { onClick: () => undoRedo("undo") });
    undoBtn.classList.add("c2cv-icon");
    undoBtn.title = "Undo (Ctrl+Z)";
    undoBtn.setAttribute("aria-label", "Undo");
    const redoBtn = button("↷", { onClick: () => undoRedo("redo") });
    redoBtn.classList.add("c2cv-icon");
    redoBtn.title = "Redo (Ctrl+Shift+Z or Ctrl+Y)";
    redoBtn.setAttribute("aria-label", "Redo");
    const fitBtn = button("Fit", { onClick: () => { st.vw = fitView(); syncInspectBar(); updateTag(); draw(); } });
    fitBtn.title = "Fit the frame (F). Wheel zooms at the cursor; Space-drag or the middle button pans.";
    const pickTools = el("div", "c2cv-row");
    pickTools.style.flex = "1 1 auto";
    // Fullscreen editor: the SAME root (same state, same widget writes) moves into a fixed overlay and back.
    let fsOverlay = null, fsMark = null, fsKey = null;
    function setFullscreen(on) {
        if (on === !!fsOverlay) return;
        if (on) {
            fsMark = document.createComment("c2cv-fullscreen");
            root.parentNode?.insertBefore(fsMark, root);
            fsOverlay = el("div", "c2c-ui c2cv-fs");
            Object.assign(fsOverlay.style, { position: "fixed", inset: "0", zIndex: "10000", display: "flex",
                flexDirection: "column", padding: "8px", boxSizing: "border-box", background: "var(--cu-ground)" });
            keepEvents(fsOverlay);
            root.classList.add("c2cv--fs");
            Object.assign(root.style, { flex: "1 1 auto", height: "100%", minHeight: "0" });
            view.style.flex = "1 1 auto";
            fsOverlay.append(root);
            document.body.append(fsOverlay);
            syncViewHeight();
            fsKey = (e) => {
                if (e.key !== "Escape") return;
                e.preventDefault(); e.stopPropagation();
                setFullscreen(false);
            };
            document.addEventListener("keydown", fsKey, true);
        } else {
            document.removeEventListener("keydown", fsKey, true);
            fsKey = null;
            root.classList.remove("c2cv--fs");
            root.style.flex = root.style.height = root.style.minHeight = "";
            view.style.flex = "";
            if (fsMark?.parentNode) fsMark.parentNode.replaceChild(root, fsMark);
            fsOverlay.remove();
            fsOverlay = fsMark = null;
            syncViewHeight();
            opts.onLayout?.();
        }
        fsBtn.textContent = on ? "Close ✕" : "⛶";
        fsBtn.title = on ? "Close the fullscreen editor (Esc)" : "Open the fullscreen editor (Esc closes it)";
        st.vw = fitView();
        requestAnimationFrame(() => { draw(); canvas.focus({ preventScroll: true }); });
    }
    const fsBtn = button("⛶", { onClick: () => setFullscreen(!fsOverlay) });
    fsBtn.title = "Open the fullscreen editor (Esc closes it)";
    fsBtn.setAttribute("aria-label", "Fullscreen editor");
    pickTools.append(toolBar, el("span", "c2cv-spacer"), undoBtn, redoBtn, fitBtn, fsBtn);
    // live look (result tab): view only, on a <= 1024 px proxy of the shown matte
    const lookTools = el("div", "c2cv-row");
    lookTools.style.flex = "1 1 auto";
    const slider = (label, min, max, key, tip) => {
        const wrap = el("label", "c2cv-dim");
        wrap.style.display = "inline-flex";
        wrap.style.alignItems = "center";
        wrap.style.gap = "3px";
        const inp = el("input", "c2cv-range");
        inp.type = "range"; inp.min = String(min); inp.max = String(max); inp.step = "1"; inp.value = "0";
        inp.title = tip;
        inp.setAttribute("aria-label", label);
        const val = el("span", "", "0");
        inp.addEventListener("input", () => { st.look[key] = Number(inp.value); val.textContent = inp.value; lookCache.clear(); draw(); });
        wrap.append(label, inp, val);
        return { wrap, inp, val };
    };
    const growS = slider("Grow", -32, 32, "grow", "Grow (+) or shrink (-) the shown matte, in proxy pixels");
    const featherS = slider("Feather", 0, 32, "feather", "Soften the shown matte's edge, in proxy pixels");
    const invertBtn = button("Invert", { onClick: () => { st.look.invert = !st.look.invert; lookCache.clear(); updateLook(); draw(); } });
    invertBtn.title = "Show the matte inverted";
    const lookReset = button("Reset", { onClick: () => { st.look = { grow: 0, feather: 0, invert: false }; lookCache.clear(); updateLook(); draw(); } });
    const lookNote = el("span", "c2cv-dim", "view only");
    lookNote.title = "A live look at the rendered matte while you drag (computed in the browser on a proxy of at most 1024 px). It does not change the node's output - chain Mask Refiner (grow / feather / invert) for that.";
    lookTools.append(growS.wrap, featherS.wrap, invertBtn, lookReset, lookNote);
    function updateLook() {
        growS.inp.value = String(st.look.grow); growS.val.textContent = String(st.look.grow);
        featherS.inp.value = String(st.look.feather); featherS.val.textContent = String(st.look.feather);
        invertBtn.setAttribute("aria-pressed", String(st.look.invert));
        invertBtn.classList.toggle("c2c-ui-btn--primary", st.look.invert);
    }
    toolbox.append(pickTools, lookTools);

    const chipRow = el("div", "c2cv-row c2cv-chips");
    chipRow.style.height = `${ROWS[10]}px`;
    chipRow.setAttribute("role", "toolbar");
    chipRow.setAttribute("aria-label", "Objects: the marks of Point, Box, Brush and Lasso go on the active one");

    root.append(head, view, toolbox, chipRow, tl.el, findRow, actions, status, tools, qcRow, advRow);
    if (qcMode) {                                     // L7.124: no pick step, no helper prompts, no settings fold
        st.tab = "result";
        modelSel.hidden = true;
        findRow.hidden = true;
        actions.hidden = true;
        tabBar.hidden = true;
        advRow.hidden = true;
        toolbox.hidden = true;
        chipRow.hidden = true;
        canvas.setAttribute("aria-label", "The plate with this node's matte. Drag to wipe to the plate; arrow keys step frames.");
    }

    // ── small state helpers ─────────────────────────────────────────────────────────────────────────────────────
    const plateFrames = () => st.plate?.count || 0;
    const previewN = () => {
        const v = Number(node.properties?.[PROP_PREVIEW]);
        return Number.isFinite(v) && v >= 1 ? Math.min(999, Math.round(v)) : DEFAULT_PREVIEW_FRAMES;
    };
    const advancedOpen = () => !!node.properties?.[PROP_ADVANCED];
    const pickStep = () => !/remove background/i.test(String(opts.getBackend?.() || ""));
    let tok = null;
    const colours = () => (tok ||= tokens(root));

    let statusHoldUntil = 0;
    function setStatus(text, kind = "", opts = null) {
        const now = performance.now();
        const holdMs = opts?.holdMs ?? (kind === "warn" || kind === "danger" ? 3000 : 0);
        // D4: do not let background progress updates overwrite a sticky busy/warn notice within its hold window
        if (!kind && now < statusHoldUntil) return;
        if (holdMs > 0) statusHoldUntil = now + holdMs;
        else if (kind === "ok") statusHoldUntil = 0;
        status.textContent = text || "";
        status.title = text || "";
        status.className = "c2cv-status" + (kind ? ` c2cv-status--${kind}` : "");
        if (opts?.toast) {
            try {
                window.app?.extensionManager?.toast?.add?.({
                    severity: kind === "danger" ? "error" : "warn",
                    summary: "MaskOps Studio",
                    detail: text,
                    life: holdMs || 3000,
                });
            } catch (_e) { /* toast optional */ }
        }
    }

    function setAdvanced(open) {
        node.properties = node.properties || {};
        node.properties[PROP_ADVANCED] = !!open;
        advBtn.lastChild.textContent = open ? "All settings ▾" : "All settings ▸";
        advBtn.setAttribute("aria-expanded", String(!!open));
        opts.onAdvanced?.(!!open);
    }

    function buildHeroMeta(sel) {
        if (!sel) return {};
        const hasDet = !!(sel.subject && st.detFrame === (sel.frame | 0) && st.objects.length && st.objects[0]?.w && st.objects[0]?.h);
        const hasPaint = Array.isArray(sel.objects) && sel.objects.some((o) =>
            o.polarity !== "neg" && (o.strokes || []).some((sk) => sk.mode === "paint"));
        const hasSeedEdits = Array.isArray(sel.objects) && sel.objects.some((o) =>
            (o.strokes || []).some((sk) => sk.mode === "paint" || sk.mode === "erase")
            || (o.boxes || []).some((b) => (o.polarity === "neg") || !b.label));
        const pw = st.plate?.width || 256, ph = st.plate?.height || 256;
        const scale = 256 / Math.max(1, pw, ph);
        const mw = hasDet ? st.objects[0].w : Math.max(1, Math.round(pw * scale));
        const mh = hasDet ? st.objects[0].h : Math.max(1, Math.round(ph * scale));
        // Always preserve every cut_region: encode fresh ones from region, or carry saved _rawCut untouched so reload + edit never drops them.
        const cutRegions = [];
        for (const c of sel.cut || []) {
            if (!c) continue;
            const cw = c.rleW || (hasDet ? mw : 0);
            const ch = c.rleH || (hasDet ? mh : 0);
            if (c.region && cw && ch && c.region.length === cw * ch) {
                const rle = encodeMaskRle(c.region, cw, ch, 256);
                if (rle) {
                    const box = c.box || maskTightBox(c.region, cw, ch);
                    cutRegions.push({
                        x: Math.round(c.x * 1e5) / 1e5,
                        y: Math.round(c.y * 1e5) / 1e5,
                        ...(box ? { box: box.map((v) => Math.round(v * 1e5) / 1e5) } : {}),
                        rle,
                    });
                    continue;
                }
            }
            if (c._rawCut) cutRegions.push(c._rawCut);
        }
        if (!hasDet && !hasPaint) {
            return {
                ...(sel._savedHeroMask ? { rawHeroMask: sel._savedHeroMask, ...(sel._savedSeedFromHero ? { seedFromHero: true } : {}) } : {}),
                ...(cutRegions.length ? { cutRegions } : {}),
            };
        }
        const hero = selectionMask(hasDet ? st.objects : [], sel, mw, mh);
        let anyOn = false;
        for (let i = 0; i < hero.length; i += 1) { if (hero[i]) { anyOn = true; break; } }
        if (!anyOn) {
            return {
                ...(sel._savedHeroMask ? { rawHeroMask: sel._savedHeroMask, ...(sel._savedSeedFromHero ? { seedFromHero: true } : {}) } : {}),
                ...(cutRegions.length ? { cutRegions } : {}),
            };
        }
        // L9.547 (0adfe92): emit explicit seed_from_hero: true ONLY when the artist used Color-K, pure Brush/Lasso
        // roto, or seed-frame Brush/Erase/Lasso/NegBox edits (plain Pick/Point stays on golden SAM-point path).
        const isColorSubject = sel.subject?.label === "color";
        const seedFromHero = !!(isColorSubject || (!hasDet && hasPaint) || hasSeedEdits);
        return {
            heroMask: { mask: hero, w: mw, h: mh },
            ...(cutRegions.length ? { cutRegions } : {}),
            ...(seedFromHero ? { seedFromHero: true } : {}),
        };
    }

    function writePicks() {
        const p = st.plate;
        const heroMeta = buildHeroMeta(st.sel);
        const json = hasSelection(st.sel) ? serialisePicks(st.sel, {
            text: st.text, model: st.model, plate: p ? { frames: p.count, w: p.width, h: p.height } : null,
            ...heroMeta,
        }) : "";
        opts.setPicks?.(json);
    }

    const selectionListeners = new Set();
    const plateListeners = new Set();
    const resultListeners = new Set();
    function notifySelection() {
        for (const fn of selectionListeners) { try { fn(st.sel); } catch (_e) { /* cosmetic */ } }
    }
    function notifyPlate() {
        for (const fn of plateListeners) { try { fn(st.plate); } catch (_e) { /* cosmetic */ } }
    }
    function notifyResult(res) {
        for (const fn of resultListeners) { try { fn(res); } catch (_e) { /* cosmetic */ } }
    }

    function selectionChanged(record = true) {
        if (record) history.record(st.lastSel);        // L9.428: undo goes back to the selection before this change
        st.lastSel = st.sel;
        st.selVer += 1;
        st.previewDone = false;
        if (st.result) st.resultStale = true;
        writePicks();
        notifySelection();
        update();
    }

    // ── plate proxy cache across page reloads (proxy PNGs/JPGs stay in ComfyUI temp/) ───────────────────────────
    function plateFingerprint() {
        try {
            const g = node?.graph;
            const imgIn = (node?.inputs || []).find((i) => i?.name === "image" || i?.name === "images");
            const linkId = imgIn?.link;
            const link = linkId != null ? (g?.links?.[linkId] ?? g?.links?.get?.(linkId)) : null;
            const src = link ? g?.getNodeById?.(link.origin_id) : null;
            if (!src) return `node:${node?.id ?? 0}`;
            const parts = [src.type || src.comfyClass || "", src.id];
            for (const w of src.widgets || []) {
                if (!w?.name) continue;
                if (/^(video|file|image|path|directory|reverse|frame_load_cap|skip_first_frames|select_every_nth|force_size|custom_width|custom_height)$/i.test(w.name)) {
                    parts.push(`${w.name}=${String(w.value ?? "")}`);
                }
            }
            return parts.join("|");
        } catch (_e) {
            return `node:${node?.id ?? 0}`;
        }
    }
    function plateCacheStorageKey() {
        return `c2c_viewer_plate_v1:${node?.id ?? "x"}`;
    }
    function savePlateCache(plate) {
        if (!plate || !Array.isArray(plate.frames) || !plate.frames.length) return;
        const payload = JSON.stringify({ fp: plateFingerprint(), ts: Date.now(), plate });
        try { globalThis.sessionStorage?.setItem?.(plateCacheStorageKey(), payload); } catch (_e) { /* quota */ }
        try { globalThis.localStorage?.setItem?.(plateCacheStorageKey(), payload); } catch (_e) { /* quota */ }
    }
    let restoringPlate = false;
    async function restoreCachedPlate() {
        if (qcMode || st.plate || st.busy || restoringPlate) return false;
        restoringPlate = true;
        try {
            const key = plateCacheStorageKey();
            let raw = null;
            try { raw = globalThis.sessionStorage?.getItem?.(key) || globalThis.localStorage?.getItem?.(key); } catch (_e) { raw = null; }
            if (!raw) return false;
            let rec = null;
            try { rec = JSON.parse(raw); } catch (_e) { return false; }
            const p = rec?.plate;
            if (!p || !Array.isArray(p.frames) || !p.frames.length || !p.width || !p.height) return false;
            const curFp = plateFingerprint();
            if (rec.fp && curFp && rec.fp !== curFp) return false;
            try {
                await loadImage(viewUrl(api, p.frames[0]));
            } catch (_e) {
                try { globalThis.sessionStorage?.removeItem?.(key); } catch (_e2) { /* ignore */ }
                try { globalThis.localStorage?.removeItem?.(key); } catch (_e2) { /* ignore */ }
                return false;
            }
            if (st.plate) return true;
            st.plate = p;
            st.lumaInfo = null;
            showExposure(null);
            plateImgs.clear();
            st.frame = Math.min(Math.max(0, st.sel?.frame ?? st.frame), p.count - 1);
            notifyFrame();
            notifyPlate();
            setStatus(`Plate restored: ${p.width} × ${p.height}, ${p.count} frame${p.count === 1 ? "" : "s"}.`, "ok");
            opts.onLayout?.();
            update();
            maybeAutoPreviewSavedPoints();
            return true;
        } finally {
            restoringPlate = false;
        }
    }

    /** Live SAM preview of the ACTIVE object's keep points + keep boxes on the shown frame (background, never busy). */
    let liveTimer = null;
    function scheduleLiveMarkPreview() {
        if (qcMode || !st.plate || !pickStep()) return;
        if (liveTimer) clearTimeout(liveTimer);
        liveTimer = setTimeout(() => { liveTimer = null; previewPointsMask({ auto: true }); }, 280);
    }

    /** Run a 1-frame SAM preview for saved Point P dots on the current frame so artists see what their dots select.
     *  When `auto: true`, runs on the dedicated background `autoRunner` WITHOUT setting `st.busy`, so canvas clicks,
     *  Point/Pick/Box/Anchor, and Preview are NEVER blocked while ComfyUI's queue is busy! */
    async function previewPointsMask({ auto = false } = {}) {
        if (!st.plate || !pickStep()) return false;
        if (!auto && st.busy) { setStatus("Busy — wait for the active job or press Cancel first.", "warn"); return false; }
        const o1 = st.sel?.objects?.[Math.min(st.sel.objects.length - 1, Math.max(0, st.sel.active | 0))] || st.sel?.objects?.[0];
        if (o1 && o1.polarity === "neg") return false;          // a take-away object has nothing to preview as a keep region
        const m = o1 ? marksOn(st.sel, o1, st.frame) : null;
        const pts = (m?.points || []).map((q) => ({ x: q.x, y: q.y, label: q.label ? 1 : 0 }));
        for (const s of m?.strokes || []) {
            if (s?.mode !== "find" || !Array.isArray(s.pts) || !s.pts.length) continue;
            const n = Math.min(5, s.pts.length);
            for (let i = 0; i < n; i += 1) {
                const idx = n === 1 ? 0 : Math.round((i * (s.pts.length - 1)) / (n - 1));
                pts.push({ x: s.pts[idx][0], y: s.pts[idx][1], label: 1 });
            }
        }
        const boxes = (m?.boxes || []).filter((b) => b.label).map((b) => b.box.slice(0, 4));
        if (!pts.length && !boxes.length) return false;
        if (auto) {
            cancelAutoPreview();
            const gen = autoPreviewGen;
            const targetFrame = st.frame;
            const targetVer = st.selVer;
            try {
                await loadModels();
                checkModel();
                const p = await bgJob("detect", { frame: targetFrame, model: st.model, points: pts, boxes });
                if (gen !== autoPreviewGen || st.frame !== targetFrame || st.selVer !== targetVer || st.busy) return false;
                const [pw, ph] = p.proxy || [];
                const ob = p.objects?.[0];
                if (ob && pw && ph) {
                    const hm = await hitMapOf(viewUrl(api, ob.mask), pw, ph);
                    if (gen !== autoPreviewGen || st.frame !== targetFrame || st.selVer !== targetVer) return false;
                    const reg = { ...ob, ...hm, label: "points_preview" };
                    st.objects = [reg];
                    st.detFrame = p.frame;
                    tintCache.clear();
                    const pct = reg.w && reg.h ? ((reg.count / (reg.w * reg.h)) * 100).toFixed(1) : "?";
                    setStatus(`Mask preview for ${pts.length ? `${pts.length} point(s)` : "the box"}${pts.length && boxes.length ? ` + ${boxes.length} box` : ""} on frame ${targetFrame} (${pct}% of frame).`, "ok");
                    update();
                    return true;
                }
            } catch (_e) { /* background preview is best-effort; never interrupt or warn the user */ }
            return false;
        }
        cancelAutoPreview();
        try {
            const r = await detect({ points: pts, boxes }, "Previewing marks with SAM…");
            if (r.objects?.length) {
                const reg = { ...r.objects[0], label: "points_preview" };
                st.objects = [reg];
                st.detFrame = r.frame;
                tintCache.clear();
                const pct = reg.w && reg.h ? ((reg.count / (reg.w * reg.h)) * 100).toFixed(1) : "?";
                setStatus(`Mask preview for ${pts.length} saved point(s) on frame ${st.frame} (${pct}% of frame).`, "ok");
                update();
                return true;
            }
        } catch (e) {
            setStatus(humanError(e), "danger");
            update();
        }
        return false;
    }

    function maybeAutoPreviewSavedPoints() {
        if (qcMode || !st.plate || !pickStep() || st.busy || st.objects.length) return;
        const o1 = st.sel?.objects?.[0];
        const m = o1 ? marksOn(st.sel, o1, st.frame) : null;
        if (m?.points?.length) {
            previewPointsMask({ auto: true });
        }
    }

    // ── the model slot (the Detect helper's definition) ─────────────────────────────────────────────────────────
    let modelsPromise = null;
    function loadModels(refresh = false) {
        if (!modelsPromise || refresh) modelsPromise = fillModels(refresh);
        return modelsPromise;
    }
    async function fillModels(refresh) {
        const info = await detectInfo(api, refresh);
        st.models = info.models;
        st.missing = info.missing;
        modelSel.replaceChildren();
        for (const m of st.models) {
            const o = el("option", "", m.startsWith(MISSING_PREFIX) ? `Missing: ${m.slice(MISSING_PREFIX.length)}` : m);
            o.value = m;
            modelSel.append(o);
        }
        if (!st.model || !st.models.includes(st.model)) st.model = st.models[0] || "";
        modelSel.value = st.model;
        modelSel.classList.toggle("c2cv-select--missing", st.model.startsWith(MISSING_PREFIX));
        if (st.model.startsWith(MISSING_PREFIX) && st.missing) {
            modelSel.title = missingModelHint(st.missing);           // L9.393: shared c2c_ui wording
        }
        update();
    }
    modelSel.addEventListener("change", () => {
        st.model = modelSel.value;
        modelSel.classList.toggle("c2cv-select--missing", st.model.startsWith(MISSING_PREFIX));
        st.objects = [];
        st.detFrame = null;
        if (hasSelection(st.sel)) writePicks();
        draw();
    });

    // ── jobs ────────────────────────────────────────────────────────────────────────────────────────────────────
    async function buildHelperPrompt(kind, o) {
        const graph = await app.graphToPrompt();
        const prompt = graph?.output || {};
        const rootGraph = app.rootGraph ?? app.graph;
        const execId = executionIdOf(rootGraph, node);
        const cls = node?.comfyClass || node?.type || MATTE_CLASS;
        const id = findNodeId(prompt, cls, execId, node.id);
        if (!id) throw new Error("This Mask + Matting node is not in the graph that would run (is it muted or bypassed?).");
        st.wrapper = "";
        if (execId && execId.includes(":")) {
            const first = rootGraph?.getNodeById?.(execId.split(":")[0]);
            st.wrapper = first ? `${first.title || first.type} #${first.id}` : `#${execId.split(":")[0]}`;
        }
        return helperPrompt(prompt, id, kind, o);
    }

    /** Background job (used only for automatic saved-point preview): NEVER sets st.busy or locks the UI. */
    async function bgJob(kind, o) {
        const { prompt: hp, helperId } = await buildHelperPrompt(kind, o);
        return await autoRunner.run(hp, helperId);
    }

    async function job(kind, o, label) {
        cancelAutoPreview();
        const { prompt: hp, helperId } = await buildHelperPrompt(kind, o);
        st.busy = true;
        setStatus(label);
        update();
        try {
            return await runner.run(hp, helperId, (_s, text) => setStatus(`${label} ${text}`.trim()));
        } finally {
            st.busy = false;
            busyEndedAt = Date.now();
            if (coolTimer) clearTimeout(coolTimer);
            coolTimer = setTimeout(() => { coolTimer = null; update(); }, 360);
        }
    }

    async function loadPlate() {
        loadModels(true);                               // a checkpoint placed since (and R pressed) shows up
        try {
            const p = await job("plate", {}, "Loading the plate…");
            st.plate = p;
            st.lumaInfo = null;
            showExposure(null);
            plateImgs.clear();
            st.objects = [];
            st.detFrame = null;
            tintCache.clear();
            st.frame = Math.min(Math.max(0, st.sel?.frame ?? st.frame), p.count - 1);
            savePlateCache(p);
            notifyFrame();
            notifyPlate();
            setStatus(`Plate: ${p.width} × ${p.height}, ${p.count} frame${p.count === 1 ? "" : "s"}`
                + (p.step > 1 ? ` (every ${p.step}th shown)` : "") + (st.wrapper ? ` · in subgraph ${st.wrapper}` : "")
                + ". " + (pickStep() ? "Type what to find, or click the subject." : "Render when ready."), "ok");
            opts.onLayout?.();
        } catch (e) {
            setStatus(humanError(e), "danger");
        }
        update();
        maybeAutoPreviewSavedPoints();
    }

    function checkModel() {
        if (!st.model || st.model.startsWith(MISSING_PREFIX)) {
            const m = st.missing;
            throw new Error(m ? missingModelHint(m, "SAM 3 checkpoint", "error")
                : "No SAM 3 checkpoint is installed, so the viewer cannot find objects.");
        }
    }

    /** Detect on the current frame -> objects with hit maps. */
    async function detect(o, label) {
        await loadModels();
        checkModel();
        const p = await job("detect", { frame: st.frame, model: st.model, ...o }, label);
        const [pw, ph] = p.proxy;
        const objects = [];
        for (const ob of p.objects || []) {
            const hm = await hitMapOf(viewUrl(api, ob.mask), pw, ph);
            objects.push({ ...ob, ...hm });
        }
        return { objects, message: p.message || "", frame: p.frame };
    }

    async function find() {
        const text = findBox.value.trim();
        if (!st.plate) { setStatus("Load the plate first.", "warn"); return; }
        if (!text) {
            // If user placed Point P dots on this frame and presses Find with empty text, run live SAM preview for those points!
            if (await previewPointsMask({ auto: false })) return;
            setStatus("Type what to find (for example: person), or click the subject on the frame.", "warn");
            findBox.focus();
            return;
        }
        st.text = text;
        try {
            const r = await detect({ text }, "Finding…");
            st.objects = r.objects;
            st.detFrame = r.frame;
            tintCache.clear();
            if (r.objects.length) st.tab = "pick";        // L9.429 live: candidates are clickable on Pick only
            if (!r.objects.length) setStatus(r.message || `Nothing found for '${text}'.`, "warn");
            else setStatus(`${r.objects.length} found: ${r.objects.map((o) => `${o.label} ${Math.round(o.score * 100)}%`).join(", ")}. Click the subject.`, "ok");
        } catch (e) {
            setStatus(humanError(e), "danger");
        }
        update();
    }

    /** L9.429 wave 3: Scan frame - Detect with a short word list on the current frame, the candidates shown tinted to
     *  click (the same objects Find gives, so a click picks one exactly as after Find). Never runs on hover. */
    async function scanFrame() {
        if (!st.plate) { setStatus("Load the plate first.", "warn"); return; }
        if (st.busy) return;
        try {
            const r = await detect({ text: scanText() }, "Scanning the frame…");
            st.objects = scanCandidates(r.objects);
            st.detFrame = r.frame;
            tintCache.clear();
            // L9.429 live: a Scan from the Result tab said "Click one to pick it" while the candidates only draw and
            // take clicks on Pick (hover / click handlers check st.tab === "pick") - show them where they work
            if (st.objects.length) st.tab = "pick";
            setStatus(scanSummary(st.objects), st.objects.length ? "ok" : "warn");
        } catch (e) {
            setStatus(humanError(e), "danger");
        }
        update();
    }

    /** The region SAM gives for one point (the part preview for Shift / Alt). null when Detect cannot run. */
    async function regionAt(x, y, label) {
        try {
            const r = await detect({ points: [{ x, y, label: 1 }] }, label);
            return r.objects[0] || null;
        } catch (e) {
            setStatus(humanError(e), "warn");
            return null;
        }
    }

    /** Pick-drag: sample up to 5 points along the stroke.
     *  - Alt-drag: cuts the dragged region (on seed frame: SAM cutPart with RLE; on keyframe N: take-away (-) points in keyframes["N"]).
     *  - Normal / Shift drag on keyframe N != sel.frame: adds a "find" stroke to keyframes["N"] without touching Frame 0!
     *  - Normal drag on seed frame (or first pick): runs SAM detect live and preserves existing cuts & keyframes. */
    async function onPickDrag(pts, mods = {}) {
        if (!st.plate || !pickStep() || !pts?.length) return;
        if (st.busy) {
            setStatus("Busy rendering — drag ignored until done (or press Cancel).", "warn", { holdMs: 3200, toast: true });
            return;
        }
        const n = Math.min(5, pts.length);
        const sampled = [];
        for (let i = 0; i < n; i += 1) {
            const idx = n === 1 ? 0 : Math.round((i * (pts.length - 1)) / (n - 1));
            sampled.push({ x: pts[idx][0], y: pts[idx][1], label: 1 });
        }
        const onKeyframe = hasSelection(st.sel) && st.frame !== (st.sel.frame | 0);
        // 1. Alt-drag = CUT along the stroke (works on BOTH seed frame and any keyframe!)
        if (mods.alt) {
            if (!hasSelection(st.sel)) {
                setStatus("Click or drag the subject first, then Alt-drag to cut ornaments/regions away.", "warn");
                return;
            }
            if (onKeyframe) {
                st.keyframeMode = st.frame;
                let nextSel = withMarks(st.sel, st.sel.frame);
                for (const q of sampled) nextSel = addMark(nextSel, st.frame, "points", { x: q.x, y: q.y, label: 0 });
                commit(nextSel, `KF ${st.frame}: ${sampled.length} cut (−) points added along drag (frame ${st.sel.frame | 0} untouched).`, "ok");
                scheduleLiveMarkPreview();
                return;
            }
            const mid = sampled[Math.floor(sampled.length / 2)];
            let reg = null;
            try {
                const r = await detect({ points: sampled }, "Finding dragged region to cut…");
                reg = r.objects?.[0] || null;
            } catch (e) {
                setStatus(humanError(e), "warn");
            }
            if (reg) {
                const cutBox = reg.box || (reg.mask ? maskTightBox(reg.mask, reg.w, reg.h) : null);
                const cr = cutPart(st.sel, mid.x, mid.y, reg.mask || null, cutBox);
                if (!cr.ok) { setStatus(cr.reason, "warn"); update(); return; }
                if (cr.sel.cut?.length) {
                    const last = cr.sel.cut[cr.sel.cut.length - 1];
                    if (last && reg.w && reg.h) { last.rleW = reg.w; last.rleH = reg.h; }
                }
                commit(cr.sel, `Drag-cut region (${sampled.length} SAM points along stroke).`, "ok");
                return;
            }
            let nextSel = st.sel;
            for (const q of sampled) {
                const cr = cutPart(nextSel, q.x, q.y, null, null);
                if (cr.ok) nextSel = cr.sel;
            }
            commit(nextSel, `Drag-cut added (${sampled.length} cut points along stroke).`, "ok");
            return;
        }
        // 2. Normal / Shift drag on ANY keyframe N != sel.frame: NEVER wipe Frame 0!
        if (onKeyframe) {
            st.keyframeMode = st.frame;
            const nextSel = addMark(st.sel, st.frame, "strokes", makeStroke("find", pts));
            commit(nextSel, `KF ${st.frame}: drag-pick added (frame ${st.sel.frame | 0} untouched). Alt-click/drag to cut.`, "ok");
            scheduleLiveMarkPreview();
            return;
        }
        // 3. Shift-drag on seed frame: add region to existing subject without wiping cuts/keyframes
        if (mods.shift && hasSelection(st.sel)) {
            const mid = sampled[Math.floor(sampled.length / 2)];
            try {
                const r = await detect({ points: sampled }, "Finding dragged part to add…");
                const reg = r.objects?.[0] || null;
                if (reg) {
                    const objs = st.detFrame === st.frame ? st.objects : [];
                    const ar = addPart(st.sel, objs, mid.x, mid.y, reg.mask || null);
                    if (ar.ok) {
                        commit(addMark(ar.sel, st.frame, "strokes", makeStroke("find", pts)),
                            `Shift-drag added part (${sampled.length} SAM points).`, "ok");
                        return;
                    }
                }
            } catch (e) { setStatus(humanError(e), "warn"); }
            commit(addMark(st.sel, st.frame, "strokes", makeStroke("find", pts)), "Find stroke added on seed frame.", "ok");
            return;
        }
        // 4. Plain drag on seed frame (or first pick)
        const prevCuts = (st.sel && (st.sel.frame | 0) === st.frame && Array.isArray(st.sel.cut) && st.sel.cut.length)
            ? [...st.sel.cut] : [];
        try {
            const r = await detect({ points: sampled }, "Finding along stroke…");
            const reg = r.objects?.[0] || null;
            if (reg) {
                const objs = st.detFrame === st.frame ? st.objects : [];
                const baseObjs = objs.filter((o) => o.label !== "clicked");
                reg.id = baseObjs.length ? Math.max(...baseObjs.map((o) => o.id)) + 1 : 0;
                reg.label = "clicked";
                st.objects = [...baseObjs, reg];
                st.detFrame = st.frame;
                tintCache.clear();
                const mid = sampled[Math.floor(sampled.length / 2)];
                const cs = clickSubject(st.objects, mid.x, mid.y, st.frame);
                let nextSel = st.sel?.objects ? { ...cs.sel, objects: st.sel.objects, active: st.sel.active } : cs.sel;
                if (prevCuts.length) nextSel = { ...nextSel, cut: prevCuts };
                nextSel = addMark(nextSel, st.frame, "strokes", makeStroke("find", pts));
                commit(nextSel, `Drag-picked subject (${sampled.length} SAM points along stroke). Alt-click/drag ornaments to cut.`);
                return;
            }
        } catch (e) {
            setStatus(humanError(e), "warn");
        }
        commit(addMark(st.sel, st.frame, "strokes", makeStroke("find", pts)), "Find stroke added: SAM gets points along it.");
    }

    async function onPick(x, y, mods) {
        if (!st.plate || !pickStep()) return;
        if (st.busy) {
            setStatus("Busy rendering — click/drag ignored until done (or press Cancel).", "warn", { holdMs: 3200, toast: true });
            return;
        }
        cancelAutoPreview();
        const onDetFrame = st.detFrame === st.frame;
        const objs = onDetFrame ? st.objects : [];
        if (mods.ctrl) {
            if (!st.sel) return;
            if (st.keyframeMode === st.frame && st.frame !== (st.sel.frame | 0)) {
                const rm = removeNearestMark(st.sel, st.frame, x, y, 0.035, plateAspect());
                if (!rm.removed) { setStatus("No keyframe mark near that point.", "warn"); return; }
                commit(rm.sel, `Removed a keyframe ${rm.removed} on frame ${st.frame}.`);
                return;
            }
            const r = removeNearest(st.sel, x, y, st.plate.width / st.plate.height);
            if (!r.removed) { setStatus("No marker near that point.", "warn"); return; }
            st.sel = r.sel.subject || r.sel.objects ? r.sel : null;
            setStatus(`Removed the ${r.removed === "excluded" ? "excluded object" : r.removed} marker.`);
            selectionChanged();
            return;
        }
        // Multi-frame anchor on ANY frame N != sel.frame: Pick W clicks automatically add/refine marks in keyframes["N"]
        // (NEVER wipe sel.frame, NEVER auto-inject a full-character bounding box that swallows ornaments/cuts!).
        if (hasSelection(st.sel) && st.frame !== (st.sel.frame | 0)) {
            st.keyframeMode = st.frame;
            if (mods.alt) {
                commit(addMark(st.sel, st.frame, "points", { x, y, label: 0 }),
                    `KF ${st.frame}: cut (−) point added (frame ${st.sel.frame | 0} untouched).`, "ok");
                scheduleLiveMarkPreview();
                return;
            }
            const nextSel = addMark(st.sel, st.frame, "points", { x, y, label: 1 });
            commit(nextSel, `KF ${st.frame}: keep (+) point added (frame ${st.sel.frame | 0} untouched). Alt-click/drag to cut.`, "ok");
            scheduleLiveMarkPreview();
            return;
        }
        if (mods.shift || mods.alt) {
            if (!hasSelection(st.sel)) { setStatus(mods.shift ? "Click the subject first (no modifier key), then Shift-click to add parts."
                : "Click the subject first, then Alt-click to cut parts away.", "warn"); return; }
            if ((st.sel.frame | 0) !== st.frame) { setStatus(`Parts are picked on the pick frame (${st.sel.frame}). Go back to it first.`, "warn"); return; }
            const hit = mods.shift ? hitTest(objs, x, y) : null;
            const reg = await regionAt(x, y, mods.shift ? "Finding the part…" : "Finding the part to cut…");
            const region = reg ? reg.mask : null;
            const cutBox = !mods.shift && reg ? (reg.box || (region ? maskTightBox(region, reg.w, reg.h) : null)) : null;
            const r = mods.shift ? addPart(st.sel, objs, x, y, region) : cutPart(st.sel, x, y, region, cutBox);
            if (!r.ok) { setStatus(r.reason, "warn"); update(); return; }
            if (!mods.shift && reg && r.sel.cut?.length) {
                const last = r.sel.cut[r.sel.cut.length - 1];
                if (last && reg.w && reg.h) { last.rleW = reg.w; last.rleH = reg.h; }
            }
            st.sel = r.sel;
            setStatus(mods.shift ? `Part added${hit ? ` (${hit.label})` : ""}${region ? "" : " (point only: no part preview)"}.`
                : `Part cut${region ? "" : " (point only: no part preview)"}.`, "ok");
            selectionChanged();
            return;
        }
        // a plain click: the subject. Only hit-test real Find/Scan candidates (not previous ad-hoc "clicked"/"color"/
        // "points_preview" masks), so clicking a new spot in Pick mode ALWAYS asks SAM for what is under your cursor!
        const scanObjs = objs.filter((o) => o.label !== "clicked" && o.label !== "color" && o.label !== "points_preview");
        let pool = scanObjs;
        let fromPoint = false;
        if (!hitTest(scanObjs, x, y)) {
            const reg = await regionAt(x, y, "Finding the subject…");
            if (reg) {
                reg.id = scanObjs.length ? Math.max(...scanObjs.map((o) => o.id)) + 1 : 0;
                reg.label = "clicked";
                pool = [...scanObjs, reg];
                st.objects = pool;
                st.detFrame = st.frame;
                tintCache.clear();
                fromPoint = true;
            }
        }
        const r = clickSubject(pool, x, y, st.frame);
        // Clear stale Point-P dots on Object 1 when doing a fresh Pick so old negative points never silently poison Pick;
        // preserve any additional user objects (objects.slice(1)) and brush/box marks cleanly.
        if (st.sel?.objects) {
            const o1 = st.sel.objects[0] ? { ...st.sel.objects[0], points: [] } : null;
            const rest = st.sel.objects.slice(1);
            const nextObjs = o1 ? [o1, ...rest] : rest;
            const hasRestMarks = nextObjs.some((o) => (o.points?.length || o.boxes?.length || o.strokes?.length || Object.keys(o.keyframes || {}).length));
            st.sel = hasRestMarks ? { ...r.sel, objects: nextObjs, active: Math.min(st.sel.active | 0, Math.max(0, nextObjs.length - 1)) } : r.sel;
        } else {
            st.sel = r.sel;
        }
        setStatus(fromPoint ? "Subject set from the click. Alt-click ornaments to cut, Shift-click to add parts, or press Find."
            : r.message, "ok");
        selectionChanged();
    }

    async function render(preview) {
        if (!st.plate) { setStatus("Load the plate first.", "warn"); return; }
        if (pickStep() && !hasSelection(st.sel)) { setStatus("Click the subject (or mark it with a point, box or brush) first.", "warn"); return; }
        const p = st.plate;
        const plate = { frames: p.count, w: p.width, h: p.height };
        // When playhead sits on a keyframe (or in KF N mode), Preview starts at that keyframe so anchors can be previewed!
        const kfs = listKeyframes(st.sel);
        const onKf = hasSelection(st.sel) && (st.keyframeMode === st.frame || kfs.includes(st.frame));
        const previewStart = onKf ? st.frame : (st.sel?.frame ?? st.frame);
        const range = preview ? previewRange(previewStart, p.count, previewN()) : null;
        const sel = hasSelection(st.sel) ? st.sel : { ...emptySelection(st.frame), subject: { x: 0.5, y: 0.5, id: null } };
        const heroMeta = buildHeroMeta(sel);
        const picks = serialisePicks(sel, { text: st.text, model: st.model, plate, range, ...heroMeta });
        writePicks();
        st.seedIoU = null;
        try {
            const res = await job("render", { picks, start: range ? range.start : 0 },
                preview ? `Rendering the preview (${range.count} frames from F${range.start})…` : "Rendering the full shot…");
            st.result = { ...res, preview: !!preview };
            st.resultStale = false;
            st.frameArea = null;
            resultImgs.clear();
            diffCache.clear();                           // L9.398 M3: keyed by frame index
            areaCache.clear();
            if (preview) st.previewDone = true;
            st.tab = "result";
            if (st.frame < res.start || st.frame >= res.start + res.count) st.frame = res.start;
            // Live Seed-Frame Collapse Guard: compare rendered pick-frame alpha vs Pick tab's hero_mask (only when pick frame is in range)
            const pickInRange = (sel.frame | 0) >= res.start && (sel.frame | 0) < res.start + res.count;
            if (pickInRange && heroMeta.heroMask?.mask && res?.frames?.length) {
                const sf = nearestFrame(res.frames, sel.frame | 0);
                if (sf?.alpha) {
                    hitMapOf(viewUrl(api, sf.alpha), heroMeta.heroMask.w, heroMeta.heroMask.h)
                        .then((hm) => {
                            st.seedIoU = maskIoU(hm.mask, heroMeta.heroMask.mask);
                            showSeedIoU(st.seedIoU);
                            if (st.seedIoU != null && st.seedIoU < 0.5) {
                                setStatus(`WARNING: Seed frame collapsed (${Math.round(st.seedIoU * 100)}% match vs Pick preview). Cuts/negative points shrank SAM on frame ${sel.frame | 0}.`, "danger");
                            }
                        })
                        .catch(() => { /* best effort */ });
                }
            }
            const empty = res.empty ? ` Frames ${res.empty[0]}–${res.empty[1] - 1} are empty: SeC + MatAnyone2 starts on the pick frame.` : "";
            const kfNote = keyframeNote(res, sel);
            const kfOutside = keyframesOutside(sel, res.start, res.count).length > 0;
            setStatus(`${preview ? "Preview" : "Full shot"} rendered: frames ${res.start}–${res.start + res.count - 1}.${empty}${kfNote}`,
                (empty || kfOutside) ? "warn" : "ok");
            notifyResult(st.result);
        } catch (e) {
            setStatus(humanError(e), /Stopped/.test(String(e?.message)) ? "warn" : "danger");
        }
        update();
    }

    function clearSelection() {
        st.sel = null;
        st.colorRegions.clear();
        setStatus("Selection cleared.");
        selectionChanged();
    }

    /** "Clear" sits next to Find / Scan, so it clears ONLY what they found (candidates, text) - never the picks. */
    function clearResults() {
        cancelAutoPreview();
        st.objects = [];
        st.detFrame = null;
        st.text = "";
        findBox.value = "";
        tintCache.clear();
        setStatus(hasSelection(st.sel) ? "Find / scan results cleared. Your picks are untouched." : "Find / scan results cleared.");
        update();
    }

    /** Number of marks in the selection (points, boxes, strokes, subject, parts, cuts, keyframes) for the confirm text. */
    function pickMarkCount() {
        const s = st.sel;
        if (!s) return 0;
        let n = (s.subject ? 1 : 0) + (s.add?.length || 0) + (s.cut?.length || 0) + (s.excluded?.length || 0);
        const cnt = (m) => (m?.points?.length || 0) + (m?.boxes?.length || 0) + (m?.strokes?.length || 0);
        for (const o of s.objects || []) {
            n += cnt(o);
            for (const m of Object.values(o.keyframes || {})) n += cnt(m);
        }
        return n;
    }
    let resetArmedAt = 0;
    let resetTimer = null;
    /** Removing ALL picks needs a second click within 3.5 s when there are any (Undo still restores them). */
    function resetPicks() {
        const n = pickMarkCount();
        const armed = Date.now() - resetArmedAt < 3500;
        if (n && !armed) {
            resetArmedAt = Date.now();
            resetBtn.lastChild.textContent = "Sure?";
            resetBtn.classList.add("c2c-ui-btn--danger");
            setStatus(`This removes all ${n} pick marks. Click "Reset picks" again to confirm (Ctrl+Z restores them).`, "warn");
            if (resetTimer) clearTimeout(resetTimer);
            resetTimer = setTimeout(() => {
                resetTimer = null;
                resetArmedAt = 0;
                resetBtn.lastChild.textContent = "Reset picks";
                resetBtn.classList.remove("c2c-ui-btn--danger");
            }, 3600);
            return;
        }
        if (resetTimer) { clearTimeout(resetTimer); resetTimer = null; }
        resetArmedAt = 0;
        resetBtn.lastChild.textContent = "Reset picks";
        resetBtn.classList.remove("c2c-ui-btn--danger");
        st.objects = [];
        st.detFrame = null;
        tintCache.clear();
        clearSelection();
    }

    const STEP_TIPS = {
        plate: "Load the plate again (after a change upstream)",
        subject: "Back to picking: the frame with the found objects and the markers",
        render: "The rendered matte",
    };
    function stepClicked(id) {
        if (qcMode) {                                 // QC mode: the steps switch what the frame shows
            st.peek = id === "plate";
            update();
            return;
        }
        if (st.busy) return;
        if (id === "plate") loadPlate();
        else if (id === "subject") { st.tab = "pick"; update(); }
        else if (id === "render") { st.tab = "result"; update(); }
    }

    let primaryAction = "load";
    let secondaryAction = null;
    function runAction(id) {
        if (id === "wait") { runner.cancel(); return; }
        // 350ms cooldown after a job ends so a Cancel click landing as the label flips never accidentally starts a render!
        if (busyEndedAt && Date.now() - busyEndedAt < 350) return;
        if (id === "load") loadPlate();
        else if (id === "find") find();
        else if (id === "preview") render(true);
        else if (id === "full") render(false);
    }

    // ── L9.428: object chips (+ keep / - take away); Point, Box, Brush and Lasso mark the active one ───────────
    function renderChips() {
        const s = withMarks(st.sel, st.frame);
        const kids = s.objects.map((o, i) => {
            const chip = el("span", `c2cv-chip c2cv-objchip${i === s.active ? " c2cv-objchip--active" : ""}`);
            chip.tabIndex = 0;
            chip.setAttribute("role", "button");
            chip.setAttribute("aria-pressed", String(i === s.active));
            chip.title = i === 0 ? "The subject: Point, Box, Brush and Lasso marks go here while it is active"
                : `${o.label}: ${o.polarity === "neg" ? "taken away" : "kept"}. Click to make it active.`;
            const pol = el("button", `c2cv-pol c2cv-pol--${o.polarity}`, o.polarity === "neg" ? "−" : "+");
            pol.type = "button";
            pol.disabled = i === 0;
            pol.title = i === 0 ? "The subject is always kept" : "Keep (+) or take away (−) this object";
            pol.setAttribute("aria-label", `${o.label} polarity ${o.polarity === "neg" ? "take away" : "keep"}`);
            pol.addEventListener("click", (e) => { e.stopPropagation(); commit(togglePolarity(st.sel, i), `${o.label}: ${o.polarity === "neg" ? "kept" : "taken away"}.`); });
            chip.append(pol);
            if (o.color) {
                const sw = el("span", "c2cv-dot");
                sw.style.background = o.color;
                sw.style.border = "1px solid rgba(255,255,255,.35)";
                chip.append(sw);
            }
            chip.append(el("span", "", o.label));
            if (i > 0) {
                const x = el("button", "c2cv-x", "×");
                x.type = "button";
                x.title = `Remove ${o.label} and its marks`;
                x.setAttribute("aria-label", `Remove ${o.label}`);
                x.addEventListener("click", (e) => { e.stopPropagation(); commit(removeObject(st.sel, i), `${o.label} removed.`); });
                chip.append(x);
            }
            const activate = () => { st.sel = setActive(withMarks(st.sel, st.frame), i); st.lastSel = st.sel; renderChips(); };
            chip.addEventListener("click", activate);
            chip.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); activate(); } });
            return chip;
        });
        const kfList = listKeyframes(st.sel);
        const kfChips = kfList.map((kf) => {
            const chip = el("span", `c2cv-chip c2cv-objchip${kf === st.frame ? " c2cv-objchip--active" : ""}`);
            chip.style.borderColor = "var(--cu-warn)";
            chip.title = `Keyframe anchor KF ${kf} (re-seeds tracker at frame ${kf}). Click to jump here.`;
            const lbl = el("span", "", `KF ${kf}`);
            const x = el("button", "c2cv-x", "×");
            x.type = "button";
            x.title = `Remove KF ${kf}`;
            x.addEventListener("click", (e) => { e.stopPropagation(); removeKeyframeAnchor(kf); });
            chip.append(lbl, x);
            chip.addEventListener("click", () => { st.keyframeMode = kf; setFrame(kf); });
            return chip;
        });
        if (st.keyframeMode === st.frame && !kfList.includes(st.frame)) {
            const pending = el("span", "c2cv-chip c2cv-objchip c2cv-objchip--active");
            pending.style.borderColor = "var(--cu-warn)";
            pending.title = `Keyframe mode active on frame ${st.frame} — click the subject to place marks for KF ${st.frame}.`;
            pending.append(el("span", "", `KF ${st.frame} (click subject)`));
            kfChips.push(pending);
        }
        const addPos = button("+ Object", { onClick: () => commit(addObject(st.sel, "pos"), "New object to keep: mark it with Point, Box, Brush or Lasso.") });
        addPos.title = "Add another object to keep";
        const addNeg = button("− Object", { onClick: () => commit(addObject(st.sel, "neg"), "New object to take away: mark it.") });
        addNeg.title = "Add an object to take away (its marks subtract)";
        addPos.disabled = addNeg.disabled = st.busy;
        chipRow.replaceChildren(...kids, ...kfChips, el("span", "c2cv-spacer"), addPos, addNeg);
    }

    // ── frames ──────────────────────────────────────────────────────────────────────────────────────────────────
    const frameListeners = new Set();
    function notifyFrame() {
        for (const fn of frameListeners) { try { fn(st.frame, plateFrames()); } catch (_e) { /* cosmetic */ } }
    }
    function setFrame(f) {
        const n = plateFrames();
        if (!n) return;
        st.frame = Math.min(n - 1, Math.max(0, Math.round(f)));
        if (st.keyframeMode != null && st.keyframeMode !== st.frame) st.keyframeMode = null;
        notifyFrame();
        update();
    }
    /** Seek to frame `f` without ever moving existing Frame-0 coordinates to a stale frame. */
    function setAnchorFrame(f) {
        const target = Math.max(0, Math.round(Number(f) || 0));
        if (plateFrames()) st.frame = Math.min(plateFrames() - 1, target);
        notifyFrame();
        update();
    }

    /**
     * Add a real picks v2 keyframe on frame `f` (objects[0].keyframes[String(f)]) without moving st.sel.frame!
     * - When a rendered Result alpha exists on frame `f`, auto-seeds keyframe `f` from the matte's tight box + interior point.
     * - Otherwise switches to Pick tab + Point P tool on frame `f` so the artist clicks the subject at its true position on frame `f`.
     */
    async function addKeyframeAnchor(f) {
        const n = plateFrames();
        const target = n ? Math.min(n - 1, Math.max(0, Math.round(Number(f ?? st.frame) || 0))) : Math.max(0, Math.round(Number(f ?? st.frame) || 0));
        st.frame = target;
        notifyFrame();
        if (!hasSelection(st.sel)) {
            st.tab = "pick";
            setTool("pick");
            setStatus(`No subject picked yet — click the subject on frame ${target} to set the seed frame.`, "warn");
            update();
            return { ok: false, mode: "no_selection", frame: target };
        }
        if (target === (st.sel.frame | 0)) {
            st.keyframeMode = null;
            setStatus(`Frame ${target} is already the seed frame (pick frame). Scrub to a drifted frame to add a re-anchor keyframe.`, "ok");
            update();
            return { ok: true, mode: "seed", frame: target };
        }
        st.keyframeMode = target;
        // If we have a rendered Result alpha covering frame `target`, auto-seed keyframe `target` from its box + centre!
        const res = st.result;
        if (res?.frames?.length && target >= res.start && target < res.start + res.count) {
            const rf = nearestFrame(res.frames, target);
            if (rf?.alpha && Math.abs(rf.index - target) <= Math.max(1, res.step || 1)) {
                try {
                    const pw = st.plate?.width || 256, ph = st.plate?.height || 256;
                    const sc = Math.min(1, 256 / Math.max(1, pw, ph));
                    const mw = Math.max(1, Math.round(pw * sc)), mh = Math.max(1, Math.round(ph * sc));
                    const hm = await hitMapOf(viewUrl(api, rf.alpha), mw, mh);
                    const pt = interiorPoint(hm.mask, hm.w, hm.h);
                    if (pt) {
                        let nextSel = withMarks(st.sel, st.sel.frame);
                        nextSel = { ...nextSel, active: 0 };
                        // NEVER add a full-character bounding box here (it swallows ornaments/cuts on the keyframe);
                        // seed only the interior keep (+) point and let the artist add + / Alt-cut marks on frame `target`.
                        nextSel = addMark(nextSel, target, "points", { x: pt.x, y: pt.y, label: 1 });
                        st.tab = "pick";
                        setTool("pick");
                        commit(nextSel, `KF ${target} added from rendered matte (centre + point; frame ${st.sel.frame | 0} untouched). Click to add +, Alt-click/drag to cut.`, "ok");
                        scheduleLiveMarkPreview();
                        return { ok: true, mode: "auto_from_result", frame: target, point: pt };
                    }
                } catch (_e) { /* fall through to click-to-seed */ }
            }
        }
        // No rendered Result matte on frame `target`: jump to frame `target`, stay in Pick mode so clicking runs SAM live!
        st.tab = "pick";
        setTool("pick");
        setStatus(`KF ${target} ready: click the subject on frame ${target} to anchor it (Alt-click to cut). Frame ${st.sel.frame | 0} stays intact.`, "warn");
        update();
        return { ok: false, mode: "await_click", frame: target };
    }

    function removeKeyframeAnchor(f) {
        const target = Math.max(0, Math.round(Number(f) || 0));
        if (!st.sel || target === (st.sel.frame | 0)) return false;
        commit(removeKeyframe(st.sel, target), `Removed keyframe anchor at frame ${target}.`);
        return true;
    }

    function getKeyframes() {
        return {
            seed: hasSelection(st.sel) ? (st.sel.frame | 0) : null,
            keyframes: listKeyframes(st.sel),
        };
    }
    findBox.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); find(); } });
    nBox.addEventListener("change", () => {
        const v = Math.min(999, Math.max(1, Math.round(Number(nBox.value) || DEFAULT_PREVIEW_FRAMES)));
        node.properties = node.properties || {};
        node.properties[PROP_PREVIEW] = v;
        st.previewDone = false;
        update();
    });
    canvas.addEventListener("keydown", (e) => {
        if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
            e.preventDefault();
            e.stopPropagation();
            setFrame(st.frame + (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 10 : 1));
        }
    });

    // ── canvas interaction ──────────────────────────────────────────────────────────────────────────────────────
    let wiping = false;
    let drag = null;                                // L9.428: the tool gesture in progress
    let pen = null;                                 // Photoshop-style cubic Bezier spline in progress: { mode, frame, nodes: [{x,y,inX,inY,outX,outY}] }

    function commitPenSpline() {
        if (!pen || pen.nodes.length < 3) {
            setStatus("Pen spline needs at least 3 anchor points before closing.", "warn");
            return false;
        }
        const poly = sampleBezierSpline(pen.nodes, true, 16);
        const mode = pen.mode;
        const targetFrame = pen.frame;
        const nAnchors = pen.nodes.length;
        pen = null;
        if (hasSelection(st.sel) && targetFrame !== (st.sel.frame | 0)) st.keyframeMode = targetFrame;
        commit(addMark(st.sel, targetFrame, "strokes", makeStroke(mode, poly, { r: 0, soft: 0, closed: true })),
            `Pen spline ${mode === "paint" ? "added (+)" : "subtracted (−)"} (${nAnchors} anchors, frame ${targetFrame}).`, "ok");
        return true;
    }
    let space = false;
    let hover = null;                               // last pointer position (box px) for the brush ring
    const boxSize = () => ({ cw: Math.max(1, canvas.clientWidth), ch: Math.max(1, canvas.clientHeight) });
    const curRect = () => {
        const p = st.plate, { cw, ch } = boxSize();
        return p ? viewRect(cw, ch, p.width, p.height, st.vw) : null;
    };
    // Pointer -> box px. getBoundingClientRect is in SCREEN px (it includes the graph zoom / Nodes 2.0 CSS
    // transform), while draw() and curRect() work in LAYOUT px (clientWidth). Rescale, never use ds.scale.
    const boxXY = (e) => {
        const b = canvas.getBoundingClientRect();
        const sx = b.width > 0 ? canvas.clientWidth / b.width : 1;
        const sy = b.height > 0 ? canvas.clientHeight / b.height : 1;
        return [(e.clientX - b.left) * sx, (e.clientY - b.top) * sy];
    };
    const platePoint = (e) => {
        const r = curRect();
        if (!r) return null;
        const [bx, by] = boxXY(e);
        const q = boxToPlate(r, bx, by);
        return { x: Math.min(1, Math.max(0, q.x)), y: Math.min(1, Math.max(0, q.y)), inside: q.inside, raw: q };
    };
    const perPixel = () => { const r = curRect(); return r && st.plate ? st.plate.width / r.w : 1; };

    function commit(sel, message, kind = "ok") {
        st.sel = sel;
        if (message) setStatus(message, kind);
        selectionChanged();
    }
    function setTool(t) {
        if (pen && t !== "pen") pen = null;
        st.tool = t;
        setPill(toolBar, t);
        canvas.style.cursor = t === "brush" || t === "erase" ? "none" : "crosshair";
        updateBrushInfo();
        syncPenBar();
        syncColorBar();
        draw();
    }
    function updateBrushInfo() {
        const b = st.brush;
        if (st.tool === "brush" || st.tool === "erase") {
            brushInfo.textContent = `${b.size}px · soft ${b.soft}%`;
            brushInfo.title = "Brush size in plate pixels and edge softness: [ ] size, Shift+[ ] softness, Alt+right-drag sets both";
        } else if (st.tool === "pen") {
            const cnt = pen?.nodes?.length || 0;
            const mode = pen ? pen.mode : penDefaultMode;
            const modeLbl = mode === "erase" ? "Subtract (−)" : "Add (+)";
            brushInfo.textContent = cnt ? `Pen ${modeLbl} · ${cnt} pt${cnt === 1 ? "" : "s"}` : `Pen ${modeLbl}`;
            brushInfo.title = "Photoshop Bezier Pen: click for corner, drag for smooth handles, drag any anchor/handle to edit, Alt+drag breaks tangent, click curve to insert point, right-click anchor to delete, X flips Add/Cut, Enter closes.";
        } else if (st.tool === "color") {
            brushInfo.textContent = `Color ΔE ${st.colorTol} · ${st.colorContiguous ? "flood" : "global"}`;
            brushInfo.title = "CIELAB colour tolerance: [ ] adjusts ΔE, Shift+[ ] toggles flood-fill vs whole frame. Click adds colour, Alt-click or right-click cuts colour.";
        } else {
            brushInfo.textContent = "";
        }
        brushInfo.hidden = !brushInfo.textContent || !st.plate || st.tab !== "pick";
    }
    function onColorPick(nx, ny, isCut, opts = {}) {
        const img = plateImageAt(st.frame);
        if (!img) { setStatus("Wait for the plate frame to load first.", "warn"); return; }
        const effAction = opts.forcedAction || (isCut ? "cut" : colorAction);
        const w = Math.min(512, img.naturalWidth || img.width || 512);
        const h = Math.max(1, Math.round(w * ((img.naturalHeight || img.height || 512) / Math.max(1, img.naturalWidth || img.width || 512))));
        const oc = document.createElement("canvas");
        oc.width = w; oc.height = h;
        const og = oc.getContext("2d", { willReadFrequently: true });
        og.drawImage(img, 0, 0, w, h);
        const rgba = og.getImageData(0, 0, w, h).data;
        const lumaW = colorSpaceMode === "exact" ? 1.35 : colorSpaceMode === "chroma" ? 0.35 : 1.0;
        const ck = colorKeyMask(rgba, w, h, nx, ny, st.colorTol, st.colorContiguous, lumaW);
        if (!ck || ck.count < 4) { setStatus("No matching colour pixels found (raise ΔE slider).", "warn"); return; }
        const { label: colorName, hex } = nameLabColor(ck.labMean[0], ck.labMean[1], ck.labMean[2]);
        const seedPt = interiorPoint(ck.mask, ck.w, ck.h) || { x: nx, y: ny };
        // Keep object dimensions aligned if an existing detection is loaded on this frame
        const o0 = st.detFrame === st.frame && st.objects.length ? st.objects[0] : null;
        let regMask = ck.mask, rw = ck.w, rh = ck.h;
        if (o0 && (o0.w !== rw || o0.h !== rh)) {
            const res = new Uint8Array(o0.w * o0.h);
            for (let y = 0; y < o0.h; y += 1) {
                const sy = Math.min(rh - 1, Math.floor((y + 0.5) * rh / o0.h));
                for (let x = 0; x < o0.w; x += 1) {
                    const sx = Math.min(rw - 1, Math.floor((x + 0.5) * rw / o0.w));
                    res[y * o0.w + x] = regMask[sy * rw + sx];
                }
            }
            regMask = res; rw = o0.w; rh = o0.h;
        }
        // Snapshot the mask before this click so dragging ΔE slider live-recomputes cleanly without accumulating!
        if (!opts.liveAdjust) {
            const baseMask = (o0?.mask && o0.w === rw && o0.h === rh) ? new Uint8Array(o0.mask) : null;
            lastColorClick = { nx, ny, frame: st.frame, baseMask, baseW: rw, baseH: rh, action: effAction };
        }
        const appendNamedColorObject = (baseSel, polarity) => {
            const s0 = withMarks(baseSel, baseSel?.frame ?? st.frame);
            const keepActive = s0.active;
            const existingCount = (s0.objects || []).filter((o) => String(o.label || "").startsWith(colorName)).length;
            const objLabel = existingCount ? `${colorName} #${existingCount + 1}` : colorName;
            let s1 = addObject(s0, polarity, objLabel);
            const idx = s1.active;
            if (s1.objects[idx]) s1.objects[idx] = { ...s1.objects[idx], color: hex, labMean: ck.labMean };
            // Seed with exact interior point (NO giant bounding box that swallows background/ornaments!)
            s1 = addMark(s1, st.frame, "points", { x: seedPt.x, y: seedPt.y, label: 1 });
            const newId = s1.objects[idx]?.id;
            if (newId != null) st.colorRegions.set(newId, { frame: st.frame, mask: regMask, w: rw, h: rh, color: hex, polarity });
            return { sel: { ...s1, active: Math.min(keepActive, s1.objects.length - 1) }, objLabel };
        };
        const hasContent = !!st.sel?.subject || (st.sel?.objects || []).some((o) =>
            (o.points?.length || 0) + (o.boxes?.length || 0) + (o.strokes?.length || 0) + Object.keys(o.keyframes || {}).length > 0);
        const pct = Math.round((ck.count / (ck.w * ck.h)) * 100);
        if (effAction === "cut") {
            if (!hasContent) { setStatus("Pick or colour-select the subject first, then cut a colour.", "warn"); return; }
            if (st.frame !== (st.sel?.frame | 0)) {
                st.keyframeMode = st.frame;
                commit(addMark(st.sel, st.frame, "points", { x: seedPt.x, y: seedPt.y, label: 0 }),
                    `KF ${st.frame}: colour cut (−) "${colorName}" added (frame ${st.sel.frame | 0} untouched).`, "ok");
                scheduleLiveMarkPreview();
                return;
            }
            if (st.sel?.subject) {
                const baseSel = opts.liveAdjust && st.sel.cut?.length ? { ...st.sel, cut: st.sel.cut.slice(0, -1) } : st.sel;
                const r = cutPart(baseSel, nx, ny, regMask, ck.box);
                if (!r.ok) { setStatus(r.reason, "warn"); return; }
                if (r.sel.cut?.length) {
                    const last = r.sel.cut[r.sel.cut.length - 1];
                    if (last) { last.rleW = rw; last.rleH = rh; }
                }
                st.sel = r.sel;
                setStatus(`Colour cut: ${colorName} (ΔE ${st.colorTol}, ${pct}% of frame). Adjust ΔE slider to fine-tune.`, "ok");
            } else {
                const { sel: withObj, objLabel } = appendNamedColorObject(st.sel, "neg");
                st.sel = withObj;
                setStatus(`Excluded colour "${objLabel}" (ΔE ${st.colorTol}, ${pct}% of frame).`, "ok");
            }
            tintCache.clear();
            selectionChanged(!opts.liveAdjust);
            return;
        }
        // First click OR "+ Add" mode on an existing Subject: UNION cleanly into the Subject hero_mask (no duplicate Skin #2!)
        if (!hasContent || effAction === "add") {
            const onKf = hasContent && st.frame !== (st.sel?.frame | 0);
            if (onKf) {
                st.keyframeMode = st.frame;
                commit(addMark(st.sel, st.frame, "points", { x: seedPt.x, y: seedPt.y, label: 1 }),
                    `KF ${st.frame}: colour keep (+) "${colorName}" added (frame ${st.sel.frame | 0} untouched).`, "ok");
                scheduleLiveMarkPreview();
                return;
            }
            let merged = new Uint8Array(regMask);
            const prevBase = opts.liveAdjust ? lastColorClick?.baseMask : (o0?.mask && o0.w === rw && o0.h === rh ? o0.mask : null);
            if (hasContent && prevBase && prevBase.length === merged.length) {
                for (let i = 0; i < merged.length; i += 1) if (prevBase[i]) merged[i] = 1;
            }
            let mergedCount = 0;
            for (let i = 0; i < merged.length; i += 1) if (merged[i]) mergedCount += 1;
            const obj = { id: 0, label: "color", score: 1, box: maskTightBox(merged, rw, rh), mask: merged, w: rw, h: rh, count: mergedCount };
            st.objects = [obj];
            st.detFrame = st.frame;
            tintCache.clear();
            if (!hasContent) {
                const r = clickSubject(st.objects, nx, ny, st.frame);
                let nextSel = withMarks(st.sel?.objects ? { ...r.sel, objects: st.sel.objects, active: st.sel.active } : r.sel, st.frame);
                nextSel = { ...nextSel, objects: nextSel.objects.map((o, i) => (i === 0 ? { ...o, label: colorName, color: hex, labMean: ck.labMean } : o)) };
                st.sel = nextSel;
                setStatus(`Subject "${colorName}" selected (ΔE ${st.colorTol}, ${pct}% of frame). Click more areas to add, or adjust ΔE slider.`, "ok");
            } else {
                const mergedPct = Math.round((mergedCount / (rw * rh)) * 100);
                setStatus(`Added "${colorName}" to Subject (ΔE ${st.colorTol}, total ${mergedPct}% of frame).`, "ok");
            }
            selectionChanged(!opts.liveAdjust);
            return;
        }
        // Explicit "+ New Obj" mode: separate Cryptomatte object
        const { sel: withObj, objLabel } = appendNamedColorObject(st.sel, "pos");
        st.sel = withObj;
        tintCache.clear();
        setStatus(`New object "${objLabel}" from colour (ΔE ${st.colorTol}, ${pct}% of frame).`, "ok");
        selectionChanged();
    }
    function undoRedo(which) {
        const snap = which === "undo" ? history.undo(st.sel) : history.redo(st.sel);
        if (snap === null) { setStatus(which === "undo" ? "Nothing to undo." : "Nothing to redo."); return; }
        st.sel = snap;
        lastColorClick = null;
        if (!hasSelection(st.sel) && st.objects?.[0]?.label === "color") {
            st.objects = [];
            tintCache.clear();
        }
        setStatus(which === "undo" ? "Undone." : "Redone.");
        selectionChanged(false);
    }
    const plateAspect = () => (st.plate ? st.plate.width / st.plate.height : 1);

    canvas.addEventListener("contextmenu", (e) => { e.preventDefault(); e.stopPropagation(); });
    canvas.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        canvas.focus({ preventScroll: true });
        const pt = platePoint(e);
        if (!pt) return;
        const [bx, by] = boxXY(e);
        if (e.button === 1 || (space && e.button === 0)) {          // pan, any tab
            e.preventDefault();
            drag = { kind: "pan", last: [bx, by] };
            canvas.setPointerCapture?.(e.pointerId);
            return;
        }
        if (st.tab === "result") {
            if (e.button !== 0 || (!pt.inside && !st.result)) return;
            wiping = true;
            canvas.setPointerCapture?.(e.pointerId);
            st.wipe = pt.x;
            draw();
            return;
        }
        if (!st.plate || !pickStep()) return;
        if (st.busy) {
            setStatus("Busy rendering — click/drag ignored until done (or press Cancel).", "warn", { holdMs: 3200, toast: true });
            return;
        }
        cancelAutoPreview();
        const r = curRect();
        const tol = 7 / Math.max(1, r.w);
        const h = st.tool === "box" ? handleAt(st.sel, st.frame, pt.x, pt.y, tol) : null;
        const a = pressAction(st.tool, e, { space, onHandle: !!h });
        if (a.action === "none") return;
        if (a.action !== "pick" && !pt.inside && a.action !== "adjust") return;
        e.preventDefault();
        canvas.setPointerCapture?.(e.pointerId);
        if (a.action === "pick") { drag = { kind: "pick", start: pt, pts: [[pt.x, pt.y]], mods: { shift: e.shiftKey, alt: e.altKey, ctrl: e.ctrlKey || e.metaKey } }; return; }
        if (a.action === "color") { onColorPick(pt.x, pt.y, !!a.cut); return; }
        if (a.action === "point") {
            commit(addMark(st.sel, st.frame, "points", { x: pt.x, y: pt.y, label: a.label }),
                `${a.label ? "Keep" : "Take-away"} point added${st.sel && st.frame !== (st.sel.frame | 0) ? ` (keyframe ${st.frame})` : ""}.`);
            scheduleLiveMarkPreview();
            return;
        }
        if (a.action === "remove") {
            const rm = removeNearestMark(st.sel, st.frame, pt.x, pt.y, 0.035, plateAspect());
            if (!rm.removed) { setStatus("No point or box near there.", "warn"); return; }
            commit(rm.sel, `Removed a ${rm.removed}.`);
            return;
        }
        if (a.action === "resize") { drag = { kind: "resize", h, base: st.sel }; return; }
        if (a.action === "box") { drag = { kind: "box", label: a.label, start: pt, cur: pt }; return; }
        if (a.action === "adjust") { drag = { kind: "adjust", s: startAdjust(bx, by, st.brush, BRUSH_SIZE) }; return; }
        if (a.action === "stroke" || a.action === "lasso") {
            drag = { kind: a.action, mode: a.mode, pts: [[pt.x, pt.y]] };
            draw();
        }
        if (a.action === "pen") {
            if (pen && pen.frame !== st.frame) pen = null;
            const rr = curRect();
            const pxDist = (nx, ny) => Math.hypot((nx - pt.x) * rr.w, (ny - pt.y) * rr.h);
            if (pen && pen.nodes.length) {
                // 1. Hit existing tangent handle knob -> drag to refine curve (Alt breaks symmetry like Photoshop!)
                for (let i = 0; i < pen.nodes.length; i += 1) {
                    const nd = pen.nodes[i];
                    if (Math.hypot(nd.outX - nd.x, nd.outY - nd.y) > 1e-4 && pxDist(nd.outX, nd.outY) <= 9) {
                        drag = { kind: "pen_handle_edit", idx: i, which: "out", breakSym: e.altKey };
                        draw();
                        return;
                    }
                    if (Math.hypot(nd.inX - nd.x, nd.inY - nd.y) > 1e-4 && pxDist(nd.inX, nd.inY) <= 9) {
                        drag = { kind: "pen_handle_edit", idx: i, which: "in", breakSym: e.altKey };
                        draw();
                        return;
                    }
                }
                // 2. Hit existing anchor square
                const hitIdx = pen.nodes.findIndex((nd) => pxDist(nd.x, nd.y) <= 10);
                if (hitIdx >= 0) {
                    // Right-click or Alt+click on an existing anchor deletes it (Photoshop Pen −)
                    if (e.button === 2 || e.altKey) {
                        pen.nodes.splice(hitIdx, 1);
                        if (!pen.nodes.length) pen = null;
                        syncPenBar(); updateBrushInfo(); draw();
                        return;
                    }
                    // Click first anchor when >= 3 points -> close & commit!
                    if (hitIdx === 0 && pen.nodes.length >= 3) {
                        commitPenSpline();
                        syncPenBar(); updateBrushInfo();
                        return;
                    }
                    // Double-click on last anchor when >= 3 points -> close & commit!
                    if (e.detail >= 2 && hitIdx === pen.nodes.length - 1 && pen.nodes.length >= 3) {
                        commitPenSpline();
                        syncPenBar(); updateBrushInfo();
                        return;
                    }
                    // Otherwise drag anchor to reposition it smoothly!
                    drag = { kind: "pen_move", idx: hitIdx };
                    draw();
                    return;
                }
                // 3. Click on an existing curve segment -> insert anchor point (Photoshop Pen +)
                if (e.button === 0 && pen.nodes.length >= 2) {
                    let bestSeg = -1, bestD = 8;
                    for (let i = 0; i < pen.nodes.length - 1; i += 1) {
                        const a0 = pen.nodes[i], b0 = pen.nodes[i + 1];
                        for (let s = 1; s < 16; s += 1) {
                            const t = s / 16, u = 1 - t;
                            const sx = u * u * u * a0.x + 3 * u * u * t * a0.outX + 3 * u * t * t * b0.inX + t * t * t * b0.x;
                            const sy = u * u * u * a0.y + 3 * u * u * t * a0.outY + 3 * u * t * t * b0.inY + t * t * t * b0.y;
                            const d0 = pxDist(sx, sy);
                            if (d0 < bestD) { bestD = d0; bestSeg = i; }
                        }
                    }
                    if (bestSeg >= 0) {
                        const ins = { x: pt.x, y: pt.y, inX: pt.x, inY: pt.y, outX: pt.x, outY: pt.y };
                        pen.nodes.splice(bestSeg + 1, 0, ins);
                        drag = { kind: "pen_handle", idx: bestSeg + 1 };
                        syncPenBar(); updateBrushInfo(); draw();
                        return;
                    }
                }
            }
            if (!pen) {
                const startMode = (e.button === 2 || e.altKey || e.ctrlKey) ? "erase" : penDefaultMode;
                pen = { mode: startMode, frame: st.frame, nodes: [] };
            }
            const nd = { x: pt.x, y: pt.y, inX: pt.x, inY: pt.y, outX: pt.x, outY: pt.y };
            pen.nodes.push(nd);
            drag = { kind: "pen_handle", idx: pen.nodes.length - 1 };
            syncPenBar();
            updateBrushInfo();
            setStatus(`Pen ${pen.mode === "paint" ? "Add (+)" : "Subtract (−)"}: ${pen.nodes.length} pt(s). Drag for curve, click 1st point or Enter to close.`, "ok");
            draw();
        }
    });
    canvas.addEventListener("pointermove", (e) => {
        hover = boxXY(e);
        st.inspect.cursor = { bx: hover[0], by: hover[1] };
        if (wiping) { const pt = platePoint(e); if (pt) { st.wipe = pt.x; draw(); } return; }
        if (!drag) {
            hoverTag(e);
            updateNukeHud(e);
            if (st.tool === "brush" || st.tool === "erase" || st.tool === "pen" || st.inspect.loupe) draw();
            return;
        }
        const pt = platePoint(e);
        const [bx, by] = hover;
        if (drag.kind === "pan") {
            const { cw, ch } = boxSize();
            st.vw = panBy(st.vw, bx - drag.last[0], by - drag.last[1], cw, ch, st.plate.width, st.plate.height);
            drag.last = [bx, by];
        } else if (drag.kind === "adjust") {
            drag.s = moveAdjust(drag.s, bx, by, perPixel());
            st.brush = { ...drag.s.brush };
            updateBrushInfo();
        } else if (drag.kind === "box") {
            drag.cur = pt;
        } else if (drag.kind === "resize") {
            const m = marksOn(drag.base, drag.base.objects[drag.h.oi], st.frame);
            const box = resizeBox(m.boxes[drag.h.bi].box, drag.h.corner, pt.x, pt.y);
            st.sel = setBox(drag.base, st.frame, drag.h.oi, drag.h.bi, box);
        } else if (drag.kind === "pen_handle" && pen && pt) {
            const nd = pen.nodes[drag.idx];
            if (nd) {
                nd.outX = pt.x;
                nd.outY = pt.y;
                if (!e.altKey) {
                    nd.inX = nd.x - (pt.x - nd.x);
                    nd.inY = nd.y - (pt.y - nd.y);
                }
            }
        } else if (drag.kind === "pen_handle_edit" && pen && pt) {
            const nd = pen.nodes[drag.idx];
            if (nd) {
                const breakSym = drag.breakSym || e.altKey;
                if (drag.which === "out") {
                    nd.outX = pt.x; nd.outY = pt.y;
                    if (!breakSym) { nd.inX = nd.x - (pt.x - nd.x); nd.inY = nd.y - (pt.y - nd.y); }
                } else {
                    nd.inX = pt.x; nd.inY = pt.y;
                    if (!breakSym) { nd.outX = nd.x - (pt.x - nd.x); nd.outY = nd.y - (pt.y - nd.y); }
                }
            }
        } else if (drag.kind === "pen_move" && pen && pt) {
            const nd = pen.nodes[drag.idx];
            if (nd) {
                const dx = pt.x - nd.x, dy = pt.y - nd.y;
                nd.x = pt.x; nd.y = pt.y;
                nd.inX += dx; nd.inY += dy;
                nd.outX += dx; nd.outY += dy;
            }
        } else if (pt) {
            drag.pts.push([pt.x, pt.y]);
        }
        draw();
    });
    const endDrag = (e) => {
        if (wiping) { wiping = false; canvas.releasePointerCapture?.(e.pointerId); return; }
        if (!drag) return;
        const d = drag;
        drag = null;
        canvas.releasePointerCapture?.(e.pointerId);
        if (e.type === "pointercancel") { if (d.kind === "resize") st.sel = d.base; draw(); return; }
        if (st.busy && d.kind !== "pan" && d.kind !== "adjust") {
            setStatus("Busy rendering — drag ignored until done (or press Cancel).", "warn");
            draw();
            return;
        }
        const p = st.plate;
        if (d.kind === "pick") {
            const r = curRect();
            const len = d.pts.reduce((acc, q, i) => i ? acc + Math.hypot((q[0] - d.pts[i - 1][0]) * r.w, (q[1] - d.pts[i - 1][1]) * r.h) : 0, 0);
            if (len < 6 || d.mods.ctrl) { if (d.start.inside) onPick(d.start.x, d.start.y, d.mods); return; }
            onPickDrag(d.pts, d.mods);
            return;
        }
        if (d.kind === "box") {
            const b = [d.start.x, d.start.y, d.cur.x, d.cur.y];
            if (Math.abs(b[2] - b[0]) < 0.005 || Math.abs(b[3] - b[1]) < 0.005) { setStatus("Drag to draw a box.", "warn"); draw(); return; }
            const box = [Math.min(b[0], b[2]), Math.min(b[1], b[3]), Math.max(b[0], b[2]), Math.max(b[1], b[3])];
            commit(addMark(st.sel, st.frame, "boxes", { box, label: d.label }), `${d.label ? "Keep" : "Take-away"} box added.`);
            scheduleLiveMarkPreview();
            return;
        }
        if (d.kind === "resize") {
            const after = st.sel;
            st.sel = d.base;                               // record the box as it was, then apply the resize
            commit(after, "Box resized.");
            return;
        }
        if (d.kind === "stroke") {
            const { r, soft } = strokeRadius(st.brush.size, st.brush.soft, p.width, p.height);
            commit(addMark(st.sel, st.frame, "strokes", makeStroke(d.mode, d.pts, { r, soft })),
                `${d.mode === "paint" ? "Painted" : "Erased"} a stroke (applied to the matte after segmentation).`);
            return;
        }
        if (d.kind === "lasso") {
            if (d.pts.length < 3) { setStatus("Draw a closed shape with the lasso.", "warn"); draw(); return; }
            commit(addMark(st.sel, st.frame, "strokes", makeStroke(d.mode, d.pts, { r: 0, soft: 0, closed: true })),
                `Lasso ${d.mode === "paint" ? "added" : "taken away"}.`);
            return;
        }
        if (d.kind === "pen_handle" || d.kind === "pen_handle_edit" || d.kind === "pen_move") {
            draw();
            return;
        }
        draw();
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    // L9.428: Nodes 2.0 forwards every wheel over a node to the graph (capture phase on the node layer, before this
    // canvas sees it) unless the target is inside [data-capture-wheel="true"] that holds the focus. So the frame
    // claims the wheel and takes the focus while hovered - never from a text field or another widget - and gives
    // a hover-taken focus back on leave, so graph keys work again outside the frame. Ctrl+wheel still zooms the graph.
    canvas.setAttribute("data-capture-wheel", "true");
    let hoverFocus = false;
    canvas.addEventListener("pointerenter", () => {
        const a = document.activeElement;
        if (a === canvas) return;
        const free = !a || a === document.body || a.id === "graph-canvas" || a.tagName === "CANVAS" && !a.closest(".c2cv");
        if (!free) return;
        canvas.focus({ preventScroll: true });
        hoverFocus = document.activeElement === canvas;
    });
    canvas.addEventListener("pointerdown", () => { hoverFocus = false; });   // a click keeps the focus
    canvas.addEventListener("pointerleave", () => {
        if (hoverFocus && !drag && document.activeElement === canvas) canvas.blur();
        hoverFocus = false;
    });
    canvas.addEventListener("pointerleave", () => { hover = null; st.inspect.cursor = null; if (!wiping && !drag) { updateTag(); draw(); } });
    canvas.addEventListener("dblclick", (e) => { if (st.tab === "result") { st.wipe = 1; draw(); e.stopPropagation(); } });
    canvas.addEventListener("wheel", (e) => {
        if (!st.plate) return;
        e.preventDefault();
        e.stopPropagation();
        const [bx, by] = boxXY(e);
        const { cw, ch } = boxSize();
        st.vw = zoomAt(st.vw, Math.exp(-e.deltaY * 0.0015), cw, ch, st.plate.width, st.plate.height, bx, by);
        syncInspectBar();
        updateTag();
        draw();
    }, { passive: false });
    // keys only while the frame has focus (never global: memory keybinding-choice-traps)
    canvas.addEventListener("keydown", (e) => {
        if (e.key === " " || e.code === "Space") { space = true; e.preventDefault(); e.stopPropagation(); return; }
        const ed = editKey(e);
        if (ed === "undo" || ed === "redo") { e.preventDefault(); e.stopPropagation(); undoRedo(ed); return; }
        if (ed === "fit") { e.preventDefault(); e.stopPropagation(); st.vw = fitView(); syncInspectBar(); updateTag(); draw(); return; }
        // L9.415: canvas-focused inspect shortcuts (loupe, 1:1/step zoom, Shift+channel solo, Shift+Up/Down EV)
        if (!e.ctrlKey && !e.metaKey && !e.altKey) {
            if (e.key === "l" || e.key === "L") { e.preventDefault(); e.stopPropagation(); setInspect({ loupe: !st.inspect.loupe }); return; }
            if (e.key === "1" && !e.shiftKey) { e.preventDefault(); e.stopPropagation(); toggleOneToOne(); return; }
            if (e.key === "=" || e.key === "+") { e.preventDefault(); e.stopPropagation(); stepZoomCenter(1.5); return; }
            if (e.key === "-" || e.key === "_") { e.preventDefault(); e.stopPropagation(); stepZoomCenter(1 / 1.5); return; }
            if (e.shiftKey) {
                const soloMap = { R: "r", G: "g", B: "b", A: "a", Y: "luma" };
                const kUp = String(e.key || "").toUpperCase();
                if (soloMap[kUp]) {
                    e.preventDefault(); e.stopPropagation();
                    setInspect({ solo: st.inspect.solo === soloMap[kUp] ? "rgb" : soloMap[kUp] });
                    return;
                }
                if (e.key === "ArrowUp") { e.preventDefault(); e.stopPropagation(); setInspect({ gainEv: st.inspect.gainEv + 0.5 }); return; }
                if (e.key === "ArrowDown") { e.preventDefault(); e.stopPropagation(); setInspect({ gainEv: st.inspect.gainEv - 0.5 }); return; }
                if (e.key === ")" || e.key === "0") { e.preventDefault(); e.stopPropagation(); setInspect({ gainEv: 0 }); return; }
            }
        }
        if (ed === "delete") {
            e.preventDefault();
            e.stopPropagation();
            if (pen && pen.nodes.length) {
                pen.nodes.pop();
                if (!pen.nodes.length) pen = null;
                syncPenBar();
                updateBrushInfo();
                draw();
            }
            return;
        }   // never deletes the node from here
        if (st.tool === "pen" && (e.key === "x" || e.key === "X") && !e.ctrlKey && !e.altKey && !e.metaKey) {
            e.preventDefault(); e.stopPropagation();
            const next = (pen ? pen.mode : penDefaultMode) === "erase" ? "paint" : "erase";
            penDefaultMode = next;
            if (pen) pen.mode = next;
            syncPenBar(); updateBrushInfo(); draw();
            return;
        }
        if (pen && e.key === "Enter") { e.preventDefault(); e.stopPropagation(); commitPenSpline(); syncPenBar(); updateBrushInfo(); return; }
        if (pen && e.key === "Escape") { e.preventDefault(); e.stopPropagation(); pen = null; syncPenBar(); updateBrushInfo(); setStatus("Pen spline cancelled."); draw(); return; }
        if (st.tab !== "pick" || qcMode) return;
        const t = toolKey(e);
        if (t) { e.preventDefault(); e.stopPropagation(); setTool(t); return; }
        if (st.tool === "color") {
            const ck = brushKey(e);
            if (ck) {
                e.preventDefault();
                e.stopPropagation();
                if (ck.what === "size") st.colorTol = Math.min(60, Math.max(4, st.colorTol + (ck.up ? 2 : -2)));
                else st.colorContiguous = !st.colorContiguous;
                updateBrushInfo();
                return;
            }
        }
        const bk = (st.tool === "brush" || st.tool === "erase") ? brushKey(e) : null;
        if (bk) {
            e.preventDefault();
            e.stopPropagation();
            st.brush = bk.what === "size" ? { ...st.brush, size: steppedBrushSize(st.brush.size, bk.up) }
                : { ...st.brush, soft: steppedSoft(st.brush.soft, bk.up) };
            updateBrushInfo();
            draw();
        }
    });
    canvas.addEventListener("keyup", (e) => { if (e.key === " " || e.code === "Space") { space = false; e.stopPropagation(); } });
    canvas.addEventListener("blur", () => { space = false; });

    function hoverTag(e) {
        if (st.tab !== "pick" || st.detFrame !== st.frame || !st.objects.length) return;
        const pt = platePoint(e);
        const o = pt?.inside ? hitTest(st.objects, pt.x, pt.y) : null;
        if (o) { tag.hidden = false; tag.textContent = `${o.label} #${o.id + 1} · ${Math.round(o.score * 100)}%`; }
        else updateTag();
    }

    // ── drawing ─────────────────────────────────────────────────────────────────────────────────────────────────
    const plateImgs = imageCache(IMAGE_CACHE, () => draw());
    const resultImgs = imageCache(IMAGE_CACHE * 2, () => draw());
    const tintCache = new Map();
    let checker = null;
    let loupeCanvas = null;
    let rafId = 0;

    function applyCanvasInspect(g, r, s, override = null) {
        const cfg = override || st.inspect;
        const ev = Number(cfg?.gainEv) || 0;
        const solo = cfg?.solo || "rgb";
        if (Math.abs(ev) < 1e-4 && solo === "rgb") return;
        const rx = Math.max(0, Math.floor(r.x * s));
        const ry = Math.max(0, Math.floor(r.y * s));
        const x1 = Math.min(canvas.width, Math.ceil((r.x + r.w) * s));
        const y1 = Math.min(canvas.height, Math.ceil((r.y + r.h) * s));
        const rw = x1 - rx, rh = y1 - ry;
        if (rw <= 0 || rh <= 0) return;
        try {
            const id = g.getImageData(rx, ry, rw, rh);
            applyInspectRGBA(id.data, { gainEv: ev, solo });
            g.putImageData(id, rx, ry);
        } catch (_e) { /* best effort on mock/tainted canvas */ }
    }

    function paintLoupe(g, cw, ch, r, s, T) {
        const cur = st.inspect.cursor;
        if (!cur) return;
        const LSIZE = 128;
        const SAMPLE = 32;
        const sw = Math.max(2, Math.round(SAMPLE * s));
        const sx = Math.max(0, Math.min(Math.max(0, canvas.width - sw), Math.round(cur.bx * s - sw * 0.5)));
        const sy = Math.max(0, Math.min(Math.max(0, canvas.height - sw), Math.round(cur.by * s - sw * 0.5)));
        if (!loupeCanvas) loupeCanvas = document.createElement("canvas");
        if (loupeCanvas.width !== sw || loupeCanvas.height !== sw) {
            loupeCanvas.width = sw;
            loupeCanvas.height = sw;
        }
        const lg = loupeCanvas.getContext("2d", { willReadFrequently: true });
        if (!lg) return;
        lg.clearRect(0, 0, sw, sw);
        lg.drawImage(canvas, sx, sy, sw, sw, 0, 0, sw, sw);

        let rgbTxt = "";
        try {
            const px = Math.min(sw - 1, Math.max(0, Math.round(cur.bx * s) - sx));
            const py = Math.min(sw - 1, Math.max(0, Math.round(cur.by * s) - sy));
            const d = lg.getImageData(px, py, 1, 1).data;
            rgbTxt = `RGB ${d[0]},${d[1]},${d[2]}`;
        } catch (_e) { /* ignore */ }

        const margin = 16;
        let lx = cur.bx + margin;
        let ly = cur.by + margin;
        if (lx + LSIZE + 6 > cw) lx = cur.bx - LSIZE - margin;
        if (ly + LSIZE + 22 > ch) ly = cur.by - LSIZE - 22 - margin;
        lx = Math.max(6, Math.min(cw - LSIZE - 6, Math.round(lx)));
        ly = Math.max(6, Math.min(ch - LSIZE - 22, Math.round(ly)));

        g.save();
        g.fillStyle = "rgba(6,5,10,0.92)";
        g.fillRect(lx - 1, ly - 1, LSIZE + 2, LSIZE + 20);
        g.imageSmoothingEnabled = false;
        g.drawImage(loupeCanvas, 0, 0, sw, sw, lx, ly, LSIZE, LSIZE);
        const cx = lx + LSIZE * 0.5, cy = ly + LSIZE * 0.5;
        g.strokeStyle = "rgba(255,255,255,0.75)";
        g.lineWidth = 1;
        g.beginPath();
        g.moveTo(cx - 8, cy); g.lineTo(cx - 2, cy);
        g.moveTo(cx + 2, cy); g.lineTo(cx + 8, cy);
        g.moveTo(cx, cy - 8); g.lineTo(cx, cy - 2);
        g.moveTo(cx, cy + 2); g.lineTo(cx, cy + 8);
        g.stroke();
        g.strokeStyle = T.accent;
        g.strokeRect(lx - 0.5, ly - 0.5, LSIZE + 1, LSIZE + 1);
        let coordTxt = "";
        if (st.plate && r.w > 0 && r.h > 0) {
            const ix = Math.floor(((cur.bx - r.x) / r.w) * st.plate.width);
            const iy = Math.floor(((cur.by - r.y) / r.h) * st.plate.height);
            if (ix >= 0 && ix < st.plate.width && iy >= 0 && iy < st.plate.height) coordTxt = `${ix},${iy}`;
        }
        g.fillStyle = T.ink;
        g.font = "600 11px ui-monospace,SFMono-Regular,Menlo,monospace";
        g.textBaseline = "middle";
        const info = [coordTxt, rgbTxt].filter(Boolean).join(" · ") || "4× loupe";
        g.fillText(info, lx + 4, ly + LSIZE + 10, LSIZE - 8);
        g.restore();
    }

    function draw() {
        if (rafId) return;
        rafId = requestAnimationFrame(() => { rafId = 0; paint(); });
    }

    function sizeCanvas(c) {
        const cw = Math.max(1, c.clientWidth), ch = Math.max(1, c.clientHeight);
        const s = canvasBackingScale(cw, ch);
        const W = Math.max(1, Math.round(cw * s)), H = Math.max(1, Math.round(ch * s));
        if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
        return { cw, ch, s };
    }

    function tinted(key, mask, w, h, color, alpha) {
        const k = `${key}|${color}|${alpha}`;
        let c = tintCache.get(k);
        if (!c) { c = tintCanvas(mask, w, h, color, alpha); tintCache.set(k, c); }
        return c;
    }

    function paint() {
        const { cw, ch, s } = sizeCanvas(canvas);
        const g = canvas.getContext("2d");
        const T = colours();
        g.setTransform(1, 0, 0, 1, 0, 0);
        g.fillStyle = T.sunken;
        g.fillRect(0, 0, canvas.width, canvas.height);
        paintRuler();
        if (st.live) { g.setTransform(s, 0, 0, s, 0, 0); paintLive(g, cw, ch); return; }   // L7.73
        const p = st.plate;
        if (!p) return;
        g.setTransform(s, 0, 0, s, 0, 0);
        const r = viewRect(cw, ch, p.width, p.height, st.vw);    // L9.428: pan / zoom
        if (st.tab === "result" && st.result && !(qcMode && st.peek)) paintResult(g, r, T, s);
        else if (st.tab === "result" && !st.result && !qcMode) paintPlateOnly(g, r, s);   // no render yet: plate only, the badge explains it
        else paintPick(g, r, T, s);
        if (st.inspect.loupe && st.inspect.cursor) paintLoupe(g, cw, ch, r, s, T);
    }

    function plateImageAt(index) {
        const f = nearestFrame(st.plate?.frames, index);
        const img = f ? plateImgs.get(viewUrl(api, f)) : null;
        if (img && !st.lumaInfo && (img.naturalWidth || img.width) > 0) {
            try {
                const mw = Math.min(256, img.naturalWidth || img.width);
                const mh = Math.max(1, Math.round(mw * ((img.naturalHeight || img.height) / Math.max(1, img.naturalWidth || img.width))));
                const oc = document.createElement("canvas");
                oc.width = mw; oc.height = mh;
                const og = oc.getContext("2d", { willReadFrequently: true });
                og.drawImage(img, 0, 0, mw, mh);
                st.lumaInfo = measurePlateLuma(og.getImageData(0, 0, mw, mh).data, mw, mh);
                showExposure(st.lumaInfo);
            } catch (_e) { /* best effort */ }
        }
        return img;
    }

    /** Result tab before any render: the plate dimmed, never the pick overlay (the message badge sits in a corner). */
    function paintPlateOnly(g, r, s = 1) {
        const img = plateImageAt(st.frame);
        if (!img) return;
        g.save();
        g.globalAlpha = 0.55;
        g.drawImage(img, r.x, r.y, r.w, r.h);
        g.restore();
        applyCanvasInspect(g, r, s);
    }

    const preGradeCache = new Map();
    function setPreGradePreview(patch = {}) {
        st.preGrade = { ...st.preGrade, ...patch };
        if (st.preGrade.split != null) st.preGrade.split = Math.min(1, Math.max(0, Number(st.preGrade.split) || 0));
        draw();
    }
    function preGradedCanvasFor(img, frameIdx) {
        const pg = st.preGrade;
        if (!img || !pg?.enabled || !pg.mode || pg.mode === "off") return null;
        const key = `${frameIdx}|${pg.mode}|${pg.lift}|${pg.gamma}|${pg.gain}|${pg.saturation}`;
        let c = preGradeCache.get(key);
        if (c) return c;
        const nw = img.naturalWidth || img.width || 0;
        const nh = img.naturalHeight || img.height || 0;
        if (!nw || !nh) return null;
        const sc = Math.min(1, 512 / Math.max(nw, nh));
        const w = Math.max(1, Math.round(nw * sc)), h = Math.max(1, Math.round(nh * sc));
        c = document.createElement("canvas");
        c.width = w; c.height = h;
        const cg = c.getContext("2d", { willReadFrequently: true });
        cg.drawImage(img, 0, 0, w, h);
        const id = cg.getImageData(0, 0, w, h);
        const graded = applyPreGradeRGBA(id.data, w, h, pg);
        if (!graded) return null;
        id.data.set(graded.data);
        cg.putImageData(id, 0, 0);
        if (preGradeCache.size > 16) preGradeCache.clear();
        preGradeCache.set(key, c);
        return c;
    }

    function paintPick(g, r, T, s = 1) {
        // Nuke / FrameMaskEditor pixel-crisp zoom: disable bilinear blur at >= 2x zoom so individual pixels stay razor-sharp!
        g.imageSmoothingEnabled = (st.vw?.zoom || 1) < 2.0;
        const img = plateImageAt(st.frame);
        if (img) {
            const pgCanvas = preGradedCanvasFor(img, st.frame);
            if (pgCanvas) {
                const splitX = r.x + st.preGrade.split * r.w;
                // Left side: original untouched plate
                g.drawImage(img, r.x, r.y, r.w, r.h);
                // Right side: analysis-only Pre-Key Grade copy (what SAM/matter sees)
                g.save();
                g.beginPath();
                g.rect(splitX, r.y, r.x + r.w - splitX, r.h);
                g.clip();
                g.drawImage(pgCanvas, r.x, r.y, r.w, r.h);
                g.restore();
                applyCanvasInspect(g, r, s);
                // Crisp Lone-Wolf divider + labels
                g.save();
                g.strokeStyle = T.accent;
                g.lineWidth = 1.6;
                g.setLineDash([4, 3]);
                g.beginPath();
                g.moveTo(splitX, r.y);
                g.lineTo(splitX, r.y + r.h);
                g.stroke();
                g.setLineDash([]);
                g.font = "600 11px monospace";
                const pill = (txt, px, py) => {
                    const tw = g.measureText(txt).width + 10;
                    g.fillStyle = "rgba(5,4,10,0.78)";
                    g.fillRect(px, py, tw, 15);
                    g.fillStyle = T.ink;
                    g.fillText(txt, px + 5, py + 11);
                };
                if (splitX - r.x > 68) pill("ORIGINAL", r.x + 6, r.y + r.h - 21);
                if (r.x + r.w - splitX > 96) pill("PRE-GRADE (SAM)", Math.max(splitX + 6, r.x + r.w - 112), r.y + r.h - 21);
                g.restore();
            } else {
                g.drawImage(img, r.x, r.y, r.w, r.h);
                applyCanvasInspect(g, r, s);
            }
        }
        const onDet = st.detFrame === st.frame && st.objects.length;
        const sel = st.sel;
        if (onDet) {
            const o0 = st.objects[0];
            if (sel?.subject && sel.frame === st.frame) {
                const key = `sel${st.selVer}`;
                if (!tintCache.has(`${key}|${T.accent}|0.5`)) {
                    for (const k of tintCache.keys()) if (k.startsWith("sel")) tintCache.delete(k);
                }
                const m = tintCache.has(`${key}|${T.accent}|0.5`) ? null : selectionMask(st.objects, sel, o0.w, o0.h);
                g.drawImage(tinted(key, m, o0.w, o0.h, T.accent, 0.5), r.x, r.y, r.w, r.h);
                for (const e of sel.excluded) {
                    const o = st.objects.find((x) => x.id === e.id);
                    if (o) g.drawImage(tinted(`o${o.id}`, o.mask, o.w, o.h, T.danger, 0.28), r.x, r.y, r.w, r.h);
                }
            } else if (o0?.label === "points_preview") {
                g.drawImage(tinted(`pp${st.detFrame}_${st.selVer}`, o0.mask, o0.w, o0.h, T.accent, 0.48), r.x, r.y, r.w, r.h);
            } else {
                st.objects.forEach((o, i) => {
                    g.drawImage(tinted(`o${o.id}`, o.mask, o.w, o.h, T.series[i % T.series.length], 0.38), r.x, r.y, r.w, r.h);
                });
            }
        } else if (sel?._savedHeroMask && (sel.frame | 0) === st.frame) {
            const hm = sel._savedHeroMask;
            const key = `savedHero${st.selVer}`;
            if (!tintCache.has(`${key}|${T.accent}|0.46`)) {
                for (const k of tintCache.keys()) if (k.startsWith("savedHero")) tintCache.delete(k);
                const m = decodeMaskRle(hm);
                if (m) {
                    for (const c of sel.cut || []) {
                        if (c?.region && c.region.length === m.length) {
                            for (let i = 0; i < m.length; i += 1) if (c.region[i]) m[i] = 0;
                        }
                    }
                    g.drawImage(tinted(key, m, hm.w, hm.h, T.accent, 0.46), r.x, r.y, r.w, r.h);
                }
            } else {
                g.drawImage(tinted(key, null, hm.w, hm.h, T.accent, 0.46), r.x, r.y, r.w, r.h);
            }
        }
        if (sel && (sel.frame | 0) === st.frame && (sel.subject || sel.cut?.length || sel.add?.length || sel.excluded?.length)) {
            paintMarkers(g, r, T, sel);
        }
        paintColorRegions(g, r, T);
        paintMarks(g, r, T);
    }

    /** Colour regions of Color K objects (kept apart from the Subject overlay so they never replace it). */
    function paintColorRegions(g, r, T) {
        if (!st.colorRegions.size || !st.sel?.objects) return;
        for (const o of st.sel.objects) {
            const cr = st.colorRegions.get(o.id);
            if (!cr || cr.frame !== st.frame || !cr.mask) continue;
            const col = cr.polarity === "neg" ? T.danger : (o.color || cr.color || T.accent);
            g.drawImage(tinted(`cr${o.id}_${cr.frame}`, cr.mask, cr.w, cr.h, col, 0.38), r.x, r.y, r.w, r.h);
        }
    }

    /** L9.428: the v2 marks of every object on this frame, the gesture in progress and the brush ring. */
    function paintMarks(g, r, T) {
        const X = (x) => r.x + x * r.w, Y = (y) => r.y + y * r.h;
        const sel = st.sel;
        const strokePath = (pts) => { g.beginPath(); pts.forEach((q, i) => (i ? g.lineTo(X(q[0]), Y(q[1])) : g.moveTo(X(q[0]), Y(q[1])))); };
        const short = st.plate ? Math.min(st.plate.width, st.plate.height) : 1;
        const pxPerPlate = r.w / Math.max(1, st.plate?.width || 1);
        const drawStroke = (sk, pos) => {
            const add = (sk.mode === "paint") === pos;
            const col = sk.mode === "find" ? T.accent : add ? T.ok : T.danger;
            g.save();
            if (sk.closed) {
                strokePath(sk.pts); g.closePath();
                g.globalAlpha = 0.35; g.fillStyle = col; g.fill();
                g.globalAlpha = 0.9; g.strokeStyle = col; g.lineWidth = 1.2; g.stroke();
            } else {
                strokePath(sk.pts);
                g.lineCap = g.lineJoin = "round";
                g.globalAlpha = sk.mode === "find" ? 0.8 : 0.45;
                g.strokeStyle = col;
                g.lineWidth = sk.mode === "find" ? 2 : Math.max(1, 2 * (sk.r || 0) * short * pxPerPlate);
                g.stroke();
            }
            g.restore();
        };
        if (sel?.objects) {
            sel.objects.forEach((o, oi) => {
                const m = marksOn(sel, o, st.frame);
                const pos = o.polarity !== "neg";
                const active = oi === (sel.active | 0);
                for (const sk of m.strokes || []) drawStroke(sk, pos);
                for (const b of m.boxes || []) {
                    const keep = pos ? !!b.label : false;
                    const [x0, y0, x1, y1] = b.box;
                    g.save();
                    g.strokeStyle = keep ? T.ok : T.danger;
                    g.lineWidth = active ? 2 : 1.2;
                    if (!keep) g.setLineDash([5, 3]);
                    g.strokeRect(X(x0), Y(y0), X(x1) - X(x0), Y(y1) - Y(y0));
                    g.restore();
                    if (active) {
                        g.fillStyle = T.ink;
                        for (const [hx, hy] of [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) g.fillRect(X(hx) - 3.5, Y(hy) - 3.5, 7, 7);
                    }
                }
                for (const q of m.points || []) {
                    const keep = pos ? !!q.label : false;
                    const x = X(q.x), y = Y(q.y);
                    g.beginPath(); g.arc(x, y, active ? 6 : 5, 0, Math.PI * 2);
                    g.fillStyle = keep ? T.ok : T.danger; g.fill();
                    g.lineWidth = 1.5; g.strokeStyle = T.ground; g.stroke();
                    g.beginPath(); g.moveTo(x - 3, y); g.lineTo(x + 3, y);
                    if (keep) { g.moveTo(x, y - 3); g.lineTo(x, y + 3); }
                    g.stroke();
                }
            });
        }
        const d = drag;
        if (d?.kind === "box") {
            g.save();
            g.strokeStyle = d.label ? T.ok : T.danger;
            g.setLineDash([4, 3]);
            g.lineWidth = 1.5;
            g.strokeRect(X(d.start.x), Y(d.start.y), X(d.cur.x) - X(d.start.x), Y(d.cur.y) - Y(d.start.y));
            g.restore();
        } else if (d?.kind === "stroke") {
            const { r: rr } = strokeRadius(st.brush.size, st.brush.soft, st.plate.width, st.plate.height);
            drawStroke({ mode: d.mode, r: rr, pts: d.pts }, true);
        } else if (d?.kind === "lasso" || d?.kind === "pick") {
            if (d.pts.length > 1) drawStroke({ mode: d.kind === "pick" ? "find" : d.mode, closed: d.kind === "lasso", pts: d.pts, r: 0 }, true);
        }
        if (pen && pen.frame === st.frame && pen.nodes.length) {
            const isCut = pen.mode === "erase";
            const col = isCut ? T.danger : T.accent;
            g.save();
            // Smooth cubic Bezier path preview
            g.beginPath();
            g.moveTo(X(pen.nodes[0].x), Y(pen.nodes[0].y));
            for (let i = 1; i < pen.nodes.length; i += 1) {
                const a = pen.nodes[i - 1], b = pen.nodes[i];
                g.bezierCurveTo(X(a.outX), Y(a.outY), X(b.inX), Y(b.inY), X(b.x), Y(b.y));
            }
            if (pen.nodes.length >= 3) {
                g.save();
                const last = pen.nodes[pen.nodes.length - 1], first = pen.nodes[0];
                g.bezierCurveTo(X(last.outX), Y(last.outY), X(first.inX), Y(first.inY), X(first.x), Y(first.y));
                g.closePath();
                g.fillStyle = col;
                g.globalAlpha = 0.16;
                g.fill();
                g.restore();
            }
            g.strokeStyle = col;
            g.lineWidth = 2;
            g.stroke();
            // Rubber-band preview from last anchor to cursor (exact under zoom/pan using r)
            if (hover && !drag && r.w > 0 && r.h > 0) {
                const curX = Math.max(0, Math.min(1, (hover[0] - r.x) / r.w));
                const curY = Math.max(0, Math.min(1, (hover[1] - r.y) / r.h));
                const last = pen.nodes[pen.nodes.length - 1];
                g.save();
                g.setLineDash([5, 4]);
                g.strokeStyle = col;
                g.globalAlpha = 0.8;
                g.lineWidth = 1.5;
                g.beginPath();
                g.moveTo(X(last.x), Y(last.y));
                g.bezierCurveTo(X(last.outX), Y(last.outY), X(curX), Y(curY), X(curX), Y(curY));
                g.stroke();
                // Snap-to-close ring around first anchor
                if (pen.nodes.length >= 3 && Math.hypot(X(pen.nodes[0].x) - hover[0], Y(pen.nodes[0].y) - hover[1]) <= 12) {
                    g.setLineDash([]);
                    g.lineWidth = 2;
                    g.beginPath();
                    g.arc(X(pen.nodes[0].x), Y(pen.nodes[0].y), 9, 0, Math.PI * 2);
                    g.stroke();
                }
                g.restore();
            }
            // Tangent handles & anchor squares (Photoshop Pen look)
            for (let i = 0; i < pen.nodes.length; i += 1) {
                const nd = pen.nodes[i];
                const ax = X(nd.x), ay = Y(nd.y);
                const hasIn = Math.hypot(nd.inX - nd.x, nd.inY - nd.y) > 1e-4;
                const hasOut = Math.hypot(nd.outX - nd.x, nd.outY - nd.y) > 1e-4;
                if (hasIn || hasOut) {
                    g.strokeStyle = T.ink;
                    g.globalAlpha = 0.65;
                    g.lineWidth = 1;
                    g.beginPath();
                    if (hasIn) { g.moveTo(ax, ay); g.lineTo(X(nd.inX), Y(nd.inY)); }
                    if (hasOut) { g.moveTo(ax, ay); g.lineTo(X(nd.outX), Y(nd.outY)); }
                    g.stroke();
                    g.globalAlpha = 1;
                    g.fillStyle = col;
                    if (hasIn) { g.beginPath(); g.arc(X(nd.inX), Y(nd.inY), 3, 0, Math.PI * 2); g.fill(); }
                    if (hasOut) { g.beginPath(); g.arc(X(nd.outX), Y(nd.outY), 3, 0, Math.PI * 2); g.fill(); }
                }
                g.fillStyle = i === 0 ? col : "rgb(255, 255, 255)";
                g.strokeStyle = i === 0 ? "rgb(255, 255, 255)" : col;
                g.lineWidth = 1.5;
                g.fillRect(ax - 3.5, ay - 3.5, 7, 7);
                g.strokeRect(ax - 3.5, ay - 3.5, 7, 7);
            }
            g.restore();
        }
        if ((st.tool === "brush" || st.tool === "erase") && (hover || d?.kind === "adjust")) {
            const [hx, hy] = d?.kind === "adjust" ? d.s.origin : hover;
            const outer = (st.brush.size / 2) * pxPerPlate;
            const reach = brushReach(st.brush.size, st.brush.soft / 100) * pxPerPlate;
            g.save();
            g.strokeStyle = T.ink; g.lineWidth = 1.2;
            g.beginPath(); g.arc(hx, hy, Math.max(2, outer), 0, Math.PI * 2); g.stroke();
            if (st.brush.soft > 0) {
                g.globalAlpha = 0.5; g.setLineDash([3, 3]);
                g.beginPath(); g.arc(hx, hy, Math.max(1, Math.min(outer, reach) * (1 - st.brush.soft / 200)), 0, Math.PI * 2); g.stroke();
            }
            if (d?.kind === "adjust") {
                g.setLineDash([]); g.globalAlpha = 1; g.fillStyle = T.ink; g.font = "11px sans-serif";
                g.fillText(`${st.brush.size}px · soft ${st.brush.soft}%`, hx + outer + 6, hy);
            }
            g.restore();
        }
    }

    function paintMarkers(g, r, T, sel) {
        const at = (m) => [r.x + m.x * r.w, r.y + m.y * r.h];
        const ring = (x, y, fill, rad) => {
            g.beginPath();
            g.arc(x, y, rad, 0, Math.PI * 2);
            g.fillStyle = fill;
            g.fill();
            g.lineWidth = 1.5;
            g.strokeStyle = T.ground;
            g.stroke();
        };
        const glyph = (x, y, color, kind) => {
            ring(x, y, color, 6);
            g.strokeStyle = T.ground;
            g.lineWidth = 1.6;
            g.beginPath();
            if (kind === "+") { g.moveTo(x - 3, y); g.lineTo(x + 3, y); g.moveTo(x, y - 3); g.lineTo(x, y + 3); }
            else if (kind === "-") { g.moveTo(x - 3, y); g.lineTo(x + 3, y); }
            else { g.moveTo(x - 2.5, y - 2.5); g.lineTo(x + 2.5, y + 2.5); g.moveTo(x + 2.5, y - 2.5); g.lineTo(x - 2.5, y + 2.5); }
            g.stroke();
        };
        for (const e of sel.excluded) glyph(...at(e), T.danger, "x");
        for (const a of sel.add) glyph(...at(a), T.ok, "+");
        sel.cut.forEach((c, ci) => {
            if (Array.isArray(c.box) && c.box.length === 4) {
                const [bx0, by0, bx1, by1] = c.box;
                const x0 = r.x + bx0 * r.w, y0 = r.y + by0 * r.h;
                const bw = (bx1 - bx0) * r.w, bh = (by1 - by0) * r.h;
                g.save();
                g.strokeStyle = T.warn;
                g.lineWidth = 1.25;
                g.setLineDash([4, 3]);
                g.strokeRect(x0, y0, bw, bh);
                g.setLineDash([]);
                g.font = "600 11px monospace";
                g.fillStyle = T.warn;
                g.fillText(`CUT #${ci + 1}`, x0 + 3, Math.max(r.y + 10, y0 - 3));
                g.restore();
            }
            glyph(...at(c), T.warn, "-");
        });
        if (sel.subject) {
            const [sx, sy] = at(sel.subject);
            ring(sx, sy, T.accent, 7);
            ring(sx, sy, T.ink, 2.5);
        }
    }

    function resultFrame(index) {
        const fr = st.result?.frames;
        if (!fr?.length) return null;
        const f = nearestFrame(fr, index);
        return f;
    }

    function paintResult(g, r, T, s = 1) {
        const res = st.result;
        const inRange = st.frame >= res.start && st.frame < res.start + res.count;
        const plateImg = plateImageAt(st.frame);
        if (!inRange) {
            if (plateImg) { g.globalAlpha = 0.35; g.drawImage(plateImg, r.x, r.y, r.w, r.h); g.globalAlpha = 1; applyCanvasInspect(g, r, s); }
            return;
        }
        const f = resultFrame(st.frame);
        const pImg = f ? resultImgs.get(viewUrl(api, f.plate)) : null;
        let aImg = f ? resultImgs.get(viewUrl(api, f.alpha)) : null;
        if (!pImg || !aImg) { if (plateImg) { g.drawImage(plateImg, r.x, r.y, r.w, r.h); applyCanvasInspect(g, r, s); } return; }
        // Measure & display real frame-area share of the matte on the current frame (cached per frame index)
        if (f) {
            let area = areaCache.get(f.index);
            if (area === undefined) {
                try {
                    const ad = alphaData(aImg);
                    area = alphaAreaShare(ad.data, ad.width, ad.height);
                    if (areaCache.size > 128) areaCache.clear();
                    areaCache.set(f.index, area);
                } catch (_e) { area = null; }
            }
            if (st.frameArea !== area) {
                st.frameArea = area;
                showAreaShare(area);
            }
        }
        if (st.view === "diff") { paintDiff(g, r, f, aImg, pImg); applyCanvasInspect(g, r, s); return; }   // L9.398 M3
        aImg = lookOf(f, aImg);                       // L9.428: the live grow / feather / invert look (view only)
        const alphaSolo = st.inspect.solo === "a";
        // the cut-out: plate x alpha, at proxy size
        const cut = document.createElement("canvas");
        cut.width = pImg.naturalWidth;
        cut.height = pImg.naturalHeight;
        const cg = cut.getContext("2d");
        if (st.view === "alpha" || alphaSolo) {
            cg.fillStyle = "rgb(0, 0, 0)";
            cg.fillRect(0, 0, cut.width, cut.height);
            cg.drawImage(whiteOf(aImg), 0, 0, cut.width, cut.height);
        } else if (st.view === "overlay") {
            cg.drawImage(pImg, 0, 0);
            const tint = document.createElement("canvas");
            tint.width = cut.width;
            tint.height = cut.height;
            const tg = tint.getContext("2d");
            tg.drawImage(aImg, 0, 0, cut.width, cut.height);
            tg.globalCompositeOperation = "source-in";
            tg.fillStyle = T.accent;
            tg.fillRect(0, 0, cut.width, cut.height);
            cg.globalAlpha = 0.55;
            cg.drawImage(tint, 0, 0);
            cg.globalAlpha = 1;
        } else {
            cg.drawImage(pImg, 0, 0);
            cg.globalCompositeOperation = "destination-in";
            cg.drawImage(aImg, 0, 0, cut.width, cut.height);
            cg.globalCompositeOperation = "source-over";
        }
        // ground under the cut-out
        if (!alphaSolo && (st.view === "checker" || st.view === "comp")) {
            if (st.view === "checker") {
                g.fillStyle = checkerPattern(g);
            } else {
                g.fillStyle = T.ground;
            }
            g.fillRect(r.x, r.y, r.w, r.h);
        }
        g.drawImage(cut, r.x, r.y, r.w, r.h);
        // the wipe: the plate left of the line
        if (st.wipe < 1) {
            const wx = r.x + st.wipe * r.w;
            g.save();
            g.beginPath();
            g.rect(r.x, r.y, wx - r.x, r.h);
            g.clip();
            g.drawImage(pImg, r.x, r.y, r.w, r.h);
            g.restore();
            applyCanvasInspect(g, r, s, alphaSolo ? { gainEv: st.inspect.gainEv, solo: "rgb" } : null);
            g.strokeStyle = T.ink;
            g.lineWidth = 1;
            g.beginPath();
            g.moveTo(wx, r.y);
            g.lineTo(wx, r.y + r.h);
            g.stroke();
        } else {
            applyCanvasInspect(g, r, s, alphaSolo ? { gainEv: st.inspect.gainEv, solo: "rgb" } : null);
        }
    }

    const _white = new WeakMap();
    // L9.398 M3: the matte diff against the previous shown frame; cached per frame pair
    const diffCache = new Map();
    const areaCache = new Map();
    function alphaData(img) {
        const c = document.createElement("canvas");
        c.width = img.naturalWidth;
        c.height = img.naturalHeight;
        const g2 = c.getContext("2d", { willReadFrequently: true });
        g2.drawImage(img, 0, 0);
        return g2.getImageData(0, 0, c.width, c.height);
    }
    function paintDiff(g, r, f, aImg, pImg) {
        const prev = previousSample(st.result?.frames, f);
        const pA = prev ? resultImgs.get(viewUrl(api, prev.alpha)) : null;
        g.fillStyle = colours().ground;
        g.fillRect(r.x, r.y, r.w, r.h);
        g.globalAlpha = 0.25;                              // the plate, faint, for orientation
        g.drawImage(pImg, r.x, r.y, r.w, r.h);
        g.globalAlpha = 1;
        // every branch refreshes the tag (a stale "vs frame 7" stayed on frame 0, live 2026-12-01)
        if (!prev) { st.diffNote = "first frame: nothing to compare"; updateTag(); return; }
        if (!pA) { st.diffNote = "loading the previous frame"; updateTag(); return; }
        const key = `${f.index}|${prev.index}`;
        let hit = diffCache.get(key);
        if (!hit) {
            const cur = alphaData(aImg), pre = alphaData(pA);
            const out = new ImageData(cur.width, cur.height);
            const share = matteDiff(cur.data, pre.data, out.data);
            const c = document.createElement("canvas");
            c.width = cur.width;
            c.height = cur.height;
            c.getContext("2d").putImageData(out, 0, 0);
            hit = { canvas: c, share, prev: prev.index };
            if (diffCache.size > 64) diffCache.clear();
            diffCache.set(key, hit);
        }
        g.drawImage(hit.canvas, r.x, r.y, r.w, r.h);
        const pct = (v) => `${(v * 100).toFixed(v < 0.01 ? 2 : 1)}%`;
        st.diffNote = `vs frame ${hit.prev}: +${pct(hit.share.gained)} gained, -${pct(hit.share.lost)} lost`;
        updateTag();
    }

    const lookCache = new Map();
    /** The matte with the live look applied, at <= 1024 px (a canvas whose alpha is the matte); the image itself
     *  when the look is neutral. */
    function lookOf(f, aImg) {
        const L = st.look;
        if (!L.grow && !L.feather && !L.invert) return aImg;
        const key = `${f.index}|${L.grow}|${L.feather}|${L.invert}`;
        let c = lookCache.get(key);
        if (c) return c;
        const { w, h } = proxySize(aImg.naturalWidth || aImg.width, aImg.naturalHeight || aImg.height);
        const src = document.createElement("canvas");
        src.width = w; src.height = h;
        const sg = src.getContext("2d", { willReadFrequently: true });
        sg.drawImage(aImg, 0, 0, w, h);
        const id = sg.getImageData(0, 0, w, h);
        const a = new Float32Array(w * h);
        for (let i = 0; i < a.length; i += 1) a[i] = id.data[i * 4 + 3] / 255;
        const m = lookMatte(a, w, h, L);
        for (let i = 0; i < a.length; i += 1) { id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = 255; id.data[i * 4 + 3] = Math.round(m[i] * 255); }
        sg.putImageData(id, 0, 0);
        if (lookCache.size > 24) lookCache.clear();
        lookCache.set(key, src);
        return src;
    }

    function whiteOf(aImg) {                 // the alpha PNG as white-on-transparent (its colour channels may be anything)
        let c = _white.get(aImg);
        if (c) return c;
        c = document.createElement("canvas");
        c.width = aImg.naturalWidth || aImg.width;
        c.height = aImg.naturalHeight || aImg.height;
        const g = c.getContext("2d");
        g.drawImage(aImg, 0, 0);
        g.globalCompositeOperation = "source-in";
        g.fillStyle = "rgb(255, 255, 255)";
        g.fillRect(0, 0, c.width, c.height);
        _white.set(aImg, c);
        return c;
    }

    function checkerPattern(g) {
        if (!checker) {
            checker = document.createElement("canvas");
            checker.width = checker.height = 16;
            const cg = checker.getContext("2d");
            cg.fillStyle = "rgb(107, 107, 117)";
            cg.fillRect(0, 0, 16, 16);
            cg.fillStyle = "rgb(154, 154, 166)";
            cg.fillRect(0, 0, 8, 8);
            cg.fillRect(8, 8, 8, 8);
        }
        return g.createPattern(checker, "repeat");
    }

    function paintRuler() { tl.repaint(); }

    /** L9.390: viewer-only marks on the shared timeline's ruler (ticks + playhead are the timeline's). */
    function paintRulerExtra(g, { xOf, colours: T }) {
        const res = st.result;
        if (res) {                                         // the rendered range (and the empty part of it)
            g.fillStyle = T.accent;
            g.globalAlpha = st.resultStale ? 0.25 : 0.5;
            g.fillRect(xOf(res.start), 0, Math.max(2, xOf(res.start + res.count - 1) - xOf(res.start)), 3);
            if (res.empty) {
                g.fillStyle = T.warn;
                g.fillRect(xOf(res.empty[0]), 0, Math.max(2, xOf(res.empty[1] - 1) - xOf(res.empty[0])), 3);
            }
            g.globalAlpha = 1;
        }
        for (const o of st.sel?.objects || []) {           // L9.428: keyframes (L9.429 wave 3: re-prompt the tracker)
            for (const k of Object.keys(o.keyframes || {})) {
                const x = xOf(Number(k));
                g.save();
                g.fillStyle = T.warn;
                g.strokeStyle = T.ground;
                g.lineWidth = 1.4;
                // High-contrast 9px amber diamond + top cap so KF markers stay clearly visible even under the playhead
                g.fillRect(x - 3, 0, 6, 2.5);
                g.beginPath(); g.moveTo(x, 2.5); g.lineTo(x + 4.5, 7); g.lineTo(x, 11.5); g.lineTo(x - 4.5, 7); g.closePath();
                g.fill();
                g.stroke();
                g.restore();
            }
        }
        if (hasSelection(st.sel)) {                        // the pick frame
            const x = xOf(st.sel.frame);
            g.fillStyle = T.accent;
            g.beginPath();
            g.moveTo(x - 4, 3); g.lineTo(x + 4, 3); g.lineTo(x, 9); g.closePath();
            g.fill();
        }
    }

    // ── the rest of the panel ───────────────────────────────────────────────────────────────────────────────────
    function updateTag() {
        if (st.live) { tag.hidden = false; tag.textContent = liveTagText(); return; }   // L7.73
        if (!st.plate) { tag.hidden = true; return; }
        let t = frameLabel(st.frame, st.plate.count);
        if (st.view === "diff" && st.diffNote && !(qcMode && st.peek)) t += ` · ${st.diffNote}`;   // L9.398 M3
        if (qcMode && st.peek) t += " · plate";
        else if (st.tab === "result" && st.result) {
            const res = st.result;
            if (st.frame < res.start || st.frame >= res.start + res.count) t += " · not rendered";
            else if (res.empty && st.frame >= res.empty[0] && st.frame < res.empty[1]) t += " · empty (before the pick frame)";
            if (st.resultStale) t += " · selection changed since";
        } else if (hasSelection(st.sel) && st.sel.frame !== st.frame) {
            const kfs = listKeyframes(st.sel);
            if (kfs.includes(st.frame)) t += ` · KF ${st.frame} (seed F${st.sel.frame})`;
            else if (st.keyframeMode === st.frame) t += ` · KF ${st.frame} mode (seed F${st.sel.frame})`;
            else t += ` · pick frame ${st.sel.frame}`;
        }
        const inspParts = [];
        if (st.inspect.solo !== "rgb") inspParts.push(SOLO_LABEL[st.inspect.solo] || st.inspect.solo.toUpperCase());
        if (st.inspect.gainEv !== 0) inspParts.push(`${st.inspect.gainEv > 0 ? "+" : ""}${st.inspect.gainEv.toFixed(1).replace(/\.0$/, "")} EV`);
        if (st.inspect.loupe) inspParts.push("Loupe");
        if (st.vw && Math.abs(st.vw.zoom - 1) > 0.02) inspParts.push(`${Math.round(st.vw.zoom * 100)}%`);
        if (inspParts.length) t += ` · ${inspParts.join(" · ")}`;
        tag.hidden = false;
        tag.textContent = t;
    }

    function setPill(bar, value) {
        for (const b of bar.querySelectorAll(".c2c-ui-pill")) {
            const on = b.dataset.value === value;
            b.classList.toggle("c2c-ui-pill--active", on);
            b.setAttribute("aria-pressed", on ? "true" : "false");
        }
    }

    function updateQc() {
        const p = st.plate;
        const ids = [["plate", "Plate", "The plate alone"], ["render", "Render", "The plate with this node's matte"]];
        const cur = !st.result ? "plate" : st.peek ? "plate" : "render";
        steps.replaceChildren(...ids.map(([id, label, tip], i) => {
            const state = id === cur ? "current" : (st.result ? "done" : "todo");
            const chip = el("button", `c2cv-step c2cv-step--${state}`, `${state === "done" ? "✓" : i + 1} ${label}`);
            chip.type = "button";
            chip.disabled = !st.result;
            chip.style.cursor = st.result ? "pointer" : "default";
            chip.title = tip;
            chip.setAttribute("aria-current", state === "current" ? "step" : "false");
            chip.addEventListener("click", () => stepClicked(id));
            return chip;
        }));
        const n = plateFrames();
        tl.setFrames(n, st.plate?.fps);
        tl.setFrame(st.frame);
        msg.hidden = !!p;
        if (!p) msg.textContent = opts.emptyText || "Run the workflow: the plate and this node's matte show here, with QC.";
        setPill(viewBar, st.view);
        viewBar.style.visibility = st.peek ? "hidden" : "visible";
        const res = st.result;
        const q = res?.qc;
        resultInfo.textContent = res ? `Frames ${res.start}–${res.start + res.count - 1}`
            + (res.step > 1 ? ` · every ${res.step}th shown` : "") : "";
        tl.setMarkers(qcMarkers(q));                    // L9.398 M: flagged frames on the ruler, [ ] jump
        showOverall(q, !!res);
        showColourAgreement(q, !!res);
        const rfNow = res?.frames?.length && st.frame >= res.start && st.frame < res.start + res.count ? resultFrame(st.frame) : null;
        st.frameArea = rfNow && areaCache.has(rfNow.index) ? areaCache.get(rfNow.index) : null;
        showAreaShare(st.frameArea);
        for (const [name, c] of Object.entries(qcChips)) {
            const metric = q?.[name];
            const t = q?.thresholds?.[name];
            const lvl = qcLevel(metric?.value, t);
            c.dot.className = `c2cv-dot${lvl === "n/a" ? "" : ` c2cv-dot--${lvl}`}`;
            c.label.textContent = `${QC_NAMES[name]} ${metric ? qcValueText(name, metric.value) : "n/a"}`;
            c.chip.title = metric ? qcTooltip(name, metric, t, q?.qc_side)
                + (q?.sampled_frames ? ` (measured on ${q.sampled_frames} sampled frames)` : "")
                : `${QC_NAMES[name]}: shown after a run.`;
        }
        updateTag();
        syncViewHeight();
        draw();
    }

    /** QC mode: a run's Result payload (ui "c2c_viewer" of the node) -> the plate and the matte to scrub. */
    function showResult(payload) {
        if (!payload || payload.kind !== "result" || !Array.isArray(payload.frames)) return;
        const frames = payload.frames.map((f) => ({ ...f.plate, index: f.index }));
        const aspectChanged = !st.plate || st.plate.width / st.plate.height !== payload.width / payload.height;
        const totalCount = Math.max(st.plate?.count || 0, (payload.start || 0) + (payload.count || 0));
        if (!st.plate || qcMode) {
            st.plate = { kind: "plate", count: totalCount, width: payload.width, height: payload.height,
                proxy: payload.proxy, step: payload.step, frames };
        }
        st.result = { ...payload, preview: false };
        st.resultStale = false;
        st.frameArea = null;
        plateImgs.clear();
        resultImgs.clear();
        diffCache.clear();                           // L9.398 M3: keyed by frame index
        areaCache.clear();
        st.frame = Math.min(Math.max(0, st.frame), Math.max(0, totalCount - 1));
        setStatus(`${payload.width} × ${payload.height}, ${payload.count} frame${payload.count === 1 ? "" : "s"}`
            + (payload.step > 1 ? ` (every ${payload.step}th shown)` : "") + ". Drag on the frame to wipe to the plate.", "ok");
        if (aspectChanged) opts.onLayout?.();
        notifyResult(st.result);
        update();
    }

    function update() {
        if (qcMode) { updateQc(); return; }
        const p = st.plate;
        const pick = pickStep();
        const sp = stepper({ plate: !!p, subject: hasSelection(st.sel), preview: st.previewDone, result: !!st.result,
            busy: st.busy, pickStep: pick }, previewN());
        steps.replaceChildren(...sp.steps.map((s, i) => {
            const chip = el("button", `c2cv-step c2cv-step--${s.state}`, `${s.state === "done" ? "✓" : i + 1} ${s.label}`);
            chip.type = "button";
            chip.style.cursor = st.busy ? "default" : "pointer";
            chip.disabled = st.busy;
            chip.title = STEP_TIPS[s.id] || "";
            chip.setAttribute("aria-current", s.state === "current" ? "step" : "false");
            chip.addEventListener("click", () => stepClicked(s.id));
            return chip;
        }));
        // actions: the stepper's one next action; Cancel while busy
        primaryAction = sp.action.id;
        primary.lastChild.textContent = st.busy ? "Cancel" : sp.action.label;
        primary.classList.toggle("c2c-ui-btn--danger", st.busy);
        primary.classList.toggle("c2c-ui-btn--primary", !st.busy);
        const coolingDown = !st.busy && busyEndedAt > 0 && (Date.now() - busyEndedAt < 350);
        primary.disabled = coolingDown;
        primary.title = "";
        if (sp.action.id === "find") {
            // the Find button sits next to the box: the prominent button shows what comes next, once there is a subject
            primary.lastChild.textContent = `Preview ${previewN()} frames`;
            primary.disabled = true;
            primary.title = "Find the subject (type what it is) or click it on the frame first.";
        }
        if (st.busy) { primaryAction = "wait"; primary.disabled = false; primary.lastChild.textContent = "Cancel"; }
        secondaryAction = null;
        if (!st.busy && p && sp.current === "render" && sp.action.id === "preview") secondaryAction = "full";
        else if (!st.busy && p && sp.action.id === "find") secondaryAction = null;
        else if (!st.busy && p && sp.action.id === "full") secondaryAction = "preview";
        secondary.hidden = !secondaryAction;
        if (secondaryAction === "full") secondary.lastChild.textContent = "Render full shot";
        else if (secondaryAction === "preview") secondary.lastChild.textContent = `Preview ${previewN()} again`;
        secondary.disabled = st.busy;
        nBox.value = String(previewN());
        nBox.disabled = st.busy;
        // scrubber
        const n = plateFrames();
        tl.setFrames(n, st.plate?.fps);
        tl.setFrame(st.frame);
        // find
        findRow.hidden = false;
        findBox.disabled = !p || !pick || st.busy;
        findBtn.disabled = !p || !pick || st.busy;
        scanBtn.disabled = !p || !pick || st.busy;
        clearBtn.disabled = st.busy || (!st.objects.length && !st.text);
        resetBtn.disabled = !st.sel || st.busy;
        if (document.activeElement !== findBox && !findBox.value && st.text) findBox.value = st.text;
        modelSel.disabled = st.busy || !pick;
        // message on the frame
        if (st.live) {
            msg.hidden = true;                          // L7.73: the live matte fills the frame
        } else if (!p) {
            msg.hidden = false;
            msg.textContent = "Mask + Matting viewer. Connect a plate to the image input, then press Load plate.";
        } else if (st.tab === "result" && !st.result) {
            msg.hidden = false;
            msg.textContent = "No render yet. Preview a few frames from the pick frame, then render the full shot.";
        } else {
            msg.hidden = true;
        }
        msg.classList.toggle("c2cv-msg--badge", !!p && st.tab === "result" && !st.result);
        pickTools.hidden = st.tab !== "pick";
        lookTools.hidden = st.tab !== "result";
        toolbox.style.visibility = p && pick ? "visible" : "hidden";
        chipRow.style.visibility = p && pick && st.tab === "pick" ? "visible" : "hidden";
        undoBtn.disabled = !history.canUndo || st.busy;
        redoBtn.disabled = !history.canRedo || st.busy;
        setPill(toolBar, st.tool);
        updateBrushInfo();
        updateLook();
        renderChips();
        // tools + qc
        setPill(tabBar, st.tab);
        setPill(viewBar, st.view);
        viewBar.style.visibility = st.tab === "result" ? "visible" : "hidden";
        const res = st.result;
        const q = res?.qc;
        resultInfo.textContent = res ? `${res.preview ? "Preview" : "Full shot"} ${res.start}–${res.start + res.count - 1}${st.resultStale ? " · selection changed" : ""}` : "";
        tl.setMarkers(st.tab === "result" ? qcMarkers(q) : []);   // L9.398 M: flagged frames on the ruler
        showOverall(q, st.tab === "result" && !!res);
        showColourAgreement(q, st.tab === "result" && !!res);
        const rfNow = res?.frames?.length && st.frame >= res.start && st.frame < res.start + res.count ? resultFrame(st.frame) : null;
        st.frameArea = rfNow && areaCache.has(rfNow.index) ? areaCache.get(rfNow.index) : null;
        showAreaShare(st.frameArea);
        showSeedIoU(st.seedIoU);
        showExposure(st.lumaInfo);
        for (const [name, c] of Object.entries(qcChips)) {
            const metric = q?.[name];
            const t = q?.thresholds?.[name];
            const lvl = qcLevel(metric?.value, t);
            c.dot.className = `c2cv-dot${lvl === "n/a" ? "" : ` c2cv-dot--${lvl}`}`;
            c.label.textContent = `${QC_NAMES[name]} ${metric ? qcValueText(name, metric.value) : "n/a"}`;
            c.chip.title = metric ? qcTooltip(name, metric, t, q?.qc_side) : `${QC_NAMES[name]}: shown after a render.`;
        }
        advBtn.lastChild.textContent = advancedOpen() ? "All settings ▾" : "All settings ▸";
        advLabel.textContent = st.wrapper ? `Driving the copy in subgraph ${st.wrapper}` : "";
        updateTag();
        syncViewHeight();
        draw();
    }

    // ── size, zoom, lifetime ────────────────────────────────────────────────────────────────────────────────────
    /** The frame view's height for an inner width: the plate's aspect (16:9 before a plate), clamped. */
    function viewHeight(inner) {
        const p = st.plate;
        const aspect = p ? p.width / Math.max(1, p.height) : 16 / 9;
        return Math.min(VIEW_MAX, Math.max(VIEW_MIN, Math.round(Math.max(120, inner) / aspect)));
    }
    function heightFor(width) {
        return (qcMode ? FIXED_QC : FIXED + 16) + viewHeight((width || 400) - 8 - PAD * 2 - 2);
    }
    /** The view's minimum height follows the panel's own width: Nodes 2.0 fits the node to its content, so a view
     *  that only flexed into the space shrank to VIEW_MIN there (live check 2026-10-29). */
    function syncViewHeight() {
        if (fsOverlay || root.closest?.(".c2c-ui-editor")) {
            view.style.minHeight = `${VIEW_MIN}px`;
            return;
        }   // Studio window / fullscreen: let flex-shrink keep every row below the timeline on screen
        const inner = root.clientWidth - PAD * 2 - 2;
        if (inner <= 0) return;
        const h = `${viewHeight(inner)}px`;
        if (view.style.minHeight === h) return;
        view.style.minHeight = h;
        opts.onLayout?.();                               // the node refits (a taller view must not clip the rows)
    }

    const offZoom = onZoomChange(() => draw());
    let ro = null;
    if (typeof ResizeObserver !== "undefined") {
        ro = new ResizeObserver(() => { syncViewHeight(); draw(); });
        ro.observe(view);
        ro.observe(root);
    }

    function syncFromWidget() {
        const raw = opts.getPicks?.() || "";
        const got = fromPicks(raw) || fromPicksV2(raw);
        if (got) {
            st.sel = got.sel;
            st.text = got.text;
            findBox.value = got.text;
            if (got.model) st.model = got.model;
            st.frame = got.sel.frame;
        } else {
            st.sel = null;
        }
        st.lastSel = st.sel;
        history.clear();                               // a widget change (load / paste) starts a new history
        notifySelection();
        update();
        if (!st.plate && !qcMode) setTimeout(() => { restoreCachedPlate(); }, 150);
    }

    function destroy() {
        try { setFullscreen(false); } catch (_e) { /* ignore */ }
        try { cancelAutoPreview(); } catch (_e) { /* ignore */ }
        try { runner.cancel(); } catch (_e) { /* ignore */ }
        if (coolTimer) { clearTimeout(coolTimer); coolTimer = null; }
        try { offZoom(); } catch (_e) { /* ignore */ }
        try { ro?.disconnect(); } catch (_e) { /* ignore */ }
        if (rafId) cancelAnimationFrame(rafId);
        plateImgs.clear();
        resultImgs.clear();
        diffCache.clear();                           // L9.398 M3: keyed by frame index
        areaCache.clear();
        preGradeCache.clear();
        tintCache.clear();
        loupeCanvas = null;
    }

    // ── L7.73: the live matte while the node runs ───────────────────────────────────────────────────────────────
    // mask_matting.js feeds showLive() from the "c2c.mask_matting.live" event (<= 2 per second, one proxy frame each)
    // and calls clearLive() when the node stops running; the run's normal result then shows as before. Nothing here
    // is saved. QC mode never receives it, so it behaves as before.
    let liveImg = null;
    let liveSaved = null;
    let liveText = "";
    const LIVE_STAGES = { segmentation: "Segmentation", matting: "Matting" };
    function fmtEta(sec) {
        const s = Number(sec);
        if (!Number.isFinite(s) || s < 0) return "";
        if (s < 60) return `${Math.round(s)}s`;
        const m = Math.floor(s / 60);
        return `${m}m${String(Math.round(s % 60)).padStart(2, "0")}s`;
    }
    function liveTagText() {
        const l = st.live;
        if (!l) return "";
        const pass = (l.pass_idx && l.pass_total) ? ` · P${l.pass_idx}/${l.pass_total}` : "";
        return `live · frame ${l.frame}${pass}`;
    }
    function showLive(d) {
        if (!d || typeof d !== "object") return;
        if (!st.live) liveSaved = { text: status.textContent, kind: (status.className.match(/c2cv-status--(\w+)/) || [])[1] || "" };
        const sw = Number(d.source_width) || Number(d.width) || st.live?.w || st.plate?.width || 16;
        const sh = Number(d.source_height) || Number(d.height) || st.live?.h || st.plate?.height || 9;
        st.live = {
            stage: String(d.stage || ""),
            label: String(d.label || ""),
            frame: Number(d.frame) | 0,
            done: Number(d.done) | 0,
            total: Number(d.total) | 0,
            w: sw,
            h: sh,
            // L9.587 S7 live HUD fields
            pass_idx: d.pass_idx != null ? Number(d.pass_idx) : null,
            pass_total: d.pass_total != null ? Number(d.pass_total) : null,
            model_name: d.model_name ? String(d.model_name) : "",
            device: d.device ? String(d.device) : "",
            vram_gb: typeof d.vram_gb === "number" && Number.isFinite(d.vram_gb) ? d.vram_gb : null,
            fps: typeof d.fps === "number" && Number.isFinite(d.fps) && d.fps > 0 ? d.fps : null,
            eta_sec: typeof d.eta_sec === "number" && Number.isFinite(d.eta_sec) ? d.eta_sec : null,
            cache_hit: Boolean(d.cache_hit),
        };
        if (typeof d.image === "string" && d.image.startsWith("data:image/")) {
            const img = new Image();
            img.onload = () => { if (st.live) { liveImg = img; draw(); } };
            img.src = d.image;
        }
        const l = st.live;
        const stage = LIVE_STAGES[l.stage] || l.stage || "Running";
        const parts = [];
        if (l.pass_idx && l.pass_total) parts.push(`Pass ${l.pass_idx}/${l.pass_total}`);
        parts.push(`${stage}${l.label ? ` (${l.label})` : ""}: ${l.done}/${l.total}`);
        if (l.model_name) parts.push(l.model_name);
        if (l.fps != null) parts.push(`${l.fps.toFixed(1)} fps`);
        const eta = fmtEta(l.eta_sec);
        if (eta) parts.push(`ETA ${eta}`);
        if (l.vram_gb != null) parts.push(`${l.device ? l.device + " " : ""}${l.vram_gb.toFixed(1)} GB`);
        else if (l.device) parts.push(l.device);
        if (l.cache_hit) parts.push("CACHE");
        liveText = parts.join(" · ");
        setStatus(liveText);
        msg.hidden = true;
        updateTag();
        draw();
    }
    function clearLive() {
        if (!st.live) return;
        st.live = null;
        liveImg = null;
        if (liveSaved && status.textContent === liveText) setStatus(liveSaved.text, liveSaved.kind);
        liveSaved = null;
        update();
    }
    function paintLive(g, cw, ch) {
        const l = st.live;
        const p = st.plate;
        const r = fitRect(cw, ch, p ? p.width : l.w, p ? p.height : l.h);
        g.fillStyle = "rgb(0, 0, 0)";
        g.fillRect(r.x, r.y, r.w, r.h);
        if (liveImg) g.drawImage(liveImg, r.x, r.y, r.w, r.h);
        // L9.587 S7 translucent live telemetry HUD pill in top-left of stage
        if (liveText) {
            g.save();
            g.font = "600 11px ui-monospace,SFMono-Regular,Menlo,monospace";
            const tw = Math.min(r.w - 16, g.measureText(liveText).width + 16);
            const hx = r.x + 8, hy = r.y + 8, hh = 20;
            g.beginPath();
            g.roundRect(hx, hy, tw, hh, 5);
            g.fillStyle = "rgba(8,6,16,0.84)";
            g.fill();
            g.strokeStyle = l.cache_hit ? "rgba(251, 113, 133,0.85)" : "rgba(225, 29, 72,0.42)";
            g.lineWidth = 1;
            g.stroke();
            g.fillStyle = l.cache_hit ? "rgb(255, 228, 233)" : "rgb(236, 231, 248)";
            g.textBaseline = "middle";
            g.fillText(liveText, hx + 8, hy + hh * 0.5 + 0.5, tw - 16);
            g.restore();
        }
        if (l.total > 0) {                               // progress along the bottom edge of the frame
            g.fillStyle = colours().accent;
            g.fillRect(r.x, r.y + r.h - 3, r.w * Math.min(1, l.done / l.total), 3);
        }
    }

    setStatus("");
    syncInspectBar();
    if (qcMode) update();
    else { loadModels(); syncFromWidget(); }
    return {
        root: host, panel: root, advRow, heightFor, syncFromWidget, destroy, showResult, showLive, clearLive,
        setFrame, setAnchorFrame, addKeyframeAnchor, removeKeyframeAnchor, getKeyframes, previewPointsMask,
        setPreGradePreview,
        getPreGradePreview: () => ({ ...st.preGrade }),
        setInspect,
        getInspect: () => ({ ...st.inspect }),
        setTool,
        addNegObject: (label = "") => commit(addObject(st.sel, "neg", label), "New exclude (−) object: mark it with Box, Point, Brush or Color K."),
        getExcludeEntries: () => listExcludeEntries(st.sel),
        removeExclude: (entry) => {
            if (!entry) return false;
            commit(removeExcludeEntry(st.sel, entry), `Removed exclusion: ${entry.label}.`);
            return true;
        },
        getFrame: () => st.frame,
        getFrameCount: () => plateFrames(),
        getResultMeta: () => (st.result ? { start: st.result.start, count: st.result.count, preview: !!st.result.preview } : null),
        onFrameChange: (fn) => { frameListeners.add(fn); return () => frameListeners.delete(fn); },
        onSelectionChange: (fn) => { selectionListeners.add(fn); return () => selectionListeners.delete(fn); },
        onPlateLoad: (fn) => { plateListeners.add(fn); return () => plateListeners.delete(fn); },
        onResult: (fn) => { resultListeners.add(fn); return () => resultListeners.delete(fn); },
        get live() { return !!st.live; }, get busy() { return st.busy; },
    };
}
