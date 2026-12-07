/**
 * c2c_editor/shell.mjs - the shared pop-out window of the C2C Canvas Editor (L9.462 slice 1, audit
 * docs/research/cnp_uiux_audit_neon_2026-12-06.md section 3). Vector hosts (points + boxes) in this slice.
 *
 *  - native <dialog> opened with showModal(): top layer, focus trap, ::backdrop
 *  - layout: header | options bar | [tool rail | stage | side panel] | status bar
 *  - stage = plate <canvas> (image) + mask <canvas> (reserved for raster hosts) + <svg> vector layer + HUD:
 *    hover and handle drags touch only the SVG; the plate repaints only when the view or the size changes
 *  - one Viewport (CSS px; devicePixelRatio only sizes the backing store), one SnapshotHistory, one keymap
 *  - one AbortController per open: every listener is removed on close; one ResizeObserver, disconnected on close;
 *    no timers, no idle rAF (draw on demand)
 *  - Save & close commits through the host; Cancel / Esc / backdrop click (press AND release outside) leaves the
 *    node as it was at open; removing the node closes the window
 *  - colours come only from --cu-* tokens (c2c_ui/theme.js)
 *
 * Backdrop rule idea (press and release both outside) after AusBoss js/shared/dialog_backdrop.mjs (MIT,
 * Copyright (c) 2026 ausboss); written fresh here, no code copied.
 *
 * License: Apache-2.0
 */

import { ensureStyles } from "../c2c_ui/theme.js";
import { SnapshotHistory } from "../c2c_ui/history_core.js";
import { Viewport, backingSize, clientToStage } from "./viewport_core.mjs";
import { resolveKey, TOOL_LABELS } from "./keys.mjs";
import { hitPoint, hitBox, dragBox, handlePoints, HANDLES } from "./vector_core.mjs";

const SVG_NS = "http://www.w3.org/2000/svg";
const STYLE_ID = "c2c-ed-v1";
const ALL_TOOLS = ["pick", "point", "box", "brush", "erase"];
const TOOL_GLYPH = { pick: "W", point: "P", box: "R", brush: "B", erase: "E" };
const POINT_HIT_PX = 9, HANDLE_PX = 6, MIN_BOX_PX = 4;

const CSS = `
dialog.c2c-ed { padding:0; border:1px solid var(--cu-edge-strong); border-radius:10px; background:var(--cu-panel);
  color:var(--cu-ink); width:min(96vw,1680px); height:min(92vh,1100px); max-width:none; max-height:none;
  display:grid; grid-template-rows:40px 32px minmax(0,1fr) 24px; overflow:hidden; font-family:var(--cu-font-ui); }
dialog.c2c-ed:not([open]) { display:none; }
dialog.c2c-ed::backdrop { background:color-mix(in srgb, var(--cu-ground, black) 72%, transparent); }
.c2c-ed__header, .c2c-ed__opts, .c2c-ed__status { display:flex; align-items:center; gap:8px; padding:0 10px; min-width:0; }
.c2c-ed__header { background:var(--cu-ground); border-bottom:1px solid var(--cu-edge); }
.c2c-ed__title { font-size:13px; font-weight:600; margin:0; white-space:nowrap; }
.c2c-ed__sub { color:var(--cu-ink-dim); font-size:12px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.c2c-ed__spacer { flex:1 1 auto; }
.c2c-ed__opts { background:var(--cu-sunken); border-bottom:1px solid var(--cu-edge); font-size:12px; }
.c2c-ed__status { background:var(--cu-ground); border-top:1px solid var(--cu-edge); color:var(--cu-ink-dim);
  font-size:11px; font-family:var(--cu-font-mono); }
.c2c-ed__body { display:grid; grid-template-columns:44px minmax(0,1fr) 280px; min-height:0; }
.c2c-ed__rail { display:flex; flex-direction:column; gap:4px; padding:6px 4px; background:var(--cu-sunken);
  border-right:1px solid var(--cu-edge); }
.c2c-ed__side { background:var(--cu-sunken); border-left:1px solid var(--cu-edge); overflow:auto; padding:10px;
  display:flex; flex-direction:column; gap:10px; font-size:12px; }
.c2c-ed__sect { font-size:10px; text-transform:uppercase; letter-spacing:.08em; color:var(--cu-ink-dim);
  border-bottom:1px solid var(--cu-edge); padding-bottom:3px; }
.c2c-ed button { font:inherit; color:var(--cu-ink); background:var(--cu-edge); border:1px solid transparent;
  border-radius:6px; height:26px; padding:0 10px; cursor:pointer; }
.c2c-ed button:hover:not(:disabled) { background:var(--cu-edge-strong); }
.c2c-ed button:focus-visible { outline:2px solid var(--cu-accent); outline-offset:1px; }
.c2c-ed button:disabled { opacity:.45; cursor:not-allowed; }
.c2c-ed button[aria-pressed="true"] { background:var(--cu-accent); color:var(--cu-on-accent); }
.c2c-ed button.c2c-ed__primary { background:var(--cu-accent); color:var(--cu-on-accent); font-weight:600; }
.c2c-ed__rail button { width:36px; height:36px; padding:0; font-family:var(--cu-font-mono); font-weight:600; }
.c2c-ed__stage { position:relative; overflow:hidden; background:var(--cu-ground); cursor:crosshair; touch-action:none; }
.c2c-ed__stage.is-panning { cursor:grabbing; }
.c2c-ed__stage > canvas, .c2c-ed__stage > svg { position:absolute; inset:0; width:100%; height:100%; display:block; }
.c2c-ed__plate { background:var(--cu-sunken); }
.c2c-ed__hud { position:absolute; right:8px; top:8px; padding:2px 7px; border-radius:5px; pointer-events:none;
  background:color-mix(in srgb, var(--cu-ground) 80%, transparent); color:var(--cu-ink-soft);
  font:11px var(--cu-font-mono); }
.c2c-ed__empty { position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
  color:var(--cu-ink-dim); pointer-events:none; text-align:center; padding:24px; }
.c2c-ed svg .ext { fill:none; stroke:var(--cu-edge-strong); stroke-dasharray:4 4; }
.c2c-ed svg .pt { stroke:var(--cu-ground); stroke-width:2; }
.c2c-ed svg .pos { fill:var(--cu-ok); } .c2c-ed svg .neg { fill:var(--cu-danger); }
.c2c-ed svg rect.bx { stroke-width:2; vector-effect:non-scaling-stroke; }
.c2c-ed svg rect.bx.pos { stroke:var(--cu-ok); fill:color-mix(in srgb, var(--cu-ok) 12%, transparent); }
.c2c-ed svg rect.bx.neg { stroke:var(--cu-danger); fill:color-mix(in srgb, var(--cu-danger) 12%, transparent); }
.c2c-ed svg rect.bx.off { stroke:var(--cu-ink-dim); stroke-dasharray:6 4; fill:none; }
.c2c-ed svg .is-hover { stroke:var(--cu-ink); stroke-width:3; }
.c2c-ed svg .hd { fill:var(--cu-ink); stroke:var(--cu-ground); stroke-width:1; }
.c2c-ed__list { display:flex; flex-direction:column; gap:2px; font-family:var(--cu-font-mono); font-size:11px; }
.c2c-ed__row { display:flex; align-items:center; gap:6px; padding:2px 4px; border-radius:4px; }
.c2c-ed__row.is-off { color:var(--cu-ink-dim); }
.c2c-ed__row .sw { width:8px; height:8px; border-radius:50%; flex:0 0 auto; }
.c2c-ed__row .sw.pos { background:var(--cu-ok); } .c2c-ed__row .sw.neg { background:var(--cu-danger); }
.c2c-ed__row span.t { flex:1 1 auto; }
.c2c-ed__row button { height:20px; padding:0 6px; font-size:11px; }
.c2c-ed__note { color:var(--cu-warn); font-size:11px; line-height:1.4; }
.c2c-ed__help { color:var(--cu-ink-dim); font-size:11px; line-height:1.5; }
`;

function ensureEditorStyles() {
    ensureStyles();
    if (document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID; s.textContent = CSS;
    document.head.appendChild(s);
}

const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
};
const svgEl = (tag, attrs, cls) => {
    const e = document.createElementNS(SVG_NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (cls) e.setAttribute("class", cls);
    return e;
};
const cloneModel = (m) => ({ points: m.points.map((p) => ({ ...p })), boxes: m.boxes.map((b) => b.slice()) });

/**
 * Open the editor window for one node (one window per node; a second call returns the open one).
 * @param {{node: object, title: string, subtitle?: string, tools: string[], image?: {src: any, w: number, h: number},
 *   model: {points: object[], boxes: number[][]}, boxDisabledReason?: (b: number[]) => string|null,
 *   onCommit: (model: object) => void, onCancel?: () => void, help?: string}} opts
 */
export function openCanvasEditor(opts) {
    const { node } = opts;
    if (node.__c2cEditor?.isOpen()) return node.__c2cEditor;
    ensureEditorStyles();

    const enabled = new Set(opts.tools);
    const imgW = Math.max(1, opts.image?.w | 0 || 512), imgH = Math.max(1, opts.image?.h | 0 || 512);
    const plateSrc = opts.image?.src || null;
    const model = cloneModel(opts.model);
    const history = new SnapshotHistory(120);
    const vp = new Viewport();
    const ac = new AbortController(); const sig = { signal: ac.signal };
    const prevFocus = document.activeElement;
    const disabledReason = opts.boxDisabledReason || (() => null);

    const state = { tool: opts.tools[0], sign: 1, hover: null, sel: null, drag: null, spaceHeld: false,
        fitted: false, cssW: 0, cssH: 0, dpr: 1, raf: 0, plateDirty: true, open: true, msg: "" };

    // ── DOM ───────────────────────────────────────────────────────────────────────────────────────────────────
    const dlg = el("dialog", "c2c-ui c2c-ed");
    dlg.setAttribute("aria-label", opts.title);
    dlg.tabIndex = -1;                                         // focus target when the focused control gets disabled
    const header = el("div", "c2c-ed__header");
    const title = el("h2", "c2c-ed__title", opts.title);
    const sub = el("span", "c2c-ed__sub", opts.subtitle || "");
    const undoBtn = el("button", "", "Undo"); undoBtn.title = "Undo (Ctrl+Z)";
    const redoBtn = el("button", "", "Redo"); redoBtn.title = "Redo (Ctrl+Shift+Z / Ctrl+Y)";
    const cancelBtn = el("button", "", "Cancel"); cancelBtn.title = "Close without saving: the node keeps what it had when this window opened (Esc)";
    const saveBtn = el("button", "c2c-ed__primary", "Save & close"); saveBtn.title = "Write to the node and close (Enter)";
    header.append(title, sub, el("span", "c2c-ed__spacer"), undoBtn, redoBtn, cancelBtn, saveBtn);

    const optsBar = el("div", "c2c-ed__opts");
    optsBar.setAttribute("role", "toolbar"); optsBar.setAttribute("aria-label", "Tool options");

    const body = el("div", "c2c-ed__body");
    const rail = el("div", "c2c-ed__rail");
    rail.setAttribute("role", "toolbar"); rail.setAttribute("aria-orientation", "vertical"); rail.setAttribute("aria-label", "Tools");
    const toolBtns = {};
    for (const t of ALL_TOOLS) {
        const b = el("button", "", TOOL_GLYPH[t]);
        const on = enabled.has(t);
        b.title = on ? TOOL_LABELS[t] : `${TOOL_LABELS[t]} - not available on this node`;
        b.setAttribute("aria-label", b.title);
        b.disabled = !on;
        if (on) b.addEventListener("click", () => setTool(t), sig);
        toolBtns[t] = b; rail.appendChild(b);
    }

    const stage = el("div", "c2c-ed__stage");
    const plate = el("canvas", "c2c-ed__plate");
    const mask = el("canvas", "c2c-ed__mask");          // raster hosts (brush/erase) draw here in later slices
    const svg = svgEl("svg", {}, "c2c-ed__vec");
    const hud = el("div", "c2c-ed__hud");
    stage.append(plate, mask, svg, hud);
    if (!plateSrc) stage.appendChild(el("div", "c2c-ed__empty", "No reference image yet - connect or run the image input. Points and boxes still use image pixels."));

    const side = el("div", "c2c-ed__side");
    body.append(rail, stage, side);
    const status = el("div", "c2c-ed__status");
    dlg.append(header, optsBar, body, status);
    document.body.appendChild(dlg);
    if (typeof dlg.showModal === "function") dlg.showModal(); else dlg.setAttribute("open", "");

    // ── history ───────────────────────────────────────────────────────────────────────────────────────────────
    const snap = () => JSON.stringify(model);
    const restoreSnap = (s) => { const o = JSON.parse(s); model.points = o.points; model.boxes = o.boxes; };
    const record = () => history.record(snap());
    const undo = () => { const s = history.undo(snap()); if (s != null) { restoreSnap(s); state.sel = null; changed(); } };
    const redo = () => { const s = history.redo(snap()); if (s != null) { restoreSnap(s); state.sel = null; changed(); } };

    // ── drawing (on demand) ───────────────────────────────────────────────────────────────────────────────────
    function schedule(plateToo) {
        if (plateToo) state.plateDirty = true;
        if (state.raf || !state.open) return;
        state.raf = requestAnimationFrame(() => { state.raf = 0; paint(); });
    }
    function paint() {
        if (!state.open) return;
        if (state.plateDirty) { paintPlate(); state.plateDirty = false; }
        paintVectors(); paintChrome();
    }
    function paintPlate() {
        const ctx = plate.getContext("2d");
        if (!ctx) return;
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, plate.width, plate.height);
        if (!plateSrc) return;
        ctx.setTransform(...vp.canvasTransform(state.dpr));
        ctx.imageSmoothingEnabled = vp.zoom < 2;    // crisp pixels when zoomed in
        try { ctx.drawImage(plateSrc, 0, 0, imgW, imgH); } catch (_) { /* image not decoded yet */ }
    }
    let vecEls = new Map();
    function paintVectors() {
        svg.replaceChildren();
        vecEls = new Map();
        const o = vp.imageToScreen(0, 0);
        svg.appendChild(svgEl("rect", { x: o.x, y: o.y, width: imgW * vp.zoom, height: imgH * vp.zoom }, "ext"));
        model.boxes.forEach((b, i) => {
            const a = vp.imageToScreen(b[0], b[1]), c = vp.imageToScreen(b[2], b[3]);
            const off = disabledReason(b);
            const r = svgEl("rect", { x: a.x, y: a.y, width: c.x - a.x, height: c.y - a.y },
                `bx ${b[4] === 0 ? "neg" : "pos"}${off ? " off" : ""}`);
            if (off) { const t = svgEl("title", {}); t.textContent = off; r.appendChild(t); }
            svg.appendChild(r); vecEls.set(`b${i}`, r);
            if (state.sel?.kind === "box" && state.sel.idx === i) {
                const hp = handlePoints(b);
                for (const h of HANDLES) {
                    const s = vp.imageToScreen(hp[h][0], hp[h][1]);
                    svg.appendChild(svgEl("rect", { x: s.x - HANDLE_PX / 2, y: s.y - HANDLE_PX / 2, width: HANDLE_PX, height: HANDLE_PX }, "hd"));
                }
            }
        });
        model.points.forEach((p, i) => {
            const s = vp.imageToScreen(p.x, p.y);
            const c = svgEl("circle", { cx: s.x, cy: s.y, r: 6 }, `pt ${p.label === 0 ? "neg" : "pos"}`);
            svg.appendChild(c); vecEls.set(`p${i}`, c);
        });
        applyHover();
    }
    function applyHover() {
        for (const e of vecEls.values()) e.classList?.remove("is-hover");
        const h = state.hover;
        if (h) vecEls.get(`${h.kind === "point" ? "p" : "b"}${h.idx}`)?.classList?.add("is-hover");
    }
    function paintChrome() {
        hud.textContent = `${Math.round(vp.zoom * 100)} %`;
        undoBtn.disabled = !history.canUndo; redoBtn.disabled = !history.canRedo;
        // a focused button that becomes disabled drops focus to <body> (showModal focuses Undo, the first paint then
        // disables it): keep keyboard focus in the window so Enter / Esc / typed keys never fall through to ComfyUI
        if (state.open && !dlg.contains(document.activeElement)) dlg.focus?.({ preventScroll: true });
        for (const t of ALL_TOOLS) toolBtns[t].setAttribute("aria-pressed", String(state.tool === t));
        paintStatus();
    }
    function paintStatus(cur) {
        const c = cur ? ` · ${Math.round(cur.x)}, ${Math.round(cur.y)}` : "";
        status.textContent = `${imgW} × ${imgH} px · ${Math.round(vp.zoom * 100)} %${c}${state.msg ? " · " + state.msg : ""}`;
    }
    function buildOpts() {
        optsBar.replaceChildren();
        const lab = el("span", "", state.tool === "box" ? "Boxes" : "Points");
        const pos = el("button", "", "Positive"), neg = el("button", "", "Negative");
        pos.setAttribute("aria-pressed", String(state.sign === 1)); neg.setAttribute("aria-pressed", String(state.sign === 0));
        pos.title = "Left click adds this sign (X toggles)"; neg.title = "Right click always adds negative (X toggles)";
        pos.addEventListener("click", () => { state.sign = 1; buildOpts(); }, sig);
        neg.addEventListener("click", () => { state.sign = 0; buildOpts(); }, sig);
        const clrP = el("button", "", "Clear points"), clrB = el("button", "", "Clear boxes");
        clrP.addEventListener("click", () => { if (model.points.length) { record(); model.points = []; changed(); } }, sig);
        clrB.addEventListener("click", () => { if (model.boxes.length) { record(); model.boxes = []; state.sel = null; changed(); } }, sig);
        const fit = el("button", "", "Fit"), one = el("button", "", "100 %");
        fit.title = "Fit (F)"; one.title = "100 % (1)";
        fit.addEventListener("click", () => doAction({ action: "fit" }), sig);
        one.addEventListener("click", () => doAction({ action: "actual" }), sig);
        optsBar.append(lab, pos, neg, el("span", "c2c-ed__spacer"), clrP, clrB, fit, one);
    }
    function buildSide() {
        side.replaceChildren();
        const np = model.points.filter((p) => p.label !== 0).length;
        const nb = model.boxes.filter((b) => !disabledReason(b)).length;
        side.appendChild(el("div", "c2c-ed__sect", `Points  ${np} + / ${model.points.length - np} −`));
        const pl = el("div", "c2c-ed__list");
        model.points.forEach((p, i) => pl.appendChild(row(p.label, `#${i + 1}  ${Math.round(p.x)}, ${Math.round(p.y)}`, null,
            () => { record(); model.points.splice(i, 1); changed(); }, `Delete point ${i + 1}`)));
        side.appendChild(pl);
        side.appendChild(el("div", "c2c-ed__sect", `Boxes  ${nb} saved / ${model.boxes.length}`));
        const bl = el("div", "c2c-ed__list");
        model.boxes.forEach((b, i) => bl.appendChild(row(b[4], `#${i + 1}  ${Math.round(b[0])},${Math.round(b[1])} → ${Math.round(b[2])},${Math.round(b[3])}`,
            disabledReason(b), () => { record(); model.boxes.splice(i, 1); state.sel = null; changed(); }, `Delete box ${i + 1}`)));
        side.appendChild(bl);
        if (model.boxes.some((b) => disabledReason(b))) side.appendChild(el("div", "c2c-ed__note", disabledReason(model.boxes.find((b) => disabledReason(b)))));
        if (opts.help) side.appendChild(el("div", "c2c-ed__help", opts.help));
    }
    function row(label, text, off, onDel, delLabel) {
        const r = el("div", `c2c-ed__row${off ? " is-off" : ""}`);
        if (off) r.title = off;
        const del = el("button", "", "×"); del.setAttribute("aria-label", delLabel); del.title = delLabel;
        del.addEventListener("click", onDel, sig);
        r.append(el("span", `sw ${label === 0 ? "neg" : "pos"}`), el("span", "t", text), del);
        return r;
    }
    function changed() { buildSide(); schedule(false); paintChrome(); }

    // ── view ──────────────────────────────────────────────────────────────────────────────────────────────────
    function resize() {
        const r = stage.getBoundingClientRect();
        state.cssW = r.width; state.cssH = r.height;
        state.dpr = window.devicePixelRatio || 1;
        for (const c of [plate, mask]) {
            const b = backingSize(r.width, r.height, state.dpr);
            if (c.width !== b.w) c.width = b.w;
            if (c.height !== b.h) c.height = b.h;
        }
        svg.setAttribute("viewBox", `0 0 ${r.width} ${r.height}`);
        if (!state.fitted && r.width > 0) { vp.fit(imgW, imgH, r.width, r.height); state.fitted = true; }
        state.plateDirty = true; paint();
    }

    // ── tools ─────────────────────────────────────────────────────────────────────────────────────────────────
    function setTool(t) {
        if (!enabled.has(t)) return;
        state.tool = t; state.msg = ""; buildOpts(); paintChrome();
    }
    function hitAt(sx, sy) {
        const p = vp.screenToImage(sx, sy);
        const pi = hitPoint(model.points, p.x, p.y, POINT_HIT_PX / vp.zoom);
        if (pi >= 0) return { kind: "point", idx: pi };
        const bh = hitBox(model.boxes, p.x, p.y, HANDLE_PX / vp.zoom);
        return bh ? { kind: "box", idx: bh.idx, handle: bh.handle } : null;
    }
    function deleteTarget() {
        const t = state.hover || state.sel;
        if (!t) return;
        record();
        if (t.kind === "point") model.points.splice(t.idx, 1); else model.boxes.splice(t.idx, 1);
        state.hover = null; state.sel = null; changed();
    }
    function doAction(a) {
        switch (a.action) {
            case "tool": setTool(a.tool); break;
            case "unavailable": state.msg = `${TOOL_LABELS[a.tool]} is not available on this node`; paintStatus(); break;
            case "undo": undo(); break;
            case "redo": redo(); break;
            case "delete": deleteTarget(); break;
            case "fit": vp.fit(imgW, imgH, state.cssW, state.cssH); schedule(true); break;
            case "actual": vp.actual(imgW, imgH, state.cssW, state.cssH); schedule(true); break;
            case "zoomIn": vp.zoomAt(1.25, state.cssW / 2, state.cssH / 2); schedule(true); break;
            case "zoomOut": vp.zoomAt(0.8, state.cssW / 2, state.cssH / 2); schedule(true); break;
            case "toggleSign": state.sign = state.sign ? 0 : 1; buildOpts(); break;
            case "commit": save(); break;
            case "escape": if (state.drag) cancelDrag(); else cancel(); break;
        }
    }
    function cancelDrag() {
        const d = state.drag; state.drag = null; stage.classList.remove("is-panning");
        if (d?.before != null) { restoreSnap(d.before); history.undoStack.pop(); changed(); }
    }

    // ── listeners (all on the AbortController) ────────────────────────────────────────────────────────────────
    const stopAll = (e) => e.stopPropagation();
    dlg.addEventListener("keydown", (e) => {
        e.stopPropagation();                                   // nothing typed here reaches ComfyUI's keybindings
        const onButton = e.target?.tagName === "BUTTON" && (e.code === "Enter" || e.code === "Space" || e.code === "NumpadEnter");
        if (onButton) return;                                  // native button activation
        const a = resolveKey(e, enabled);
        if (!a) return;
        e.preventDefault();
        if (a.action === "panHold") { state.spaceHeld = true; return; }
        if (e.repeat && a.action !== "zoomIn" && a.action !== "zoomOut" && a.action !== "undo" && a.action !== "redo") return;
        doAction(a);
    }, sig);
    dlg.addEventListener("keyup", (e) => { e.stopPropagation(); if (e.code === "Space") state.spaceHeld = false; }, sig);
    dlg.addEventListener("keypress", stopAll, sig);
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); doAction({ action: "escape" }); }, sig);
    const outside = (e) => {
        if (e.target !== dlg) return false;
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dlg.addEventListener("pointerdown", (e) => { pressedOutside = outside(e); e.stopPropagation(); }, sig);
    dlg.addEventListener("click", (e) => { const s = pressedOutside; pressedOutside = false; if (s && outside(e)) cancel(); }, sig);
    window.addEventListener("blur", () => { state.spaceHeld = false; if (state.drag?.kind === "pan") cancelDrag(); }, sig);
    undoBtn.addEventListener("click", undo, sig);
    redoBtn.addEventListener("click", redo, sig);
    cancelBtn.addEventListener("click", () => cancel(), sig);
    saveBtn.addEventListener("click", () => save(), sig);

    stage.addEventListener("contextmenu", (e) => e.preventDefault(), sig);
    stage.addEventListener("wheel", (e) => {
        e.preventDefault();
        const { sx, sy } = clientToStage(e, stage.getBoundingClientRect());
        vp.zoomAt(Math.exp(-(e.deltaY || 0) * 0.0015), sx, sy); schedule(true);
    }, { signal: ac.signal, passive: false });
    stage.addEventListener("pointerdown", (e) => {
        const { sx, sy } = clientToStage(e, stage.getBoundingClientRect());
        stage.setPointerCapture?.(e.pointerId);
        dlg.focus?.();
        if (e.button === 1 || state.spaceHeld) {
            e.preventDefault();
            state.drag = { kind: "pan", sx, sy, px: vp.panX, py: vp.panY }; stage.classList.add("is-panning"); return;
        }
        if (e.button !== 0 && e.button !== 2) return;
        const img = vp.screenToImage(sx, sy);
        const hit = hitAt(sx, sy);
        const before = snap();
        if (state.tool === "point") {
            if (hit?.kind === "point" && e.button === 0) {
                state.drag = { kind: "point", idx: hit.idx, sx, sy, orig: { ...model.points[hit.idx] }, before: null, moved: false };
                state.sel = { kind: "point", idx: hit.idx };
            } else {
                record();
                model.points.push({ x: img.x, y: img.y, label: e.button === 2 ? 0 : state.sign });
                const idx = model.points.length - 1;
                state.sel = { kind: "point", idx };
                state.drag = { kind: "point", idx, sx, sy, orig: { ...model.points[idx] }, before: null, moved: true, added: true };
                changed();
            }
        } else if (state.tool === "box") {
            if (hit?.kind === "box" && e.button === 0) {
                state.drag = { kind: "box", idx: hit.idx, handle: hit.handle, sx, sy, orig: model.boxes[hit.idx].slice(), before, moved: false };
                state.sel = { kind: "box", idx: hit.idx };
                schedule(false);
            } else {
                record();
                const label = e.button === 2 || e.altKey ? 0 : state.sign;
                model.boxes.push([img.x, img.y, img.x, img.y, label]);
                const idx = model.boxes.length - 1;
                state.sel = { kind: "box", idx };
                state.drag = { kind: "box", idx, handle: "se", sx, sy, orig: model.boxes[idx].slice(), before, moved: true, created: true };
            }
        }
    }, sig);
    stage.addEventListener("pointermove", (e) => {
        const { sx, sy } = clientToStage(e, stage.getBoundingClientRect());
        const d = state.drag;
        if (!d) {                                              // hover: SVG classes + status only, never the plate
            const h = hitAt(sx, sy);
            if ((h?.kind) !== (state.hover?.kind) || (h?.idx) !== (state.hover?.idx)) { state.hover = h; applyHover(); }
            paintStatus(vp.screenToImage(sx, sy));
            return;
        }
        if (d.kind === "pan") { vp.panX = d.px + sx - d.sx; vp.panY = d.py + sy - d.sy; schedule(true); return; }
        const dx = (sx - d.sx) / vp.zoom, dy = (sy - d.sy) / vp.zoom;
        if (!d.moved && Math.hypot(sx - d.sx, sy - d.sy) < 3) return;
        if (!d.moved) { d.moved = true; if (!d.created) { d.before = snap(); record(); } }
        if (d.kind === "point") { model.points[d.idx].x = d.orig.x + dx; model.points[d.idx].y = d.orig.y + dy; }
        else model.boxes[d.idx] = dragBox(d.orig, d.handle, dx, dy);
        schedule(false);
        paintStatus(vp.screenToImage(sx, sy));
    }, sig);
    const endDrag = (e) => {
        const d = state.drag; state.drag = null;
        stage.releasePointerCapture?.(e.pointerId); stage.classList.remove("is-panning");
        if (!d || d.kind === "pan") return;
        if (d.kind === "box" && d.created) {
            const b = model.boxes[d.idx];
            if (!b || (b[2] - b[0]) * vp.zoom < MIN_BOX_PX || (b[3] - b[1]) * vp.zoom < MIN_BOX_PX) {
                restoreSnap(d.before); history.undoStack.pop(); state.sel = null;   // a click, not a box
            }
        }
        changed();
    };
    stage.addEventListener("pointerup", endDrag, sig);
    stage.addEventListener("pointercancel", (e) => { if (state.drag) cancelDrag(); endDrag(e); }, sig);
    stage.addEventListener("pointerleave", () => { if (!state.drag && state.hover) { state.hover = null; applyHover(); } }, sig);

    const ro = new ResizeObserver(() => resize());
    ro.observe(stage);

    // ── close ─────────────────────────────────────────────────────────────────────────────────────────────────
    const prevRemoved = node.onRemoved;
    const onRemovedWrap = function (...args) {
        const r = prevRemoved?.apply(this, args);
        close();
        return r;
    };
    node.onRemoved = onRemovedWrap;

    function close() {
        if (!state.open) return;
        state.open = false;
        ac.abort(); ro.disconnect();
        if (state.raf) { cancelAnimationFrame(state.raf); state.raf = 0; }
        try { dlg.close?.(); } catch (_) { /* already closed */ }
        dlg.remove();
        if (node.onRemoved === onRemovedWrap) node.onRemoved = prevRemoved;
        if (node.__c2cEditor === handle) node.__c2cEditor = null;
        try { prevFocus?.focus?.(); } catch (_) { /* gone */ }
    }
    function save() {
        if (!state.open) return;
        if (state.drag) cancelDrag();
        try { opts.onCommit(cloneModel(model)); } finally { close(); }
    }
    function cancel() {
        if (!state.open) return;
        try { opts.onCancel?.(); } finally { close(); }
    }

    const handle = {
        save, cancel, close, isOpen: () => state.open,
        api: {
            get model() { return model; }, get tool() { return state.tool; }, viewport: vp, plate, stage, ro, history, resize,
            addPoint(x, y, label = 1) { record(); model.points.push({ x, y, label }); changed(); },
            addBox(b) { record(); model.boxes.push(b.slice()); changed(); },
            deleteBox(i) { record(); model.boxes.splice(i, 1); changed(); },
        },
    };
    node.__c2cEditor = handle;
    buildOpts(); buildSide(); resize(); paintChrome();
    return handle;
}
