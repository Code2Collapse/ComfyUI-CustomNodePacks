let __c2cLazyExtDef = null;
/**
 * L9.589 U2.8 — Film Grain (MEC) UI:
 * - When a `stock` look is chosen, displays `options.c2c_presets[stock]` (`amount`, `size`,
 *   `roughness`, `color`) greyed in place of the four widget controls without EVER writing into
 *   the widgets (user's custom values remain intact when switching back to custom).
 * - When `preview` is on and `ui.c2c_grain[0]` arrives, renders an interactive before/after wipe
 *   card (Wipe / Before / After / Diff + zoom/pan + values & auto readout). When `c2c_grain` is
 *   absent on a run, clears and hides the preview card.
 * - `serialize = false`, subgraph-rebind tagged, zero height impact while hidden.
 *
 * License: Apache-2.0
 */
import { api } from "../../../scripts/api.js";
import { setWidgetVisible, vueFitNodeHeight, vueNodesActive, vueSyncNodeWidgets } from "../_widget_visibility.js";
import { afterRender, rebindNode, tagDomWidget } from "../_vue_dom_rebind.js";
import { ensureStyles } from "../c2c_ui/theme.js";
import { wipeClip, wipeKey, wipePosAt, zoomAt } from "../c2c_ui/compare_core.js";
import { installPreviewRestore } from "../c2c_preview_restore.js";
import {
    GRAIN_LOOK_KNOBS,
    buildViewUrl,
    computePreviewHeight,
    extractGrainSpec,
    formatGrainReadout,
    resolveStockLook,
    shouldShowGrainPanel,
} from "./c2c_film_grain_core.mjs";

const NODE = "FilmGrainMEC";
const WIDGET_NAME = "c2c_film_grain_ui";
const STYLE_ID = "c2c-film-grain-v1";
const MARGIN = 4;

const CSS = `
.c2c-card__row.is-stock-ghost .c2c-scrub{display:none !important}
.c2c-card__row.is-stock-ghost .c2c-card__label{color:var(--cu-ink-dim,#8e7f87)}
.c2c-fg-ghost{flex:1 1 0;min-width:0;height:26px;display:flex;align-items:center;justify-content:center;
  padding:0 8px;border-radius:6px;user-select:none;cursor:default;
  background:var(--cu-sunken,#09070b);
  border:1px dashed var(--cu-edge-strong,#3d2c36);
  color:var(--cu-ink-dim,#8e7f87);font:500 11.5px/1 var(--cu-font-mono,monospace);
  font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.c2c-fg{position:relative;box-sizing:border-box;width:100%;display:flex;flex-direction:column;gap:6px;
  padding:5px 6px;border-radius:8px;user-select:none;
  background:color-mix(in srgb,var(--cu-panel,#110e14) 94%,transparent);
  border:1px solid color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 24%,var(--cu-edge,#2b2028));
  font:11px/1.3 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-ink,#f5f0f2)}
.c2c-fg *{box-sizing:border-box}
.c2c-fg [hidden]{display:none !important}
.c2c-fg__lookbar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding:3px 6px;border-radius:5px;
  background:var(--cu-sunken,#09070b);border:1px dashed var(--cu-edge-strong,#3d2c36);
  font:500 10px/1.3 var(--cu-font-mono,monospace);color:var(--cu-ink-dim,#8e7f87)}
.c2c-fg__preview{display:flex;flex-direction:column;gap:5px;min-height:0}
.c2c-fg__bar{display:flex;align-items:center;gap:4px;flex-wrap:wrap}
.c2c-fg__btn{border:1px solid var(--cu-edge-strong,#3d2c36);border-radius:4px;padding:2px 6px;margin:0;
  background:var(--cu-raised,#18131b);color:var(--cu-ink-soft,#b8abb1);cursor:pointer;
  font:600 10px/1.3 var(--cu-font-mono,monospace);white-space:nowrap;transition:border-color .12s,color .12s,background .12s}
.c2c-fg__btn:hover{color:var(--cu-ink,#f5f0f2);border-color:var(--c2c-node-stripe,var(--cu-accent,#f43f5e))}
.c2c-fg__btn[aria-pressed="true"]{color:var(--cu-on-accent,#fff);
  border-color:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 85%,transparent);
  background:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 34%,var(--cu-sunken,#09070b))}
.c2c-fg__btn--zoom{margin-left:auto}
.c2c-fg__stage{position:relative;width:100%;height:190px;border-radius:6px;overflow:hidden;
  background:var(--cu-ground,#060508);border:1px solid var(--cu-edge,#2b2028);touch-action:none}
.c2c-fg__layer{position:absolute;inset:0;transform-origin:0 0}
.c2c-fg__img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none;display:block}
.c2c-fg__divider{position:absolute;top:0;bottom:0;width:2px;margin-left:-1px;z-index:3;cursor:ew-resize;
  background:var(--c2c-node-stripe,var(--cu-accent,#f43f5e));opacity:.92}
.c2c-fg__divider:focus{outline:none}
.c2c-fg__divider:focus-visible{opacity:1;box-shadow:0 0 0 2px var(--cu-ink,#f5f0f2)}
.c2c-fg__divider::after{content:"";position:absolute;left:50%;top:50%;width:14px;height:14px;
  margin:-7px 0 0 -7px;border-radius:50%;background:var(--c2c-node-stripe,var(--cu-accent,#f43f5e));
  box-shadow:0 0 0 2px var(--cu-ground,#060508)}
.c2c-fg__tag{position:absolute;bottom:5px;z-index:4;padding:1px 5px;border-radius:3px;pointer-events:none;
  background:color-mix(in srgb,var(--cu-ground,#060508) 78%,transparent);
  border:1px solid var(--cu-edge,#2b2028);color:var(--cu-ink,#f5f0f2);
  font:600 9.5px/1.3 var(--cu-font-mono,monospace);opacity:.9}
.c2c-fg__tag--a{left:5px}
.c2c-fg__tag--b{right:5px}
.c2c-fg__readout{display:flex;flex-direction:column;gap:3px;font:500 10px/1.3 var(--cu-font-mono,monospace);
  color:var(--cu-ink-soft,#b8abb1)}
.c2c-fg__rline{display:flex;flex-wrap:wrap;align-items:center;gap:4px}
.c2c-fg__chip{padding:1px 5px;border-radius:4px;background:var(--cu-sunken,#09070b);
  border:1px solid var(--cu-edge,#2b2028);color:var(--cu-ink-dim,#8e7f87);font-size:9.5px;white-space:nowrap}
.c2c-fg__auto{font:500 10px/1.3 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-ok,#52c48c);
  white-space:normal;overflow-wrap:anywhere}
.c2c-fg__auto.is-warn{color:var(--cu-warn,#d4a65a)}
`;

function ensureGrainStyles() {
    ensureStyles();
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = CSS;
    document.head.appendChild(s);
}

const findWidget = (node, name) => (node?.widgets || []).find((w) => w?.name === name) || null;

function findCardCtl(entryEl) {
    if (!entryEl) return null;
    if (typeof entryEl.querySelector === "function") {
        const hit = entryEl.querySelector(".c2c-card__ctl");
        if (hit) return hit;
    }
    return Array.from(entryEl.children || []).find((c) => c?.classList?.contains?.("c2c-card__ctl")) || null;
}

function findGhostEl(ctl) {
    if (!ctl) return null;
    if (typeof ctl.querySelector === "function") {
        const hit = ctl.querySelector(".c2c-fg-ghost");
        if (hit) return hit;
    }
    return Array.from(ctl.children || []).find((c) => c?.classList?.contains?.("c2c-fg-ghost")) || null;
}

function clearCardLookGhosts(node) {
    const entries = node?.__c2cCard?.entries;
    if (!Array.isArray(entries)) return;
    for (const e of entries) {
        if (!GRAIN_LOOK_KNOBS.includes(e?.name)) continue;
        e.element?.classList?.remove?.("is-stock-ghost");
        const g = findGhostEl(findCardCtl(e.element));
        if (g) g.remove();
    }
}

function fitNode(node) {
    try {
        if (vueNodesActive()) {
            vueSyncNodeWidgets(node);
            vueFitNodeHeight(node);
            return;
        }
        const sz = node.computeSize?.();
        if (Array.isArray(sz) && node.size?.length >= 2) {
            node.setSize([Math.max(node.size[0], sz[0]), sz[1]]);
        }
        node.setDirtyCanvas?.(true, true);
    } catch (_e) { /* cosmetic */ }
}

function placePanelWidget(node, widget) {
    try {
        const arr = node.widgets;
        if (!Array.isArray(arr)) return;
        const cur = arr.indexOf(widget);
        if (cur < 0) return;
        let lastSaved = -1;
        arr.forEach((x, i) => {
            if (x !== widget && x.serialize !== false && x.options?.serialize !== false) lastSaved = i;
        });
        const cardIdx = arr.findIndex((x) => x?.name === "c2c_widget_card");
        const secIdx = arr.findIndex((x) => x?.name === "_c2c_layout_sections");
        const target = Math.max(lastSaved + 1, cardIdx >= 0 ? cardIdx + 1 : 0, secIdx >= 0 ? secIdx + 1 : 0);
        if (cur === target) return;
        arr.splice(cur, 1);
        const adjusted = cur < target ? target - 1 : target;
        arr.splice(Math.max(lastSaved + 1, Math.min(arr.length, adjusted)), 0, widget);
    } catch (_e) { /* order is cosmetic */ }
}

export function attachFilmGrain(node, nodeData) {
    if (!node || node.__c2cFilmGrain) return node?.__c2cFilmGrain || null;
    const spec = extractGrainSpec(nodeData ?? node.constructor?.nodeData);
    if (!spec) return null;

    ensureGrainStyles();
    node.hideOutputImages = true;

    const root = document.createElement("div");
    root.className = "c2c-fg";
    root.setAttribute("role", "group");
    root.setAttribute("aria-label", "Film grain look and preview");

    const lookBar = document.createElement("div");
    lookBar.className = "c2c-fg__lookbar";
    lookBar.hidden = true;

    const previewBox = document.createElement("div");
    previewBox.className = "c2c-fg__preview";
    previewBox.hidden = true;

    const bar = document.createElement("div");
    bar.className = "c2c-fg__bar";
    const modes = [
        ["wipe", "Wipe"],
        ["before", "Before"],
        ["after", "After"],
        ["diff", "Diff ×4"],
    ];
    const modeButtons = new Map();
    for (const [m, label] of modes) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-fg__btn";
        b.dataset.grainMode = m;
        b.textContent = label;
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            state.mode = m;
            paintPreview();
        });
        modeButtons.set(m, b);
        bar.appendChild(b);
    }
    const zoomBtn = document.createElement("button");
    zoomBtn.type = "button";
    zoomBtn.className = "c2c-fg__btn c2c-fg__btn--zoom";
    zoomBtn.textContent = "Fit";
    zoomBtn.title = "Toggle 1× Fit / 2× zoom (wheel zooms, double-click resets)";
    zoomBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    zoomBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (state.zoom > 1.01) {
            state.zoom = 1;
            state.tx = 0;
            state.ty = 0;
        } else {
            const r = stage.getBoundingClientRect?.() || { width: 300, height: 190 };
            state.zoom = 2;
            state.tx = -(r.width || 300) * 0.5;
            state.ty = -(r.height || 190) * 0.5;
        }
        paintPreview();
    });
    bar.appendChild(zoomBtn);

    const stage = document.createElement("div");
    stage.className = "c2c-fg__stage";
    const layer = document.createElement("div");
    layer.className = "c2c-fg__layer";
    const beforeImg = document.createElement("img");
    beforeImg.className = "c2c-fg__img c2c-fg__img-before";
    beforeImg.alt = "Before grain";
    const afterImg = document.createElement("img");
    afterImg.className = "c2c-fg__img c2c-fg__img-after";
    afterImg.alt = "After grain";
    layer.append(beforeImg, afterImg);

    const divider = document.createElement("div");
    divider.className = "c2c-fg__divider";
    divider.tabIndex = 0;
    divider.setAttribute("role", "separator");
    divider.setAttribute("aria-label", "Before / After grain wipe divider");
    divider.setAttribute("aria-orientation", "vertical");
    divider.setAttribute("aria-valuemin", "0");
    divider.setAttribute("aria-valuemax", "100");

    const tagA = document.createElement("span");
    tagA.className = "c2c-fg__tag c2c-fg__tag--a";
    tagA.textContent = "Before";
    const tagB = document.createElement("span");
    tagB.className = "c2c-fg__tag c2c-fg__tag--b";
    tagB.textContent = "After";
    stage.append(layer, divider, tagA, tagB);

    const readout = document.createElement("div");
    readout.className = "c2c-fg__readout";
    previewBox.append(bar, stage, readout);
    root.append(lookBar, previewBox);

    const state = {
        node,
        spec,
        root,
        widget: null,
        preview: null,
        readout: null,
        mode: "wipe",
        pos: 0.5,
        zoom: 1,
        tx: 0,
        ty: 0,
        aspectRatio: 16 / 9,
        visible: false,
        lastHeight: 0,
        pending: false,
        beforeImg,
        afterImg,
        divider,
        stage,
        lookBar,
        previewBox,
    };

    const paintPreview = () => {
        for (const [m, b] of modeButtons) b.setAttribute("aria-pressed", String(m === state.mode));
        zoomBtn.textContent = state.zoom > 1.01 ? `${state.zoom.toFixed(1)}×` : "Fit";
        const isWipe = state.mode === "wipe";
        const isDiff = state.mode === "diff";
        beforeImg.hidden = state.mode === "after";
        afterImg.hidden = state.mode === "before";
        afterImg.style.clipPath = isWipe ? wipeClip("vertical", state.pos) : "none";
        afterImg.style.mixBlendMode = isDiff ? "difference" : "normal";
        layer.style.filter = isDiff ? "brightness(4)" : "none";
        layer.style.transform = `translate(${state.tx}px, ${state.ty}px) scale(${state.zoom})`;
        divider.hidden = !isWipe;
        divider.style.left = `${(state.pos * 100).toFixed(2)}%`;
        divider.setAttribute("aria-valuenow", String(Math.round(state.pos * 100)));
        tagA.hidden = state.mode === "after" || isDiff;
        tagB.hidden = state.mode === "before" || isDiff;
    };

    // Wipe + zoom/pan interactions
    let dragMode = null;
    let panStart = null;
    const setWipeFromClientX = (clientX) => {
        const r = stage.getBoundingClientRect?.();
        if (!r || !(r.width > 0)) return;
        state.pos = wipePosAt("vertical", (clientX - r.left) / r.width, 0.5);
        paintPreview();
    };
    divider.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        dragMode = "wipe";
        try { divider.setPointerCapture?.(e.pointerId); } catch (_e) { /* synthetic */ }
    });
    divider.addEventListener("pointermove", (e) => {
        if (dragMode !== "wipe") return;
        setWipeFromClientX(e.clientX);
    });
    divider.addEventListener("pointerup", () => { dragMode = null; });
    divider.addEventListener("pointercancel", () => { dragMode = null; });
    divider.addEventListener("keydown", (e) => {
        const next = wipeKey("vertical", state.pos, e.key, e.shiftKey);
        if (next === null) return;
        e.preventDefault();
        e.stopPropagation();
        state.pos = next;
        paintPreview();
    });
    stage.addEventListener("pointerdown", (e) => {
        if (e.target === divider) return;
        e.stopPropagation();
        if (e.button === 1 || (e.button === 0 && state.zoom > 1.01 && state.mode !== "wipe")) {
            e.preventDefault();
            dragMode = "pan";
            panStart = { x: e.clientX - state.tx, y: e.clientY - state.ty };
            try { stage.setPointerCapture?.(e.pointerId); } catch (_e) { /* synthetic */ }
            return;
        }
        if (e.button === 0 && state.mode === "wipe") {
            e.preventDefault();
            dragMode = "wipe";
            setWipeFromClientX(e.clientX);
            try { stage.setPointerCapture?.(e.pointerId); } catch (_e) { /* synthetic */ }
        }
    });
    stage.addEventListener("pointermove", (e) => {
        if (dragMode === "wipe") setWipeFromClientX(e.clientX);
        else if (dragMode === "pan" && panStart) {
            state.tx = e.clientX - panStart.x;
            state.ty = e.clientY - panStart.y;
            paintPreview();
        }
    });
    stage.addEventListener("pointerup", () => { dragMode = null; panStart = null; });
    stage.addEventListener("pointercancel", () => { dragMode = null; panStart = null; });
    stage.addEventListener("wheel", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const r = stage.getBoundingClientRect?.() || { left: 0, top: 0 };
        Object.assign(state, zoomAt(state, e.clientX - r.left, e.clientY - r.top, e.deltaY));
        paintPreview();
    }, { passive: false });
    stage.addEventListener("dblclick", (e) => {
        e.stopPropagation();
        state.zoom = 1;
        state.tx = 0;
        state.ty = 0;
        paintPreview();
    });

    const onImgLoad = () => {
        const w = beforeImg.naturalWidth || afterImg.naturalWidth || 0;
        const h = beforeImg.naturalHeight || afterImg.naturalHeight || 0;
        if (w > 0 && h > 0) {
            const nextRatio = w / h;
            if (Math.abs(nextRatio - state.aspectRatio) > 0.05) {
                state.aspectRatio = nextRatio;
                sync({ fit: true });
            }
        }
    };
    beforeImg.addEventListener("load", onImgLoad);
    afterImg.addEventListener("load", onImgLoad);

    const syncCardLookGhosts = (look) => {
        const card = node.__c2cCard;
        if (!card || card.disposed || !Array.isArray(card.entries)) return;
        for (const entry of card.entries) {
            if (!GRAIN_LOOK_KNOBS.includes(entry?.name) || !entry.element) continue;
            const ctl = findCardCtl(entry.element);
            if (!ctl) continue;
            const existing = findGhostEl(ctl);
            if (!look) {
                entry.element.classList?.remove?.("is-stock-ghost");
                if (existing) existing.remove();
                continue;
            }
            entry.element.classList?.add?.("is-stock-ghost");
            const ghost = existing || document.createElement("div");
            ghost.className = "c2c-fg-ghost";
            ghost.dataset.grainGhost = entry.name;
            ghost.setAttribute("aria-disabled", "true");
            ghost.textContent = look.display[entry.name];
            const ownW = findWidget(node, entry.name);
            const ownVal = ownW ? ownW.value : spec.defaults[entry.name];
            ghost.title = `Set by look "${look.stock}": ${entry.name} = ${look.display[entry.name]}.\n`
                + `Your custom value (${ownVal}) is untouched — switch Stock back to "${spec.customStock}" to edit.`;
            if (!existing) ctl.appendChild(ghost);
        }
    };

    const renderReadout = (info) => {
        readout.replaceChildren?.();
        if (!readout.replaceChildren) readout.children.length = 0;
        if (!info) {
            readout.title = "";
            return;
        }
        readout.title = info.tooltip || "";
        const line = document.createElement("div");
        line.className = "c2c-fg__rline";
        if (info.summary) {
            const s = document.createElement("span");
            s.textContent = info.summary;
            line.appendChild(s);
        }
        for (const t of info.tags || []) {
            const chip = document.createElement("span");
            chip.className = "c2c-fg__chip";
            chip.textContent = t;
            line.appendChild(chip);
        }
        readout.appendChild(line);
        if (info.autoNote) {
            const autoEl = document.createElement("div");
            autoEl.className = info.autoWarn ? "c2c-fg__auto is-warn" : "c2c-fg__auto";
            autoEl.textContent = info.autoNote;
            readout.appendChild(autoEl);
        }
    };

    const panelHeight = (width) => {
        const hasCard = Boolean(node.__c2cCard && !node.__c2cCard.disposed);
        const stockW = findWidget(node, "stock");
        const strengthW = findWidget(node, "stock_strength");
        const look = resolveStockLook(stockW?.value, strengthW?.value, spec);
        const plan = shouldShowGrainPanel({
            hasPreview: Boolean(state.preview),
            hasStockLook: Boolean(look),
            hasCard,
        });
        const h = computePreviewHeight({
            width: Math.max(260, Number(width || node.size?.[0] || 300)),
            aspectRatio: state.aspectRatio,
            showPreview: plan.showPreview,
            showLookBar: plan.showLookBar,
            hasAutoNote: Boolean(state.readout?.autoNote),
        });
        if (plan.showPreview) {
            const innerW = Math.max(220, Number(width || node.size?.[0] || 300) - 20);
            const safeAspect = Math.max(0.5, Math.min(3.0, Number(state.aspectRatio) || 16 / 9));
            const stageH = Math.max(150, Math.min(280, Math.round(innerW / safeAspect)));
            stage.style.height = `${stageH}px`;
        }
        return h;
    };

    const widget = node.addDOMWidget(WIDGET_NAME, "div", root, {
        serialize: false,
        hideOnZoom: false,
        margin: MARGIN,
        getMinHeight: () => (state.visible ? panelHeight(node.size?.[0]) + 2 * MARGIN : 0),
        getMaxHeight: () => (state.visible ? panelHeight(node.size?.[0]) + 2 * MARGIN : 0),
    });
    widget.serialize = false;
    if (widget.options) widget.options.serialize = false;
    widget.computeLayoutSize = undefined;
    widget.computeSize = (w) => {
        if (!state.visible) return [0, -4];
        const W = Math.max(260, Number(w || node.size?.[0] || 300));
        return [W, panelHeight(W) + 2 * MARGIN];
    };
    tagDomWidget(widget);
    placePanelWidget(node, widget);
    state.widget = widget;

    const sync = ({ fit = true } = {}) => {
        state.pending = false;
        const stockW = findWidget(node, "stock");
        const strengthW = findWidget(node, "stock_strength");
        const look = resolveStockLook(stockW?.value, strengthW?.value, spec);
        const hasCard = Boolean(node.__c2cCard && !node.__c2cCard.disposed);
        syncCardLookGhosts(look);

        const plan = shouldShowGrainPanel({
            hasPreview: Boolean(state.preview),
            hasStockLook: Boolean(look),
            hasCard,
        });

        lookBar.hidden = !plan.showLookBar;
        if (plan.showLookBar && look) {
            lookBar.textContent = `Look · Amt ${look.display.amount} · Size ${look.display.size} · Rough ${look.display.roughness} · Color ${look.display.color}`;
            lookBar.title = `Greyed values from look "${look.stock}" (custom widgets untouched).`;
        }

        previewBox.hidden = !plan.showPreview;
        if (plan.showPreview) {
            paintPreview();
            renderReadout(state.readout);
        }

        const prevVisible = state.visible;
        const prevHeight = state.lastHeight;
        state.visible = plan.visible;
        setWidgetVisible(widget, plan.visible);
        const nextHeight = plan.visible ? panelHeight(node.size?.[0]) : 0;
        state.lastHeight = nextHeight;

        if (fit && (prevVisible !== plan.visible || (plan.visible && Math.abs(nextHeight - prevHeight) >= 2))) {
            fitNode(node);
        }
    };

    const scheduleSync = (fit = true) => {
        if (state.pending) return;
        state.pending = true;
        queueMicrotask(() => {
            if (!state.pending) return;
            sync({ fit });
        });
    };

    const hookedWidgets = [];
    for (const name of ["stock", "stock_strength", "preview"]) {
        const w = findWidget(node, name);
        if (!w || w.__c2cFgHooked) continue;
        w.__c2cFgHooked = true;
        const prev = w.callback;
        const wrapped = function (...a) {
            const r = prev?.apply(this, a);
            scheduleSync(true);
            return r;
        };
        w.callback = wrapped;
        hookedWidgets.push({ w, prev, wrapped });
    }

    const prevRelayout = node.__c2cOnRelayout;
    const relayoutWrapped = () => {
        try { prevRelayout?.(); } catch (_e) { /* ignore */ }
        sync({ fit: false });
    };
    node.__c2cOnRelayout = relayoutWrapped;

    state.sync = sync;
    state.scheduleSync = scheduleSync;
    state.paintPreview = paintPreview;
    state.onExecuted = (output) => {
        const list = output?.c2c_grain;
        const card = Array.isArray(list) && list.length ? list[0] : null;
        if (!card) {
            state.preview = null;
            state.readout = null;
            beforeImg.removeAttribute?.("src");
            afterImg.removeAttribute?.("src");
            beforeImg.src = "";
            afterImg.src = "";
            sync({ fit: true });
            return;
        }
        state.preview = card;
        state.readout = formatGrainReadout(card);
        const urlFn = (p) => (typeof api?.apiURL === "function" ? api.apiURL(p) : p);
        const bUrl = buildViewUrl(card.before, urlFn);
        const aUrl = buildViewUrl(card.after, urlFn);
        beforeImg.src = bUrl || "";
        afterImg.src = aUrl || "";
        sync({ fit: true });
    };
    state.onConfigure = () => {
        queueMicrotask(() => sync({ fit: false }));
    };
    state.onAdded = () => {
        afterRender(() => rebindNode(node));
        scheduleSync(false);
    };
    state.dispose = () => {
        state.pending = false;
        clearCardLookGhosts(node);
        for (const { w, prev, wrapped } of hookedWidgets) {
            if (w.callback === wrapped) w.callback = prev;
            delete w.__c2cFgHooked;
        }
        hookedWidgets.length = 0;
        if (node.__c2cOnRelayout === relayoutWrapped) {
            node.__c2cOnRelayout = prevRelayout;
        }
        try {
            if (widget && node.widgets?.includes(widget) && typeof node.removeWidget === "function") {
                node.removeWidget(widget);
            } else if (widget) {
                const idx = node.widgets?.indexOf(widget) ?? -1;
                if (idx >= 0) node.widgets.splice(idx, 1);
                widget.onRemove?.();
            }
        } catch (_e) { /* node mid-removal */ }
        try { root.remove?.(); } catch (_e) { /* ignore */ }
        node.__c2cFilmGrain = undefined;
    };

    node.__c2cFilmGrain = state;
    sync({ fit: false });
    return state;
}

(__c2cLazyExtDef = {
    name: "C2C.FilmGrainUI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE) return;
        installPreviewRestore(nodeType, { hideCore: true, type: NODE });
        const P = nodeType.prototype;
        const wrap = (key, fn) => {
            const orig = P[key];
            P[key] = function (...a) {
                const r = orig?.apply(this, a);
                try { fn.apply(this, a); } catch (e) { console.warn("[C2C.FilmGrainUI]", key, e); }
                return r;
            };
        };
        wrap("onNodeCreated", function () { attachFilmGrain(this, nodeData); });
        wrap("onConfigure", function () { (this.__c2cFilmGrain || attachFilmGrain(this, nodeData))?.onConfigure(); });
        wrap("onAdded", function () { (this.__c2cFilmGrain || attachFilmGrain(this, nodeData))?.onAdded(); });
        wrap("onExecuted", function (output) { (this.__c2cFilmGrain || attachFilmGrain(this, nodeData))?.onExecuted(output); });
        wrap("onRemoved", function () { this.__c2cFilmGrain?.dispose(); });
    },
});
export const extensionDef = __c2cLazyExtDef;
