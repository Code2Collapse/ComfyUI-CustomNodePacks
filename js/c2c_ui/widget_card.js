/**
 * c2c_ui/widget_card.js — the C2C widget card (L9.423 / L9.426, Phase 0.2 of the Nightcall Crimson UI plan).
 *
 * One compact DOM panel stands in for a node's classic widget rows. The standard widgets stay the SINGLE source of
 * truth: each card row mirrors one hidden widget, writes `widget.value` and runs the widget's own callback, so
 * save / load, undo, API prompts, widget-to-input links and every other extension keep working through the widget.
 * The card widget itself is display-only (`serialize = false` on the widget AND its options), placed after the
 * node's last saved widget, so widgets_values positions never move (fe 1.53 restore-by-position, L9.102).
 *
 * Rows: numbers -> scrub control (drag, Shift fine, double-click to type a value or a sum, steppers, fill track in
 * the pack accent, unit suffix); short combos -> segmented pill; long combos -> select; booleans -> off | on pill;
 * one-line strings -> a value you double-click to edit (Enter commits, Esc cancels). Row options:
 *   { widget, kind: "hidden" }                 managed + hidden with no row (another panel on the node edits it)
 *   { widget, label?, unit?, kind?, when?(values, node), hint?, title?, step?, snap?, slider?, labels?{value: text} }
 *   { section: "Caption" }                       a small uppercase caption with a hairline
 *   { group: "more", label: "More" }             a disclosure; later rows (or rows with group: "more") fold under it
 * A row also hides when the node's one visibility owner does not want its widget (`widget.__c2cWanted === false`,
 * set by CNP js/_widget_visibility.js setWidgetVisible while a card manages the widget) - one owner per node.
 * A row whose widget is driven by a link dims and says so. While a link is dragged, each row takes the drop for its
 * widget, and every hidden widget reports its row's y, so the socket sits on the row (both renderers draw it there).
 *
 * PORTED FROM: ComfyUI-AusBoss js/shared/widget_card.mjs mountWidgetCard + js/shared/widget_visibility.mjs
 * hideWidget/showWidget + js/shared/panel_layout.mjs pinVuePanelHeight (MIT, Copyright (c) 2026 ausboss,
 * LICENSE-AUSBOSS.txt). Adapted to C2C tokens (--cu-*), double-click editing, owner-driven visibility, hints, the
 * "More · n" count, the resize rules of c2c_ui (no per-frame loop: every update is event-driven).
 *
 * License: Apache-2.0 (adaptation).
 */
import {
    CARD_PAD, GROUP_HEIGHT, HINT_HEIGHT, ROW_GAP, ROW_HEIGHT, SECTION_HEIGHT, WRAPPER_INSET, WRAPPER_TOP,
    cardHeight, commitEdit, commitWidgetValue, comboValues, groupCount, isControl, isFloatWidget, isHeader, isSection,
    normaliseRows, rowKind, rowTops, controlWidth, scrubSteps, shortHint, socketMap, stepDecimals, visibleRows, widgetTooltip,
    prettyLabel,
} from "./widget_card_core.js";
import { ensureStyles } from "./theme.js";
import { keepKeyInField, makeScrubInput } from "./scrub_input.js";

export const CARD_WIDGET = "c2c_widget_card";
const STYLE_ID = "c2c-ui-widget-card-v1";

const CSS = `
.dom-widget:has(> .c2c-card){pointer-events:none !important;user-select:none}
.c2c-card{position:relative;box-sizing:border-box;width:calc(100% - 9px);margin-left:9px;display:flex;flex-direction:column;gap:${ROW_GAP}px;
  padding:${CARD_PAD + 1}px 8px;overflow:hidden;border-radius:8px;user-select:none;
  background:linear-gradient(180deg,color-mix(in srgb,var(--cu-sunken) 92%,#000) 0%,var(--cu-sunken) 100%);
  border:1px solid color-mix(in srgb,var(--cu-edge) 78%,transparent);
  box-shadow:inset 0 1px 0 color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 38%,transparent),inset 0 2px 10px rgba(0,0,0,.32);
  font:12px/1.3 var(--cu-font-ui);color:var(--cu-ink-soft);--cw-accent:var(--c2c-node-stripe,var(--cu-accent));pointer-events:none}
.c2c-card *{box-sizing:border-box}
.c2c-card__row{display:grid;grid-template-columns:minmax(68px,36%) 1fr;align-items:center;column-gap:8px;
  height:${ROW_HEIGHT}px;padding:0 3px;margin:0;border-radius:5px;flex:none;pointer-events:auto;
  transition:background .12s ease}
.c2c-card__row:hover{background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 7%,transparent)}
.c2c-card__row:hover .c2c-card__label{color:var(--cu-ink)}
.c2c-card__row.has-hint{height:${ROW_HEIGHT + HINT_HEIGHT}px;grid-template-rows:${ROW_HEIGHT}px ${HINT_HEIGHT}px}
.c2c-card__row[hidden],.c2c-card__section[hidden],.c2c-card__group[hidden]{display:none}
.c2c-card__label{overflow:hidden;white-space:nowrap;text-overflow:ellipsis;color:var(--cu-ink-soft);font-size:11px;
  font-weight:500;letter-spacing:.01em;user-select:none;cursor:default;transition:color .12s ease}
.c2c-card__hint{grid-column:1 / -1;font-size:10px;line-height:${HINT_HEIGHT}px;color:var(--cu-ink-dim);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-style:italic}
.c2c-card__ctl{display:flex;align-items:center;gap:6px;min-width:0;height:${ROW_HEIGHT}px}
.c2c-card__row.is-linked .c2c-card__ctl{opacity:.45;pointer-events:none}
.c2c-card__row.is-linked .c2c-card__label::after{content:" ← wired";color:var(--cw-accent);font-size:10px}
.c2c-card__section{height:${SECTION_HEIGHT}px;flex:none;display:flex;align-items:flex-end;gap:8px;
  color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 72%,var(--cu-ink-dim));
  font:600 9.5px/1 var(--cu-font-mono);letter-spacing:.1em;text-transform:uppercase;user-select:none}
.c2c-card__section::after{content:"";flex:1;height:1px;margin-bottom:4px;
  background:linear-gradient(90deg,color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 40%,var(--cu-edge)),transparent)}
.c2c-card__group{height:${GROUP_HEIGHT}px;flex:none;display:flex;align-items:center;gap:6px;padding:0 7px;margin-top:2px;
  border:1px solid color-mix(in srgb,var(--cu-edge) 60%,transparent);border-radius:5px;
  background:color-mix(in srgb,var(--cu-raised) 55%,transparent);color:var(--cu-ink-soft);
  font:600 10px/1 var(--cu-font-mono);letter-spacing:.08em;text-transform:uppercase;cursor:pointer;
  text-align:left;pointer-events:auto;transition:border-color .12s ease,background .12s ease,color .12s ease}
.c2c-card__group:hover{color:var(--cu-ink);border-color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 55%,var(--cu-edge));
  background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 10%,var(--cu-raised))}
.c2c-card__group .glyph{display:inline-block;width:10px;color:var(--cw-accent,var(--cu-accent));transition:transform .14s ease}
.c2c-card__group[aria-expanded="true"] .glyph{transform:rotate(90deg)}
.c2c-card__group .count{margin-left:auto;padding:1px 5px;border-radius:9px;font-variant-numeric:tabular-nums;font-size:9.5px;
  background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 16%,transparent);color:var(--cu-ink-soft)}
.c2c-card button:focus-visible,.c2c-card select:focus-visible,.c2c-card input:focus-visible{outline:2px solid var(--cw-accent);
  outline-offset:1px}
.c2c-scrub{position:relative;display:flex;flex:1 1 0;min-width:0;height:22px;border:1px solid var(--cu-edge);
  border-radius:5px;background:var(--cu-ground);overflow:hidden;color:var(--cu-ink);
  box-shadow:inset 0 1px 2px rgba(0,0,0,.45);
  font:500 11.5px var(--cu-font-mono);font-variant-numeric:tabular-nums;transition:border-color .12s ease}
.c2c-scrub:hover{border-color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 52%,var(--cu-edge))}
.c2c-scrub:focus-within{border-color:var(--cw-accent,var(--cu-accent));box-shadow:0 0 0 1px color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 35%,transparent)}
.c2c-scrub.is-invalid{border-color:var(--cu-danger)}
.c2c-scrub__fill{position:absolute;left:0;top:0;bottom:0;pointer-events:none;
  background:linear-gradient(90deg,color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 16%,transparent),
    color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 36%,transparent));
  border-right:1.5px solid color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 85%,transparent)}
.c2c-scrub>.c2c-scrub__input{position:relative;flex:1 1 auto;min-width:0;width:100%;height:100%;border:0;padding:0 5px;
  margin:0;background:transparent;color:inherit;text-align:center;cursor:ew-resize;user-select:none;font:inherit;
  outline:none;border-radius:0}
.c2c-scrub.is-editing>.c2c-scrub__input{cursor:text;user-select:text;background:var(--cu-sunken)}
.c2c-scrub.is-editing>.c2c-scrub__fill{display:none}
.c2c-scrub>.c2c-scrub__unit{position:relative;flex:none;align-self:center;padding:0 4px 0 1px;color:var(--cu-ink-dim);
  font:600 9.5px var(--cu-font-ui);letter-spacing:.04em;user-select:none;pointer-events:none}
.c2c-scrub>.c2c-scrub__step{position:relative;flex:none;width:15px;display:flex;flex-direction:column;
  border-left:1px solid var(--cu-edge);background:color-mix(in srgb,var(--cu-raised) 80%,transparent)}
.c2c-scrub>.c2c-scrub__step>button{flex:1 1 0;min-height:0;border:0;background:transparent;color:var(--cu-ink-soft);
  cursor:pointer;padding:0;margin:0;display:grid;place-items:center;border-radius:0;transition:color .1s,background .1s}
.c2c-scrub>.c2c-scrub__step>button:hover{color:var(--cw-accent,var(--cu-accent));background:var(--cu-panel)}
.c2c-card__seg{display:grid;grid-auto-flow:column;grid-auto-columns:1fr;width:100%;height:22px;padding:2px;gap:2px;
  border:1px solid var(--cu-edge);border-radius:5px;background:var(--cu-ground);box-shadow:inset 0 1px 2px rgba(0,0,0,.4)}
.c2c-card__seg button{min-width:0;border:0;border-radius:3px;padding:0 4px;background:transparent;
  color:var(--cu-ink-soft);font:600 10.5px/1 var(--cu-font-ui);cursor:pointer;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis;transition:background .12s,color .12s,box-shadow .12s}
.c2c-card__seg button:hover{color:var(--cu-ink);background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 14%,transparent)}
.c2c-card__seg button[aria-checked="true"]{background:var(--cw-accent,var(--cu-accent));color:var(--cu-on-accent);
  box-shadow:0 1px 4px color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 45%,transparent)}
.c2c-card__select{width:100%;height:22px;padding:0 22px 0 7px;border:1px solid var(--cu-edge);border-radius:5px;
  background:var(--cu-ground);color:var(--cu-ink);font:500 11.5px var(--cu-font-ui);cursor:pointer;min-width:0;
  box-shadow:inset 0 1px 2px rgba(0,0,0,.4);text-overflow:ellipsis;appearance:none;-webkit-appearance:none;
  background-image:linear-gradient(45deg,transparent 50%,var(--cu-ink-soft) 50%),linear-gradient(135deg,var(--cu-ink-soft) 50%,transparent 50%);
  background-position:calc(100% - 12px) 9px,calc(100% - 8px) 9px;background-size:4px 4px;background-repeat:no-repeat;
  transition:border-color .12s ease}
.c2c-card__select:hover{border-color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 52%,var(--cu-edge))}
.c2c-card__select option{background:var(--cu-panel);color:var(--cu-ink)}
.c2c-card__text{width:100%;height:22px;padding:0 7px;border:1px solid var(--cu-edge);border-radius:5px;
  background:var(--cu-ground);color:var(--cu-ink);font:11.5px var(--cu-font-mono);min-width:0;cursor:default;
  box-shadow:inset 0 1px 2px rgba(0,0,0,.4);text-overflow:ellipsis;transition:border-color .12s ease}
.c2c-card__text:hover{border-color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 45%,var(--cu-edge))}
.c2c-card__text[readonly]{user-select:none}
.c2c-card__text:not([readonly]){cursor:text;border-color:var(--cw-accent,var(--cu-accent));background:var(--cu-sunken)}
.c2c-card__text::placeholder{color:var(--cu-ink-dim);font-style:italic}
.c2c-card__corner{position:absolute;top:2px;right:4px;pointer-events:auto}
.c2c-card__live{display:flex;align-items:center;gap:6px;margin-top:2px;padding:2px 6px;border-radius:4px;
  background:color-mix(in srgb,var(--cu-ground) 85%,transparent);border:1px solid color-mix(in srgb,var(--cu-edge) 50%,transparent);
  font:600 9.5px/1.2 var(--cu-font-mono);color:var(--cu-ink-dim);letter-spacing:.03em;pointer-events:none}
.c2c-card__live[hidden]{display:none}
.c2c-card__live-dot{width:6px;height:6px;border-radius:50%;flex:none;background:var(--cw-accent,var(--cu-accent))}
.c2c-card__live.is-ok .c2c-card__live-dot{background:#7fe0ab}
.c2c-card__live.is-err .c2c-card__live-dot{background:#ff2a4b}
.c2c-card__live.is-run .c2c-card__live-dot{background:var(--cw-accent,var(--cu-accent));box-shadow:0 0 6px var(--cw-accent,var(--cu-accent))}
.c2c-card__live-bar{flex:1;height:3px;border-radius:2px;background:color-mix(in srgb,var(--cu-edge) 60%,transparent);overflow:hidden}
.c2c-card__live-fill{height:100%;width:0%;background:var(--cw-accent,var(--cu-accent));transition:width .12s linear}
.c2c-sections-bar{gap:4px !important;padding:4px 6px !important;border-radius:7px;
  background:color-mix(in srgb,var(--cu-sunken,#0d0d14) 88%,transparent);
  border:1px solid color-mix(in srgb,var(--cu-edge,#2b2c3d) 65%,transparent);
  font:600 10px/1.3 var(--cu-font-mono,monospace) !important;letter-spacing:.03em}
.c2c-sections-bar .c2c-section-chip{border-radius:5px !important;padding:2px 7px !important;
  border:1px solid color-mix(in srgb,var(--cu-edge,#2b2c3d) 85%,transparent) !important;
  background:color-mix(in srgb,var(--cu-raised,#161724) 80%,transparent) !important;
  color:var(--cu-ink-soft,#b8bbd4) !important;transition:border-color .12s ease,background .12s ease,color .12s ease}
.c2c-sections-bar .c2c-section-chip:hover{color:var(--cu-ink,#f2f3fb) !important;
  border-color:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#ff2a4b)) 55%,var(--cu-edge,#2b2c3d)) !important;
  background:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#ff2a4b)) 14%,var(--cu-raised,#161724)) !important}
.c2c-sections-bar .c2c-section-chip[aria-expanded="true"]{
  color:var(--cu-ink,#f6f7ff) !important;
  border-color:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#ff2a4b)) 75%,transparent) !important;
  background:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#ff2a4b)) 26%,var(--cu-sunken,#0d0d14)) !important;
  box-shadow:0 0 8px color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#ff2a4b)) 25%,transparent)}
`;

export function ensureCardStyles() {
    ensureStyles();                                          // tokens and fonts: a graph can hold a card and no other C2C panel
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const el = document.createElement("style");
    el.id = STYLE_ID;
    el.textContent = CSS;
    document.head.appendChild(el);
}

/** True when `name` is an accessor somewhere on the object's prototype chain (not an own property). */
function protoAccessor(obj, name) {
    for (let p = Object.getPrototypeOf(obj); p; p = Object.getPrototypeOf(p)) {
        const d = Object.getOwnPropertyDescriptor(p, name);
        if (d) return !!(d.get || d.set);
    }
    return false;
}

// ── hide / show a standard widget (both renderers) ─────────────────────────────────────────────────────────────────
const STASH = "__c2cCardStash";

/** Collapse a widget to no space in classic LiteGraph and hide it in Nodes 2.0; the value and socket stay. */
export function hideWidget(w) {
    if (!w) return false;
    if (w[STASH]) { if (w.options) w.options.hidden = true; return false; }
    let options = w.options ?? {};
    w[STASH] = {
        computeSize: w.computeSize, computeLayoutSize: w.computeLayoutSize, draw: w.draw,
        own: Object.fromEntries(["computeSize", "computeLayoutSize", "draw"].map((k) => [k, Object.prototype.hasOwnProperty.call(w, k)])),
        hidden: w.hidden, optionsHidden: options.hidden,
    };
    w.hidden = true;
    options.hidden = true;
    // fe 1.53+ BaseWidget keeps options in a reactive store behind a prototype accessor whose setter already carries
    // `hidden` over (and Nodes 2.0 reads that store): never shadow it. Older plain widgets get an own accessor that
    // re-applies the flag when the frontend swaps the options object (restore, control_after_generate).
    if (!protoAccessor(w, "options")) {
        try {
            Object.defineProperty(w, "options", {
                configurable: true, enumerable: true,
                get: () => options,
                set: (next) => { options = next ?? {}; options.hidden = true; },
            });
            w[STASH].ownOptions = true;
        } catch (_e) { w.options = options; }
    }
    w.computeSize = () => [0, -4];
    w.computeLayoutSize = () => ({ minWidth: 0, minHeight: 0 });
    w.draw = () => {};
    if (w.element) w.element.style.display = "none";
    return true;
}

export function showWidget(w) {
    const s = w?.[STASH];
    if (!s) return false;
    for (const k of ["computeSize", "computeLayoutSize", "draw"]) {
        if (!s.own[k]) delete w[k]; else w[k] = s[k];
    }
    if (s.ownOptions) {
        const options = w.options;
        try { delete w.options; } catch (_e) { /* not configurable */ }
        w.options = options;
    }
    if (w.options) { if (s.optionsHidden === undefined) delete w.options.hidden; else w.options.hidden = s.optionsHidden; }
    w.hidden = s.hidden;
    if (w.element) w.element.style.display = "";
    w[STASH] = undefined;
    return true;
}

// ── helpers ────────────────────────────────────────────────────────────────────────────────────────────────────────
const el = (tag, cls = "", text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
};
const findWidget = (node, name) => node.widgets?.find((w) => w?.name === name) ?? null;
const widgetSlotIndex = (node, name) => (node.inputs ? node.inputs.findIndex((i) => i?.widget?.name === name || i?.__c2cOrigWidget?.name === name) : -1);
const widgetSlot = (node, name) => { const idx = widgetSlotIndex(node, name); return idx >= 0 ? node.inputs[idx] : null; };
const isLinked = (node, name) => {
    const idx = widgetSlotIndex(node, name);
    if (idx < 0) return false;
    const s = node.inputs[idx];
    if (!s || s.link == null) return false;
    if (typeof node.getInputLink === "function" && node.getInputLink(idx)) return true;
    const L = node.graph?.links;
    if (L) {
        const l = typeof L.get === "function" ? L.get(s.link) : L[s.link];
        if (l) return true;
    }
    return true;
};
/** True when `name` on `node` is wired to its enclosing Subgraph's inputNode (-10) (promoted widget).
 *  Promoted widgets must NOT be marked hidden in ComfyUI's widget store, or the outer SubgraphNode hides them. */
function isPromotedToSubgraph(node, name) {
    const g = node?.graph;
    if (!g) return false;
    const slot = widgetSlot(node, name);
    if (!slot || slot.link == null) return false;
    const L = g.links;
    const link = L ? (typeof L.get === "function" ? L.get(slot.link) : L[slot.link]) : null;
    if (!link) return false;
    const inputId = g.inputNode?.id ?? -10;
    return link.origin_id === inputId || link.origin_id === -10;
}
const isVue = () => {
    try { return globalThis.app?.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled") === true || !!globalThis.LiteGraph?.vueNodesMode; }
    catch (_e) { return false; }
};
/** Tell core's change tracker a gesture finished (one undo step). */
export function markChanged() {
    try { globalThis.app?.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.(); } catch (_e) { /* ignore */ }
    try { globalThis.app?.graph?.setDirtyCanvas?.(true, true); } catch (_e) { /* ignore */ }
}

/**
 * Mount a card on `node`. Returns the card state { element, widget, refresh(), dispose(), rows } or null when no
 * row found its widget. Options:
 *   rows        row list (see header); `normaliseRows` gives every row its group
 *   minWidth    node width floor while the card is on (default 280)
 *   accent      pack colour for fills / focus ("#b494ff"); default the node's Nodes 2.0 stripe or the C2C accent
 *   corner      an element placed in the card's top-right corner (a "?" button)
 *   fit(node)   called after the card's height changed (Nodes 2.0: the owner's fit-to-content); classic default:
 *               the node keeps its extra height and moves by the change, never below its computed floor
 *   nodeData    the definition, for tooltips (default node.constructor.nodeData)
 */
export function mountWidgetCard(node, { rows, minWidth = 280, accent = "", corner = null, fit = null, nodeData = null } = {}) {
    if (!node || node.__c2cCard) return node?.__c2cCard ?? null;
    ensureCardStyles();
    const def = nodeData ?? node.constructor?.nodeData ?? {};
    const list = normaliseRows(rows).filter((r) => !isControl(r) || findWidget(node, r.widget));
    if (!list.some(isControl)) return null;

    const root = el("div", "c2c-card c2c-ui-card");
    root.setAttribute("role", "group");
    root.setAttribute("aria-label", `${node.title || def.display_name || "Node"} settings`);
    if (accent) root.style.setProperty("--cw-accent", accent);
    const state = { node, element: root, rows: list, entries: [], height: 0, widget: null, disposed: false,
        managed: [], socketed: [], queued: false };
    node.__c2cCard = state;

    const values = () => Object.fromEntries((node.widgets ?? []).map((w) => [w.name, w.value]));
    const PROP = "c2c_card_open";
    const groupOpen = (g) => Array.isArray(node.properties?.[PROP]) && node.properties[PROP].includes(g);
    const setGroupOpen = (g, open) => {
        node.properties ??= {};
        const s = new Set(Array.isArray(node.properties[PROP]) ? node.properties[PROP] : []);
        if (open) s.add(g); else s.delete(g);
        node.properties[PROP] = [...s];
        refresh();
    };
    const setWidget = (name, value, settle = true) => {
        const w = findWidget(node, name);
        if (!w || w.value === value) return;
        commitWidgetValue(node, w, value, globalThis.app?.canvas);
        node.setDirtyCanvas?.(true, true);
        if (settle) markChanged();
    };

    // ── builders: each returns sync(values) ──
    const buildScrub = (row, w, into) => {
        const isFloat = isFloatWidget(w);
        const s = scrubSteps(w.options, isFloat, row.unit === "px");
        const step = row.step ?? s.step;
        const ctl = makeScrubInput({
            value: Number(w.value) || 0, min: Number(w.options?.min ?? -Infinity), max: Number(w.options?.max ?? Infinity),
            step, fineStep: s.fineStep, decimals: row.decimals ?? s.decimals, isFloat,
            minDecimals: isFloat ? Math.min(row.decimals ?? s.decimals, Math.max(1, stepDecimals(step))) : null,
            unit: row.unit || "", label: row.label, title: row.title ?? widgetTooltip(def, row.widget, w),
            snap: !!row.snap, slider: row.slider !== false,
            onChange: (v) => setWidget(row.widget, isFloat ? v : Math.round(v), false),
            onSettle: markChanged,
        });
        into.append(ctl.root);
        state.editors.set(row.widget, () => ctl.edit());
        return (vals) => ctl.set(Number(vals[row.widget]) || 0);
    };
    const buildSegment = (row, w, into, bool = false) => {
        const seg = el("div", "c2c-card__seg");
        seg.setAttribute("role", "radiogroup");
        seg.setAttribute("aria-label", row.label);
        const buttons = new Map();
        let built = [];
        const add = (v) => {
            const label = bool ? (v ? (row.onText ?? "on") : (row.offText ?? "off")) : (row.labels?.[v] ?? String(v));
            const b = el("button", "", label);
            b.type = "button";
            b.setAttribute("role", "radio");
            b.title = row.titles?.[v] ?? String(label);
            b.addEventListener("pointerdown", (e) => e.stopPropagation());
            b.addEventListener("click", (e) => { e.stopPropagation(); setWidget(row.widget, v); });
            seg.append(b);
            buttons.set(v, b);
        };
        const build = () => {
            seg.textContent = ""; buttons.clear();
            built = bool ? [false, true] : comboValues(w);
            built.forEach(add);
        };
        build();
        // arrow keys move inside a radiogroup
        seg.addEventListener("keydown", (e) => {
            keepKeyInField(e);
            if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
            const vals = [...buttons.keys()];
            const i = vals.indexOf(bool ? !!w.value : w.value);
            const n = vals[(i + (e.key === "ArrowRight" ? 1 : -1) + vals.length) % vals.length];
            setWidget(row.widget, n);
            buttons.get(n)?.focus();
            e.preventDefault();
        });
        into.append(seg);
        return (vals) => {
            if (!bool) {
                const now = comboValues(w);
                if (now.length !== built.length || now.some((v, i) => v !== built[i])) build();
            }
            const cur = bool ? !!vals[row.widget] : vals[row.widget];
            if (!bool && typeof cur === "string" && cur !== "" && !buttons.has(cur)) add(cur);
            for (const [v, b] of buttons) {
                const on = v === cur;
                b.setAttribute("aria-checked", String(on));
                b.tabIndex = on ? 0 : -1;
            }
        };
    };
    const buildSelect = (row, w, into) => {
        const sel = el("select", "c2c-card__select");
        sel.title = row.title ?? widgetTooltip(def, row.widget, w);
        sel.setAttribute("aria-label", row.label);
        let shown = null;
        const fill = (cur) => {
            const opts = comboValues(w);
            const listed = opts.includes(cur) || cur === undefined || cur === "" ? opts : [...opts, cur];
            const key = listed.join("\u0001");
            if (key !== shown) {
                shown = key;
                sel.textContent = "";
                for (const v of listed) { const o = el("option", "", row.labels?.[v] ?? String(v)); o.value = String(v); sel.append(o); }
            }
            sel.value = String(cur ?? "");
            sel.title = `${String(cur ?? "")}\n${row.title ?? widgetTooltip(def, row.widget, w)}`.trim();
        };
        sel.addEventListener("pointerdown", (e) => e.stopPropagation());
        sel.addEventListener("keydown", keepKeyInField);
        sel.addEventListener("change", () => {
            const opts = comboValues(w);
            const hit = opts.find((v) => String(v) === sel.value);
            setWidget(row.widget, hit !== undefined ? hit : sel.value);
        });
        into.append(sel);
        return (vals) => fill(vals[row.widget]);
    };
    const buildText = (row, w, into) => {
        const input = el("input", "c2c-card__text");
        input.type = "text";
        input.readOnly = true;
        input.spellcheck = false;
        input.placeholder = row.placeholder ?? "double-click to type";
        input.setAttribute("aria-label", row.label);
        input.title = `${row.title ?? widgetTooltip(def, row.widget, w)}\nDouble-click to edit · Enter commits · Esc cancels`.trim();
        let before = "";
        const begin = () => {
            if (!input.readOnly) return;
            before = String(findWidget(node, row.widget)?.value ?? "");
            input.readOnly = false; input.focus(); input.select();
        };
        const end = (accept) => {
            if (input.readOnly) return;
            input.readOnly = true;
            const r = commitEdit(input.value, { kind: "text", current: before });
            if (accept && r.changed) setWidget(row.widget, r.value);
            else input.value = before;
        };
        input.addEventListener("pointerdown", (e) => { e.stopPropagation(); });
        input.addEventListener("dblclick", (e) => { e.preventDefault(); e.stopPropagation(); begin(); });
        input.addEventListener("blur", () => end(true));
        input.addEventListener("keydown", (e) => {
            keepKeyInField(e);
            if (input.readOnly) { if (e.key === "Enter" || e.key === "F2") { e.preventDefault(); begin(); } return; }
            if (e.key === "Enter") { e.preventDefault(); end(true); }
            else if (e.key === "Escape") { e.preventDefault(); end(false); }
        });
        into.append(input);
        state.editors.set(row.widget, begin);
        return (vals) => { if (input.readOnly) input.value = String(vals[row.widget] ?? ""); };
    };
    state.editors = new Map();

    // ── build rows ──
    for (const row of list) {
        if (isSection(row)) {
            const s = el("div", "c2c-card__section", row.section);
            state.entries.push({ row, element: s, syncs: [] });
            root.append(s);
            continue;
        }
        if (isHeader(row)) {
            const h = el("button", "c2c-card__group");
            h.type = "button";
            h.title = row.title ?? "Show / hide the secondary settings";
            const glyph = el("span", "glyph", "▸");
            const count = el("span", "count", "");
            h.append(glyph, el("span", "", row.label ?? "More"), count);
            h.addEventListener("pointerdown", (e) => e.stopPropagation());
            h.addEventListener("click", (e) => { e.stopPropagation(); setGroupOpen(row.group, !groupOpen(row.group)); });
            state.entries.push({ row, element: h, header: true, count, syncs: [] });
            root.append(h);
            continue;
        }
        const w = findWidget(node, row.widget);
        // the widget's real type: an owner may already have set type = "hidden" (CNP setWidgetVisible)
        w.__c2cCardType = w.__mec_origType ?? w.type;
        const kind = rowKind(row, w, controlWidth(Math.max(minWidth, Number(node.size?.[0]) || 0)));
        if (kind === "skip") continue;
        // D3: a widget hidden ONLY because its input socket is currently linked must remain wanted when unwired
        const alreadyHidden = !isLinked(node, w.name) && (w.__mec_hidden === true || w.hidden === true || String(w.type || "").includes("hidden"));
        const syncManagedHide = (mw) => {
            if (!mw) return;
            if (isPromotedToSubgraph(node, mw.name)) {
                showWidget(mw);
                if ("__mec_origType" in mw && mw.__mec_origType !== undefined) {
                    mw.type = mw.__mec_origType;
                    delete mw.__mec_origType;
                }
                mw.hidden = false;
                if (mw.options) mw.options.hidden = false;
            } else {
                hideWidget(mw);
            }
        };
        if (kind === "hidden") {
            // another panel on the node owns this control (e.g. the lerp panel's curve chips): the widget stays
            // the saved value, hidden under the card, its socket on the card's top edge
            if (w.__c2cWanted === undefined) w.__c2cWanted = !alreadyHidden;
            syncManagedHide(w);
            w.__c2cCard = state;
            state.managed.push(w);
            continue;
        }
        // the owner's verdict before the card took the widget over (it may already be hidden)
        if (w.__c2cWanted === undefined) w.__c2cWanted = !alreadyHidden;
        syncManagedHide(w);
        w.__c2cCard = state;
        state.managed.push(w);
        const line = el("div", "c2c-card__row");
        const label = el("span", "c2c-card__label", (w.label && w.label !== row.widget) ? w.label : (row.label ?? prettyLabel(row.widget)));
        const tip = row.title ?? widgetTooltip(def, row.widget, w);
        label.title = tip ? `${tip}\n(double-click to edit)` : "double-click to edit";
        label.addEventListener("dblclick", (e) => { e.stopPropagation(); state.editors.get(row.widget)?.(); });
        const ctl = el("div", "c2c-card__ctl");
        let sync;
        if (kind === "scrub") sync = buildScrub(row, w, ctl);
        else if (kind === "segment") sync = buildSegment(row, w, ctl);
        else if (kind === "switch") sync = buildSegment(row, w, ctl, true);
        else if (kind === "select") sync = buildSelect(row, w, ctl);
        else sync = buildText(row, w, ctl);
        line.append(label, ctl);
        if (row.hint) {
            const text = typeof row.hint === "string" ? row.hint : shortHint(tip);
            if (text) { line.classList.add("has-hint"); line.append(el("div", "c2c-card__hint", text)); }
            else row.hint = false;
        }
        state.entries.push({ row, element: line, labelEl: label, syncs: [sync], name: row.widget });
        root.append(line);
    }
    if (corner) {
        const c = el("div", "c2c-card__corner");
        c.append(corner);
        root.append(c);
    }
    if (!state.managed.length) { node.__c2cCard = undefined; return null; }

    // empty card space falls through to the canvas (node drag); controls keep their own pointer events
    root.addEventListener("pointerdown", (e) => {
        if (e.target.closest("button,input,select,.c2c-scrub")) e.stopPropagation();
    });

    // ── the DOM widget: display-only, after the last saved widget ──
    const widget = node.addDOMWidget(CARD_WIDGET, "c2c-card", root, {
        serialize: false, hideOnZoom: false,
        getMinHeight: () => state.height + WRAPPER_INSET,
        getMaxHeight: () => state.height + WRAPPER_INSET,
    });
    widget.serialize = false;                  // options.serialize alone still saves it (fe 1.53, L9.102)
    if (widget.options) widget.options.serialize = false;
    widget.computeSize = (width) => [Math.max(minWidth, Number(width || node.size?.[0] || minWidth)), state.height + WRAPPER_INSET];
    widget.computeLayoutSize = undefined;       // Nodes 2.0: a fixed row, never a share of spare height (AusBoss)
    state.widget = widget;
    try {
        const arr = node.widgets;
        const at = arr.indexOf(widget);
        let lastSaved = -1;
        arr.forEach((x, i) => { if (x !== widget && x.serialize !== false && x.options?.serialize !== false) lastSaved = i; });
        if (at > lastSaved + 1) { arr.splice(at, 1); arr.splice(lastSaved + 1, 0, widget); }
    } catch (_e) { /* order is cosmetic */ }
    // width floor: DOM widget computeSize gives height only, so the node's computeSize carries the floor
    const ownCompute = node.computeSize;
    node.computeSize = function (...a) {
        const out = ownCompute.apply(this, a);
        if (state.disposed) return out;
        return [Math.max(out[0], minWidth), out[1]];
    };
    root.style.minWidth = `${Math.max(0, minWidth - 20)}px`;

    // ── sockets: each hidden widget with an input slot reports its row's y ──
    let sockets = new Map();
    for (const w of state.managed) {
        if (!widgetSlot(node, w.name)) continue;
        const desc = Object.getOwnPropertyDescriptor(w, "y");
        if (desc?.get) continue;
        let stored = w.y;
        try {
            Object.defineProperty(w, "y", {
                configurable: true, enumerable: true,
                get: () => {
                    if (state.disposed) return stored;
                    const cy = Number(state.widget?.y);
                    if (!Number.isFinite(cy)) return stored;
                    const off = sockets.get(w.name);
                    return off !== undefined ? cy + off : stored;
                },
                set: (v) => { stored = v; },
            });
            state.socketed.push({ w, restore: () => { delete w.y; w.y = stored; } });
        } catch (_e) { /* sealed widget */ }
    }
    // while a link is dragged, the row under the pointer takes the drop for its widget
    const rowAt = (canvasY) => {
        const cardY = Number(state.widget?.y);
        if (!Number.isFinite(cardY)) return null;
        const local = canvasY - node.pos[1] - cardY - WRAPPER_TOP;
        const vis = state.visible || [];
        const tops = rowTops(vis);
        for (let i = 0; i < vis.length; i++) {
            if (!isControl(vis[i])) continue;
            if (local >= tops[i] && local <= tops[i] + ROW_HEIGHT) return vis[i].widget;
        }
        return null;
    };
    const ownGetWidgetOnPos = node.getWidgetOnPos;
    if (typeof ownGetWidgetOnPos === "function") {
        node.getWidgetOnPos = function (x, y, inc) {
            const found = ownGetWidgetOnPos.call(this, x, y, inc);
            if (state.disposed || found !== state.widget) return found;
            // Map card row -> real widget while dragging links OR when ComfyUI queries with inc=true
            // (e.g. right-click "Promote Widget" inside a subgraph).
            if (!inc && !globalThis.app?.canvas?.linkConnector?.isConnecting) return found;
            const name = rowAt(y);
            return (name && findWidget(this, name)) || found;
        };
    }

    // ── refresh (event-driven only) ──
    function refresh() {
        state.queued = false;
        if (state.disposed) return;
        const vals = values();
        const groups = {};
        for (const e of state.entries) if (e.header) groups[e.row.group] = groupOpen(e.row.group);
        const ctx = { node, wanted: (name) => findWidget(node, name)?.__c2cWanted };
        const vis = visibleRows(list, vals, groups, ctx);
        state.visible = vis;
        const shown = new Set(vis);
        for (const e of state.entries) {
            const on = shown.has(e.row);
            e.element.hidden = !on;
            if (e.header) {
                e.element.setAttribute("aria-expanded", String(!!groups[e.row.group]));
                e.count.textContent = String(groupCount(list, e.row.group, vals, ctx));
            }
            if (!on || !e.name) continue;
            if (e.labelEl) {
                const w = findWidget(node, e.name);
                const nextLabel = (w?.label && w.label !== e.name) ? w.label : (e.row.label ?? prettyLabel(e.name));
                if (e.labelEl.textContent !== nextLabel) e.labelEl.textContent = nextLabel;
            }
            const linked = isLinked(node, e.name);
            e.element.classList.toggle("is-linked", linked);
            for (const s of e.syncs) { try { s(vals); } catch (err) { console.error(err); } }
        }
        // Store relative offsets (base 0) so w.y getter adds live state.widget.y once LiteGraph lays out the node (N1)
        sockets = socketMap(list, vis, 0);
        // D2 (Nodes 2.0): NodeSlots only renders input dots for non-widgeted or already-linked inputs.
        // While a card hides a widget in VueNodes, detach slot.widget on visible/linked card rows so native
        // 2-in-* sockets stay renderable and wireable; onSerialize and dispose() restore slot.widget losslessly.
        if (isVue() && Array.isArray(node.inputs)) {
            const visNames = new Set(vis.filter((r) => r?.widget).map((r) => r.widget));
            for (const mw of state.managed) {
                const slot = widgetSlot(node, mw.name);
                if (!slot) continue;
                if (slot.widget && !slot.__c2cOrigWidget) slot.__c2cOrigWidget = slot.widget;
                if (!slot.__c2cOrigWidget) continue;
                const wantSocket = visNames.has(mw.name) || slot.link != null;
                if (wantSocket) {
                    if (slot.widget) slot.widget = undefined;
                } else if (!slot.widget) {
                    slot.widget = slot.__c2cOrigWidget;
                }
            }
        }
        const h = vis.length ? cardHeight(vis) : 0;
        root.style.display = vis.length ? "" : "none";
        root.style.height = `${h}px`;
        if (h !== state.height) {
            const first = !state.height;
            const change = first ? 0 : h - state.height;
            state.height = h;
            if (typeof fit === "function" && isVue()) {
                // Never refit a workflow-loaded node on initial mount (prevents size drift on tab/workflow swap);
                // only refit on interactive height changes or freshly added nodes.
                if (!first || (!state.restoring && !node.__c2cFromWorkflow)) {
                    try { fit(node); } catch (_e) { /* cosmetic */ }
                }
            } else if (!state.restoring && node.size) {
                if (!first || !node.__c2cFromWorkflow) {
                    try {
                        const floor = node.computeSize()[1];
                        // Never add +change on top of node.size[1] when growing (layout/fitNode already sized to floor -> prevented additive double-count growth!)
                        const want = first ? floor : (change > 0 ? Math.max(floor, node.size[1]) : Math.max(floor, node.size[1] + change));
                        node.setSize([Math.max(node.size[0], minWidth), want]);
                    } catch (_e) { /* cosmetic */ }
                }
            }
        }
        node._widgetSlotsDirty = true;
        node.setDirtyCanvas?.(true, true);
    }
    const refreshSoon = () => {
        if (state.queued || state.disposed) return;
        state.queued = true;
        queueMicrotask(refresh);
    };
    state.refresh = refresh;
    state.refreshSoon = refreshSoon;

    const chain = (obj, name, fn) => {
        const prev = obj[name];
        obj[name] = function (...a) { const r = prev?.apply(this, a); try { fn.apply(this, a); } catch (e) { console.error(e); } return r; };
        return () => { obj[name] = prev; };
    };
    const undo = [];
    for (const w of state.managed) undo.push(chain(w, "callback", refreshSoon));
    const syncAllManagedHide = () => {
        for (const mw of state.managed) {
            if (isPromotedToSubgraph(node, mw.name)) {
                showWidget(mw);
                if ("__mec_origType" in mw && mw.__mec_origType !== undefined) {
                    mw.type = mw.__mec_origType;
                    delete mw.__mec_origType;
                }
                mw.hidden = false;
                if (mw.options) mw.options.hidden = false;
            } else {
                hideWidget(mw);
            }
        }
    };
    undo.push(chain(node, "onConfigure", (info) => {
        state.restoring = true;
        queueMicrotask(() => {
            syncAllManagedHide();
            try { refresh(); } finally { state.restoring = false; }
            // a save made before the card fits the classic rows: never leave the card clipped
            try {
                const floor = node.computeSize()[1];
                if (!isVue() && node.size[1] < floor) node.setSize([node.size[0], floor]);
            } catch (_e) { /* cosmetic */ }
        });
    }));
    undo.push(chain(node, "onConnectionsChange", () => {
        syncAllManagedHide();
        refreshSoon();
    }));
    if (typeof node.disconnectInput === "function") {
        undo.push(chain(node, "disconnectInput", () => {
            syncAllManagedHide();
            refreshSoon();
        }));
    }
    undo.push(chain(node, "onSerialize", (o) => {
        if (!Array.isArray(node.inputs) || !Array.isArray(o?.inputs)) return;
        for (let i = 0; i < node.inputs.length; i++) {
            const orig = node.inputs[i]?.__c2cOrigWidget;
            if (orig && o.inputs[i] && !o.inputs[i].widget) o.inputs[i].widget = orig;
        }
    }));
    // A removed node releases its card at once (both renderers; a subgraph convert's old instance too): every
    // listener lives on the card's own elements, so dropping them + the chained hooks frees the whole closure. A node
    // added back gets a new card from its mounter (CNP js/c2c_widget_cards.js onAdded).
    undo.push(chain(node, "onRemoved", () => state.dispose()));

    state.dispose = () => {
        if (state.disposed) return;
        state.disposed = true;
        for (const s of state.socketed) s.restore();
        for (const u of undo.reverse()) u();
        if (typeof ownGetWidgetOnPos === "function") node.getWidgetOnPos = ownGetWidgetOnPos;
        node.computeSize = ownCompute;
        for (const w of state.managed) {
            const slot = widgetSlot(node, w.name);
            if (slot?.__c2cOrigWidget) {
                slot.widget = slot.__c2cOrigWidget;
                delete slot.__c2cOrigWidget;
            }
            showWidget(w);
            w.__c2cCard = undefined;
        }
        try {
            // removeWidget also drops it from the frontend's DOM-widget store (a bare splice left the element there)
            if (node.widgets?.includes(widget) && typeof node.removeWidget === "function") node.removeWidget(widget);
            else {
                const i = node.widgets?.indexOf(widget) ?? -1;
                if (i >= 0) node.widgets.splice(i, 1);
                widget.onRemove?.();
            }
        } catch (_e) { /* node mid-removal */ }
        try { root.remove(); root.replaceChildren?.(); } catch (_e) { /* ignore */ }
        state.editors.clear();
        state.entries.length = 0;
        state.managed.length = 0;
        state.socketed.length = 0;
        state.visible = [];
        sockets = new Map();
        state.widget = null;
        state.node = null;
        node.__c2cCard = undefined;
    };
    refresh();
    return state;
}
