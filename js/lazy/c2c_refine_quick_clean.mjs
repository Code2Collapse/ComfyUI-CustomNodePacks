let __c2cLazyExtDef = null;
/**
 * L9.589 U1.8 — Quick clean UI for Mask Refiner (MaskRefineMEC).
 *
 * - Renders `clean_preset` as clickable chips (read from `nodeData`, never hardcoded).
 * - Displays the active preset's values from `options.c2c_presets[preset]` as non-mutating ghosts
 *   (both in the Quick clean panel and inline on C2C Widget Card rows when cards are on): NEVER
 *   writes preset values into the knob widgets.
 * - Provides a small per-ghost "keep" toggle that edits `clean_keep` (comma-separated knob names).
 * - Displays an execution badge populated from `ui.c2c_refine_clean[0]` (`specks_removed`,
 *   `hole_pixels_filled`, `notes`), clearing cleanly when a run omits it.
 * - `serialize = false`, tagged for Nodes 2.0 subgraphs, zero height impact when folded & off.
 *
 * License: Apache-2.0
 */
import { app } from "../../../scripts/app.js";
import { setWidgetVisible, vueFitNodeHeight, vueNodesActive, vueSyncNodeWidgets } from "../_widget_visibility.js";
import { afterRender, rebindNode, tagDomWidget } from "../_vue_dom_rebind.js";
import { widgetShown } from "../_c2c_node_layout.js";
import { commitWidgetValue } from "../c2c_ui/widget_card_core.js";
import { markChanged } from "../c2c_ui/widget_card.js";
import { ensureStyles } from "../c2c_ui/theme.js";
import {
    computeGhostEntries,
    estimatePanelHeight,
    extractCleanSpec,
    formatCleanBadge,
    shouldShowPanel,
    toggleKeepKnob,
} from "./c2c_refine_quick_clean_core.mjs";

const NODE = "MaskRefineMEC";
const WIDGET_NAME = "c2c_quick_clean_ui";
const STYLE_ID = "c2c-refine-qc-v1";
const MARGIN = 4;

const CSS = `
.c2c-rqc{position:relative;box-sizing:border-box;width:100%;display:flex;flex-direction:column;gap:6px;
  padding:6px 7px;border-radius:8px;user-select:none;
  background:color-mix(in srgb,var(--cu-panel,#110e14) 94%,transparent);
  border:1px solid color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 24%,var(--cu-edge,#2b2028));
  font:11px/1.3 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-ink,#f5f0f2)}
.c2c-rqc *{box-sizing:border-box}
.c2c-rqc__chips,.c2c-rqc__ghosts,.c2c-rqc__pills{display:flex;flex-wrap:wrap;align-items:center;gap:4px}
.c2c-rqc__label{padding:1px 6px;border-radius:5px;font:600 9.5px/1.4 var(--cu-font-mono,monospace);
  letter-spacing:.05em;text-transform:uppercase;color:var(--cu-ink-dim,#8e7f87);
  background:var(--cu-sunken,#09070b);border:1px solid var(--cu-edge,#2b2028)}
.c2c-rqc__wired{font:600 9.5px/1.3 var(--cu-font-mono,monospace);color:var(--c2c-node-stripe,var(--cu-accent,#f43f5e))}
.c2c-rqc__chips.is-wired .c2c-rqc__chip{opacity:.48;pointer-events:none}
.c2c-rqc__chip{border:1px solid var(--cu-edge-strong,#3d2c36);border-radius:5px;padding:2px 7px;margin:0;
  background:var(--cu-raised,#18131b);color:var(--cu-ink-soft,#b8abb1);cursor:pointer;white-space:nowrap;
  font:600 10px/1.4 var(--cu-font-mono,monospace);transition:border-color .12s,background .12s,color .12s}
.c2c-rqc__chip:hover{color:var(--cu-ink,#f5f0f2);
  border-color:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 60%,var(--cu-edge-strong,#3d2c36))}
.c2c-rqc__chip[aria-pressed="true"]{color:var(--cu-on-accent,#fff);
  border-color:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 85%,transparent);
  background:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 34%,var(--cu-sunken,#09070b))}
.c2c-rqc__chip:focus-visible,.c2c-rqc__keep:focus-visible,.c2c-rqc-inline__keep:focus-visible{
  outline:2px solid var(--c2c-node-stripe,var(--cu-accent,#f43f5e));outline-offset:1px}
.c2c-rqc__ghosts{padding-top:4px;border-top:1px solid color-mix(in srgb,var(--cu-edge,#2b2028) 70%,transparent)}
.c2c-rqc__ghost{display:inline-flex;align-items:center;gap:4px;padding:2px 5px 2px 6px;border-radius:5px;
  background:var(--cu-sunken,#09070b);
  border:1px dashed color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 42%,var(--cu-edge-strong,#3d2c36));
  font:500 10px/1.3 var(--cu-font-mono,monospace);color:var(--cu-ink-soft,#b8abb1)}
.c2c-rqc__ghost[data-ghost-status="kept"]{opacity:.62;border-style:dotted;border-color:var(--cu-edge-strong,#3d2c36)}
.c2c-rqc__ghost[data-ghost-status="kept"] .c2c-rqc__gval{text-decoration:line-through;color:var(--cu-ink-dim,#8e7f87)}
.c2c-rqc__ghost[data-ghost-status="override"]{border-style:solid;border-color:color-mix(in srgb,var(--cu-ok,#52c48c) 45%,var(--cu-edge,#2b2028))}
.c2c-rqc__gname{color:var(--cu-ink-dim,#8e7f87)}
.c2c-rqc__gval{font-style:italic;color:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 76%,var(--cu-ink,#f5f0f2))}
.c2c-rqc__guser{font-style:normal;color:var(--cu-ok,#52c48c)}
.c2c-rqc__gdim{font-style:italic;color:var(--cu-ink-dim,#8e7f87)}
.c2c-rqc__keep,.c2c-rqc-inline__keep{border:1px solid var(--cu-edge-strong,#3d2c36);border-radius:4px;
  padding:1px 5px;margin:0;background:var(--cu-raised,#18131b);color:var(--cu-ink-dim,#8e7f87);
  font:600 9px/1.3 var(--cu-font-mono,monospace);cursor:pointer;white-space:nowrap;
  transition:border-color .12s,background .12s,color .12s}
.c2c-rqc__keep:hover,.c2c-rqc-inline__keep:hover{color:var(--cu-ink,#f5f0f2);border-color:var(--cu-accent,#f43f5e)}
.c2c-rqc__keep[aria-pressed="true"],.c2c-rqc-inline__keep[aria-pressed="true"]{
  color:var(--cu-warn,#d4a65a);
  border-color:color-mix(in srgb,var(--cu-warn,#d4a65a) 72%,transparent);
  background:color-mix(in srgb,var(--cu-warn,#d4a65a) 16%,var(--cu-sunken,#09070b))}
.c2c-rqc__badge{display:flex;flex-direction:column;gap:3px;padding-top:4px;
  border-top:1px solid color-mix(in srgb,var(--cu-edge,#2b2028) 70%,transparent)}
.c2c-rqc__badge.is-solo{padding-top:0;border-top:0}
.c2c-rqc__pill{display:inline-flex;align-items:center;padding:1px 6px;border-radius:4px;white-space:nowrap;
  font:600 9.5px/1.35 var(--cu-font-mono,monospace);font-variant-numeric:tabular-nums;
  border:1px solid var(--cu-edge-strong,#3d2c36);background:var(--cu-sunken,#09070b);color:var(--cu-ink-soft,#b8abb1)}
.c2c-rqc__pill--specks,.c2c-rqc__pill--holes{color:var(--cu-ok,#52c48c);
  border-color:color-mix(in srgb,var(--cu-ok,#52c48c) 44%,var(--cu-edge,#2b2028));
  background:color-mix(in srgb,var(--cu-ok,#52c48c) 10%,var(--cu-sunken,#09070b))}
.c2c-rqc__pill--applied{color:var(--cu-ink,#f5f0f2);
  border-color:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 45%,var(--cu-edge,#2b2028))}
.c2c-rqc__pill--note{color:var(--cu-warn,#d4a65a);
  border-color:color-mix(in srgb,var(--cu-warn,#d4a65a) 55%,var(--cu-edge,#2b2028));
  background:color-mix(in srgb,var(--cu-warn,#d4a65a) 12%,var(--cu-sunken,#09070b))}
.c2c-rqc__notes{display:flex;flex-direction:column;gap:2px;font:500 10px/1.3 var(--cu-font-ui,system-ui,sans-serif);
  color:var(--cu-warn,#d4a65a);white-space:normal;overflow-wrap:anywhere}
.c2c-rqc-inline{flex:0 0 auto;display:inline-flex;align-items:center;gap:3px;max-width:52%;
  padding:1px 4px;border-radius:4px;background:var(--cu-sunken,#09070b);
  border:1px dashed color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 44%,var(--cu-edge,#2b2028));
  font:500 10px/1.2 var(--cu-font-mono,monospace);white-space:nowrap}
.c2c-rqc-inline[data-ghost-status="kept"]{opacity:.62;border-style:dotted}
.c2c-rqc-inline[data-ghost-status="kept"] .c2c-rqc-inline__val{text-decoration:line-through;color:var(--cu-ink-dim,#8e7f87)}
.c2c-rqc-inline[data-ghost-status="override"]{border-style:solid;border-color:color-mix(in srgb,var(--cu-ok,#52c48c) 45%,var(--cu-edge,#2b2028))}
.c2c-rqc-inline__val{font-style:italic;color:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#f43f5e)) 78%,var(--cu-ink,#f5f0f2))}
.c2c-rqc-inline[data-ghost-status="override"] .c2c-rqc-inline__val{font-style:normal;color:var(--cu-ok,#52c48c)}
`;

function ensureQuickCleanStyles() {
    ensureStyles();
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = CSS;
    document.head.appendChild(s);
}

const findWidget = (node, name) => (node?.widgets || []).find((w) => w?.name === name) || null;

function isWidgetLinked(node, name) {
    const slot = (node?.inputs || []).find(
        (i) => i?.widget?.name === name || i?.__c2cOrigWidget?.name === name || i?.name === name,
    );
    return Boolean(slot && slot.link != null);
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
        const secIdx = arr.findIndex((x) => x?.name === "_c2c_layout_sections");
        const viewerIdx = arr.findIndex((x) => x?.name === "c2c_viewer");
        let target = Math.max(lastSaved + 1, secIdx >= 0 ? secIdx + 1 : lastSaved + 1);
        if (viewerIdx >= 0 && target > viewerIdx) target = viewerIdx;
        if (cur === target) return;
        arr.splice(cur, 1);
        const adjusted = cur < target ? target - 1 : target;
        arr.splice(Math.max(lastSaved + 1, Math.min(arr.length, adjusted)), 0, widget);
    } catch (_e) { /* order is cosmetic */ }
}

function findCardCtl(entryEl) {
    if (!entryEl) return null;
    if (typeof entryEl.querySelector === "function") {
        const hit = entryEl.querySelector(".c2c-card__ctl");
        if (hit) return hit;
    }
    return Array.from(entryEl.children || []).find((c) => c?.classList?.contains?.("c2c-card__ctl")) || null;
}

function findInlineGhost(ctl) {
    if (!ctl) return null;
    if (typeof ctl.querySelector === "function") {
        const hit = ctl.querySelector(".c2c-rqc-inline");
        if (hit) return hit;
    }
    return Array.from(ctl.children || []).find((c) => c?.classList?.contains?.("c2c-rqc-inline")) || null;
}

function clearCardRowGhosts(node) {
    const entries = node?.__c2cCard?.entries;
    if (!Array.isArray(entries)) return;
    for (const e of entries) {
        const ctl = findCardCtl(e?.element);
        const inline = findInlineGhost(ctl);
        if (inline) inline.remove();
    }
}

export function attachQuickClean(node, nodeData) {
    if (!node || node.__c2cRefineQuickClean) return node?.__c2cRefineQuickClean || null;
    const spec = extractCleanSpec(nodeData ?? node.constructor?.nodeData);
    if (!spec) return null;
    if (!findWidget(node, "clean_preset")) return null;

    ensureQuickCleanStyles();

    const root = document.createElement("div");
    root.className = "c2c-rqc";
    root.setAttribute("role", "group");
    root.setAttribute("aria-label", "Quick clean presets and ghosts");

    const chipsRow = document.createElement("div");
    chipsRow.className = "c2c-rqc__chips";
    const ghostsRow = document.createElement("div");
    ghostsRow.className = "c2c-rqc__ghosts";
    const badgeBox = document.createElement("div");
    badgeBox.className = "c2c-rqc__badge";
    root.append(chipsRow, ghostsRow, badgeBox);

    const state = {
        node,
        spec,
        root,
        widget: null,
        report: null,
        visible: false,
        lastHeight: 0,
        lastPlan: null,
        lastGhosts: [],
        lastBadge: null,
        pending: false,
        resizeRaf: 0,
    };

    const readValues = () => {
        const out = {};
        for (const k of spec.watchedKnobs) {
            const w = findWidget(node, k);
            if (w) out[k] = w.value;
        }
        return out;
    };

    const selectPreset = (presetName) => {
        if (isWidgetLinked(node, "clean_preset")) return;
        const w = findWidget(node, "clean_preset");
        if (!w || String(w.value) === String(presetName)) return;
        // Write ONLY clean_preset — never write preset knob values into the widgets.
        commitWidgetValue(node, w, presetName, app?.canvas);
        node.setDirtyCanvas?.(true, true);
        markChanged();
        sync({ fit: true });
    };

    const toggleKeep = (knob) => {
        const w = findWidget(node, "clean_keep");
        if (!w) return;
        const next = toggleKeepKnob(w.value, knob);
        if (String(w.value ?? "") === next) return;
        commitWidgetValue(node, w, next, app?.canvas);
        node.setDirtyCanvas?.(true, true);
        markChanged();
        sync({ fit: true });
    };

    // Build preset chips once (updated by aria-pressed on sync)
    const chipLabel = document.createElement("span");
    chipLabel.className = "c2c-rqc__label";
    chipLabel.textContent = "Quick clean";
    const wiredTag = document.createElement("span");
    wiredTag.className = "c2c-rqc__wired";
    wiredTag.textContent = "← wired";
    wiredTag.hidden = true;
    chipsRow.append(chipLabel, wiredTag);

    const chipButtons = new Map();
    for (const presetName of spec.presetNames) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "c2c-rqc__chip";
        btn.dataset.cleanPreset = presetName;
        btn.textContent = presetName;
        const entries = Object.entries(spec.presets[presetName] || {});
        btn.title = entries.length
            ? `${presetName}: ${entries.map(([k, v]) => `${k}=${v}`).join(", ")}`
            : `${presetName}: quick clean off`;
        btn.addEventListener("pointerdown", (e) => e.stopPropagation());
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            selectPreset(presetName);
        });
        chipButtons.set(presetName, btn);
        chipsRow.appendChild(btn);
    }

    const renderGhosts = (ghosts) => {
        ghostsRow.replaceChildren?.();
        if (!ghostsRow.replaceChildren) ghostsRow.children.length = 0;
        for (const g of ghosts) {
            const pill = document.createElement("span");
            pill.className = "c2c-rqc__ghost";
            pill.dataset.ghostKnob = g.knob;
            pill.dataset.ghostStatus = g.status;

            const nameEl = document.createElement("span");
            nameEl.className = "c2c-rqc__gname";
            nameEl.textContent = g.label;

            const valEl = document.createElement("span");
            valEl.className = "c2c-rqc__gval";
            if (g.status === "override") {
                valEl.className = "c2c-rqc__guser";
                valEl.textContent = `yours ${g.currentText}`;
                const dim = document.createElement("span");
                dim.className = "c2c-rqc__gdim";
                dim.textContent = `(~${g.ghostText})`;
                pill.append(nameEl, valEl, dim);
                pill.title = `${g.knob}: your value (${g.currentText}) overrides preset ghost (${g.ghostText}).`;
            } else {
                valEl.textContent = `~${g.ghostText}`;
                pill.append(nameEl, valEl);
                pill.title = g.status === "kept"
                    ? `${g.knob}: kept at default via clean_keep (preset ghost ${g.ghostText} skipped).`
                    : `${g.knob}: preset ghost ${g.ghostText} (widget stays at default ${g.currentText}).`;
            }

            const keepBtn = document.createElement("button");
            keepBtn.type = "button";
            keepBtn.className = "c2c-rqc__keep";
            keepBtn.dataset.keepKnob = g.knob;
            keepBtn.setAttribute("aria-pressed", String(g.kept));
            keepBtn.textContent = g.kept ? "kept" : "keep";
            keepBtn.title = g.kept
                ? `Remove ${g.knob} from clean_keep so the preset fills it`
                : `Keep ${g.knob} at its default (add to clean_keep)`;
            keepBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
            keepBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                toggleKeep(g.knob);
            });

            pill.appendChild(keepBtn);
            ghostsRow.appendChild(pill);
        }
    };

    const renderBadge = (badge, solo) => {
        badgeBox.replaceChildren?.();
        if (!badgeBox.replaceChildren) badgeBox.children.length = 0;
        badgeBox.classList.toggle("is-solo", Boolean(solo));
        if (!badge) {
            badgeBox.title = "";
            return;
        }
        badgeBox.title = badge.tooltip || "";
        const pillsWrap = document.createElement("div");
        pillsWrap.className = "c2c-rqc__pills";
        for (const p of badge.pills) {
            const el = document.createElement("span");
            el.className = `c2c-rqc__pill c2c-rqc__pill--${p.kind}`;
            el.dataset.badgeKind = p.kind;
            el.textContent = p.text;
            el.title = p.title || badge.tooltip || "";
            pillsWrap.appendChild(el);
        }
        badgeBox.appendChild(pillsWrap);
        if (badge.notes?.length) {
            const notesWrap = document.createElement("div");
            notesWrap.className = "c2c-rqc__notes";
            for (const line of badge.notes) {
                const n = document.createElement("span");
                n.textContent = line;
                notesWrap.appendChild(n);
            }
            badgeBox.appendChild(notesWrap);
        }
    };

    const syncCardRowGhosts = (ghosts) => {
        const card = node.__c2cCard;
        if (!card || card.disposed || !Array.isArray(card.entries)) return;
        const byKnob = new Map(ghosts.map((g) => [g.knob, g]));
        for (const entry of card.entries) {
            if (!entry?.name || !entry.element) continue;
            const ctl = findCardCtl(entry.element);
            if (!ctl) continue;
            const g = byKnob.get(entry.name);
            const existing = findInlineGhost(ctl);
            if (!g) {
                if (existing) existing.remove();
                continue;
            }
            const wrap = existing || document.createElement("span");
            wrap.className = "c2c-rqc-inline";
            wrap.dataset.ghostKnob = g.knob;
            wrap.dataset.ghostStatus = g.status;
            wrap.replaceChildren?.();
            if (!wrap.replaceChildren) wrap.children.length = 0;

            const val = document.createElement("span");
            val.className = "c2c-rqc-inline__val";
            val.textContent = g.status === "override" ? "yours" : `~${g.ghostText}`;
            val.title = g.status === "kept"
                ? `Kept at default (preset ${g.ghostText} skipped)`
                : g.status === "override"
                    ? `Your value (${g.currentText}) overrides preset (${g.ghostText})`
                    : `Preset ghost: ${g.ghostText} (not written to widget)`;

            const kb = document.createElement("button");
            kb.type = "button";
            kb.className = "c2c-rqc-inline__keep";
            kb.dataset.keepKnob = g.knob;
            kb.setAttribute("aria-pressed", String(g.kept));
            kb.textContent = g.kept ? "kept" : "keep";
            kb.title = g.kept ? `Remove ${g.knob} from clean_keep` : `Keep ${g.knob} at default (clean_keep)`;
            kb.addEventListener("pointerdown", (e) => e.stopPropagation());
            kb.addEventListener("click", (e) => {
                e.stopPropagation();
                toggleKeep(g.knob);
            });

            wrap.append(val, kb);
            if (!existing) ctl.appendChild(wrap);
        }
    };

    const measureHeight = (width) => {
        if (!state.visible || !state.lastPlan?.visible) return 0;
        const W = Math.max(240, Number(width || node.size?.[0] || 300));
        const est = estimatePanelHeight({
            width: W,
            presetNames: spec.presetNames,
            ghosts: state.lastGhosts,
            badge: state.lastBadge,
            showChips: state.lastPlan.showChips,
            showGhosts: state.lastPlan.showGhosts,
            showBadge: state.lastPlan.showBadge,
        });
        // Measure strictly relative to root's own top edge via getBoundingClientRect (NEVER ch.offsetTop).
        if (root.isConnected && root.clientWidth > 20 && typeof root.getBoundingClientRect === "function") {
            const br = root.getBoundingClientRect();
            const scale = br.width > 0 ? br.width / root.clientWidth : 1;
            if (scale > 0.05) {
                let bottom = 0;
                for (const ch of root.children) {
                    if (ch.hidden) continue;
                    const cr = ch.getBoundingClientRect();
                    const b = (cr.bottom - br.top) / scale;
                    if (Number.isFinite(b) && b > bottom) bottom = b;
                }
                if (bottom > 0) {
                    const measured = Math.ceil(bottom + 7);
                    const lo = Math.max(24, est - 6);
                    const hi = est + 160;
                    if (measured >= lo && measured <= hi) return measured;
                }
            }
        }
        return est;
    };

    const widget = node.addDOMWidget(WIDGET_NAME, "div", root, {
        serialize: false,
        hideOnZoom: false,
        margin: MARGIN,
        getMinHeight: () => (state.visible ? measureHeight(node.size?.[0]) + 2 * MARGIN : 0),
        getMaxHeight: () => (state.visible ? measureHeight(node.size?.[0]) + 2 * MARGIN : 0),
    });
    widget.serialize = false;
    if (widget.options) widget.options.serialize = false;
    widget.computeLayoutSize = undefined;
    widget.computeSize = (w) => {
        if (!state.visible) return [0, -4];
        const W = Math.max(260, Number(w || node.size?.[0] || 300));
        return [W, measureHeight(W) + 2 * MARGIN];
    };
    tagDomWidget(widget);
    placePanelWidget(node, widget);
    state.widget = widget;

    const sectionIsOpen = () => {
        try {
            return widgetShown(node, "clean_preset") === true;
        } catch (_e) {
            const open = node.properties?.c2c_sections_open;
            return Array.isArray(open) && open.includes("Quick clean");
        }
    };

    const sync = ({ fit = true } = {}) => {
        state.pending = false;
        const vals = readValues();
        const presetName = String(vals.clean_preset ?? "off");
        const keepText = String(vals.clean_keep ?? "");
        const ghosts = computeGhostEntries(presetName, spec, vals, keepText);
        const badge = formatCleanBadge(state.report);
        const plan = shouldShowPanel({
            sectionOpen: sectionIsOpen(),
            presetName,
            hasBadge: Boolean(badge),
        });

        state.lastPlan = plan;
        state.lastGhosts = ghosts;
        state.lastBadge = badge;

        const linked = isWidgetLinked(node, "clean_preset");
        chipsRow.hidden = !plan.showChips;
        chipsRow.classList.toggle("is-wired", linked);
        wiredTag.hidden = !linked;
        for (const [name, btn] of chipButtons) {
            btn.setAttribute("aria-pressed", String(name === presetName));
        }

        const showGhostsNow = plan.showGhosts && ghosts.length > 0;
        ghostsRow.hidden = !showGhostsNow;
        renderGhosts(showGhostsNow ? ghosts : []);

        badgeBox.hidden = !plan.showBadge;
        renderBadge(plan.showBadge ? badge : null, !plan.showChips && !showGhostsNow);

        syncCardRowGhosts(ghosts);

        const prevVisible = state.visible;
        const prevHeight = state.lastHeight;
        state.visible = plan.visible;
        setWidgetVisible(widget, plan.visible);
        const nextHeight = plan.visible ? measureHeight(node.size?.[0]) : 0;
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

    // Hook watched widgets (idempotent)
    const hookedWidgets = [];
    for (const name of spec.watchedKnobs) {
        const w = findWidget(node, name);
        if (!w || w.__c2cRqcHooked) continue;
        w.__c2cRqcHooked = true;
        const prev = w.callback;
        const wrapped = function (...a) {
            const r = prev?.apply(this, a);
            scheduleSync(true);
            return r;
        };
        w.callback = wrapped;
        hookedWidgets.push({ w, prev, wrapped });
    }

    // Hook _c2c_node_layout relayouts synchronously BEFORE its own fit(node)
    const prevRelayout = node.__c2cOnRelayout;
    const relayoutWrapped = () => {
        try { prevRelayout?.(); } catch (_e) { /* ignore */ }
        sync({ fit: false });
    };
    node.__c2cOnRelayout = relayoutWrapped;

    state.sync = sync;
    state.scheduleSync = scheduleSync;
    state.onExecuted = (output) => {
        const list = output?.c2c_refine_clean;
        state.report = Array.isArray(list) && list.length ? list[0] : null;
        sync({ fit: true });
    };
    state.onAdded = () => {
        afterRender(() => rebindNode(node));
        scheduleSync(false);
    };
    state.onConfigure = () => {
        queueMicrotask(() => {
            const wasVis = state.visible;
            sync({ fit: false });
            if (!wasVis && state.visible) fitNode(node);
        });
    };
    state.onConnectionsChange = () => scheduleSync(false);
    state.onResize = () => {
        if (vueNodesActive() || !state.visible) return;
        const nextH = measureHeight(node.size?.[0]);
        if (Math.abs(nextH - state.lastHeight) < 2) return;
        if (state.resizeRaf) cancelAnimationFrame(state.resizeRaf);
        state.resizeRaf = requestAnimationFrame(() => {
            state.resizeRaf = 0;
            state.lastHeight = measureHeight(node.size?.[0]);
            fitNode(node);
        });
    };
    state.dispose = () => {
        state.pending = false;
        if (state.resizeRaf) { cancelAnimationFrame(state.resizeRaf); state.resizeRaf = 0; }
        clearCardRowGhosts(node);
        for (const { w, prev, wrapped } of hookedWidgets) {
            if (w.callback === wrapped) w.callback = prev;
            delete w.__c2cRqcHooked;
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
        node.__c2cRefineQuickClean = undefined;
    };

    node.__c2cRefineQuickClean = state;
    // Initial sync with fit:false so untouched/folded nodes keep their exact saved/initial height.
    sync({ fit: false });
    return state;
}

(__c2cLazyExtDef = {
    name: "C2C.MaskRefineQuickClean",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE) return;
        const P = nodeType.prototype;
        const wrap = (key, fn) => {
            const orig = P[key];
            P[key] = function (...a) {
                const r = orig?.apply(this, a);
                try { fn.apply(this, a); } catch (e) { console.warn("[C2C.MaskRefineQuickClean]", key, e); }
                return r;
            };
        };
        wrap("onNodeCreated", function () { attachQuickClean(this, nodeData); });
        wrap("onConfigure", function () { (this.__c2cRefineQuickClean || attachQuickClean(this, nodeData))?.onConfigure(); });
        wrap("onAdded", function () { (this.__c2cRefineQuickClean || attachQuickClean(this, nodeData))?.onAdded(); });
        wrap("onExecuted", function (output) { (this.__c2cRefineQuickClean || attachQuickClean(this, nodeData))?.onExecuted(output); });
        wrap("onConnectionsChange", function () { this.__c2cRefineQuickClean?.onConnectionsChange(); });
        wrap("onResize", function () { this.__c2cRefineQuickClean?.onResize(); });
        wrap("onRemoved", function () { this.__c2cRefineQuickClean?.dispose(); });
    },
});
export const extensionDef = __c2cLazyExtDef;
