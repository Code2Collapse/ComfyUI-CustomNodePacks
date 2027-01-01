/**
 * Face Guide GNM (C2C) interactive node panel (L9.688).
 *
 * Provides:
 *   1. Wide-plate framing hint & live fit-warning banner.
 *   2. Clickable SVG face-map part picker + quick part chips synced 2-way with the `part` widget,
 *      with live visual feedback for opacity, edge_softness, grow, look, and teeth mode.
 *   3. Interactive scrubbed-frame lip-opening timeline (`plate_open_px` vs `mesh_open_px`) from
 *      `ui.c2c_gnm_guide[0]`, marking lost frames, lip-seal frames, estimated frames, and scene cuts,
 *      with prev/next/worst/lost jump buttons.
 *
 * Mounted via c2c_ui/node_panel.js `mountPanel` (serialize=false; Classic, Nodes 2.0 & Subgraph safe).
 * License: Apache-2.0
 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { mountPanel } from "../c2c_ui/node_panel.js";
import { vueFitNodeHeight, vueNodesActive } from "../_widget_visibility.js";
import { relayoutNode } from "../_c2c_node_layout.js";

const STYLE_ID = "c2c-gnm-guide-v1";
const PANEL_MIN_H = 286;
const PANEL_MAX_H = 640;
const PANEL_MARGIN = 4;
const TIMELINE_H = 54;
const SVG_NS = "http://www.w3.org/2000/svg";
const OWN_OUTLINE_MODES = new Set([
    "creature skin, own outline",
    "creature skin, own outline with the full chin",
]);

const PARTS = {
    MOUTH: "mouth (lips, teeth, tongue)",
    LIPS: "lips only",
    LOWER: "lower face (nose tip to chin)",
    JAW: "jaw + chin",
    NOSE: "nose",
    EYES: "eyes",
    BROWS: "brows",
    UPPER: "upper face",
    FACE: "whole face",
    HEAD: "full head",
    NECK: "head + neck",
    CUSTOM: "custom (vertex groups)",
};

const QUICK_PARTS = [
    { label: "Mouth", value: PARTS.MOUTH },
    { label: "Lips Only", value: PARTS.LIPS },
    { label: "Lower Face", value: PARTS.LOWER },
    { label: "Whole Face", value: PARTS.FACE },
    { label: "Full Head", value: PARTS.HEAD },
    { label: "Custom", value: PARTS.CUSTOM },
];

/** Map each selectable part to which SVG sub-regions should illuminate on the face map. */
const ACTIVE_ZONES = {
    [PARTS.MOUTH]: ["mouth", "lips"],
    [PARTS.LIPS]: ["lips"],
    [PARTS.LOWER]: ["lower", "jaw", "mouth", "lips"],
    [PARTS.JAW]: ["jaw"],
    [PARTS.NOSE]: ["nose"],
    [PARTS.EYES]: ["eyes"],
    [PARTS.BROWS]: ["brows"],
    [PARTS.UPPER]: ["upper", "brows", "eyes", "nose"],
    [PARTS.FACE]: ["upper", "brows", "eyes", "nose", "lower", "jaw", "mouth", "lips"],
    [PARTS.HEAD]: ["head", "upper", "brows", "eyes", "nose", "lower", "jaw", "mouth", "lips"],
    [PARTS.NECK]: ["neck", "head", "upper", "brows", "eyes", "nose", "lower", "jaw", "mouth", "lips"],
    [PARTS.CUSTOM]: ["upper", "lower", "mouth"],
};

const WATCHED_WIDGETS = [
    "part", "look", "opacity", "edge_softness", "grow", "teeth", "under_part",
    "creature", "creature_strength", "creature_draw", "creature_teeth",
    "creature_adjust", "creature_keys", "mouth_delay", "mouth_delay_frames",
];

const CSS = `
.c2c-gnm {
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
  padding: 6px;
  border-radius: 7px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink);
  font-family: var(--cu-font-ui);
  font-size: 11px;
  line-height: 1.3;
  user-select: none;
}
.c2c-gnm__inner {
  display: flex;
  flex-direction: column;
  gap: 6px;
  width: 100%;
  flex: 0 0 auto;
}
.c2c-gnm__banner {
  flex-shrink: 0;
  min-height: 22px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 4px 7px;
  border-radius: 5px;
  font-size: 11px;
  font-weight: 600;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.c2c-gnm__banner[data-tone="warn"] {
  border-color: var(--cu-warn);
  background: color-mix(in srgb, var(--cu-warn) 14%, var(--cu-ground));
  color: var(--cu-warn);
}
.c2c-gnm__banner[data-tone="danger"] {
  border-color: var(--cu-danger);
  background: color-mix(in srgb, var(--cu-danger) 15%, var(--cu-ground));
  color: var(--cu-danger);
}
.c2c-gnm__banner[data-tone="ok"] {
  border-color: color-mix(in srgb, var(--cu-ok) 55%, var(--cu-edge));
  background: color-mix(in srgb, var(--cu-ok) 10%, var(--cu-ground));
  color: var(--cu-ok);
}
.c2c-gnm__mid {
  flex-shrink: 0;
  display: flex;
  align-items: stretch;
  gap: 8px;
  min-height: 108px;
}
.c2c-gnm__mapwrap {
  flex: 0 0 92px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 6px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
  padding: 4px;
  position: relative;
  overflow: hidden;
}
.c2c-gnm__svg {
  width: 84px;
  height: 100px;
  display: block;
}
.c2c-gnm__zone {
  fill: var(--cu-raised);
  stroke: var(--cu-edge-strong);
  stroke-width: 1.1;
  cursor: pointer;
  transition: fill 0.12s, stroke 0.12s, opacity 0.12s;
}
.c2c-gnm__zone:hover {
  stroke: var(--cu-accent-hover);
  fill: color-mix(in srgb, var(--cu-accent) 24%, var(--cu-raised));
}
.c2c-gnm__zone[data-active="true"] {
  fill: color-mix(in srgb, var(--cu-accent) 52%, var(--cu-raised));
  stroke: var(--cu-accent);
  stroke-width: 1.6;
}
.c2c-gnm__zone--lips[data-active="true"] {
  fill: var(--cu-accent);
  stroke: var(--cu-on-accent);
  stroke-width: 1.2;
}
.c2c-gnm__right {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 5px;
}
.c2c-gnm__chips {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.c2c-gnm__chip {
  all: unset;
  cursor: pointer;
  padding: 3px 6px;
  border-radius: 5px;
  font-size: 11px;
  font-weight: 600;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
  transition: border-color 0.12s, background 0.12s, color 0.12s;
}
.c2c-gnm__chip:hover {
  border-color: var(--cu-accent-hover);
  color: var(--cu-ink);
}
.c2c-gnm__chip[aria-pressed="true"] {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 20%, var(--cu-panel));
  color: var(--cu-ink);
}
.c2c-gnm__meta {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  font-family: var(--cu-font-mono);
  font-size: 11px;
  color: var(--cu-ink-dim);
}
.c2c-gnm__pill {
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
}
.c2c-gnm__timeline-box {
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.c2c-gnm__tbar {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  flex-wrap: wrap;
}
.c2c-gnm__stats {
  display: flex;
  align-items: center;
  gap: 4px;
  flex-wrap: wrap;
  font-family: var(--cu-font-mono);
  font-size: 11px;
}
.c2c-gnm__stat {
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
}
.c2c-gnm__stat[data-tone="warn"] {
  border-color: var(--cu-warn);
  color: var(--cu-warn);
}
.c2c-gnm__stat[data-tone="danger"] {
  border-color: var(--cu-danger);
  color: var(--cu-danger);
}
.c2c-gnm__stat[data-tone="ok"] {
  border-color: color-mix(in srgb, var(--cu-ok) 60%, var(--cu-edge));
  color: var(--cu-ok);
}
.c2c-gnm__nav {
  display: flex;
  align-items: center;
  gap: 3px;
}
.c2c-gnm__btn {
  all: unset;
  cursor: pointer;
  padding: 1px 6px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink-soft);
}
.c2c-gnm__btn:hover:not(:disabled) {
  border-color: var(--cu-accent);
  color: var(--cu-ink);
}
.c2c-gnm__btn--icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  padding: 0;
}
.c2c-gnm__btn--icon svg {
  width: 14px;
  height: 14px;
  display: block;
}
.c2c-gnm__ctiny {
  width: 22px;
  height: 22px;
  border-radius: 4px;
  object-fit: cover;
  flex-shrink: 0;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge);
}
.c2c-gnm__cv {
  flex-shrink: 0;
  display: block;
  width: 100%;
  height: 54px;
  border-radius: 5px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
  cursor: ew-resize;
}
.c2c-gnm__foot {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 2px 6px;
  font-family: var(--cu-font-mono);
  font-size: 11px;
  color: var(--cu-ink-soft);
  white-space: normal;
  overflow: visible;
}
.c2c-gnm__flag {
  font-weight: 700;
  color: var(--cu-ok);
}
.c2c-gnm__flag[data-tone="warn"] { color: var(--cu-warn); }
.c2c-gnm__flag[data-tone="danger"] { color: var(--cu-danger); }
.c2c-gnm__crow {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 4px 7px;
  border-radius: 5px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
}
.c2c-gnm__cleft {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
  flex: 1 1 auto;
}
.c2c-gnm__clabel {
  font-weight: 700;
  color: var(--cu-ink-soft);
  flex-shrink: 0;
}
.c2c-gnm__cbtns {
  display: flex;
  align-items: center;
  gap: 4px;
  flex-shrink: 0;
}
.c2c-gnm__warnbox {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 8px;
  border-radius: 5px;
  border: 1px solid color-mix(in srgb, var(--cu-warn) 55%, var(--cu-edge));
  background: var(--cu-panel);
  color: var(--cu-ink);
  font-size: 11px;
  line-height: 1.3;
}
.c2c-gnm__warnbox[data-tone="warn"] {
  border-color: color-mix(in srgb, var(--cu-warn) 55%, var(--cu-edge));
  background: var(--cu-panel);
  color: var(--cu-ink);
}
.c2c-gnm__warnico {
  width: 16px;
  height: 16px;
  flex-shrink: 0;
  color: var(--cu-warn);
}
.c2c-gnm__warntxt {
  flex: 1 1 auto;
  min-width: 0;
  word-break: break-word;
}
.c2c-gnm__picker {
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  max-height: 248px;
  overflow: hidden;
  border-radius: 5px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
}
.c2c-gnm__psearch {
  flex: none;
  display: flex;
  align-items: center;
  gap: 5px;
  padding: 5px 6px;
  border-bottom: 1px solid var(--cu-edge);
  background: var(--cu-panel);
}
.c2c-gnm__pinput {
  flex: 1 1 auto;
  min-width: 0;
  height: 24px;
  padding: 0 7px;
  border-radius: 4px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-ground);
  color: var(--cu-ink);
  font-size: 11px;
  outline: none;
}
.c2c-gnm__pinput:focus {
  border-color: var(--cu-accent);
}
.c2c-gnm__pcount {
  font-family: var(--cu-font-mono);
  font-size: 11px;
  color: var(--cu-ink-dim);
  white-space: nowrap;
  flex: none;
}
.c2c-gnm__plist {
  flex: 1 1 auto;
  overflow-y: auto;
  padding: 6px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-height: 0;
}
.c2c-gnm__pgroup {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.c2c-gnm__pghdr {
  font-size: 11px;
  font-weight: 700;
  color: var(--cu-ink-soft);
  letter-spacing: 0.02em;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 1px 2px;
  border-bottom: 1px solid var(--cu-edge);
}
.c2c-gnm__pgrid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(116px, 1fr));
  gap: 5px;
}
.c2c-gnm__pcard {
  all: unset;
  box-sizing: border-box;
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 5px;
  border-radius: 5px;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink);
  min-width: 0;
}
.c2c-gnm__pcard:hover:not(:disabled) {
  border-color: var(--cu-accent-hover);
}
.c2c-gnm__pcard[aria-pressed="true"] {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 18%, var(--cu-panel));
}
.c2c-gnm__pcard[data-usable="false"], .c2c-gnm__pcard:disabled {
  opacity: 0.48;
  cursor: not-allowed;
}
.c2c-gnm__pthumb {
  width: 38px;
  height: 38px;
  border-radius: 4px;
  object-fit: cover;
  flex-shrink: 0;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge);
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 700;
  font-size: 11px;
  color: var(--cu-ink-soft);
}
.c2c-gnm__pinfo {
  display: flex;
  flex-direction: column;
  min-width: 0;
  gap: 2px;
}
.c2c-gnm__pname {
  font-weight: 700;
  font-size: 11px;
  line-height: 1.25;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  word-break: break-word;
}
.c2c-gnm__psub {
  font-family: var(--cu-font-mono);
  font-size: 11px;
  color: var(--cu-ink-dim);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.c2c-gnm__cinfo {
  flex-shrink: 0;
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 6px;
  border-radius: 6px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
}
.c2c-gnm__cthumb {
  width: 52px;
  height: 52px;
  border-radius: 5px;
  object-fit: cover;
  flex-shrink: 0;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge);
}
.c2c-gnm__cbody {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.c2c-gnm__cstrip {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 3px 6px;
  border-radius: 5px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
  font-size: 11px;
  color: var(--cu-ink-soft);
}
.c2c-gnm__clink {
  color: var(--cu-accent);
  text-decoration: underline;
  font-size: 11px;
}
.c2c-gnm__sliders {
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 5px 6px;
  border-radius: 5px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
}
.c2c-gnm__shdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.c2c-gnm__sgrid {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 4px;
}
.c2c-gnm__srow {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 74px 36px;
  align-items: center;
  gap: 4px;
  font-size: 11px;
}
.c2c-gnm__slabel {
  color: var(--cu-ink-soft);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  cursor: pointer;
}
.c2c-gnm__srange {
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  height: 5px;
  margin: 0;
  border-radius: 99px;
  background: var(--cu-edge);
  outline: none;
  cursor: pointer;
}
.c2c-gnm__srange::-webkit-slider-runnable-track {
  height: 5px;
  border-radius: 99px;
  background: var(--cu-edge);
}
.c2c-gnm__srange::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 12px;
  height: 12px;
  margin-top: -3.5px;
  border-radius: 50%;
  background: var(--cu-accent);
  border: 2px solid var(--cu-ink);
  cursor: pointer;
}
.c2c-gnm__srange::-moz-range-track {
  height: 5px;
  border-radius: 99px;
  background: var(--cu-edge);
}
.c2c-gnm__srange::-moz-range-thumb {
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: var(--cu-accent);
  border: 2px solid var(--cu-ink);
  cursor: pointer;
}
.c2c-gnm__sval {
  font-family: var(--cu-font-mono);
  font-size: 11px;
  text-align: right;
  color: var(--cu-ink-soft);
  cursor: pointer;
}
.c2c-gnm__keys {
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 4px 6px;
  border-radius: 5px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
}
.c2c-gnm__krow {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  flex-wrap: wrap;
}
.c2c-gnm__kgrid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 4px;
}
.c2c-gnm__kfield {
  display: flex;
  flex-direction: column;
  gap: 2px;
  font-size: 11px;
  color: var(--cu-ink-dim);
}
.c2c-gnm__kinput {
  box-sizing: border-box;
  width: 100%;
  padding: 2px 4px;
  border-radius: 4px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-panel);
  color: var(--cu-ink);
  font-family: var(--cu-font-mono);
  font-size: 11px;
}
`;

function ensureCss() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = CSS;
    document.head.appendChild(s);
}

function resolveColor(el, token, fallbackRgb) {
    try {
        const v = getComputedStyle(el).getPropertyValue(token).trim();
        if (v) return v;
    } catch (_e) { /* ignore */ }
    return fallbackRgb;
}

function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
}

function widgetByName(node, name) {
    return (node.widgets || []).find((w) => w && w.name === name) || null;
}

function setWidgetValue(node, name, value) {
    const w = widgetByName(node, name);
    if (!w || w.value === value) return;
    w.value = value;
    try { w.callback?.(value, app.canvas, node); } catch (_e) { /* ignore */ }
    if (name === "creature" || name === "creature_draw" || name === "creature_teeth") {
        try { relayoutNode(node); } catch (_e) { /* ignore */ }
    }
    node.setDirtyCanvas?.(true, true);
}

const catalogState = {
    state: "idle", // "idle" | "loading" | "ok" | "error"
    creatures: [],
    sliders: [],
    folder: "",
    error: "",
    code: "",
    fix: null,
    promise: null,
};

function loadCreatureCatalog(force = false) {
    if (!force && catalogState.state === "ok") return Promise.resolve(catalogState);
    if (!force && catalogState.promise) return catalogState.promise;
    catalogState.state = "loading";
    catalogState.error = "";
    catalogState.code = "";
    const p = (async () => {
        try {
            const resp = await api.fetchApi("/c2c/gnm/creatures", { cache: "no-store" });
            const data = await resp.json().catch(() => null);
            if (!resp.ok || !data || data.ok === false) {
                catalogState.state = "error";
                catalogState.error = String(data?.error || `HTTP ${resp.status}`);
                catalogState.code = String(data?.code || "");
                catalogState.fix = data?.fix || null;
            } else {
                catalogState.state = "ok";
                catalogState.creatures = Array.isArray(data.creatures) ? data.creatures : [];
                catalogState.sliders = Array.isArray(data.sliders) ? data.sliders : [];
                catalogState.folder = String(data.folder || "");
                catalogState.error = "";
                catalogState.code = "";
                catalogState.fix = null;
            }
        } catch (err) {
            catalogState.state = "error";
            catalogState.error = String(err?.message || err || "Failed to load creatures");
        } finally {
            catalogState.promise = null;
        }
        return catalogState;
    })();
    catalogState.promise = p;
    return p;
}

function syncComboValues(node, creatures) {
    const w = widgetByName(node, "creature");
    if (!w || !w.options || !Array.isArray(w.options.values)) return;
    const seen = new Set(w.options.values);
    let added = false;
    for (const c of creatures) {
        if (c && c.usable !== false && c.id && !seen.has(c.id)) {
            w.options.values.push(c.id);
            seen.add(c.id);
            added = true;
        }
    }
    if (added) node.setDirtyCanvas?.(true, true);
}

function parseJsonObject(raw) {
    if (raw && typeof raw === "object" && !Array.isArray(raw)) return { ok: true, obj: { ...raw } };
    const s = String(raw ?? "").trim();
    if (!s || s === "{}") return { ok: true, obj: {} };
    try {
        const parsed = JSON.parse(s);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return { ok: true, obj: parsed };
    } catch (_e) { /* invalid JSON */ }
    return { ok: false, obj: {} };
}

function roundStep(val, step) {
    const s = Number(step);
    const v = Number(val);
    if (!Number.isFinite(v)) return 0;
    const snapped = Number.isFinite(s) && s > 0 ? Math.round(v / s) * s : v;
    return Number(snapped.toFixed(4));
}

function safeHttpsLink(url) {
    if (typeof url !== "string") return "";
    const trimmed = url.trim();
    return trimmed.startsWith("https://") ? trimmed : "";
}

function fmtPx(v) {
    return (v === null || v === undefined || !Number.isFinite(Number(v))) ? "—" : Number(v).toFixed(1);
}

function buildFaceMapSvg(onPickPart) {
    const svg = svgEl("svg", { viewBox: "0 0 100 120", class: "c2c-gnm__svg", role: "img", "aria-label": "GNM face part picker" });

    // Ordered back-to-front so clicking inner features (lips, mouth, nose, eyes, brows) wins over outer head/face.
    const specs = [
        { zone: "neck", part: PARTS.NECK, title: "Head + Neck", tag: "path",
          attrs: { d: "M 34 90 L 34 112 Q 50 118 66 112 L 66 90 Z" } },
        { zone: "head", part: PARTS.HEAD, title: "Full Head", tag: "path",
          attrs: { d: "M 22 48 C 22 14 78 14 78 48 C 78 72 68 94 50 96 C 32 94 22 72 22 48 Z" } },
        { zone: "upper", part: PARTS.UPPER, title: "Upper Face", tag: "path",
          attrs: { d: "M 27 46 C 27 26 73 26 73 46 L 71 58 L 29 58 Z" } },
        { zone: "lower", part: PARTS.LOWER, title: "Lower Face (nose tip to chin)", tag: "path",
          attrs: { d: "M 29 58 L 71 58 C 70 76 62 91 50 93 C 38 91 30 76 29 58 Z" } },
        { zone: "jaw", part: PARTS.JAW, title: "Jaw + Chin", tag: "path",
          attrs: { d: "M 30 68 C 33 83 41 92 50 94 C 59 92 67 83 70 68 L 65 78 C 60 85 55 88 50 88 C 45 88 40 85 35 78 Z" } },
        { zone: "brows", part: PARTS.BROWS, title: "Brows", tag: "path",
          attrs: { d: "M 31 41 Q 38 36 45 40 Q 38 39 31 42 Z M 55 40 Q 62 36 69 41 Q 62 39 55 42 Z" } },
        { zone: "eyes", part: PARTS.EYES, title: "Eyes", tag: "path",
          attrs: { d: "M 32 48 Q 38.5 44 45 48 Q 38.5 52 32 48 Z M 55 48 Q 61.5 44 68 48 Q 61.5 52 55 48 Z" } },
        { zone: "nose", part: PARTS.NOSE, title: "Nose", tag: "path",
          attrs: { d: "M 47 47 L 53 47 L 56 62 Q 50 65 44 62 Z" } },
        { zone: "mouth", part: PARTS.MOUTH, title: "Mouth (lips, teeth, tongue)", tag: "ellipse",
          attrs: { cx: 50, cy: 74, rx: 13, ry: 7.5 } },
        { zone: "lips", part: PARTS.LIPS, title: "Lips Only", tag: "path",
          attrs: { d: "M 39 74 Q 44.5 69.5 50 71.5 Q 55.5 69.5 61 74 Q 55.5 79 50 79 Q 44.5 79 39 74 Z",
                   class: "c2c-gnm__zone c2c-gnm__zone--lips" } },
    ];

    const zoneEls = new Map();
    for (const sp of specs) {
        const el = svgEl(sp.tag, { class: sp.attrs.class || "c2c-gnm__zone", ...sp.attrs });
        el.dataset.zone = sp.zone;
        el.dataset.part = sp.part;
        const titleEl = svgEl("title");
        titleEl.textContent = `${sp.title} — click to select`;
        el.appendChild(titleEl);
        el.addEventListener("pointerdown", (e) => e.stopPropagation());
        el.addEventListener("click", (e) => {
            e.stopPropagation();
            onPickPart(sp.part);
        });
        svg.appendChild(el);
        zoneEls.set(sp.zone, el);
    }

    return { svg, zoneEls };
}

function attachPanel(node) {
    if (node.__c2cGnmPanel) return;
    ensureCss();

    const root = document.createElement("div");
    root.className = "c2c-gnm";

    // Row 1: framing / warning banner
    const banner = document.createElement("div");
    banner.className = "c2c-gnm__banner";
    banner.textContent = "Wide plate in, crop after this node";

    // Row 1b: creature strip + missing/damaged warning + collapsible picker tray
    let pickerOpen = false;
    let pickerQuery = "";
    let lastPickerKey = "";
    let needScrollToActive = false;
    let thumbIo = null;
    let moreSlidersOpen = false;
    let keyEditOpen = false;

    const crow = document.createElement("div");
    crow.className = "c2c-gnm__crow";
    const cleft = document.createElement("div");
    cleft.className = "c2c-gnm__cleft";
    const clabel = document.createElement("span");
    clabel.className = "c2c-gnm__clabel";
    clabel.textContent = "Creature";
    const ctiny = document.createElement("img");
    ctiny.className = "c2c-gnm__ctiny";
    ctiny.alt = "";
    ctiny.style.display = "none";
    const cbadge = document.createElement("span");
    cbadge.className = "c2c-gnm__stat";
    cbadge.textContent = "Human";
    cleft.append(clabel, ctiny, cbadge);

    const cbtns = document.createElement("div");
    cbtns.className = "c2c-gnm__cbtns";
    const btnPick = document.createElement("button");
    btnPick.type = "button";
    btnPick.className = "c2c-gnm__btn";
    btnPick.textContent = "Pick ▸";
    btnPick.title = "Choose a creature";
    btnPick.addEventListener("pointerdown", (e) => e.stopPropagation());
    btnPick.addEventListener("click", (e) => {
        e.stopPropagation();
        pickerOpen = !pickerOpen;
        if (pickerOpen) needScrollToActive = true;
        if (pickerOpen && catalogState.state === "idle") {
            loadCreatureCatalog(false).then(() => {
                if (catalogState.state === "ok") syncComboValues(node, catalogState.creatures);
                schedulePaint();
            });
        }
        schedulePaint();
    });
    const btnRefresh = document.createElement("button");
    btnRefresh.type = "button";
    btnRefresh.className = "c2c-gnm__btn";
    btnRefresh.textContent = "↻";
    btnRefresh.title = "Refresh creature list";
    btnRefresh.addEventListener("pointerdown", (e) => e.stopPropagation());
    btnRefresh.addEventListener("click", (e) => {
        e.stopPropagation();
        loadCreatureCatalog(true).then(() => {
            if (catalogState.state === "ok") syncComboValues(node, catalogState.creatures);
            schedulePaint();
        });
        schedulePaint();
    });
    cbtns.append(btnPick, btnRefresh);
    crow.append(cleft, cbtns);

    const warnBox = document.createElement("div");
    warnBox.className = "c2c-gnm__warnbox";
    warnBox.style.display = "none";
    const warnIco = svgEl("svg", { class: "c2c-gnm__warnico", viewBox: "0 0 16 16", fill: "none", stroke: "currentColor", "stroke-width": "1.5", "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" });
    warnIco.append(
        svgEl("path", { d: "M8 2.2 14.2 13.2H1.8Z" }),
        svgEl("path", { d: "M8 6.2v3.3" }),
        svgEl("circle", { cx: "8", cy: "11.4", r: "0.6", fill: "currentColor", stroke: "none" }),
    );
    const warnTxt = document.createElement("span");
    warnTxt.className = "c2c-gnm__warntxt";
    const warnBtn = document.createElement("button");
    warnBtn.type = "button";
    warnBtn.className = "c2c-gnm__btn";
    warnBtn.textContent = "Choose another creature";
    warnBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    warnBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        pickerOpen = true;
        needScrollToActive = true;
        schedulePaint();
    });
    warnBox.append(warnIco, warnTxt, warnBtn);

    const pickerTray = document.createElement("div");
    pickerTray.className = "c2c-gnm__picker";
    pickerTray.style.display = "none";

    const pickerSearchBar = document.createElement("div");
    pickerSearchBar.className = "c2c-gnm__psearch";
    const pickerInput = document.createElement("input");
    pickerInput.type = "search";
    pickerInput.className = "c2c-gnm__pinput";
    pickerInput.placeholder = "Search creatures…";
    pickerInput.setAttribute("aria-label", "Search creatures");
    for (const ev of ["pointerdown", "mousedown", "wheel", "keydown"]) {
        pickerInput.addEventListener(ev, (e) => e.stopPropagation());
    }
    pickerInput.addEventListener("input", (e) => {
        e.stopPropagation();
        pickerQuery = pickerInput.value;
        schedulePaint();
    });
    const pickerClearBtn = document.createElement("button");
    pickerClearBtn.type = "button";
    pickerClearBtn.className = "c2c-gnm__btn";
    pickerClearBtn.textContent = "×";
    pickerClearBtn.title = "Clear search";
    pickerClearBtn.style.display = "none";
    pickerClearBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    pickerClearBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        pickerQuery = "";
        pickerInput.value = "";
        pickerInput.focus();
        schedulePaint();
    });
    const pickerCount = document.createElement("span");
    pickerCount.className = "c2c-gnm__pcount";
    pickerSearchBar.append(pickerInput, pickerClearBtn, pickerCount);

    const pickerList = document.createElement("div");
    pickerList.className = "c2c-gnm__plist";
    pickerList.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });
    pickerTray.append(pickerSearchBar, pickerList);

    const cinfoCard = document.createElement("div");
    cinfoCard.className = "c2c-gnm__cinfo";
    cinfoCard.style.display = "none";

    const cstrip = document.createElement("div");
    cstrip.className = "c2c-gnm__cstrip";
    cstrip.style.display = "none";

    const slidersBox = document.createElement("div");
    slidersBox.className = "c2c-gnm__sliders";
    slidersBox.style.display = "none";

    // Row 2: face map + quick chips + live parameter readout
    const mid = document.createElement("div");
    mid.className = "c2c-gnm__mid";

    const mapWrap = document.createElement("div");
    mapWrap.className = "c2c-gnm__mapwrap";
    const { svg, zoneEls } = buildFaceMapSvg((part) => {
        setWidgetValue(node, "part", part);
        schedulePaint();
    });
    mapWrap.appendChild(svg);

    const right = document.createElement("div");
    right.className = "c2c-gnm__right";

    const chips = document.createElement("div");
    chips.className = "c2c-gnm__chips";
    const chipMap = new Map();
    for (const qp of QUICK_PARTS) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "c2c-gnm__chip";
        btn.textContent = qp.label;
        btn.title = qp.value;
        btn.addEventListener("pointerdown", (e) => e.stopPropagation());
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            setWidgetValue(node, "part", qp.value);
            schedulePaint();
        });
        chips.appendChild(btn);
        chipMap.set(qp.value, btn);
    }

    const meta = document.createElement("div");
    meta.className = "c2c-gnm__meta";
    right.append(chips, meta);
    mid.append(mapWrap, right);

    // Row 3: scrubbed lip-opening timeline & fit diagnostics
    const tbox = document.createElement("div");
    tbox.className = "c2c-gnm__timeline-box";

    const tbar = document.createElement("div");
    tbar.className = "c2c-gnm__tbar";
    const statsEl = document.createElement("div");
    statsEl.className = "c2c-gnm__stats";

    const nav = document.createElement("div");
    nav.className = "c2c-gnm__nav";
    const mkBtn = (label, title, onClick) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-gnm__btn";
        b.textContent = label;
        b.title = title;
        b.disabled = true;
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            onClick();
        });
        return b;
    };

    let curFrame = 0;
    let raf = 0;

    const getCard = () => node.__c2cGnmCard || null;
    const setFrame = (f) => {
        const card = getCard();
        const n = Number(card?.frames) || 0;
        if (n <= 0) return;
        curFrame = Math.max(0, Math.min(n - 1, Math.round(f)));
        schedulePaint();
    };

    const mkStepBtn = (dir, title, onClick) => {
        const b = mkBtn("", title, onClick);
        b.classList.add("c2c-gnm__btn--icon");
        b.setAttribute("aria-label", title);
        const s = svgEl("svg", { viewBox: "0 0 16 16", fill: "none", stroke: "currentColor", "stroke-width": "1.5", "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" });
        if (dir < 0) {
            s.append(svgEl("path", { d: "M4.5 3.5v9" }), svgEl("path", { d: "M11.5 3.5 6.5 8l5 4.5" }));
        } else {
            s.append(svgEl("path", { d: "M11.5 3.5v9" }), svgEl("path", { d: "M4.5 3.5 9.5 8l-5 4.5" }));
        }
        b.appendChild(s);
        return b;
    };
    const btnPrev = mkStepBtn(-1, "Previous frame", () => setFrame(curFrame - 1));
    const btnNext = mkStepBtn(1, "Next frame", () => setFrame(curFrame + 1));
    const btnWorst = mkBtn("Worst", "Jump to frame with largest lip error", () => {
        const card = getCard();
        const errs = card?.lip_error_px;
        if (!Array.isArray(errs) || !errs.length) return;
        let bestIdx = 0;
        let bestVal = -1;
        for (let i = 0; i < errs.length; i++) {
            const e = Number(errs[i]);
            if (Number.isFinite(e) && e > bestVal) {
                bestVal = e;
                bestIdx = i;
            }
        }
        setFrame(bestIdx);
    });
    const btnLost = mkBtn("Lost", "Jump to next lost frame", () => {
        const lost = getCard()?.lost;
        if (!Array.isArray(lost) || !lost.length) return;
        const next = lost.find((f) => f > curFrame);
        setFrame(next !== undefined ? next : lost[0]);
    });
    const btnNarrow = mkBtn("Narrow", "Jump to next narrow frame", () => {
        const narrow = getCard()?.narrow_frames;
        if (!Array.isArray(narrow) || !narrow.length) return;
        const next = narrow.find((f) => f > curFrame);
        setFrame(next !== undefined ? next : narrow[0]);
    });
    btnNarrow.style.display = "none";
    const btnWide = mkBtn("Wide", "Jump to widest frame", () => {
        const f = getCard()?.peak_frames?.widest;
        if (f !== null && f !== undefined) setFrame(f);
    });
    btnWide.style.display = "none";
    const btnShut = mkBtn("Shut", "Jump to shut frame", () => {
        const f = getCard()?.peak_frames?.shut;
        if (f !== null && f !== undefined) setFrame(f);
    });
    btnShut.style.display = "none";
    const btnTight = mkBtn("Tight", "Jump to narrowest frame", () => {
        const f = getCard()?.peak_frames?.narrowest;
        if (f !== null && f !== undefined) setFrame(f);
    });
    btnTight.style.display = "none";
    nav.append(btnPrev, btnNext, btnWorst, btnLost, btnNarrow, btnWide, btnShut, btnTight);
    tbar.append(statsEl, nav);

    const cv = document.createElement("canvas");
    cv.className = "c2c-gnm__cv";

    const foot = document.createElement("div");
    foot.className = "c2c-gnm__foot";
    const footText = document.createElement("span");
    footText.textContent = "Run once to inspect per-frame lip fit";
    const footFlag = document.createElement("span");
    footFlag.className = "c2c-gnm__flag";
    foot.append(footText, footFlag);

    tbox.append(tbar, cv, foot);

    const keysBox = document.createElement("div");
    keysBox.className = "c2c-gnm__keys";
    keysBox.style.display = "none";

    const inner = document.createElement("div");
    inner.className = "c2c-gnm__inner";
    inner.append(banner, crow, warnBox, pickerTray, cinfoCard, mid, cstrip, slidersBox, tbox, keysBox);
    root.append(inner);

    // Canvas scrubbing interaction
    let scrubbing = false;
    const frameFromPointer = (ev) => {
        const card = getCard();
        const n = Number(card?.frames) || 0;
        if (n <= 1) return 0;
        const br = cv.getBoundingClientRect();
        const u = Math.max(0, Math.min(1, (ev.clientX - br.left) / Math.max(1, br.width)));
        return Math.round(u * (n - 1));
    };
    cv.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        if (!getCard()?.frames) return;
        scrubbing = true;
        try { cv.setPointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
        setFrame(frameFromPointer(e));
    });
    cv.addEventListener("pointermove", (e) => {
        if (!scrubbing) return;
        e.stopPropagation();
        setFrame(frameFromPointer(e));
    });
    const endScrub = (e) => {
        if (!scrubbing) return;
        scrubbing = false;
        try { cv.releasePointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
    };
    cv.addEventListener("pointerup", endScrub);
    cv.addEventListener("pointercancel", endScrub);

    function addPill(container, text, tone = null) {
        const sp = document.createElement("span");
        sp.className = container === meta ? "c2c-gnm__pill" : "c2c-gnm__stat";
        if (tone) sp.dataset.tone = tone;
        sp.textContent = text;
        container.appendChild(sp);
    }

    const GROUP_ORDER = [
        ["apes", "Apes"],
        ["cats", "Cats"],
        ["dogs", "Dogs"],
        ["bears", "Bears"],
        ["hoofed", "Hoofed"],
        ["rodents", "Rodents"],
        ["reptiles", "Reptiles"],
        ["fish", "Fish"],
        ["birds", "Birds"],
        ["fantasy", "Fantasy & Monsters"],
        ["monsters", "Monsters"],
        ["mine", "My creatures"],
    ];
    const GROUP_LABELS = new Map(GROUP_ORDER);

    function renderPickerTray(activeId) {
        if (!pickerOpen) {
            pickerTray.style.display = "none";
            lastPickerKey = "";
            return;
        }
        pickerTray.style.display = "flex";
        pickerClearBtn.style.display = pickerQuery.trim() ? "" : "none";

        const key = [
            activeId, pickerQuery.trim().toLowerCase(),
            catalogState.state, catalogState.creatures.length,
        ].join("|");
        if (key === lastPickerKey) return;
        lastPickerKey = key;

        if (thumbIo) {
            thumbIo.disconnect();
            thumbIo = null;
        }
        pickerList.textContent = "";

        if (typeof IntersectionObserver === "function") {
            thumbIo = new IntersectionObserver((entries) => {
                for (const entry of entries) {
                    if (!entry.isIntersecting) continue;
                    const img = entry.target;
                    const src = img.dataset.src;
                    if (src) {
                        img.src = src;
                        delete img.dataset.src;
                    }
                    thumbIo?.unobserve(img);
                }
            }, { root: pickerList, rootMargin: "80px" });
        }

        const mkCard = (id, name, sub, thumbUrl, usable, warnText) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "c2c-gnm__pcard";
            btn.setAttribute("aria-pressed", String(id === activeId));
            btn.title = usable ? name : (warnText || `${name} (damaged creature file)`);
            if (!usable) {
                btn.dataset.usable = "false";
                btn.disabled = true;
            }
            if (thumbUrl) {
                const img = document.createElement("img");
                img.className = "c2c-gnm__pthumb";
                img.alt = "";
                const resolved = api.apiURL ? api.apiURL(thumbUrl) : thumbUrl;
                if (thumbIo) {
                    img.dataset.src = resolved;
                    thumbIo.observe(img);
                } else {
                    img.src = resolved;
                }
                btn.appendChild(img);
            } else {
                const ph = document.createElement("div");
                ph.className = "c2c-gnm__pthumb";
                ph.textContent = id === "human" ? "H" : "?";
                btn.appendChild(ph);
            }
            const info = document.createElement("div");
            info.className = "c2c-gnm__pinfo";
            const nm = document.createElement("div");
            nm.className = "c2c-gnm__pname";
            nm.textContent = name;
            const sb = document.createElement("div");
            sb.className = "c2c-gnm__psub";
            sb.textContent = usable ? sub : (warnText || "Damaged file");
            info.append(nm, sb);
            btn.appendChild(info);
            btn.addEventListener("pointerdown", (e) => e.stopPropagation());
            btn.addEventListener("click", (e) => {
                e.stopPropagation();
                if (!usable) return;
                setWidgetValue(node, "creature", id);
                pickerOpen = false;
                schedulePaint();
            });
            return btn;
        };

        const q = pickerQuery.trim().toLowerCase();
        const showHuman = !q || "human".includes(q) || "default".includes(q);
        if (showHuman) {
            const hGrid = document.createElement("div");
            hGrid.className = "c2c-gnm__pgrid";
            hGrid.appendChild(mkCard("human", "Human", "default", "", true, ""));
            pickerList.appendChild(hGrid);
        }

        if (catalogState.state === "loading") {
            pickerCount.textContent = "…";
            const msg = document.createElement("div");
            msg.className = "c2c-gnm__psub";
            msg.textContent = "Loading creatures...";
            pickerList.appendChild(msg);
            return;
        }
        if (catalogState.state === "ok" && catalogState.creatures.length === 0) {
            pickerCount.textContent = "0";
            const msg = document.createElement("div");
            msg.className = "c2c-gnm__psub";
            msg.textContent = `No creature files found. Put .npz files into: ${catalogState.folder || "user/default/c2c/creatures"}`;
            pickerList.appendChild(msg);
            return;
        }

        const filtered = [];
        for (const c of catalogState.creatures) {
            const gKey = String(c.group || "other").toLowerCase();
            const gLabel = GROUP_LABELS.get(gKey) || gKey;
            if (q) {
                const hay = `${c.name || ""} ${c.id || ""} ${gKey} ${gLabel}`.toLowerCase();
                if (!hay.includes(q)) continue;
            }
            filtered.push({ c, gKey });
        }
        pickerCount.textContent = `${filtered.length}/${catalogState.creatures.length}`;

        if (!filtered.length && !showHuman) {
            const empty = document.createElement("div");
            empty.className = "c2c-gnm__cstrip";
            const msg = document.createElement("span");
            msg.textContent = `No creatures matching "${pickerQuery.trim()}"`;
            const clr = document.createElement("button");
            clr.type = "button";
            clr.className = "c2c-gnm__btn";
            clr.textContent = "Clear search";
            clr.addEventListener("pointerdown", (e) => e.stopPropagation());
            clr.addEventListener("click", (e) => {
                e.stopPropagation();
                pickerQuery = "";
                pickerInput.value = "";
                schedulePaint();
            });
            empty.append(msg, clr);
            pickerList.appendChild(empty);
            return;
        }

        const byGroup = new Map();
        for (const { c, gKey } of filtered) {
            if (!byGroup.has(gKey)) byGroup.set(gKey, []);
            byGroup.get(gKey).push(c);
        }

        const orderedKeys = [];
        for (const [gKey] of GROUP_ORDER) {
            if (byGroup.has(gKey)) orderedKeys.push(gKey);
        }
        for (const gKey of byGroup.keys()) {
            if (!GROUP_LABELS.has(gKey)) orderedKeys.push(gKey);
        }

        for (const gKey of orderedKeys) {
            const list = byGroup.get(gKey);
            const sec = document.createElement("div");
            sec.className = "c2c-gnm__pgroup";
            const hdr = document.createElement("div");
            hdr.className = "c2c-gnm__pghdr";
            const title = document.createElement("span");
            title.textContent = GROUP_LABELS.get(gKey) || (gKey.charAt(0).toUpperCase() + gKey.slice(1));
            const cnt = document.createElement("span");
            cnt.className = "c2c-gnm__pcount";
            cnt.textContent = String(list.length);
            hdr.append(title, cnt);
            const grid = document.createElement("div");
            grid.className = "c2c-gnm__pgrid";
            for (const c of list) {
                const usable = c.usable !== false;
                const turn = c.turn_ok_deg != null ? ` · ≤${c.turn_ok_deg}°` : "";
                const sub = `${c.lip_quality || "high"}${turn}`;
                grid.appendChild(mkCard(c.id, c.name || c.id, sub, c.thumb || "", usable, c.warning || ""));
            }
            sec.append(hdr, grid);
            pickerList.appendChild(sec);
        }

        if (needScrollToActive) {
            needScrollToActive = false;
            requestAnimationFrame(() => {
                const activeCard = pickerList.querySelector('.c2c-gnm__pcard[aria-pressed="true"]');
                if (!activeCard) return;
                const lr = pickerList.getBoundingClientRect();
                const cr = activeCard.getBoundingClientRect();
                if (lr.height > 0 && cr.height > 0) {
                    pickerList.scrollTop += (cr.top - lr.top) - (lr.height - cr.height) / 2;
                }
            });
        }
    }

    function renderCreatureInfo(creatureVal, creatureObj, drawVal, teethVal, strengthVal, delayVal) {
        const isCreature = creatureVal !== "human";
        const ownOutline = isCreature && OWN_OUTLINE_MODES.has(drawVal);
        mid.style.display = ownOutline ? "none" : "flex";
        cinfoCard.textContent = "";
        cstrip.textContent = "";

        if (!isCreature) {
            cinfoCard.style.display = "none";
            cstrip.style.display = "none";
            return;
        }

        const cName = creatureObj?.name || creatureVal;
        const linkHref = safeHttpsLink(creatureObj?.link);
        const creditTxt = [creatureObj?.credit, creatureObj?.licence].filter(Boolean).join(" · ");

        if (ownOutline) {
            cinfoCard.style.display = "flex";
            cstrip.style.display = "none";
            if (creatureObj?.thumb) {
                const img = document.createElement("img");
                img.className = "c2c-gnm__cthumb";
                img.alt = "";
                img.src = api.apiURL ? api.apiURL(creatureObj.thumb) : creatureObj.thumb;
                cinfoCard.appendChild(img);
            }
            const body = document.createElement("div");
            body.className = "c2c-gnm__cbody";
            const top = document.createElement("div");
            top.className = "c2c-gnm__stats";
            addPill(top, cName);
            addPill(top, `str ${Number(strengthVal).toFixed(2)}`);
            if (Number(delayVal) > 0) addPill(top, `delay +${Number(delayVal).toFixed(2)}f`);
            addPill(top, drawVal.includes("full chin") ? "full chin" : "own outline");
            addPill(top, `teeth: ${teethVal}`);
            body.appendChild(top);
            if (creditTxt || linkHref) {
                const cr = document.createElement("div");
                cr.className = "c2c-gnm__psub";
                if (creditTxt) cr.appendChild(document.createTextNode(creditTxt));
                if (linkHref) {
                    if (creditTxt) cr.appendChild(document.createTextNode(" · "));
                    const a = document.createElement("a");
                    a.className = "c2c-gnm__clink";
                    a.href = linkHref;
                    a.target = "_blank";
                    a.rel = "noopener noreferrer";
                    a.textContent = "source";
                    a.addEventListener("pointerdown", (e) => e.stopPropagation());
                    cr.appendChild(a);
                }
                body.appendChild(cr);
            }
            if (creatureObj?.warning) {
                const wn = document.createElement("div");
                wn.className = "c2c-gnm__psub";
                wn.textContent = creatureObj.warning;
                body.appendChild(wn);
            }
            cinfoCard.appendChild(body);
        } else {
            cinfoCard.style.display = "none";
            cstrip.style.display = "flex";
            const leftTxt = document.createElement("span");
            leftTxt.className = "c2c-gnm__warntxt";
            leftTxt.textContent = [cName, creditTxt, creatureObj?.warning].filter(Boolean).join(" · ");
            cstrip.appendChild(leftTxt);
            if (linkHref) {
                const a = document.createElement("a");
                a.className = "c2c-gnm__clink";
                a.href = linkHref;
                a.target = "_blank";
                a.rel = "noopener noreferrer";
                a.textContent = "source";
                a.addEventListener("pointerdown", (e) => e.stopPropagation());
                cstrip.appendChild(a);
            }
        }
    }

    function renderSliders(creatureVal) {
        slidersBox.textContent = "";
        const sliders = Array.isArray(catalogState.sliders) ? catalogState.sliders : [];
        if (creatureVal === "human" || sliders.length === 0) {
            slidersBox.style.display = "none";
            return;
        }
        slidersBox.style.display = "flex";

        const rawAdjust = widgetByName(node, "creature_adjust")?.value ?? "{}";
        const parsed = parseJsonObject(rawAdjust);
        const adj = parsed.obj;

        const shdr = document.createElement("div");
        shdr.className = "c2c-gnm__shdr";
        const stitle = document.createElement("span");
        stitle.className = "c2c-gnm__clabel";
        stitle.textContent = parsed.ok ? "Creature Sliders" : "Creature Sliders (invalid JSON)";
        const sbtns = document.createElement("div");
        sbtns.className = "c2c-gnm__cbtns";

        const inlineCount = Math.min(4, sliders.length);
        const extraSliders = sliders.slice(inlineCount);
        let extraSetCount = 0;
        let anySet = false;
        for (let i = 0; i < sliders.length; i++) {
            const s = sliders[i];
            const def = Number(s.default ?? 0);
            const cur = Number(adj[s.key] ?? def);
            if (Math.abs(cur - def) >= 1e-6) {
                anySet = true;
                if (i >= inlineCount) extraSetCount++;
            }
        }

        if (extraSliders.length > 0) {
            const btnMore = document.createElement("button");
            btnMore.type = "button";
            btnMore.className = "c2c-gnm__btn";
            const setNote = extraSetCount > 0 ? `, ${extraSetCount} set` : "";
            btnMore.textContent = moreSlidersOpen
                ? `Less sliders ▾`
                : `More sliders (+${extraSliders.length}${setNote}) ▸`;
            btnMore.addEventListener("pointerdown", (e) => e.stopPropagation());
            btnMore.addEventListener("click", (e) => {
                e.stopPropagation();
                moreSlidersOpen = !moreSlidersOpen;
                schedulePaint();
            });
            sbtns.appendChild(btnMore);
        }

        const btnReset = document.createElement("button");
        btnReset.type = "button";
        btnReset.className = "c2c-gnm__btn";
        btnReset.textContent = "Reset";
        btnReset.disabled = !anySet;
        btnReset.addEventListener("pointerdown", (e) => e.stopPropagation());
        btnReset.addEventListener("click", (e) => {
            e.stopPropagation();
            setWidgetValue(node, "creature_adjust", "{}");
            schedulePaint();
        });
        sbtns.appendChild(btnReset);
        shdr.append(stitle, sbtns);
        slidersBox.appendChild(shdr);

        const visibleSliders = moreSlidersOpen ? sliders : sliders.slice(0, inlineCount);
        const grid = document.createElement("div");
        grid.className = "c2c-gnm__sgrid";

        const writeSlider = (s, val) => {
            const next = { ...parseJsonObject(widgetByName(node, "creature_adjust")?.value ?? "{}").obj };
            const def = Number(s.default ?? 0);
            const min = Number(s.min ?? -1);
            const max = Number(s.max ?? 1);
            const clamped = Math.max(min, Math.min(max, roundStep(val, s.step ?? 0.02)));
            if (Math.abs(clamped - def) < 1e-6) delete next[s.key];
            else next[s.key] = clamped;
            setWidgetValue(node, "creature_adjust", Object.keys(next).length ? JSON.stringify(next) : "{}");
        };

        for (const s of visibleSliders) {
            const row = document.createElement("div");
            row.className = "c2c-gnm__srow";
            const def = Number(s.default ?? 0);
            const cur = Number(adj[s.key] ?? def);

            const lbl = document.createElement("span");
            lbl.className = "c2c-gnm__slabel";
            lbl.textContent = s.label || s.key;
            lbl.title = `${s.label || s.key} (double-click to reset)`;

            const rng = document.createElement("input");
            rng.type = "range";
            rng.className = "c2c-gnm__srange";
            rng.min = String(s.min ?? -1);
            rng.max = String(s.max ?? 1);
            rng.step = String(s.step ?? 0.02);
            rng.value = String(cur);

            const valEl = document.createElement("span");
            valEl.className = "c2c-gnm__sval";
            valEl.textContent = cur.toFixed(2);
            valEl.title = "Double-click to reset";

            const stop = (e) => e.stopPropagation();
            rng.addEventListener("pointerdown", stop);
            rng.addEventListener("mousedown", stop);
            rng.addEventListener("input", (e) => {
                e.stopPropagation();
                const v = Number(rng.value);
                valEl.textContent = v.toFixed(2);
                writeSlider(s, v);
            });
            const resetOne = (e) => {
                e.stopPropagation();
                writeSlider(s, def);
                schedulePaint();
            };
            lbl.addEventListener("dblclick", resetOne);
            valEl.addEventListener("dblclick", resetOne);

            row.append(lbl, rng, valEl);
            grid.appendChild(row);
        }
        slidersBox.appendChild(grid);
    }

    function renderKeysEditor(creatureVal, narrowSet) {
        keysBox.textContent = "";
        if (creatureVal === "human") {
            keysBox.style.display = "none";
            return;
        }
        keysBox.style.display = "flex";
        const parsed = parseJsonObject(widgetByName(node, "creature_keys")?.value ?? "{}");
        const keysObj = parsed.obj;
        const fKey = String(curFrame);
        const curEntry = (keysObj[fKey] && typeof keysObj[fKey] === "object") ? keysObj[fKey] : {};
        const keyCount = Object.keys(keysObj).filter((k) => /^\d+$/.test(k)).length;
        const refW = Number.isFinite(Number(keysObj.width)) && Number(keysObj.width) > 0
            ? Math.round(Number(keysObj.width))
            : null;
        const pxUnit = refW ? `px @ ${refW}w` : "px";
        const isNarrowOrKeyed = narrowSet.has(curFrame) || Boolean(keysObj[fKey]);

        const krow = document.createElement("div");
        krow.className = "c2c-gnm__krow";
        const kstat = document.createElement("span");
        kstat.className = "c2c-gnm__psub";
        kstat.textContent = parsed.ok ? `Keys: ${keyCount} frame(s)` : "Keys: invalid JSON";
        const kbtns = document.createElement("div");
        kbtns.className = "c2c-gnm__cbtns";

        const btnToggle = document.createElement("button");
        btnToggle.type = "button";
        btnToggle.className = "c2c-gnm__btn";
        btnToggle.textContent = keyEditOpen ? `Hide f${curFrame} ▾` : `Key f${curFrame} ▸`;
        if (isNarrowOrKeyed) btnToggle.style.borderColor = "var(--cu-warn)";
        btnToggle.addEventListener("pointerdown", (e) => e.stopPropagation());
        btnToggle.addEventListener("click", (e) => {
            e.stopPropagation();
            keyEditOpen = !keyEditOpen;
            schedulePaint();
        });
        kbtns.appendChild(btnToggle);
        krow.append(kstat, kbtns);
        keysBox.appendChild(krow);

        if (!keyEditOpen) return;

        const grid = document.createElement("div");
        grid.className = "c2c-gnm__kgrid";
        const mkField = (label, initVal, step, onCommit) => {
            const wrap = document.createElement("label");
            wrap.className = "c2c-gnm__kfield";
            wrap.textContent = label;
            const inp = document.createElement("input");
            inp.type = "number";
            inp.step = step;
            inp.className = "c2c-gnm__kinput";
            inp.value = (initVal !== undefined && initVal !== null && Number.isFinite(Number(initVal))) ? String(initVal) : "";
            inp.addEventListener("pointerdown", (e) => e.stopPropagation());
            inp.addEventListener("mousedown", (e) => e.stopPropagation());
            inp.addEventListener("change", (e) => {
                e.stopPropagation();
                onCommit();
            });
            wrap.appendChild(inp);
            grid.appendChild(wrap);
            return inp;
        };

        let inL, inR, inJaw, inPucker;
        const commitFrame = () => {
            const next = { ...parseJsonObject(widgetByName(node, "creature_keys")?.value ?? "{}").obj };
            const entry = {};
            const l = inL.value.trim() === "" ? NaN : Number(inL.value);
            const r = inR.value.trim() === "" ? NaN : Number(inR.value);
            const j = inJaw.value.trim() === "" ? NaN : Number(inJaw.value);
            const p = inPucker.value.trim() === "" ? NaN : Number(inPucker.value);
            if (Number.isFinite(l) && Number.isFinite(r)) entry.ends = [Number(l.toFixed(1)), Number(r.toFixed(1))];
            if (Number.isFinite(j)) entry.jaw = Number(j.toFixed(1));
            if (Number.isFinite(p)) entry.pucker = Number(Math.max(0, Math.min(1, p)).toFixed(2));
            if (Object.keys(entry).length) next[fKey] = entry;
            else delete next[fKey];
            setWidgetValue(node, "creature_keys", Object.keys(next).length ? JSON.stringify(next) : "{}");
            schedulePaint();
        };

        inL = mkField(`L ${pxUnit}`, curEntry.ends?.[0], "0.5", commitFrame);
        inR = mkField(`R ${pxUnit}`, curEntry.ends?.[1], "0.5", commitFrame);
        inJaw = mkField(`Jaw ${pxUnit}`, curEntry.jaw, "0.5", commitFrame);
        inPucker = mkField("Pucker", curEntry.pucker, "0.05", commitFrame);
        keysBox.appendChild(grid);

        if (keysObj[fKey]) {
            const btnClr = document.createElement("button");
            btnClr.type = "button";
            btnClr.className = "c2c-gnm__btn";
            btnClr.textContent = `Clear f${curFrame}`;
            btnClr.addEventListener("pointerdown", (e) => e.stopPropagation());
            btnClr.addEventListener("click", (e) => {
                e.stopPropagation();
                const next = { ...parseJsonObject(widgetByName(node, "creature_keys")?.value ?? "{}").obj };
                delete next[fKey];
                setWidgetValue(node, "creature_keys", Object.keys(next).length ? JSON.stringify(next) : "{}");
                schedulePaint();
            });
            kbtns.appendChild(btnClr);
        }
    }

    function paint() {
        raf = 0;
        const part = String(widgetByName(node, "part")?.value ?? PARTS.MOUTH);
        const look = String(widgetByName(node, "look")?.value ?? "studio");
        const opacity = Number(widgetByName(node, "opacity")?.value ?? 1.0);
        const edge = Number(widgetByName(node, "edge_softness")?.value ?? 1.0);
        const grow = Number(widgetByName(node, "grow")?.value ?? 0.0);
        const teeth = String(widgetByName(node, "teeth")?.value ?? "");
        const creatureVal = String(widgetByName(node, "creature")?.value ?? "human");
        const strengthVal = Number(widgetByName(node, "creature_strength")?.value ?? 1.0);
        const drawVal = String(widgetByName(node, "creature_draw")?.value ?? "creature skin, own outline");
        const cTeethVal = String(widgetByName(node, "creature_teeth")?.value ?? "from the creature");
        const delayVal = Number(widgetByName(node, "mouth_delay")?.value ?? 0.0);

        if (creatureVal !== "human" && catalogState.state === "idle") {
            loadCreatureCatalog(false).then(() => {
                if (catalogState.state === "ok") syncComboValues(node, catalogState.creatures);
                schedulePaint();
            });
        }

        const creatureObj = creatureVal === "human"
            ? null
            : catalogState.creatures.find((c) => c.id === creatureVal) || null;
        const isMissing = creatureVal !== "human" && catalogState.state === "ok" && !creatureObj;
        const isDamaged = Boolean(creatureObj && creatureObj.usable === false);

        btnPick.textContent = pickerOpen ? "Pick ▾" : "Pick ▸";
        if (creatureVal !== "human" && creatureObj?.thumb) {
            const thumbSrc = api.apiURL ? api.apiURL(creatureObj.thumb) : creatureObj.thumb;
            if (ctiny.getAttribute("src") !== thumbSrc) ctiny.src = thumbSrc;
            ctiny.style.display = "";
        } else {
            ctiny.style.display = "none";
        }
        if (creatureVal === "human") {
            cbadge.textContent = "Human";
            cbadge.dataset.tone = "";
        } else if (isMissing) {
            cbadge.textContent = `${creatureVal} · not on this machine`;
            cbadge.dataset.tone = "warn";
        } else if (isDamaged) {
            cbadge.textContent = `${creatureObj.name || creatureVal} · damaged file`;
            cbadge.dataset.tone = "warn";
        } else if (creatureObj) {
            cbadge.textContent = `${creatureObj.name || creatureVal} · ${creatureObj.lip_quality || "high"}`;
            cbadge.dataset.tone = "ok";
        } else {
            cbadge.textContent = creatureVal;
            cbadge.dataset.tone = "";
        }

        if (isMissing) {
            warnBox.style.display = "flex";
            warnBox.dataset.tone = "warn";
            warnBtn.style.display = "";
            warnTxt.textContent = `Creature '${creatureVal}' is not on this machine. Put its .npz file into ${catalogState.folder || "user/default/c2c/creatures"}, or choose another creature.`;
        } else if (isDamaged) {
            warnBox.style.display = "flex";
            warnBox.dataset.tone = "warn";
            warnBtn.style.display = "";
            warnTxt.textContent = creatureObj.warning || `Creature '${creatureVal}' is damaged.`;
        } else if (catalogState.state === "error" && (pickerOpen || creatureVal !== "human")) {
            warnBox.style.display = "flex";
            warnBox.dataset.tone = "warn";
            warnBtn.style.display = "none";
            warnTxt.textContent = catalogState.error || "Could not load creature list.";
        } else {
            warnBox.style.display = "none";
        }

        renderPickerTray(creatureVal);
        renderCreatureInfo(creatureVal, creatureObj, drawVal, cTeethVal, strengthVal, delayVal);
        renderSliders(creatureVal);

        // 1. Update SVG face map highlights & live visual feedback for opacity / edge / grow
        const activeList = ACTIVE_ZONES[part] || ACTIVE_ZONES[PARTS.MOUTH];
        const activeSet = new Set(activeList);
        const visOpacity = Number.isFinite(opacity) ? Math.max(0.2, Math.min(1.0, 0.2 + 0.8 * opacity)) : 1.0;
        const growStroke = Number.isFinite(grow) ? Math.max(0.8, Math.min(3.4, 1.5 + grow * 0.09)) : 1.5;
        const blurPx = Number.isFinite(edge) ? Math.max(0, Math.min(2.2, edge * 0.14)) : 0;

        for (const [z, el] of zoneEls.entries()) {
            const on = activeSet.has(z);
            el.dataset.active = on ? "true" : "false";
            el.style.opacity = on ? String(visOpacity) : "0.75";
            el.style.strokeWidth = on ? `${growStroke.toFixed(2)}` : "";
            el.style.filter = (on && blurPx > 0.15) ? `drop-shadow(0 0 ${blurPx.toFixed(1)}px var(--cu-accent))` : "";
        }

        for (const [val, btn] of chipMap.entries()) {
            btn.setAttribute("aria-pressed", String(val === part));
        }

        meta.textContent = "";
        addPill(meta, look);
        addPill(meta, `op ${Number.isFinite(opacity) ? opacity.toFixed(2) : "1.00"}`);
        addPill(meta, `edge ${Number.isFinite(edge) ? edge.toFixed(1) : "1.0"}%`);
        addPill(meta, `grow ${Number.isFinite(grow) ? (grow >= 0 ? `+${grow.toFixed(1)}` : grow.toFixed(1)) : "0.0"}%`);
        if (teeth) {
            const shortTeeth = teeth.startsWith("closed") ? "teeth: closed"
                : teeth.startsWith("none") ? "teeth: dark" : "teeth: auto";
            addPill(meta, shortTeeth);
        }

        // 2. Update banner, summary stats, and timeline canvas from card
        const card = getCard();
        statsEl.textContent = "";
        const nFrames = Number(card?.frames) || 0;
        const hasCard = Boolean(card && nFrames > 0);

        btnPrev.disabled = !hasCard || curFrame <= 0;
        btnNext.disabled = !hasCard || curFrame >= nFrames - 1;
        btnWorst.disabled = !hasCard || !Array.isArray(card?.lip_error_px) || !card.lip_error_px.length;
        btnLost.disabled = !hasCard || !Array.isArray(card?.lost) || !card.lost.length;

        const narrowList = Array.isArray(card?.narrow_frames) ? card.narrow_frames : [];
        const narrowSet = new Set(narrowList);
        const unsureSet = new Set(Array.isArray(card?.unsure_frames) ? card.unsure_frames : []);
        const peaks = card?.peak_frames || null;
        btnNarrow.style.display = hasCard && narrowList.length > 0 ? "" : "none";
        btnWide.style.display = hasCard && peaks && peaks.widest !== null && peaks.widest !== undefined ? "" : "none";
        btnShut.style.display = hasCard && peaks && peaks.shut !== null && peaks.shut !== undefined ? "" : "none";
        btnTight.style.display = hasCard && peaks && peaks.narrowest !== null && peaks.narrowest !== undefined ? "" : "none";

        renderKeysEditor(creatureVal, narrowSet);

        const layoutKey = [
            creatureVal, drawVal, pickerOpen ? 1 : 0, moreSlidersOpen ? 1 : 0,
            keyEditOpen ? 1 : 0, isMissing ? 1 : 0, isDamaged ? 1 : 0,
            catalogState.state, catalogState.creatures.length, catalogState.sliders.length,
            hasCard ? 1 : 0, peaks ? 1 : 0,
        ].join("|");

        if (!hasCard) {
            banner.dataset.tone = "";
            banner.textContent = "Wide plate in, crop after this node";
            addPill(statsEl, "ready");
            footText.textContent = "Run once to inspect per-frame lip fit";
            footFlag.textContent = "";
            footFlag.dataset.tone = "";
            paintCanvas(null);
            syncPanelHeight(layoutKey);
            return;
        }

        const lostSet = new Set(Array.isArray(card.lost) ? card.lost : []);
        const estSet = new Set(Array.isArray(card.estimated) ? card.estimated : []);
        const sealSet = new Set(Array.isArray(card.closed_by_seal) ? card.closed_by_seal : []);
        const cutSet = new Set(Array.isArray(card.scene_cuts) ? card.scene_cuts : []);
        const meanErr = Number(card.stats?.lip_error_px);
        const facesFound = Number(card.faces_found) || 0;
        const faceUsed = Number(card.face_used) || 1;

        if (lostSet.size > 0) {
            banner.dataset.tone = "danger";
            banner.textContent = `${lostSet.size}/${nFrames} lost frame(s) — untouched plate shown there`;
        } else if (Number.isFinite(meanErr) && meanErr > 2.5) {
            banner.dataset.tone = "warn";
            banner.textContent = `Mean lip error ${meanErr.toFixed(1)} px — feed wide uncropped plate`;
        } else {
            banner.dataset.tone = "ok";
            banner.textContent = `Tracked ${nFrames} f cleanly · wide plate in, crop after`;
        }

        addPill(statsEl, `${nFrames}f`);
        if (facesFound > 0) addPill(statsEl, `face ${faceUsed}/${facesFound}`);
        if (Number.isFinite(meanErr)) {
            addPill(statsEl, `err ${meanErr.toFixed(1)}px`, meanErr > 2.5 ? "warn" : "ok");
        }
        if (lostSet.size > 0) addPill(statsEl, `lost ${lostSet.size}`, "danger");
        if (sealSet.size > 0) addPill(statsEl, `seal ${sealSet.size}`, "warn");
        if (cutSet.size > 0) addPill(statsEl, `cuts ${cutSet.size}`);
        if (card.mouth_delay_frames) addPill(statsEl, `delay ${card.mouth_delay_frames}`);
        else if (Number(card.mouth_delay) > 0) addPill(statsEl, `delay +${Number(card.mouth_delay).toFixed(2)}f`);
        if (narrowSet.size > 0) addPill(statsEl, `narrow ${narrowSet.size}`, "warn");
        if (unsureSet.size > 0) addPill(statsEl, `unsure ${unsureSet.size}`, "warn");
        if (card.folds && Number(card.folds.lips_max) > 0) {
            const fPill = document.createElement("span");
            fPill.className = "c2c-gnm__stat";
            fPill.dataset.tone = "warn";
            fPill.textContent = `folds ${card.folds.lips_max}`;
            fPill.title = `worst f${card.folds.worst_frame}, shape ${card.folds.shape_max}`;
            statsEl.appendChild(fPill);
        }

        curFrame = Math.max(0, Math.min(nFrames - 1, curFrame));
        const pVal = card.plate_open_px?.[curFrame];
        const mVal = card.mesh_open_px?.[curFrame];
        const eVal = card.lip_error_px?.[curFrame];
        const crVal = Array.isArray(card.creature_open_px) ? card.creature_open_px[curFrame] : undefined;
        const crPart = Array.isArray(card.creature_open_px) ? ` · cr ${fmtPx(crVal)}` : "";
        footText.textContent = `f${curFrame}/${nFrames - 1} · p ${fmtPx(pVal)} · m ${fmtPx(mVal)}${crPart} · err ${fmtPx(eVal)}px`;

        if (lostSet.has(curFrame)) {
            footFlag.textContent = "LOST (plate)";
            footFlag.dataset.tone = "danger";
        } else if (narrowSet.has(curFrame)) {
            footFlag.textContent = "NARROW";
            footFlag.dataset.tone = "warn";
        } else if (unsureSet.has(curFrame)) {
            footFlag.textContent = "UNSURE TEETH";
            footFlag.dataset.tone = "warn";
        } else if (estSet.has(curFrame)) {
            footFlag.textContent = "ESTIMATED";
            footFlag.dataset.tone = "warn";
        } else if (sealSet.has(curFrame)) {
            footFlag.textContent = "SEALED";
            footFlag.dataset.tone = "warn";
        } else {
            footFlag.textContent = "OK";
            footFlag.dataset.tone = "";
        }

        paintCanvas({ card, lostSet, estSet, sealSet, cutSet, narrowSet });
        syncPanelHeight(layoutKey);
    }

    function paintCanvas(state) {
        const dpr = window.devicePixelRatio || 1;
        const W = Math.max(160, Math.round(cv.clientWidth || 280));
        const H = TIMELINE_H;
        if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
            cv.width = Math.round(W * dpr);
            cv.height = Math.round(H * dpr);
        }
        const g = cv.getContext("2d");
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, W, H);

        const colAccent = resolveColor(root, "--cu-accent", "rgb(244, 63, 94)");
        const colOk = resolveColor(root, "--cu-ok", "rgb(82, 196, 140)");
        const colWarn = resolveColor(root, "--cu-warn", "rgb(212, 166, 90)");
        const colDanger = resolveColor(root, "--cu-danger", "rgb(255, 42, 75)");
        const colDim = resolveColor(root, "--cu-ink-dim", "rgb(142, 127, 135)");
        const colInk = resolveColor(root, "--cu-ink", "rgb(245, 240, 242)");

        if (!state) {
            g.fillStyle = colDim;
            g.font = "11px sans-serif";
            g.textAlign = "center";
            g.textBaseline = "middle";
            g.fillText("No run yet — plate vs mesh lip curve shows here", W / 2, H / 2);
            return;
        }

        const { card, lostSet, estSet, sealSet, cutSet, narrowSet } = state;
        const n = Number(card.frames) || 1;
        const plate = Array.isArray(card.plate_open_px) ? card.plate_open_px : [];
        const mesh = Array.isArray(card.mesh_open_px) ? card.mesh_open_px : [];
        const crOpen = Array.isArray(card.creature_open_px) ? card.creature_open_px : [];

        let vmax = 1.0;
        for (let i = 0; i < n; i++) {
            const a = Number(plate[i]);
            const b = Number(mesh[i]);
            const c = Number(crOpen[i]);
            if (Number.isFinite(a) && a > vmax) vmax = a;
            if (Number.isFinite(b) && b > vmax) vmax = b;
            if (Number.isFinite(c) && c > vmax) vmax = c;
        }
        const padX = 6;
        const padTop = 6;
        const padBot = 9;
        const plotW = Math.max(1, W - padX * 2);
        const plotH = Math.max(1, H - padTop - padBot);
        const xOf = (i) => padX + (n > 1 ? (i / (n - 1)) * plotW : plotW * 0.5);
        const yOf = (v) => padTop + plotH * (1 - Math.max(0, Math.min(1, v / vmax)));

        // Baseline
        g.strokeStyle = colDim;
        g.globalAlpha = 0.25;
        g.lineWidth = 1;
        g.beginPath();
        g.moveTo(padX, padTop + plotH);
        g.lineTo(W - padX, padTop + plotH);
        g.stroke();
        g.globalAlpha = 1;

        // Scene cuts
        if (cutSet.size > 0) {
            g.strokeStyle = colDim;
            g.globalAlpha = 0.55;
            g.setLineDash([2, 2]);
            for (const c of cutSet) {
                const x = xOf(c);
                g.beginPath();
                g.moveTo(x, padTop);
                g.lineTo(x, padTop + plotH);
                g.stroke();
            }
            g.setLineDash([]);
            g.globalAlpha = 1;
        }

        // Lost frame danger bands
        if (lostSet.size > 0) {
            g.fillStyle = colDanger;
            g.globalAlpha = 0.35;
            const bw = Math.max(2, plotW / Math.max(1, n));
            for (const lf of lostSet) {
                g.fillRect(xOf(lf) - bw * 0.5, padTop, bw, plotH);
            }
            g.globalAlpha = 1;
        }

        // Helper to draw a possibly-gapped curve
        const drawCurve = (arr, color, dashed) => {
            g.strokeStyle = color;
            g.lineWidth = dashed ? 1.3 : 1.7;
            if (dashed) g.setLineDash([3, 2]);
            g.beginPath();
            let pen = false;
            for (let i = 0; i < n; i++) {
                const raw = arr[i];
                const v = raw === null || raw === undefined ? NaN : Number(raw);
                if (!Number.isFinite(v)) {
                    pen = false;
                    continue;
                }
                const x = xOf(i);
                const y = yOf(v);
                if (!pen) {
                    g.moveTo(x, y);
                    pen = true;
                } else {
                    g.lineTo(x, y);
                }
            }
            g.stroke();
            if (dashed) g.setLineDash([]);
        };

        drawCurve(plate, colAccent, false);
        drawCurve(mesh, colOk, true);
        if (crOpen.length > 0) {
            const colSeries2 = resolveColor(root, "--cu-series-2", "rgb(110, 180, 255)");
            drawCurve(crOpen, colSeries2, false);
        }

        // Narrow / hand-keyed frame ticks along top
        if (narrowSet && narrowSet.size > 0) {
            g.fillStyle = colWarn;
            for (const nf of narrowSet) {
                g.fillRect(xOf(nf) - 1, 1, 2, 4);
            }
        }
        const keysObj = parseJsonObject(widgetByName(node, "creature_keys")?.value ?? "{}").obj;
        const keyFrames = Object.keys(keysObj).map((k) => Number(k)).filter((k) => Number.isFinite(k));
        if (keyFrames.length > 0) {
            g.fillStyle = colInk;
            for (const kf of keyFrames) {
                g.fillRect(xOf(kf) - 1.5, 1, 3, 4);
            }
        }

        // Sealed / estimated frame ticks along bottom
        if (sealSet.size > 0 || estSet.size > 0) {
            g.fillStyle = colWarn;
            for (const sf of sealSet) {
                g.fillRect(xOf(sf) - 1, H - 5, 2, 3);
            }
            for (const ef of estSet) {
                g.fillRect(xOf(ef) - 1, H - 6, 2, 4);
            }
        }

        // Playhead
        const px = xOf(curFrame);
        g.strokeStyle = colInk;
        g.globalAlpha = 0.85;
        g.lineWidth = 1.2;
        g.beginPath();
        g.moveTo(px, 2);
        g.lineTo(px, H - 2);
        g.stroke();
        g.globalAlpha = 1;
    }

    function schedulePaint() {
        if (!raf) raf = requestAnimationFrame(paint);
    }

    // Hook watched widgets non-destructively so card/widget changes update the face map live
    const origCbs = [];
    for (const wName of WATCHED_WIDGETS) {
        const w = widgetByName(node, wName);
        if (!w) continue;
        const prev = w.callback;
        origCbs.push([w, prev]);
        w.callback = function (...args) {
            const r = prev?.apply(this, args);
            schedulePaint();
            return r;
        };
    }

    let panelReserved = PANEL_MIN_H + 2 * PANEL_MARGIN;
    let lastLayoutKey = null;
    let prevMinNodeH = null;
    const panelWidget = mountPanel(node, "c2c_gnm_guide_panel", root, {
        minHeight: PANEL_MIN_H,
        margin: PANEL_MARGIN,
    });
    panelWidget.onPanelResize = () => schedulePaint();

    function syncPanelHeight(layoutKey) {
        if (!layoutKey || layoutKey === lastLayoutKey) return;
        if (!root.isConnected || (root.clientWidth || 0) < 200) return;
        const innerH = Math.ceil(inner.offsetHeight || 0);
        if (innerH <= 0) return;
        lastLayoutKey = layoutKey;
        const needed = Math.min(PANEL_MAX_H, Math.max(PANEL_MIN_H, innerH + 14)) + 2 * PANEL_MARGIN;
        if (needed !== panelReserved) {
            panelReserved = needed;
            panelWidget.computeSize = (w) => [w, panelReserved];
            if (panelWidget.options) panelWidget.options.getMinHeight = () => panelReserved;
        }
        if (vueNodesActive()) {
            try { vueFitNodeHeight(node); } catch (_e) { /* ignore */ }
            return;
        }
        if (node.size && node.size.length >= 2) {
            const minNodeH = node.computeSize?.()?.[1];
            if (Number.isFinite(minNodeH)) {
                const userResized = prevMinNodeH !== null && node.size[1] > prevMinNodeH + 24;
                if (minNodeH > node.size[1] || (!userResized && minNodeH < node.size[1])) {
                    node.setSize?.([node.size[0], minNodeH]);
                }
                prevMinNodeH = minNodeH;
            }
        }
        node.setDirtyCanvas?.(true, true);
    }

    function clampBloatedHeight() {
        if (window.LiteGraph?.vueNodesMode) return;
        if (!node.size || node.size.length < 2) return;
        const minNodeH = node.computeSize?.()?.[1];
        if (Number.isFinite(minNodeH) && node.size[1] > minNodeH + 800) {
            delete node.__c2cSavedH;
            if (node.__c2cSavedHTimer) {
                clearTimeout(node.__c2cSavedHTimer);
                delete node.__c2cSavedHTimer;
            }
            node.setSize?.([node.size[0], minNodeH]);
            node.setDirtyCanvas?.(true, true);
        }
    }

    const origRemoved = node.onRemoved;
    node.onRemoved = function (...args) {
        if (raf) {
            cancelAnimationFrame(raf);
            raf = 0;
        }
        for (const [w, prev] of origCbs) {
            try { w.callback = prev; } catch (_e) { /* ignore */ }
        }
        return origRemoved?.apply(this, args);
    };

    node.__c2cGnmPanel = { schedulePaint, setFrame, syncPanelHeight, clampBloatedHeight };
    schedulePaint();
}

export const extensionDef = {
    name: "C2C.GNMFaceGuide",
    beforeRegisterNodeDef(nodeType) {
        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const r = origCreated?.apply(this, args);
            attachPanel(this);
            return r;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            const r = origConfigure?.apply(this, args);
            attachPanel(this);
            const tok = (this.__c2cGnmCfgTok = (this.__c2cGnmCfgTok || 0) + 1);
            this.__c2cGnmPanel?.clampBloatedHeight();
            queueMicrotask(() => {
                if (this.__c2cGnmCfgTok === tok) this.__c2cGnmPanel?.clampBloatedHeight();
            });
            if (typeof requestAnimationFrame === "function") {
                requestAnimationFrame(() => {
                    if (this.__c2cGnmCfgTok === tok) this.__c2cGnmPanel?.clampBloatedHeight();
                });
            }
            this.__c2cGnmPanel?.schedulePaint();
            return r;
        };

        const origExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message, ...rest) {
            const r = origExecuted?.apply(this, [message, ...rest]);
            const card = message?.c2c_gnm_guide?.[0];
            if (card && typeof card === "object") {
                this.__c2cGnmCard = card;
                attachPanel(this);
                this.__c2cGnmPanel?.schedulePaint();
            }
            return r;
        };
    },
};

export default extensionDef;
