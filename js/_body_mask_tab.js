/**
 * _body_mask_tab.js - Mask tab for the Body & Creature Resize window (L9.519 S1).
 *
 * Pure DOM (createElement + textContent; never innerHTML with user text).
 * All server communication goes through a single adapter object.
 *
 * License: Apache-2.0
 */

import { button, section } from "./c2c_ui/components.js";

const STYLE_ID = "c2c-body-mask-tab-styles";
const SVG_NS = "http://www.w3.org/2000/svg";

const IS_OPTIONS = [
    { value: "person", label: "Person" },
    { value: "bird", label: "Bird" },
    { value: "snake", label: "Snake" },
    { value: "four", label: "Four-legged" },
    { value: "any", label: "Anything" },
    { value: "front", label: "In front" },
    { value: "ignore", label: "Ignore" },
];

const ERROR_COPY = {
    not_wired: "Mask server routes are not wired yet. You can still place points and boxes.",
    no_finder: "No auto finder is installed. Get a finder model or click the subject directly.",
    finder_failed: "The finder model could not be loaded.",
    words: "The installed finder does not know one or more of those words.",
    no_tracker: "Cutting and tracking needs a SAM 2.1 model.",
    nothing_found: "Nothing matching that search was found in this clip.",
    clip_gone: "The preview clip is no longer available. Refresh frames and try again.",
    bad_request: "The request could not be completed. Add a + point or box first.",
    low_memory: "Not enough GPU memory for that model. Try a smaller model.",
    local_only: "Model downloads are only allowed from the local machine.",
    never_download: "Downloads are disabled in C2C settings (Never download models).",
    disk: "Not enough free disk space for this download.",
    failed: "The operation failed. Check ComfyUI logs for details.",
};

const CSS = `
.c2c-mask-root [hidden],
.c2c-mask-pane [hidden],
.c2c-mask-pane[hidden] { display: none !important; }   /* .c2c-ui-btn's display:inline-flex would beat [hidden] */
.c2c-mask-root {
  display: flex;
  width: 100%;
  height: 100%;
  min-width: 0;
  min-height: 0;
  background: var(--cu-ground);
  color: var(--cu-ink);
  font-family: var(--cu-font-ui);
  font-size: 12px;
}
.c2c-mask-pane {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-height: 100%;
}
.c2c-mask-pane[hidden] {
  display: none !important;
}
.c2c-mask-root > .c2c-mask-pane--left {
  width: 220px;
  padding: 8px 10px;
  border-right: 1px solid var(--cu-edge);
  background: var(--cu-panel);
  overflow-y: auto;
  flex-shrink: 0;
}
.c2c-mask-root > .c2c-mask-pane--right {
  width: 268px;
  padding: 8px 10px;
  border-left: 1px solid var(--cu-edge);
  background: var(--cu-panel);
  overflow-y: auto;
  flex-shrink: 0;
}
.c2c-mask-standalone-stage {
  position: relative;
  flex: 1 1 auto;
  min-width: 160px;
  min-height: 160px;
  background: var(--cu-ground);
  overflow: hidden;
}
.c2c-mask-overlay {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  touch-action: none;
  z-index: 2;
}
.c2c-mask-overlay[hidden] {
  display: none !important;
}
.c2c-mask-banner {
  position: absolute;
  top: 8px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 5;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 8px;
  padding: 6px 10px;
  border-radius: 6px;
  background: color-mix(in srgb, var(--cu-panel) 94%, transparent);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink);
  font-size: 11.5px;
  max-width: calc(100% - 24px);
}
.c2c-mask-banner[hidden] {
  display: none !important;
}
.c2c-mask-banner--warn {
  border-color: var(--cu-warn);
  color: var(--cu-warn);
}
.c2c-mask-banner--danger {
  border-color: var(--cu-danger);
  color: var(--cu-danger);
}
@keyframes c2c-mask-banner-flash {
  0%   { box-shadow: 0 0 0 2px color-mix(in srgb, currentColor 55%, transparent); transform: translateX(-50%) scale(1.03); }
  100% { box-shadow: 0 0 0 0 transparent; transform: translateX(-50%) scale(1); }
}
.c2c-mask-banner.is-flash {
  animation: c2c-mask-banner-flash 0.35s ease-out;
}
.c2c-mask-banner__dismiss {
  margin-left: auto;
  padding: 1px 6px;
  border-radius: 4px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised);
  color: var(--cu-ink-soft);
  font-size: 10.5px;
  cursor: pointer;
}
.c2c-mask-banner__dismiss:hover {
  color: var(--cu-ink);
  border-color: var(--cu-accent);
}
.c2c-mask-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.c2c-mask-obj {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 5px 6px;
  border-radius: 5px;
  border: 1px solid transparent;
  background: var(--cu-sunken);
  color: var(--cu-ink);
  cursor: pointer;
  min-width: 0;
}
.c2c-mask-obj:hover {
  border-color: var(--cu-edge-strong);
}
.c2c-mask-obj.is-selected {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 14%, var(--cu-sunken));
}
.c2c-mask-obj.is-hidden {
  opacity: 0.55;
}
.c2c-mask-obj.is-error {
  border-color: var(--cu-danger);
  background: color-mix(in srgb, var(--cu-danger) 14%, var(--cu-sunken));
}
.c2c-mask-obj__top {
  display: flex;
  align-items: center;
  gap: 5px;
  min-width: 0;
}
.c2c-mask-obj__dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
}
.c2c-mask-obj__name {
  flex: 1 1 auto;
  min-width: 0;
  font-size: 11.5px;
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.c2c-mask-obj__name-input {
  flex: 1 1 auto;
  min-width: 0;
  height: 20px;
  padding: 0 4px;
  border-radius: 4px;
  border: 1px solid var(--cu-accent);
  background: var(--cu-ground);
  color: var(--cu-ink);
  font: inherit;
  font-size: 11.5px;
}
.c2c-mask-obj__bottom {
  display: flex;
  align-items: center;
  gap: 5px;
}
.c2c-mask-obj__is-lbl {
  font-size: 10px;
  color: var(--cu-ink-dim);
  flex-shrink: 0;
}
.c2c-mask-obj__select {
  flex: 1 1 auto;
  min-width: 0;
  height: 22px;
  padding: 0 4px;
  border-radius: 4px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised);
  color: var(--cu-ink);
  font: inherit;
  font-size: 11px;
}
.c2c-mask-eye {
  width: 22px;
  height: 22px;
  padding: 0;
  border: 1px solid transparent;
  border-radius: 4px;
  background: transparent;
  color: var(--cu-ink-soft);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  flex-shrink: 0;
}
.c2c-mask-eye:hover {
  border-color: var(--cu-edge-strong);
  background: var(--cu-raised);
  color: var(--cu-ink);
}
.c2c-mask-eye.is-off {
  color: var(--cu-ink-dim);
  opacity: 0.6;
}
.c2c-mask-mini-btn {
  padding: 2px 6px;
  font-size: 10.5px;
  border-radius: 4px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised);
  color: var(--cu-ink-soft);
  cursor: pointer;
  flex-shrink: 0;
}
.c2c-mask-mini-btn:hover:not(:disabled) {
  border-color: var(--cu-accent);
  color: var(--cu-ink);
}
.c2c-mask-mini-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}
.c2c-mask-mini-btn--primary {
  background: var(--cu-accent);
  border-color: var(--cu-accent);
  color: var(--cu-on-accent);
  font-weight: 600;
}
.c2c-mask-mini-btn--primary:hover:not(:disabled) {
  background: var(--cu-accent-hover);
  color: var(--cu-on-accent);
}
.c2c-mask-mini-btn--danger {
  border-color: var(--cu-danger);
  color: var(--cu-danger);
}
.c2c-mask-row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.c2c-mask-find-row {
  display: flex;
  gap: 5px;
}
.c2c-mask-input {
  flex: 1 1 auto;
  min-width: 0;
  height: 26px;
  padding: 0 7px;
  border-radius: 5px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-sunken);
  color: var(--cu-ink);
  font: inherit;
  font-size: 11.5px;
}
.c2c-mask-input:focus {
  outline: none;
  border-color: var(--cu-accent);
}
.c2c-mask-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.c2c-mask-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 3px 7px;
  border-radius: 10px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-sunken);
  color: var(--cu-ink);
  font-size: 11px;
  cursor: pointer;
}
.c2c-mask-chip:hover {
  border-color: var(--cu-accent);
  background: var(--cu-raised);
}
.c2c-mask-chip:focus-visible {
  outline: 1.5px solid var(--cu-accent);
  outline-offset: 1px;
  border-color: var(--cu-accent);
  background: var(--cu-raised);
}
.c2c-mask-chip--muted {
  opacity: 0.65;
  border-style: dashed;
  color: var(--cu-ink-dim);
}
.c2c-mask-chip--muted:hover,
.c2c-mask-chip--muted:focus-visible {
  opacity: 0.95;
  color: var(--cu-ink);
}
.c2c-mask-chip__score {
  color: var(--cu-ink-dim);
  font-size: 10px;
  font-variant-numeric: tabular-nums;
}
.c2c-mask-badge {
  display: inline-flex;
  align-items: center;
  padding: 0 5px;
  border-radius: 4px;
  font-size: 9.5px;
  font-weight: 600;
  line-height: 1.5;
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink-soft);
  background: var(--cu-raised);
}
.c2c-mask-badge--warn {
  border-color: var(--cu-warn);
  color: var(--cu-warn);
}
.c2c-mask-badge--ok {
  border-color: var(--cu-ok);
  color: var(--cu-ok);
}
.c2c-mask-badge--nc {
  border-color: var(--cu-danger);
  color: var(--cu-danger);
}
.c2c-mask-empty-finder {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px;
  border-radius: 6px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge-strong);
}
.c2c-mask-empty-finder[hidden] {
  display: none !important;
}
.c2c-mask-empty-finder__title {
  margin: 0;
  font-size: 11.5px;
  font-weight: 600;
  color: var(--cu-ink);
}
.c2c-mask-note {
  margin: 0;
  font-size: 11px;
  color: var(--cu-ink-dim);
  line-height: 1.35;
}
.c2c-mask-note--warn {
  color: var(--cu-warn);
}
.c2c-mask-note--danger {
  color: var(--cu-danger);
}
.c2c-mask-model {
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding: 6px 7px;
  border-radius: 5px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-sunken);
}
.c2c-mask-model.is-selected {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 12%, var(--cu-sunken));
}
.c2c-mask-model.is-selectable {
  cursor: pointer;
}
.c2c-mask-model__head {
  display: flex;
  align-items: center;
  gap: 5px;
  min-width: 0;
}
.c2c-mask-model__title {
  flex: 1 1 auto;
  min-width: 0;
  font-size: 11.5px;
  font-weight: 600;
  color: var(--cu-ink);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.c2c-mask-model__use {
  font-size: 10.5px;
  color: var(--cu-ink-soft);
  line-height: 1.3;
}
.c2c-mask-model__meta {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 5px;
  font-size: 10px;
  color: var(--cu-ink-dim);
}
.c2c-mask-model__link {
  color: var(--cu-accent);
  text-decoration: none;
}
.c2c-mask-model__link:hover {
  text-decoration: underline;
}
.c2c-mask-model-summary {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  min-width: 0;
}
.c2c-mask-model-summary__lines {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.c2c-mask-model-summary__line {
  font-size: 11px;
  color: var(--cu-ink);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.c2c-mask-model-summary__label {
  color: var(--cu-ink-dim);
}
.c2c-mask-confirm {
  display: flex;
  flex-direction: column;
  gap: 5px;
  margin-top: 4px;
  padding: 6px;
  border-radius: 5px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-warn);
  font-size: 10.5px;
  color: var(--cu-ink);
}
.c2c-mask-progress {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.c2c-mask-progress[hidden] {
  display: none !important;
}
.c2c-mask-progress__track {
  width: 100%;
  height: 6px;
  border-radius: 3px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
  overflow: hidden;
}
.c2c-mask-progress__fill {
  height: 100%;
  width: 0%;
  background: var(--cu-accent);
  transition: width 0.15s linear;
}
.c2c-mask-progress__row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 10.5px;
  color: var(--cu-ink-soft);
  font-variant-numeric: tabular-nums;
}
.c2c-mask-tool-active {
  background: var(--cu-accent) !important;
  border-color: var(--cu-accent) !important;
  color: var(--cu-on-accent) !important;
  font-weight: 600;
}
.c2c-mask-problems {
  display: flex;
  align-items: center;
  gap: 6px;
}
.c2c-mask-problems__count {
  flex: 1 1 auto;
  text-align: center;
  font-size: 11px;
  color: var(--cu-ink-soft);
  font-variant-numeric: tabular-nums;
}
`;

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = CSS;
    document.head.appendChild(style);
}

function clone(v) {
    return v === undefined ? undefined : JSON.parse(JSON.stringify(v));
}

function clamp01(v) {
    return Math.min(1, Math.max(0, Number(v) || 0));
}

function r5(v) {
    return Math.round(clamp01(v) * 1e5) / 1e5;
}

function formatSizeMb(mb) {
    const n = Number(mb);
    if (!Number.isFinite(n) || n <= 0) return "";
    if (n >= 1000) return `${(n / 1000).toFixed(2)} GB`;
    return `${Math.round(n)} MB`;
}

function makeEyeSvg(on) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("width", "13");
    svg.setAttribute("height", "13");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.5");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    const addPath = (d) => {
        const p = document.createElementNS(SVG_NS, "path");
        p.setAttribute("d", d);
        svg.appendChild(p);
    };
    if (on) {
        addPath("M1.5 8s2.5-4.2 6.5-4.2S14.5 8 14.5 8s-2.5 4.2-6.5 4.2S1.5 8 1.5 8z");
        const c = document.createElementNS(SVG_NS, "circle");
        c.setAttribute("cx", "8");
        c.setAttribute("cy", "8");
        c.setAttribute("r", "2");
        svg.appendChild(c);
    } else {
        addPath("M2 2l12 12");
        addPath("M6.6 6.7a2 2 0 0 0 2.7 2.7");
        addPath("M9.9 4.1A6.8 6.8 0 0 1 14.5 8s-1.2 2-3.2 3.2");
        addPath("M5.2 4.6C3 5.7 1.5 8 1.5 8s2.5 4.2 6.5 4.2c.8 0 1.6-.1 2.3-.4");
    }
    return svg;
}

function resolveCanvasPalette(el) {
    const cs = el && typeof getComputedStyle === "function" ? getComputedStyle(el) : null;
    const get = (name, fb) => {
        const v = cs ? (cs.getPropertyValue(name) || "").trim() : "";
        return v && !v.startsWith("var(") ? v : fb;
    };
    return {
        ground: get("--cu-ground", "#07081a"),
        panel: get("--cu-panel", "#1e1f47"),
        ink: get("--cu-ink", "#eceaf8"),
        dim: get("--cu-ink-dim", "#9c99cc"),
        accent: get("--cu-accent", "#b494ff"),
        ok: get("--cu-ok", "#7fe0ab"),
        warn: get("--cu-warn", "#f3d288"),
        danger: get("--cu-danger", "#ff4d6a"),
        series: [
            get("--cu-series-5", "#7fd4f2"),
            get("--cu-series-1", "#b494ff"),
            get("--cu-series-2", "#76dccb"),
            get("--cu-series-3", "#f3d288"),
            get("--cu-series-4", "#f27a92"),
            get("--cu-series-6", "#8ee09d"),
        ],
    };
}

function hexToRgba(color, alpha) {
    const s = String(color || "").trim();
    const hex = s.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
    if (hex) {
        let h = hex[1];
        if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
        const r = parseInt(h.slice(0, 2), 16);
        const g = parseInt(h.slice(2, 4), 16);
        const b = parseInt(h.slice(4, 6), 16);
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
    const rgb = s.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/i);
    if (rgb) return `rgba(${rgb[1]}, ${rgb[2]}, ${rgb[3]}, ${alpha})`;
    return `rgba(127, 212, 242, ${alpha})`;
}

function sanitizeObjForSave(obj) {
    const out = {
        id: Number(obj.id) || 1,
        label: String(obj.label || "Subject"),
        is: String(obj.is || "any"),
        keys: {},
    };
    const keys = obj.keys && typeof obj.keys === "object" ? obj.keys : {};
    for (const [fKey, entry] of Object.entries(keys)) {
        if (!entry || typeof entry !== "object") continue;
        const boxes = Array.isArray(entry.boxes)
            ? entry.boxes
                .filter((b) => b && Array.isArray(b.box) && b.box.length === 4)
                .map((b) => ({ box: b.box.map(r5), label: b.label === 0 ? 0 : 1 }))
            : [];
        const points = Array.isArray(entry.points)
            ? entry.points
                .filter((p) => p && Number.isFinite(Number(p.x)) && Number.isFinite(Number(p.y)))
                .map((p) => ({ x: r5(p.x), y: r5(p.y), label: p.label === 0 ? 0 : 1 }))
            : [];
        if (!boxes.length && !points.length) continue;
        const cleanEntry = { boxes, points };
        if (Number.isInteger(entry.turn) && entry.turn > 0 && !boxes.length && points.every((p) => p.label === 0)) {
            cleanEntry.turn = entry.turn;
        }
        out.keys[String(fKey)] = cleanEntry;
    }
    return out;
}

function nextFreeId(objects) {
    let max = 0;
    for (const o of objects || []) {
        const id = Number(o?.id) || 0;
        if (id > max) max = id;
    }
    return max + 1;
}

function nextTurn(obj) {
    let max = 0;
    for (const entry of Object.values(obj?.keys || {})) {
        const t = Number(entry?.turn) || 0;
        if (t > max) max = t;
    }
    return max + 1;
}

function isCutOnlyEntry(entry) {
    if (!entry) return false;
    const boxes = entry.boxes || [];
    const points = entry.points || [];
    return boxes.length === 0 && points.length > 0 && points.every((p) => p.label === 0);
}

const LOW_CONF_THRESHOLD = 0.70;

function chipDisplayLabel(c) {
    const raw = String(c?.label || "Subject");
    if (c?.is !== "person" && /^Creature(?:\s|$)/i.test(raw)) {
        return raw.replace(/^Creature/i, "Other");
    }
    return raw;
}

function formatError(err) {
    if (!err) return { code: "failed", message: ERROR_COPY.failed, fix: [] };
    const normalize = (s) => String(s)
        .replace(/\bonly - clicks\b/g, "only \u2212 clicks")
        .replace(/\bUse - on\b/g, "Use \u2212 on");
    if (typeof err === "string") return { code: "failed", message: normalize(err), fix: [] };
    const code = String(err.code || "failed");
    const message = normalize(err.error || err.message || ERROR_COPY[code] || ERROR_COPY.failed);
    const fix = Array.isArray(err.fix) ? err.fix : [];
    return { code, message, fix };
}

function isTypingTarget(target) {
    return !!(target && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName || "")));
}

function expandSpans(spans, maxFrames) {
    const out = [];
    for (const sp of spans || []) {
        if (!Array.isArray(sp) || sp.length < 2) continue;
        const a = Math.max(0, sp[0] | 0);
        const b = Math.min(Math.max(0, (maxFrames | 0) - 1), sp[1] | 0);
        for (let f = a; f <= b; f++) out.push(f);
    }
    return out;
}

/**
 * Default stub adapter. All async methods reject with { code: "not_wired" }.
 */
export function makeMaskAdapter(_node) {
    const notWired = () => Promise.reject({
        ok: false,
        code: "not_wired",
        error: ERROR_COPY.not_wired,
    });
    return {
        listModels: () => notWired(),
        getModel: (_id) => notWired(),
        downloadProgress: (_job) => notWired(),
        cancelDownload: (_job) => notWired(),
        find: (_opts) => notWired(),
        click: (_opts) => notWired(),
        track: (_opts) => notWired(),
        cancel: () => notWired(),
        masks: (_opts) => notWired(),
        maskUrl: (_mid, _frame) => "",
    };
}

export default makeMaskAdapter;

/**
 * Create the Mask tab UI and controller.
 *
 * @param {{
 *   host: HTMLElement | { left?: HTMLElement, right?: HTMLElement, stage?: HTMLElement,
 *                         toScreen?: (pt: [number, number]) => [number, number],
 *                         toFrame?: (cx: number, cy: number) => [number, number],
 *                         frameSize?: () => [number, number] | null,
 *                         onMaskSpans?: (spans: { known: number[][], empty: number[][] }) => void },
 *   adapter?: ReturnType<typeof makeMaskAdapter>,
 *   getFrame: () => number,
 *   setFrame: (f: number) => void,
 *   frameCount: () => number,
 *   getState: () => object | null,
 *   setState: (next: object) => void,
 *   onChange?: () => void,
 * }} opts
 */
export function createMaskTab({
    host,
    adapter,
    getFrame,
    setFrame,
    frameCount,
    getState,
    setState,
    onChange,
}) {
    ensureStyles();

    const api = adapter || makeMaskAdapter(null);
    const isHostEl = typeof HTMLElement !== "undefined" && host instanceof HTMLElement;
    const hostObj = !isHostEl && host && typeof host === "object" ? host : null;

    // ── Runtime State ───────────────────────────────────────────────────────────────────────────────────────
    let visible = false;
    let destroyed = false;
    let tool = "point"; // "point" | "box"
    let selectedObjId = null;
    let selectedMark = null; // { objId, frame, kind: "point"|"box", index }
    const hiddenObjIds = new Set();

    let modelsList = [];
    let neverDownload = false;
    let modelsLoaded = false;
    let modelsExpanded = false;
    let finderDismissed = false;
    let confirmModelId = null; // which model row currently shows inline size+licence confirm
    const activeDownloads = new Map(); // modelId -> { job, pct, text, timer }

    let chips = []; // last find() results (with chip metadata, not saved)
    let hoveredChip = null; // chip currently hovered or keyboard-focused
    let errorObjId = null; // subject row highlighted as blocking Track
    let findWordsSummary = "";
    let findNote = "";
    let findFix = [];
    let finding = false;

    let tracking = false;
    let trackDone = 0;
    let trackTotal = 0;
    let trackPollTimer = 0;

    let masksInfo = {}; // { [objId]: { id: MID, known: [[a,b]], empty: [[a,b]] } }
    let keyPolled = false; // a reopened window asks once for the stored track, as soon as the clip key is known
    const maskImgCache = new Map(); // `${mid}:${frame}` -> HTMLImageElement | "loading" | "missing"

    let problemFrames = [];
    let problemIdx = -1;

    let boxDrag = null; // { sx, sy, cx, cy } in normalized 0..1 coords
    let palette = null;
    let ro = null;

    // ── State Helpers ───────────────────────────────────────────────────────────────────────────────────────
    function readTabState() {
        const raw = typeof getState === "function" ? getState() : null;
        if (!raw || typeof raw !== "object") {
            return { objects: [], model: "auto", finder: "auto", words: "" };
        }
        return {
            objects: Array.isArray(raw.objects) ? raw.objects.map(sanitizeObjForSave) : [],
            model: typeof raw.model === "string" && raw.model ? raw.model : "auto",
            finder: typeof raw.finder === "string" && raw.finder ? raw.finder : "auto",
            words: typeof raw.words === "string" ? raw.words : "",
        };
    }

    let tabState = readTabState();
    if (tabState.objects.length) selectedObjId = tabState.objects[0].id;

    function commitState(notify = true) {
        const clean = {
            objects: tabState.objects.map(sanitizeObjForSave),
            model: tabState.model || "auto",
            finder: tabState.finder || "auto",
            words: tabState.words || "",
        };
        if (typeof setState === "function") setState(clean);
        if (notify && typeof onChange === "function") onChange();
    }

    function curFrame() {
        return Math.max(0, (typeof getFrame === "function" ? getFrame() : 0) | 0);
    }

    function totalFrames() {
        return Math.max(0, (typeof frameCount === "function" ? frameCount() : 0) | 0);
    }

    function selectedObj() {
        if (!tabState.objects.length) return null;
        return tabState.objects.find((o) => o.id === selectedObjId) || tabState.objects[0] || null;
    }

    function colorForObj(obj) {
        const idx = Math.max(0, tabState.objects.findIndex((o) => o.id === obj.id));
        const series = palette?.series || ["#7fd4f2", "#b494ff", "#76dccb", "#f3d288", "#f27a92", "#8ee09d"];
        return series[idx % series.length];
    }

    // ── DOM Construction (Pure DOM, zero innerHTML) ─────────────────────────────────────────────────────────
    const leftEl = document.createElement("div");
    leftEl.className = "c2c-mask-pane c2c-mask-pane--left";
    leftEl.hidden = true;

    const rightEl = document.createElement("div");
    rightEl.className = "c2c-mask-pane c2c-mask-pane--right";
    rightEl.hidden = true;

    const ovCanvas = document.createElement("canvas");
    ovCanvas.className = "c2c-mask-overlay";
    ovCanvas.setAttribute("aria-label", "Mask marks overlay");
    ovCanvas.hidden = true;

    const bannerEl = document.createElement("div");
    bannerEl.className = "c2c-mask-banner";
    bannerEl.hidden = true;

    let rootEl = leftEl;
    let stageParent = null;

    if (hostObj) {
        hostObj.left?.appendChild(leftEl);
        hostObj.right?.appendChild(rightEl);
        if (hostObj.stage) {
            stageParent = hostObj.stage;
            hostObj.stage.append(ovCanvas, bannerEl);
        }
        rootEl = leftEl;
    } else {
        rootEl = document.createElement("div");
        rootEl.className = "c2c-mask-root";
        rootEl.hidden = true;
        const stageWrap = document.createElement("div");
        stageWrap.className = "c2c-mask-standalone-stage";
        stageWrap.append(ovCanvas, bannerEl);
        stageParent = stageWrap;
        leftEl.hidden = false;
        rightEl.hidden = false;
        rootEl.append(leftEl, stageWrap, rightEl);
        if (isHostEl) host.appendChild(rootEl);
    }

    // ── Banner Helper ───────────────────────────────────────────────────────────────────────────────────────
    function showBanner(text, kind = "", fixList = [], { flash = false } = {}) {
        while (bannerEl.firstChild) bannerEl.removeChild(bannerEl.firstChild);
        if (!text) {
            bannerEl.hidden = true;
            bannerEl.classList.remove("is-flash");
            return;
        }
        bannerEl.className = "c2c-mask-banner" + (kind ? ` c2c-mask-banner--${kind}` : "");
        const msg = document.createElement("span");
        msg.textContent = text;
        bannerEl.appendChild(msg);

        for (const f of fixList || []) {
            if (!f || !f.id || f.id === "sam3.1") continue;  // owner rule: SAM 3.1 is never downloaded here
            const sizeTxt = f.size_mb ? ` (${formatSizeMb(f.size_mb)})` : "";
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "c2c-mask-mini-btn c2c-mask-mini-btn--primary";
            btn.textContent = `${f.label || `Get ${f.id}`}${sizeTxt}`;
            btn.addEventListener("click", () => openModelConfirm(f.id));
            bannerEl.appendChild(btn);
        }

        const dismiss = document.createElement("button");
        dismiss.type = "button";
        dismiss.className = "c2c-mask-banner__dismiss";
        dismiss.textContent = "Dismiss";
        dismiss.addEventListener("click", () => {
            bannerEl.hidden = true;
            if (errorObjId !== null) {
                errorObjId = null;
                renderObjects();
            }
        });
        bannerEl.appendChild(dismiss);
        bannerEl.hidden = false;
        if (flash) {
            bannerEl.classList.remove("is-flash");
            void bannerEl.offsetWidth;
            bannerEl.classList.add("is-flash");
        }
    }

    function handleAdapterError(err) {
        const { code, message, fix } = formatError(err);
        const kind = code === "not_wired" || code === "nothing_found" || code === "no_finder" || code === "words"
            ? "warn"
            : "danger";
        showBanner(message, kind, fix, { flash: true });
    }

    // ── Left Pane: OBJECTS ──────────────────────────────────────────────────────────────────────────────────
    const objectsListEl = document.createElement("div");
    objectsListEl.className = "c2c-mask-list";

    const objBtnRow = document.createElement("div");
    objBtnRow.className = "c2c-mask-row";
    const addSubBtn = button("+ Add subject", {
        onClick: () => addObject("any", "Subject"),
    });
    const addFrontBtn = button("+ In front", {
        onClick: () => addObject("front", "In front"),
    });
    objBtnRow.append(addSubBtn, addFrontBtn);

    const objectsSection = section("Objects", objectsListEl, objBtnRow);

    // ── Left Pane: FIND ─────────────────────────────────────────────────────────────────────────────────────
    const emptyFinderCard = document.createElement("div");
    emptyFinderCard.className = "c2c-mask-empty-finder";
    emptyFinderCard.hidden = true;

    const emptyFinderTitle = document.createElement("p");
    emptyFinderTitle.className = "c2c-mask-empty-finder__title";
    emptyFinderTitle.textContent = "No finder installed";
    const emptyFinderHint = document.createElement("p");
    emptyFinderHint.className = "c2c-mask-note";
    emptyFinderHint.textContent = "Install a finder to search by word, or click the subject yourself.";

    const emptyGetSamBtn = button("Get SAM 3.1", {
        primary: true,
        block: true,
        onClick: () => openModelConfirm("sam3.1"),
    });
    const emptyGetLightBtn = button("Get light finder (124 MB)", {
        block: true,
        onClick: () => openModelConfirm("rtdetr"),
    });
    const emptyClickOnlyBtn = button("I will click, no download", {
        block: true,
        onClick: () => {
            finderDismissed = true;
            emptyFinderCard.hidden = true;
            setTool("point");
        },
    });
    emptyGetSamBtn.hidden = true;  // owner rule: SAM 3.1 is never downloaded from this window
    emptyFinderCard.append(emptyFinderTitle, emptyFinderHint, emptyGetSamBtn, emptyGetLightBtn, emptyClickOnlyBtn);

    const findRow = document.createElement("div");
    findRow.className = "c2c-mask-find-row";
    const wordsInput = document.createElement("input");
    wordsInput.type = "text";
    wordsInput.className = "c2c-mask-input";
    wordsInput.placeholder = "person, bird, snake...";
    wordsInput.setAttribute("aria-label", "Words to find");
    wordsInput.value = tabState.words || "";
    wordsInput.addEventListener("input", () => {
        tabState.words = wordsInput.value;
        commitState(true);
        const hasWords = wordsInput.value.trim().length > 0;
        findWordsEl.hidden = !findWordsSummary || !hasWords;
        findNoteEl.hidden = !findNote || !hasWords;
        findFixRow.hidden = findFixRow.childElementCount === 0 || !hasWords;
    });
    wordsInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            e.preventDefault();
            runFind();
        }
    });
    const findBtn = button("Find", {
        primary: true,
        onClick: () => runFind(),
    });
    findRow.append(wordsInput, findBtn);

    const chipsWrap = document.createElement("div");
    chipsWrap.className = "c2c-mask-chips";

    const findWordsEl = document.createElement("p");
    findWordsEl.className = "c2c-mask-note";
    findWordsEl.hidden = true;

    const findNoteEl = document.createElement("p");
    findNoteEl.className = "c2c-mask-note c2c-mask-note--warn";
    findNoteEl.hidden = true;

    const findFixRow = document.createElement("div");
    findFixRow.className = "c2c-mask-row";
    findFixRow.hidden = true;

    const findSection = section("Find", emptyFinderCard, findRow, chipsWrap, findWordsEl, findNoteEl, findFixRow);
    leftEl.append(objectsSection, findSection);

    // ── Right Pane: PICTURE TOOLS ───────────────────────────────────────────────────────────────────────────
    const toolRow = document.createElement("div");
    toolRow.className = "c2c-mask-row";
    const pointToolBtn = button("Point (P)", { onClick: () => setTool("point") });
    const boxToolBtn = button("Box (R)", { onClick: () => setTool("box") });
    const delMarkBtn = button("Delete (Del)", { onClick: () => deleteSelectedMark() });
    toolRow.append(pointToolBtn, boxToolBtn, delMarkBtn);

    const toolHint = document.createElement("p");
    toolHint.className = "c2c-mask-note";
    toolHint.textContent = "Left-click: + point · Right-click: \u2212 point · R: box drag · Del: delete point · Esc: cancel";

    const frameMarksNote = document.createElement("p");
    frameMarksNote.className = "c2c-mask-note";

    const toolsSection = section("Mark Tools", toolRow, toolHint, frameMarksNote);

    // ── Right Pane: MODEL PICKER ────────────────────────────────────────────────────────────────────────────
    const modelSummaryRow = document.createElement("div");
    modelSummaryRow.className = "c2c-mask-model-summary";
    const modelSummaryLines = document.createElement("div");
    modelSummaryLines.className = "c2c-mask-model-summary__lines";

    const modelCutLine = document.createElement("div");
    modelCutLine.className = "c2c-mask-model-summary__line";
    const modelCutLbl = document.createElement("span");
    modelCutLbl.className = "c2c-mask-model-summary__label";
    modelCutLbl.textContent = "Cut/track: ";
    const modelCutVal = document.createElement("span");
    modelCutVal.textContent = "Auto";
    modelCutLine.append(modelCutLbl, modelCutVal);

    const modelFindLine = document.createElement("div");
    modelFindLine.className = "c2c-mask-model-summary__line";
    const modelFindLbl = document.createElement("span");
    modelFindLbl.className = "c2c-mask-model-summary__label";
    modelFindLbl.textContent = "Find: ";
    const modelFindVal = document.createElement("span");
    modelFindVal.textContent = "Auto";
    modelFindLine.append(modelFindLbl, modelFindVal);

    modelSummaryLines.append(modelCutLine, modelFindLine);

    const modelToggleBtn = document.createElement("button");
    modelToggleBtn.type = "button";
    modelToggleBtn.className = "c2c-mask-mini-btn";
    modelToggleBtn.textContent = "Change";
    modelToggleBtn.setAttribute("aria-expanded", "false");
    modelToggleBtn.addEventListener("click", () => {
        modelsExpanded = !modelsExpanded;
        if (!modelsExpanded) confirmModelId = null;
        renderModels();
    });
    modelSummaryRow.append(modelSummaryLines, modelToggleBtn);

    const modelsListEl = document.createElement("div");
    modelsListEl.className = "c2c-mask-list";
    modelsListEl.hidden = true;
    const modelsStatusEl = document.createElement("p");
    modelsStatusEl.className = "c2c-mask-note";
    modelsStatusEl.hidden = true;
    const modelsSection = section("Model", modelSummaryRow, modelsListEl, modelsStatusEl);

    // ── Right Pane: TRACK ───────────────────────────────────────────────────────────────────────────────────
    const trackBtnRow = document.createElement("div");
    trackBtnRow.className = "c2c-mask-row";
    const trackBtn = button("Track", { primary: true, onClick: () => runTrack() });
    const cancelTrackBtn = button("Cancel", { danger: true, onClick: () => runCancelTrack() });
    cancelTrackBtn.hidden = true;
    trackBtnRow.append(trackBtn);

    const trackProgWrap = document.createElement("div");
    trackProgWrap.className = "c2c-mask-progress";
    trackProgWrap.hidden = true;
    const trackProgTrack = document.createElement("div");
    trackProgTrack.className = "c2c-mask-progress__track";
    const trackProgFill = document.createElement("div");
    trackProgFill.className = "c2c-mask-progress__fill";
    trackProgTrack.appendChild(trackProgFill);
    const trackProgRow = document.createElement("div");
    trackProgRow.className = "c2c-mask-progress__row";
    const trackProgText = document.createElement("span");
    trackProgRow.append(trackProgText, cancelTrackBtn);
    trackProgWrap.append(trackProgTrack, trackProgRow);

    const trackSummaryEl = document.createElement("p");
    trackSummaryEl.className = "c2c-mask-note";

    const trackSection = section("Track", trackBtnRow, trackProgWrap, trackSummaryEl);

    // ── Right Pane: PROBLEMS ────────────────────────────────────────────────────────────────────────────────
    const problemsRow = document.createElement("div");
    problemsRow.className = "c2c-mask-problems";
    const prevProbBtn = button("Prev", { onClick: () => stepProblem(-1) });
    const probCountEl = document.createElement("span");
    probCountEl.className = "c2c-mask-problems__count";
    probCountEl.textContent = "0 of 0";
    const nextProbBtn = button("Next", { onClick: () => stepProblem(1) });
    problemsRow.append(prevProbBtn, probCountEl, nextProbBtn);

    const problemsNote = document.createElement("p");
    problemsNote.className = "c2c-mask-note";
    problemsNote.textContent = "Frames with missing or empty masks appear here after tracking.";

    const problemsSection = section("Problems", problemsRow, problemsNote);

    rightEl.append(toolsSection, trackSection, problemsSection, modelsSection);

    // ── Actions: Objects ────────────────────────────────────────────────────────────────────────────────────
    function addObject(isKind = "any", baseName = "Subject") {
        const id = nextFreeId(tabState.objects);
        const count = tabState.objects.filter((o) => o.is === isKind).length + 1;
        const label = count > 1 ? `${baseName} ${count}` : baseName;
        const obj = { id, label, is: isKind, keys: {} };
        tabState.objects.push(obj);
        selectedObjId = id;
        selectedMark = null;
        commitState(true);
        syncUI();
        drawOverlay();
        return obj;
    }

    function deleteObject(id) {
        tabState.objects = tabState.objects.filter((o) => o.id !== id);
        hiddenObjIds.delete(id);
        delete masksInfo[String(id)];
        if (selectedObjId === id) selectedObjId = tabState.objects[0]?.id ?? null;
        if (selectedMark?.objId === id) selectedMark = null;
        if (errorObjId === id) errorObjId = null;
        commitState(true);
        recomputeProblems();
        syncUI();
        drawOverlay();
    }

    function objectMarkFrames(obj) {
        const out = [];
        for (const [k, entry] of Object.entries(obj?.keys || {})) {
            if (!entry) continue;
            const hasBoxes = Array.isArray(entry.boxes) && entry.boxes.length > 0;
            const hasPoints = Array.isArray(entry.points) && entry.points.length > 0;
            if (!hasBoxes && !hasPoints) continue;
            const n = Number(k);
            if (Number.isFinite(n)) out.push(n);
        }
        out.sort((a, b) => a - b);
        return out;
    }

    function chipFrameOf(chipObj) {
        if (chipObj?.chip?.frame != null && Number.isFinite(Number(chipObj.chip.frame))) {
            return Number(chipObj.chip.frame) | 0;
        }
        const frames = objectMarkFrames(chipObj);
        return frames.length ? frames[0] : null;
    }

    function chipBoxOf(chipObj) {
        const b = chipObj?.chip?.box;
        if (Array.isArray(b) && b.length === 4) return b;
        const f = chipFrameOf(chipObj);
        const entry = f !== null ? chipObj?.keys?.[String(f)] : null;
        const kb = entry?.boxes?.[0]?.box;
        if (Array.isArray(kb) && kb.length === 4) return kb;
        for (const e of Object.values(chipObj?.keys || {})) {
            const fb = e?.boxes?.[0]?.box;
            if (Array.isArray(fb) && fb.length === 4) return fb;
        }
        return null;
    }

    function addOrSelectChip(chipObj, addNew = false) {
        const clean = sanitizeObjForSave(chipObj);
        clean.label = chipDisplayLabel(chipObj);
        const cFrame = chipFrameOf(chipObj);
        const sel = selectedObj();
        if (!addNew && sel) {
            sel.label = clean.label;
            sel.is = clean.is;
            sel.keys = clean.keys;
            selectedObjId = sel.id;
            if (errorObjId === sel.id) errorObjId = null;
            delete masksInfo[String(sel.id)];
        } else {
            clean.id = nextFreeId(tabState.objects);
            tabState.objects.push(clean);
            selectedObjId = clean.id;
        }
        selectedMark = null;
        commitState(true);
        if (cFrame !== null && typeof setFrame === "function") setFrame(cFrame);
        syncUI();
        drawOverlay();
        pollMasks();
    }

    // ── Actions: Tool & Marks ───────────────────────────────────────────────────────────────────────────────
    function setTool(next) {
        tool = next === "box" ? "box" : "point";
        boxDrag = null;
        syncToolButtons();
        ovCanvas.style.cursor = tool === "box" ? "crosshair" : "crosshair";
        drawOverlay();
    }

    function syncToolButtons() {
        pointToolBtn.classList.toggle("c2c-mask-tool-active", tool === "point");
        pointToolBtn.setAttribute("aria-pressed", String(tool === "point"));
        boxToolBtn.classList.toggle("c2c-mask-tool-active", tool === "box");
        boxToolBtn.setAttribute("aria-pressed", String(tool === "box"));
        delMarkBtn.disabled = !selectedMark;
    }

    function ensureFrameEntry(obj, frame) {
        if (!obj.keys || typeof obj.keys !== "object") obj.keys = {};
        const fk = String(frame);
        if (!obj.keys[fk]) obj.keys[fk] = { boxes: [], points: [] };
        if (!Array.isArray(obj.keys[fk].boxes)) obj.keys[fk].boxes = [];
        if (!Array.isArray(obj.keys[fk].points)) obj.keys[fk].points = [];
        return obj.keys[fk];
    }

    function cleanupFrameEntry(obj, frame) {
        const fk = String(frame);
        const entry = obj.keys?.[fk];
        if (!entry) return;
        const boxes = entry.boxes || [];
        const points = entry.points || [];
        if (!boxes.length && !points.length) {
            delete obj.keys[fk];
            return;
        }
        if (isCutOnlyEntry(entry)) {
            if (!Number.isInteger(entry.turn) || entry.turn <= 0) {
                entry.turn = nextTurn(obj);
            }
        } else {
            delete entry.turn;
        }
    }

    async function addPointMark(nx, ny, label) {
        let obj = selectedObj();
        if (!obj) obj = addObject("any", "Subject");
        const f = curFrame();
        const entry = ensureFrameEntry(obj, f);
        const wasCutOnly = isCutOnlyEntry(entry);
        const hadAny = entry.boxes.length > 0 || entry.points.length > 0;

        entry.points.push({ x: r5(nx), y: r5(ny), label: label === 0 ? 0 : 1 });

        if (label === 0) {
            if (!hadAny || (wasCutOnly && !(entry.turn > 0))) {
                if (entry.boxes.length === 0 && entry.points.every((p) => p.label === 0)) {
                    if (!entry.turn) entry.turn = nextTurn(obj);
                }
            }
        } else {
            // A + point makes it a frame that marks the subject on its own
            delete entry.turn;
            if (errorObjId === obj.id) errorObjId = null;
        }

        selectedMark = { objId: obj.id, frame: f, kind: "point", index: entry.points.length - 1 };
        commitState(true);
        syncUI();
        drawOverlay();
        await runClick(obj, f);
    }

    async function addBoxMark(x0, y0, x1, y1) {
        let obj = selectedObj();
        if (!obj) obj = addObject("any", "Subject");
        const f = curFrame();
        const entry = ensureFrameEntry(obj, f);
        const box = [r5(Math.min(x0, x1)), r5(Math.min(y0, y1)), r5(Math.max(x0, x1)), r5(Math.max(y0, y1))];
        entry.boxes.push({ box, label: 1 });
        delete entry.turn;
        if (errorObjId === obj.id) errorObjId = null;
        selectedMark = { objId: obj.id, frame: f, kind: "box", index: entry.boxes.length - 1 };
        commitState(true);
        syncUI();
        drawOverlay();
        await runClick(obj, f);
    }

    function deleteSelectedMark() {
        if (!selectedMark) return;
        const obj = tabState.objects.find((o) => o.id === selectedMark.objId);
        if (!obj) { selectedMark = null; syncToolButtons(); return; }
        const fk = String(selectedMark.frame);
        const entry = obj.keys?.[fk];
        if (!entry) { selectedMark = null; syncToolButtons(); return; }
        if (selectedMark.kind === "point" && Array.isArray(entry.points)) {
            entry.points.splice(selectedMark.index, 1);
        } else if (selectedMark.kind === "box" && Array.isArray(entry.boxes)) {
            entry.boxes.splice(selectedMark.index, 1);
        }
        cleanupFrameEntry(obj, selectedMark.frame);
        selectedMark = null;
        commitState(true);
        syncUI();
        drawOverlay();
        pollMasks();
    }

    // ── Adapter Calls ───────────────────────────────────────────────────────────────────────────────────────
    async function loadModels() {
        try {
            const res = await api.listModels();
            if (destroyed) return;
            modelsList = Array.isArray(res?.models) ? res.models : [];
            neverDownload = !!res?.never_download;
            modelsLoaded = true;
            modelsStatusEl.hidden = true;
            syncEmptyFinder();
            renderModels();
        } catch (err) {
            if (destroyed) return;
            const { code, message } = formatError(err);
            modelsStatusEl.textContent = message;
            modelsStatusEl.className = "c2c-mask-note " + (code === "not_wired" ? "c2c-mask-note--warn" : "c2c-mask-note--danger");
            modelsStatusEl.hidden = false;
            if (code !== "not_wired") handleAdapterError(err);
        }
    }

    function openModelConfirm(modelId) {
        confirmModelId = modelId;
        renderModels();
        const row = modelsListEl.querySelector(`[data-model-id="${CSS.escape ? CSS.escape(modelId) : modelId}"]`);
        if (row) {
            row.scrollIntoView?.({ block: "nearest" });
        } else {
            // Model not in list yet (e.g. stub adapter or not loaded): show confirm in banner
            const fallback = {
                "sam3.1": { title: "SAM 3.1", size_mb: 1746, licence: "SAM License", licence_note: "Commercial use allowed. No military use.", nc: false },
                "rtdetr": { title: "RT-DETR (light finder)", size_mb: 124, licence: "Apache-2.0", licence_note: "", nc: false },
            }[modelId] || { title: modelId, size_mb: 0, licence: "See model page", licence_note: "", nc: false };
            showConfirmBanner(modelId, fallback);
        }
    }

    function showConfirmBanner(modelId, info) {
        while (bannerEl.firstChild) bannerEl.removeChild(bannerEl.firstChild);
        bannerEl.className = "c2c-mask-banner c2c-mask-banner--warn";
        const msg = document.createElement("span");
        const sz = info.size_mb ? `${formatSizeMb(info.size_mb)} · ` : "";
        msg.textContent = `Download ${info.title}? ${sz}Licence: ${info.licence}${info.nc ? " (Non-commercial)" : ""}${info.licence_note ? ` — ${info.licence_note}` : ""}`;
        const okBtn = document.createElement("button");
        okBtn.type = "button";
        okBtn.className = "c2c-mask-mini-btn c2c-mask-mini-btn--primary";
        okBtn.textContent = "Download";
        okBtn.addEventListener("click", () => {
            bannerEl.hidden = true;
            startModelDownload(modelId);
        });
        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.className = "c2c-mask-mini-btn";
        cancelBtn.textContent = "Cancel";
        cancelBtn.addEventListener("click", () => {
            confirmModelId = null;
            bannerEl.hidden = true;
        });
        bannerEl.append(msg, okBtn, cancelBtn);
        bannerEl.hidden = false;
    }

    async function startModelDownload(modelId) {
        confirmModelId = null;
        renderModels();
        try {
            const res = await api.getModel(modelId);
            if (destroyed) return;
            if (res && res.ok === false) {
                handleAdapterError(res);
                return;
            }
            if (res?.status === "installed") {
                await loadModels();
                return;
            }
            if (res?.job) {
                const dl = { job: res.job, pct: 0, text: "Starting download\u2026", timer: 0 };
                activeDownloads.set(modelId, dl);
                renderModels();
                pollDownload(modelId, dl);
            } else {
                await loadModels();
            }
        } catch (err) {
            if (destroyed) return;
            handleAdapterError(err);
        }
    }

    function pollDownload(modelId, dl) {
        const tick = async () => {
            if (destroyed || activeDownloads.get(modelId) !== dl) return;
            try {
                const p = await api.downloadProgress(dl.job);
                if (destroyed || activeDownloads.get(modelId) !== dl) return;
                const status = String(p?.status || "").toLowerCase();
                const done = Number(p?.done) || 0;
                const total = Number(p?.total) || 0;
                if (Number.isFinite(Number(p?.progress))) {
                    dl.pct = Math.min(100, Math.max(0, Number(p.progress) <= 1 ? Number(p.progress) * 100 : Number(p.progress)));
                } else if (done > 0 && total > 0) {
                    dl.pct = Math.min(100, Math.max(0, (done / total) * 100));
                }
                if (total > 0) {
                    const doneMb = Math.round(done / (1024 * 1024));
                    const totalMb = Math.round(total / (1024 * 1024));
                    dl.text = `Downloading\u2026 ${Math.round(dl.pct)}% (${doneMb} / ${totalMb} MB)`;
                } else if (done > 0) {
                    dl.text = `Downloading\u2026 ${Math.round(done / (1024 * 1024))} MB`;
                } else {
                    dl.text = "Starting download\u2026";
                }
                renderModels();
                if (status === "done" || status === "completed" || status === "installed" || dl.pct >= 100) {
                    activeDownloads.delete(modelId);
                    await loadModels();
                    return;
                }
                if (status === "error" || status === "failed" || status === "cancelled" || status === "canceled") {
                    activeDownloads.delete(modelId);
                    renderModels();
                    if (status === "error" || status === "failed") {
                        handleAdapterError(p?.error || "Download failed.");
                    }
                    return;
                }
                dl.timer = window.setTimeout(tick, 600);
            } catch (err) {
                if (destroyed) return;
                activeDownloads.delete(modelId);
                renderModels();
                handleAdapterError(err);
            }
        };
        dl.timer = window.setTimeout(tick, 400);
    }

    async function cancelModelDownload(modelId) {
        const dl = activeDownloads.get(modelId);
        if (!dl) return;
        if (dl.timer) clearTimeout(dl.timer);
        activeDownloads.delete(modelId);
        renderModels();
        try {
            await api.cancelDownload(dl.job);
        } catch (err) {
            if (!destroyed) handleAdapterError(err);
        }
    }

    async function runFind() {
        if (finding) return;
        finding = true;
        findBtn.disabled = true;
        showBanner("");
        try {
            const words = wordsInput.value.trim();
            const res = await api.find({ words, finder: tabState.finder || "auto" });
            if (destroyed) return;
            if (res && res.ok === false) {
                handleAdapterError(res);
                return;
            }
            chips = Array.isArray(res?.objects) ? res.objects : [];
            hoveredChip = null;
            errorObjId = null;
            findNote = words ? String(res?.note || "") : "";
            findFix = words && Array.isArray(res?.fix) ? res.fix : [];
            findWordsSummary = words ? formatWordCounts(chips) : "";

            // Put only the top match into OBJECTS (other results stay as chips); seek to its frame and select it
            if (chips.length) {
                const topClean = sanitizeObjForSave(chips[0]);
                topClean.label = chipDisplayLabel(chips[0]);
                const topFrame = chipFrameOf(chips[0]);
                if (tabState.objects.length === 0) {
                    topClean.id = nextFreeId(tabState.objects);
                    tabState.objects.push(topClean);
                    selectedObjId = topClean.id;
                    selectedMark = null;
                    commitState(true);
                    pollMasks();
                } else {
                    const sel = selectedObj();
                    if (sel && Object.keys(sel.keys || {}).length === 0) {
                        sel.label = topClean.label;
                        sel.is = topClean.is;
                        sel.keys = topClean.keys;
                        selectedObjId = sel.id;
                        selectedMark = null;
                        commitState(true);
                        pollMasks();
                    }
                }
                if (topFrame !== null && typeof setFrame === "function") setFrame(topFrame);
            }
            syncUI();
            drawOverlay();
        } catch (err) {
            if (!destroyed) handleAdapterError(err);
        } finally {
            finding = false;
            findBtn.disabled = false;
        }
    }

    function formatWordCounts(chipsList) {
        const n = Array.isArray(chipsList) ? chipsList.length : 0;
        if (!n) return "";
        if (n === 1) return "1 found";
        const kinds = new Set(chipsList.map((c) => c?.is).filter(Boolean));
        const plural = kinds.size === 1
            ? ({ person: "people", bird: "birds", snake: "snakes" }[[...kinds][0]] || "")
            : "";
        return `${n}${plural ? ` ${plural}` : ""} found \u2014 click one to pick`;
    }

    async function runClick(obj, frame) {
        try {
            const res = await api.click({
                object: sanitizeObjForSave(obj),
                frame,
                model: tabState.model || "auto",
            });
            if (destroyed) return;
            if (res && res.ok === false) {
                if (res.code === "bad_request") {
                    errorObjId = obj.id;
                    renderObjects();
                }
                handleAdapterError(res);
                return;
            }
            if (res?.masks) {
                const key = String(obj.id);
                const prev = masksInfo[key] || { id: res.masks, known: [], empty: [] };
                prev.id = res.masks;
                masksInfo[key] = prev;
                maskImgCache.delete(`${res.masks}:${frame}`);
                drawOverlay();
            }
            pollMasks();
        } catch (err) {
            if (!destroyed) handleAdapterError(err);
        }
    }

    async function pollMasks() {
        const objs = tabState.objects.filter((o) => o.is !== "ignore" && Object.keys(o.keys || {}).length > 0);
        if (!objs.length) {
            masksInfo = {};
            recomputeProblems();
            notifyTimelineSpans();
            return;
        }
        try {
            const res = await api.masks({
                objects: objs.map(sanitizeObjForSave),
                model: tabState.model || "auto",
            });
            if (destroyed) return;
            if (res && res.ok === false) {
                if (res.code !== "not_wired") handleAdapterError(res);
                return;
            }
            if (res?.masks && typeof res.masks === "object") {
                masksInfo = res.masks;
                // frames asked for before the tracker reached them were "missing": ask again
                for (const [k, v] of maskImgCache) if (v === "missing") maskImgCache.delete(k);
                recomputeProblems();
                notifyTimelineSpans();
                syncTrackSummary();
                drawOverlay();
            }
        } catch (err) {
            // Silent on not_wired during background poll; surface other errors
            if (!destroyed && err?.code !== "not_wired") handleAdapterError(err);
        }
    }

    function findInvalidTrackObject(objs) {
        for (const obj of objs) {
            const entries = Object.values(obj?.keys || {});
            let hasAny = false;
            let hasStart = false;
            for (const entry of entries) {
                const boxes = entry?.boxes || [];
                const points = entry?.points || [];
                if (boxes.length > 0 || points.length > 0) hasAny = true;
                if (boxes.length > 0 || points.some((p) => p.label !== 0)) hasStart = true;
            }
            if (!hasAny) {
                return {
                    obj,
                    message: `${obj.label || "Subject"} has no marks yet: add a + click or box, or remove it.`,
                };
            }
            if (!hasStart) {
                return {
                    obj,
                    message: `${obj.label || "Subject"} has only \u2212 clicks: add a + click or remove it.`,
                };
            }
        }
        return null;
    }

    async function runTrack() {
        if (tracking) return;
        const objs = tabState.objects.filter((o) => o.is !== "ignore").map(sanitizeObjForSave);
        if (!objs.length) {
            showBanner("Add a subject and place at least one + point or box before tracking.", "warn", [], { flash: true });
            return;
        }
        const bad = findInvalidTrackObject(objs);
        if (bad) {
            errorObjId = bad.obj.id;
            renderObjects();
            const badRow = objectsListEl.querySelector(`[data-obj-id="${bad.obj.id}"]`);
            badRow?.scrollIntoView?.({ block: "nearest" });
            showBanner(bad.message, "danger", [], { flash: true });
            return;
        }
        if (errorObjId !== null) {
            errorObjId = null;
            renderObjects();
        }
        tracking = true;
        trackDone = 0;
        trackTotal = Math.max(1, totalFrames());
        trackBtn.disabled = true;
        cancelTrackBtn.hidden = false;
        trackProgWrap.hidden = false;
        trackSummaryEl.hidden = true;
        updateTrackProgress(0, trackTotal);
        showBanner("");

        // Poll masks() during track so timeline bar grows live
        const startPoll = () => {
            if (trackPollTimer) clearInterval(trackPollTimer);
            trackPollTimer = window.setInterval(() => {
                if (tracking && !destroyed) pollMasks();
            }, 1200);
        };
        startPoll();

        try {
            const res = await api.track({
                objects: objs,
                model: tabState.model || "auto",
                onProgress: (done, total) => {
                    if (destroyed) return;
                    trackDone = Number(done) || 0;
                    trackTotal = Math.max(1, Number(total) || trackTotal);
                    updateTrackProgress(trackDone, trackTotal);
                },
            });
            if (destroyed) return;
            if (res && res.ok === false) {
                handleAdapterError(res);
            } else {
                updateTrackProgress(trackTotal, trackTotal);
            }
        } catch (err) {
            if (!destroyed) handleAdapterError(err);
        } finally {
            tracking = false;
            if (trackPollTimer) { clearInterval(trackPollTimer); trackPollTimer = 0; }
            trackBtn.disabled = false;
            cancelTrackBtn.hidden = true;
            trackProgWrap.hidden = true;
            trackSummaryEl.hidden = false;
            if (!destroyed) {
                await pollMasks();
                syncTrackSummary();
            }
        }
    }

    async function runCancelTrack() {
        if (!tracking) return;
        cancelTrackBtn.disabled = true;
        try {
            await api.cancel();
        } catch (err) {
            if (!destroyed) handleAdapterError(err);
        } finally {
            cancelTrackBtn.disabled = false;
        }
    }

    function updateTrackProgress(done, total) {
        const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
        trackProgFill.style.width = `${pct}%`;
        trackProgText.textContent = `Tracking ${done} of ${total} (${pct}%)`;
    }

    function syncTrackSummary() {
        if (tracking) {
            trackSummaryEl.hidden = true;
            return;
        }
        trackSummaryEl.hidden = false;
        const sel = selectedObj();
        const info = sel ? masksInfo[String(sel.id)] : null;
        const n = totalFrames();
        if (!info || !n) {
            trackSummaryEl.textContent = tabState.objects.length
                ? "Click the subject or press Track to generate masks."
                : "Add or find a subject to begin.";
            return;
        }
        const knownCount = expandSpans(info.known, n).length;
        const emptyCount = expandSpans(info.empty, n).length;
        const base = knownCount >= n
            ? `Tracked all ${n} frames`
            : `Tracked ${knownCount} of ${n} frames`;
        trackSummaryEl.textContent = base + (emptyCount ? ` \u00B7 ${emptyCount} problem` : "");
    }

    // ── Problems Navigation ─────────────────────────────────────────────────────────────────────────────────
    function recomputeProblems() {
        const n = totalFrames();
        const set = new Set();
        const sel = selectedObj();
        const targetKeys = sel && masksInfo[String(sel.id)]
            ? [String(sel.id)]
            : Object.keys(masksInfo);
        for (const k of targetKeys) {
            for (const f of expandSpans(masksInfo[k]?.empty, n)) set.add(f);
        }
        problemFrames = [...set].sort((a, b) => a - b);
        const cur = curFrame();
        problemIdx = problemFrames.indexOf(cur);
        syncProblemsUI();
    }

    function syncProblemsUI() {
        const m = problemFrames.length;
        const cur = curFrame();
        const exact = problemFrames.indexOf(cur);
        if (exact >= 0) problemIdx = exact;
        const n = m === 0 ? 0 : (problemIdx >= 0 ? problemIdx + 1 : 0);
        probCountEl.textContent = `${n} of ${m}`;
        prevProbBtn.disabled = m === 0;
        nextProbBtn.disabled = m === 0;
    }

    function stepProblem(dir) {
        const m = problemFrames.length;
        if (!m) return;
        const cur = curFrame();
        let targetIdx;
        if (dir > 0) {
            targetIdx = problemFrames.findIndex((f) => f > cur);
            if (targetIdx < 0) targetIdx = 0;
        } else {
            targetIdx = -1;
            for (let i = m - 1; i >= 0; i--) {
                if (problemFrames[i] < cur) { targetIdx = i; break; }
            }
            if (targetIdx < 0) targetIdx = m - 1;
        }
        problemIdx = targetIdx;
        const f = problemFrames[targetIdx];
        if (typeof setFrame === "function") setFrame(f);
        syncProblemsUI();
    }

    function notifyTimelineSpans() {
        if (typeof hostObj?.onMaskSpans !== "function") return;
        const sel = selectedObj();
        const info = sel ? masksInfo[String(sel.id)] : Object.values(masksInfo)[0];
        hostObj.onMaskSpans({
            known: info?.known || [],
            empty: info?.empty || [],
        });
    }

    // ── Rendering Lists (Pure DOM) ──────────────────────────────────────────────────────────────────────────
    function syncEmptyFinder() {
        if (!modelsLoaded || finderDismissed) {
            emptyFinderCard.hidden = true;
            return;
        }
        const finders = modelsList.filter((m) => m.job === "find");
        const anyInstalled = finders.some((m) => m.installed);
        emptyFinderCard.hidden = anyInstalled || finders.length === 0;
    }

    function renderObjects() {
        while (objectsListEl.firstChild) objectsListEl.removeChild(objectsListEl.firstChild);
        if (!tabState.objects.length) {
            const p = document.createElement("p");
            p.className = "c2c-mask-note";
            p.textContent = "No subjects yet. Use Find or + Add subject.";
            objectsListEl.appendChild(p);
            return;
        }
        for (const obj of tabState.objects) {
            const isSel = obj.id === selectedObjId;
            const isHidden = hiddenObjIds.has(obj.id);
            const isErr = obj.id === errorObjId;

            const row = document.createElement("div");
            row.className = "c2c-mask-obj"
                + (isSel ? " is-selected" : "")
                + (isHidden ? " is-hidden" : "")
                + (isErr ? " is-error" : "");
            row.dataset.objId = String(obj.id);
            row.addEventListener("click", () => {
                selectedObjId = obj.id;
                selectedMark = null;
                recomputeProblems();
                notifyTimelineSpans();
                syncUI();
                drawOverlay();
            });

            const top = document.createElement("div");
            top.className = "c2c-mask-obj__top";

            const eyeBtn = document.createElement("button");
            eyeBtn.type = "button";
            eyeBtn.className = "c2c-mask-eye" + (isHidden ? " is-off" : "");
            eyeBtn.title = isHidden ? `Show ${obj.label}` : `Hide ${obj.label}`;
            eyeBtn.setAttribute("aria-label", eyeBtn.title);
            eyeBtn.setAttribute("aria-pressed", String(!isHidden));
            eyeBtn.appendChild(makeEyeSvg(!isHidden));
            eyeBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                if (hiddenObjIds.has(obj.id)) hiddenObjIds.delete(obj.id);
                else hiddenObjIds.add(obj.id);
                renderObjects();
                drawOverlay();
            });

            const dot = document.createElement("span");
            dot.className = "c2c-mask-obj__dot";
            dot.style.background = colorForObj(obj);

            const nameSpan = document.createElement("span");
            nameSpan.className = "c2c-mask-obj__name";
            nameSpan.textContent = obj.label;
            nameSpan.title = "Double-click to rename";
            nameSpan.addEventListener("dblclick", (e) => {
                e.stopPropagation();
                const inp = document.createElement("input");
                inp.type = "text";
                inp.className = "c2c-mask-obj__name-input";
                inp.value = obj.label;
                const finish = () => {
                    const next = inp.value.trim();
                    if (next && next !== obj.label) {
                        obj.label = next;
                        commitState(true);
                    }
                    renderObjects();
                    drawOverlay();
                };
                inp.addEventListener("blur", finish);
                inp.addEventListener("keydown", (ke) => {
                    if (ke.key === "Enter") { ke.preventDefault(); inp.blur(); }
                    else if (ke.key === "Escape") { ke.preventDefault(); ke.stopPropagation(); renderObjects(); }
                });
                top.replaceChild(inp, nameSpan);
                inp.focus();
                inp.select();
            });

            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "c2c-mask-mini-btn";
            delBtn.textContent = "Del";
            delBtn.setAttribute("aria-label", `Delete ${obj.label}`);
            delBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                deleteObject(obj.id);
            });

            top.append(eyeBtn, dot, nameSpan, delBtn);

            const bottom = document.createElement("div");
            bottom.className = "c2c-mask-obj__bottom";
            const isLbl = document.createElement("span");
            isLbl.className = "c2c-mask-obj__is-lbl";
            isLbl.textContent = "This is";

            const sel = document.createElement("select");
            sel.className = "c2c-mask-obj__select";
            sel.setAttribute("aria-label", `This is for ${obj.label}`);
            for (const opt of IS_OPTIONS) {
                const o = document.createElement("option");
                o.value = opt.value;
                o.textContent = opt.label;
                sel.appendChild(o);
            }
            sel.value = IS_OPTIONS.some((x) => x.value === obj.is) ? obj.is : "any";
            sel.addEventListener("click", (e) => e.stopPropagation());
            sel.addEventListener("change", (e) => {
                e.stopPropagation();
                obj.is = sel.value;
                if (obj.id === errorObjId && obj.is === "ignore") {
                    errorObjId = null;
                    renderObjects();
                }
                commitState(true);
                pollMasks();
            });

            bottom.append(isLbl, sel);
            row.append(top, bottom);
            objectsListEl.appendChild(row);
        }
    }

    function renderChips() {
        while (chipsWrap.firstChild) chipsWrap.removeChild(chipsWrap.firstChild);
        for (const c of chips) {
            const btn = document.createElement("button");
            btn.type = "button";
            const score = c.chip?.score;
            const isMuted = Number.isFinite(Number(score)) && Number(score) < LOW_CONF_THRESHOLD;
            btn.className = "c2c-mask-chip" + (isMuted ? " c2c-mask-chip--muted" : "");
            btn.title = "Click to replace selected subject · Shift+click to add as new subject";
            btn.addEventListener("click", (e) => addOrSelectChip(c, e.shiftKey));
            const onEnter = () => {
                if (hoveredChip !== c) {
                    hoveredChip = c;
                    drawOverlay();
                }
            };
            const onLeave = () => {
                if (hoveredChip === c) {
                    hoveredChip = null;
                    drawOverlay();
                }
            };
            btn.addEventListener("mouseenter", onEnter);
            btn.addEventListener("mouseleave", onLeave);
            btn.addEventListener("focus", onEnter);
            btn.addEventListener("blur", onLeave);

            const lbl = document.createElement("span");
            lbl.textContent = chipDisplayLabel(c);
            btn.appendChild(lbl);

            if (Number.isFinite(Number(score))) {
                const sc = document.createElement("span");
                sc.className = "c2c-mask-chip__score";
                sc.textContent = `${Math.round(Number(score) * 100)}%`;
                btn.appendChild(sc);
            }
            if (c.chip?.cut_off) {
                const badge = document.createElement("span");
                badge.className = "c2c-mask-badge c2c-mask-badge--warn";
                badge.textContent = "cut off";
                btn.appendChild(badge);
            }
            if (c.chip && c.chip.sure === false) {
                const badge = document.createElement("span");
                badge.className = "c2c-mask-badge c2c-mask-badge--warn";
                badge.textContent = "unsure";
                btn.appendChild(badge);
            }
            chipsWrap.appendChild(btn);
        }

        const hasWords = wordsInput.value.trim().length > 0;
        findWordsEl.textContent = findWordsSummary;
        findWordsEl.hidden = !findWordsSummary || !hasWords;

        findNoteEl.textContent = findNote;
        findNoteEl.hidden = !findNote || !hasWords;

        while (findFixRow.firstChild) findFixRow.removeChild(findFixRow.firstChild);
        for (const f of findFix) {
            if (!f || !f.id) continue;
            const b = document.createElement("button");
            b.type = "button";
            b.className = "c2c-mask-mini-btn c2c-mask-mini-btn--primary";
            b.textContent = f.size_mb ? `${f.label || `Get ${f.id}`} (${formatSizeMb(f.size_mb)})` : (f.label || `Get ${f.id}`);
            b.addEventListener("click", () => openModelConfirm(f.id));
            findFixRow.appendChild(b);
        }
        findFixRow.hidden = findFixRow.childElementCount === 0 || !hasWords;
    }

    function renderModels() {
        const finders = modelsList.filter((m) => m.job === "find");
        const noFinder = modelsLoaded && finders.length > 0 && !finders.some((m) => m.installed);
        const downloading = activeDownloads.size > 0;
        const forceExpand = downloading || noFinder;
        const expanded = modelsExpanded || forceExpand || confirmModelId !== null;

        const cuts = modelsList.filter((m) => m.job === "cut");
        const activeCut = (tabState.model && tabState.model !== "auto" && cuts.find((m) => m.id === tabState.model))
            || cuts.find((m) => m.installed);
        const activeFinder = (tabState.finder && tabState.finder !== "auto" && finders.find((m) => m.id === tabState.finder && m.installed))
            || finders.find((m) => m.installed);
        modelCutVal.textContent = activeCut
            ? (activeCut.title || activeCut.id)
            : (modelsLoaded && cuts.length > 0 ? "Not installed" : "Auto");
        modelFindVal.textContent = activeFinder
            ? (activeFinder.title || activeFinder.id)
            : (modelsLoaded && noFinder ? "Not installed" : "Auto");
        modelToggleBtn.textContent = expanded ? "Done" : "Change";
        modelToggleBtn.setAttribute("aria-expanded", String(expanded));
        modelToggleBtn.hidden = forceExpand;
        modelsListEl.hidden = !expanded;

        while (modelsListEl.firstChild) modelsListEl.removeChild(modelsListEl.firstChild);
        if (!modelsList.length) return;

        for (const m of modelsList) {
            const isCut = m.job === "cut";
            const isFind = m.job === "find";
            const isSelectable = (isCut || isFind) && m.installed;
            const isSelected = m.installed && ((isCut && tabState.model === m.id) || (isFind && tabState.finder === m.id));
            const dl = activeDownloads.get(m.id);

            const row = document.createElement("div");
            row.className = "c2c-mask-model"
                + (isSelected ? " is-selected" : "")
                + (isSelectable ? " is-selectable" : "");
            row.dataset.modelId = m.id;
            if (isSelectable) {
                row.addEventListener("click", () => {
                    if (isCut) tabState.model = m.id;
                    else tabState.finder = m.id;
                    modelsExpanded = false;
                    confirmModelId = null;
                    commitState(true);
                    renderModels();
                    if (isCut) pollMasks();
                });
            }

            const head = document.createElement("div");
            head.className = "c2c-mask-model__head";

            const title = document.createElement("span");
            title.className = "c2c-mask-model__title";
            title.textContent = m.title || m.id;

            const stateBadge = document.createElement("span");
            stateBadge.className = "c2c-mask-badge" + (m.installed ? " c2c-mask-badge--ok" : "");
            stateBadge.textContent = m.installed ? "Installed" : "Not installed";

            head.append(title, stateBadge);

            if (!m.installed && !dl && !m.never_get) {
                const getBtn = document.createElement("button");
                getBtn.type = "button";
                getBtn.className = "c2c-mask-mini-btn";
                getBtn.textContent = "Get";
                // SAM 3.1 Get is allowed by the row (backend gates it); disable only if never_download and not sam3.1
                if (neverDownload && m.can_download === false && m.id !== "sam3.1") {
                    getBtn.disabled = true;
                }
                getBtn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    confirmModelId = confirmModelId === m.id ? null : m.id;
                    renderModels();
                });
                head.appendChild(getBtn);
            }

            const useEl = document.createElement("div");
            useEl.className = "c2c-mask-model__use";
            useEl.textContent = m.use || "";

            const metaRow = document.createElement("div");
            metaRow.className = "c2c-mask-model__meta";
            const sz = document.createElement("span");
            sz.textContent = formatSizeMb(m.size_mb);
            metaRow.appendChild(sz);

            if (m.licence) {
                const sep = document.createElement("span");
                sep.textContent = "\u00B7";
                metaRow.appendChild(sep);
                if (typeof m.licence_url === "string" && /^https:\/\//i.test(m.licence_url)) {
                    const a = document.createElement("a");
                    a.className = "c2c-mask-model__link";
                    a.href = m.licence_url;
                    a.target = "_blank";
                    a.rel = "noopener noreferrer";
                    a.textContent = m.licence;
                    a.addEventListener("click", (e) => e.stopPropagation());
                    metaRow.appendChild(a);
                } else {
                    const lic = document.createElement("span");
                    lic.textContent = m.licence;
                    metaRow.appendChild(lic);
                }
            }

            if (m.nc) {
                const ncBadge = document.createElement("span");
                ncBadge.className = "c2c-mask-badge c2c-mask-badge--nc";
                ncBadge.textContent = "NC";
                ncBadge.title = "Non-commercial weights only";
                metaRow.appendChild(ncBadge);
            }

            row.append(head, useEl, metaRow);

            if (m.note) {
                const note = document.createElement("p");
                note.className = "c2c-mask-note c2c-mask-note--warn";
                note.textContent = m.note;
                row.appendChild(note);
            }

            // Inline size + licence confirm step before downloading
            if (confirmModelId === m.id && !m.installed && !dl) {
                const conf = document.createElement("div");
                conf.className = "c2c-mask-confirm";
                conf.addEventListener("click", (e) => e.stopPropagation());

                const cText = document.createElement("span");
                cText.textContent = `Download ${m.title} (${formatSizeMb(m.size_mb)}) · Licence: ${m.licence || "Unknown"}${m.nc ? " [Non-commercial]" : ""}${m.licence_note ? ` — ${m.licence_note}` : ""}`;

                const cBtns = document.createElement("div");
                cBtns.className = "c2c-mask-row";
                const goBtn = document.createElement("button");
                goBtn.type = "button";
                goBtn.className = "c2c-mask-mini-btn c2c-mask-mini-btn--primary";
                goBtn.textContent = "Download";
                goBtn.addEventListener("click", () => startModelDownload(m.id));
                const noBtn = document.createElement("button");
                noBtn.type = "button";
                noBtn.className = "c2c-mask-mini-btn";
                noBtn.textContent = "Cancel";
                noBtn.addEventListener("click", () => { confirmModelId = null; renderModels(); });
                cBtns.append(goBtn, noBtn);
                conf.append(cText, cBtns);
                row.appendChild(conf);
            }

            // Active download progress bar
            if (dl) {
                const prog = document.createElement("div");
                prog.className = "c2c-mask-progress";
                const tr = document.createElement("div");
                tr.className = "c2c-mask-progress__track";
                const fl = document.createElement("div");
                fl.className = "c2c-mask-progress__fill";
                fl.style.width = `${Math.round(dl.pct)}%`;
                tr.appendChild(fl);

                const pr = document.createElement("div");
                pr.className = "c2c-mask-progress__row";
                const pt = document.createElement("span");
                pt.textContent = dl.text;
                const cancelBtn = document.createElement("button");
                cancelBtn.type = "button";
                cancelBtn.className = "c2c-mask-mini-btn c2c-mask-mini-btn--danger";
                cancelBtn.textContent = "Cancel";
                cancelBtn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    cancelModelDownload(m.id);
                });
                pr.append(pt, cancelBtn);
                prog.append(tr, pr);
                row.appendChild(prog);
            }

            modelsListEl.appendChild(row);
        }
    }

    function syncFrameMarksNote() {
        const obj = selectedObj();
        const f = curFrame();
        if (!obj) {
            frameMarksNote.textContent = "No subject selected.";
            return;
        }
        const entry = obj.keys?.[String(f)];
        if (!entry) {
            const frames = objectMarkFrames(obj);
            if (frames.length > 3) {
                frameMarksNote.textContent = `${obj.label} \u00B7 Marks on ${frames.length} frames`;
            } else if (frames.length > 1) {
                frameMarksNote.textContent = `${obj.label} \u00B7 Marks on frames ${frames.join(", ")}`;
            } else if (frames.length === 1) {
                frameMarksNote.textContent = `${obj.label} \u00B7 Marks on frame ${frames[0]}`;
            } else {
                frameMarksNote.textContent = `${obj.label} \u00B7 No marks on frame ${f}`;
            }
            return;
        }
        const plus = (entry.points || []).filter((p) => p.label !== 0).length;
        const minus = (entry.points || []).filter((p) => p.label === 0).length;
        const boxes = (entry.boxes || []).length;
        const parts = [];
        if (boxes > 0) parts.push(`${boxes} ${boxes === 1 ? "box" : "boxes"}`);
        if (plus > 0) parts.push(`${plus} +`);
        if (minus > 0) parts.push(`${minus} \u2212`);
        const cutTag = isCutOnlyEntry(entry) ? ` \u00B7 cut turn ${entry.turn || 1}` : "";
        frameMarksNote.textContent = `${obj.label} \u00B7 Frame ${f}: ${parts.join(", ")}${cutTag}`;
    }

    function syncUI() {
        renderObjects();
        renderChips();
        syncEmptyFinder();
        syncToolButtons();
        syncFrameMarksNote();
        syncTrackSummary();
        syncProblemsUI();
    }

    // ── Canvas Coordinate Mapping & Drawing ─────────────────────────────────────────────────────────────────
    function normToCanvas(nx, ny, cw, ch) {
        const fsz = hostObj?.frameSize?.();
        if (fsz && fsz[0] > 0 && fsz[1] > 0 && typeof hostObj.toScreen === "function") {
            return hostObj.toScreen([nx * fsz[0], ny * fsz[1]]);
        }
        return [nx * cw, ny * ch];
    }

    function canvasToNorm(cx, cy, cw, ch) {
        const fsz = hostObj?.frameSize?.();
        if (fsz && fsz[0] > 0 && fsz[1] > 0 && typeof hostObj.toFrame === "function") {
            const fp = hostObj.toFrame(cx, cy);
            return [clamp01(fp[0] / fsz[0]), clamp01(fp[1] / fsz[1])];
        }
        return [clamp01(cw > 0 ? cx / cw : 0), clamp01(ch > 0 ? cy / ch : 0)];
    }

    // The route sends an opaque grey PNG (white = subject). Turn it once into a coloured tint + contour edge.
    function getMaskImage(mid, frame, col) {
        if (!mid || typeof api.maskUrl !== "function") return null;
        const url = api.maskUrl(mid, frame);
        if (!url) return null;
        const key = `${mid}:${frame}`;
        const cached = maskImgCache.get(key);
        if (cached && typeof cached === "object") {
            if (!cached.tint.has(col)) {
                const t = document.createElement("canvas");
                t.width = cached.alpha.width;
                t.height = cached.alpha.height;
                const tg = t.getContext("2d");
                tg.drawImage(cached.alpha, 0, 0);
                tg.globalCompositeOperation = "source-in";
                tg.fillStyle = col;
                tg.fillRect(0, 0, t.width, t.height);
                cached.tint.set(col, t);
            }
            if (!cached.edge.has(col)) {
                const e = document.createElement("canvas");
                e.width = cached.alpha.width;
                e.height = cached.alpha.height;
                const eg = e.getContext("2d");
                const d = Math.max(1.5, Math.min(3, Math.max(e.width, e.height) / 500));
                const diag = d * 0.707;
                for (const [dx, dy] of [[d, 0], [-d, 0], [0, d], [0, -d], [diag, diag], [-diag, diag], [diag, -diag], [-diag, -diag]]) {
                    eg.drawImage(cached.alpha, dx, dy);
                }
                eg.globalCompositeOperation = "destination-out";
                eg.drawImage(cached.alpha, 0, 0);
                eg.globalCompositeOperation = "source-in";
                eg.fillStyle = col;
                eg.fillRect(0, 0, e.width, e.height);
                cached.edge.set(col, e);
            }
            return { tint: cached.tint.get(col), edge: cached.edge.get(col) };
        }
        if (cached === "loading" || cached === "missing") return null;
        maskImgCache.set(key, "loading");
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => {
            if (destroyed) return;
            const a = document.createElement("canvas");
            a.width = img.naturalWidth;
            a.height = img.naturalHeight;
            const ag = a.getContext("2d", { willReadFrequently: true });
            ag.drawImage(img, 0, 0);
            const d = ag.getImageData(0, 0, a.width, a.height);
            for (let i = 0; i < d.data.length; i += 4) {
                d.data[i + 3] = d.data[i];
                d.data[i] = d.data[i + 1] = d.data[i + 2] = 255;
            }
            ag.putImageData(d, 0, 0);
            maskImgCache.set(key, { alpha: a, tint: new Map(), edge: new Map() });
            if (visible) drawOverlay();
        };
        img.onerror = () => {
            maskImgCache.set(key, "missing");
        };
        img.src = url;
        return null;
    }

    function drawOverlay() {
        if (!visible || destroyed) return;
        const cw = Math.max(1, ovCanvas.clientWidth || stageParent?.clientWidth || 1);
        const ch = Math.max(1, ovCanvas.clientHeight || stageParent?.clientHeight || 1);
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const bw = Math.round(cw * dpr);
        const bh = Math.round(ch * dpr);
        if (ovCanvas.width !== bw || ovCanvas.height !== bh) {
            ovCanvas.width = bw;
            ovCanvas.height = bh;
        }
        const g = ovCanvas.getContext("2d");
        if (!g) return;
        if (!palette) palette = resolveCanvasPalette(rootEl);

        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, cw, ch);

        const f = curFrame();
        const fk = String(f);
        const p0 = normToCanvas(0, 0, cw, ch);
        const p1 = normToCanvas(1, 1, cw, ch);
        const picW = p1[0] - p0[0];
        const picH = p1[1] - p0[1];

        for (const obj of tabState.objects) {
            if (hiddenObjIds.has(obj.id)) continue;
            const col = colorForObj(obj);
            const isSel = obj.id === selectedObjId;

            // Optional mask preview from maskUrl
            const mid = masksInfo[String(obj.id)]?.id;
            const maskImg = getMaskImage(mid, f, col);
            if (maskImg && picW > 1 && picH > 1) {
                g.save();
                g.globalAlpha = isSel ? 0.30 : 0.16;
                g.drawImage(maskImg.tint, p0[0], p0[1], picW, picH);
                g.globalAlpha = isSel ? 0.95 : 0.55;
                g.drawImage(maskImg.edge, p0[0], p0[1], picW, picH);
                g.restore();
            }

            const entry = obj.keys?.[fk];
            if (!entry) continue;

            // Boxes
            const boxes = entry.boxes || [];
            for (let bi = 0; bi < boxes.length; bi++) {
                const b = boxes[bi].box;
                const a = normToCanvas(b[0], b[1], cw, ch);
                const c = normToCanvas(b[2], b[3], cw, ch);
                const bx = Math.min(a[0], c[0]);
                const by = Math.min(a[1], c[1]);
                const bwBox = Math.abs(c[0] - a[0]);
                const bhBox = Math.abs(c[1] - a[1]);
                const hot = selectedMark?.objId === obj.id && selectedMark.frame === f && selectedMark.kind === "box" && selectedMark.index === bi;

                g.save();
                g.fillStyle = hexToRgba(col, isSel ? 0.12 : 0.06);
                g.fillRect(bx, by, bwBox, bhBox);
                g.strokeStyle = hot ? palette.warn : col;
                g.lineWidth = hot ? 2.5 : isSel ? 2 : 1.25;
                g.setLineDash(isSel ? [] : [5, 4]);
                g.strokeRect(bx, by, bwBox, bhBox);

                // Label pill
                g.setLineDash([]);
                g.font = "600 10.5px system-ui, sans-serif";
                const tw = g.measureText(obj.label).width;
                g.fillStyle = palette.ground;
                g.globalAlpha = 0.85;
                g.fillRect(bx, Math.max(0, by - 16), tw + 8, 15);
                g.globalAlpha = 1;
                g.fillStyle = col;
                g.fillText(obj.label, bx + 4, Math.max(11, by - 4));
                g.restore();
            }

            // Points
            const points = entry.points || [];
            for (let pi = 0; pi < points.length; pi++) {
                const pt = points[pi];
                const [sx, sy] = normToCanvas(pt.x, pt.y, cw, ch);
                const isPlus = pt.label !== 0;
                const hot = selectedMark?.objId === obj.id && selectedMark.frame === f && selectedMark.kind === "point" && selectedMark.index === pi;
                const rad = hot ? 7 : isSel ? 5.5 : 4.5;

                g.save();
                g.beginPath();
                g.arc(sx, sy, rad, 0, Math.PI * 2);
                g.fillStyle = isPlus ? palette.ok : palette.danger;
                g.fill();
                g.lineWidth = hot ? 2.5 : 1.5;
                g.strokeStyle = hot ? palette.warn : palette.ground;
                g.stroke();

                // Crisp + or - glyph inside dot
                g.strokeStyle = palette.ground;
                g.lineWidth = 1.6;
                g.beginPath();
                g.moveTo(sx - 2.6, sy);
                g.lineTo(sx + 2.6, sy);
                if (isPlus) {
                    g.moveTo(sx, sy - 2.6);
                    g.lineTo(sx, sy + 2.6);
                }
                g.stroke();
                g.restore();
            }
        }

        // Faint box + label preview when hovering or focusing a Find chip
        const hb = hoveredChip ? chipBoxOf(hoveredChip) : null;
        if (hb) {
            const a = normToCanvas(hb[0], hb[1], cw, ch);
            const c = normToCanvas(hb[2], hb[3], cw, ch);
            const bx = Math.min(a[0], c[0]);
            const by = Math.min(a[1], c[1]);
            const bwBox = Math.abs(c[0] - a[0]);
            const bhBox = Math.abs(c[1] - a[1]);
            const chipCol = palette.accent;
            const labelText = chipDisplayLabel(hoveredChip);
            const score = hoveredChip.chip?.score;
            const pillText = Number.isFinite(Number(score))
                ? `${labelText} ${Math.round(Number(score) * 100)}%`
                : labelText;

            g.save();
            g.fillStyle = hexToRgba(chipCol, 0.10);
            g.fillRect(bx, by, bwBox, bhBox);
            g.strokeStyle = hexToRgba(chipCol, 0.75);
            g.lineWidth = 1.75;
            g.setLineDash([6, 4]);
            g.strokeRect(bx, by, bwBox, bhBox);

            g.setLineDash([]);
            g.font = "600 10.5px system-ui, sans-serif";
            const tw = g.measureText(pillText).width;
            const pillY = by >= 18 ? by - 17 : by + 2;
            g.fillStyle = palette.ground;
            g.globalAlpha = 0.85;
            g.fillRect(bx, pillY, tw + 8, 15);
            g.globalAlpha = 1;
            g.fillStyle = chipCol;
            g.fillText(pillText, bx + 4, pillY + 11);
            g.restore();
        }

        // Active box drag preview
        if (boxDrag) {
            const a = normToCanvas(boxDrag.sx, boxDrag.sy, cw, ch);
            const c = normToCanvas(boxDrag.cx, boxDrag.cy, cw, ch);
            const bx = Math.min(a[0], c[0]);
            const by = Math.min(a[1], c[1]);
            g.save();
            g.fillStyle = hexToRgba(palette.accent, 0.16);
            g.fillRect(bx, by, Math.abs(c[0] - a[0]), Math.abs(c[1] - a[1]));
            g.strokeStyle = palette.accent;
            g.lineWidth = 2;
            g.setLineDash([4, 3]);
            g.strokeRect(bx, by, Math.abs(c[0] - a[0]), Math.abs(c[1] - a[1]));
            g.restore();
        }
    }

    // ── Pointer Interaction on Overlay ──────────────────────────────────────────────────────────────────────
    function hitTestPoint(cx, cy, cw, ch) {
        const f = curFrame();
        const fk = String(f);
        for (let oi = tabState.objects.length - 1; oi >= 0; oi--) {
            const obj = tabState.objects[oi];
            if (hiddenObjIds.has(obj.id)) continue;
            const pts = obj.keys?.[fk]?.points || [];
            for (let pi = pts.length - 1; pi >= 0; pi--) {
                const [sx, sy] = normToCanvas(pts[pi].x, pts[pi].y, cw, ch);
                if (Math.hypot(sx - cx, sy - cy) <= 10) {
                    return { objId: obj.id, frame: f, kind: "point", index: pi };
                }
            }
        }
        return null;
    }

    function canvasXY(e) {
        const r = ovCanvas.getBoundingClientRect();
        return [e.clientX - r.left, e.clientY - r.top, r.width || 1, r.height || 1];
    }

    ovCanvas.addEventListener("contextmenu", (e) => {
        if (!visible) return;
        e.preventDefault();
    });

    ovCanvas.addEventListener("pointerdown", (e) => {
        if (!visible || destroyed) return;
        const [cx, cy, cw, ch] = canvasXY(e);

        // Right-click = negative point
        if (e.button === 2) {
            e.preventDefault();
            const [nx, ny] = canvasToNorm(cx, cy, cw, ch);
            addPointMark(nx, ny, 0);
            return;
        }
        if (e.button !== 0) return;

        const [nx, ny] = canvasToNorm(cx, cy, cw, ch);
        if (tool === "box") {
            ovCanvas.setPointerCapture?.(e.pointerId);
            boxDrag = { sx: nx, sy: ny, cx: nx, cy: ny };
            drawOverlay();
            return;
        }

        // Point mode: click existing point to select it, else add + point
        const hit = hitTestPoint(cx, cy, cw, ch);
        if (hit) {
            selectedObjId = hit.objId;
            selectedMark = hit;
            syncUI();
            drawOverlay();
            return;
        }
        addPointMark(nx, ny, 1);
    });

    ovCanvas.addEventListener("pointermove", (e) => {
        if (!visible || !boxDrag) return;
        const [cx, cy, cw, ch] = canvasXY(e);
        const [nx, ny] = canvasToNorm(cx, cy, cw, ch);
        boxDrag.cx = nx;
        boxDrag.cy = ny;
        drawOverlay();
    });

    const endBoxDrag = (e) => {
        if (!boxDrag) return;
        try { ovCanvas.releasePointerCapture?.(e.pointerId); } catch (_) { /* ignore */ }
        const finished = boxDrag;
        boxDrag = null;
        const [cw, ch] = [ovCanvas.clientWidth || 1, ovCanvas.clientHeight || 1];
        const a = normToCanvas(finished.sx, finished.sy, cw, ch);
        const b = normToCanvas(finished.cx, finished.cy, cw, ch);
        if (Math.hypot(b[0] - a[0], b[1] - a[1]) >= 4) {
            addBoxMark(finished.sx, finished.sy, finished.cx, finished.cy);
        } else {
            drawOverlay();
        }
    };
    ovCanvas.addEventListener("pointerup", endBoxDrag);
    ovCanvas.addEventListener("pointercancel", () => {
        if (boxDrag) { boxDrag = null; drawOverlay(); }
    });

    // ── Keyboard Shortcuts (active ONLY while Mask tab is shown) ────────────────────────────────────────────
    const onKeyDown = (e) => {
        if (!visible || destroyed || isTypingTarget(e.target)) return;
        if (e.ctrlKey || e.metaKey || e.altKey) return;

        if (e.key === "p" || e.key === "P") {
            e.preventDefault();
            e.stopPropagation();
            setTool("point");
            return;
        }
        if (e.key === "r" || e.key === "R") {
            e.preventDefault();
            e.stopPropagation();
            setTool("box");
            return;
        }
        if (e.key === "Delete" || e.key === "Backspace") {
            if (selectedMark) {
                e.preventDefault();
                e.stopPropagation();
                deleteSelectedMark();
            }
            return;
        }
        if (e.key === "Escape") {
            if (boxDrag) {
                e.preventDefault();
                e.stopImmediatePropagation();
                boxDrag = null;
                drawOverlay();
                return;
            }
            if (tool !== "point") {
                e.preventDefault();
                e.stopImmediatePropagation();
                setTool("point");
                return;
            }
            if (selectedMark) {
                e.preventDefault();
                e.stopImmediatePropagation();
                selectedMark = null;
                syncToolButtons();
                drawOverlay();
            }
        }
    };

    if (typeof ResizeObserver !== "undefined" && stageParent) {
        ro = new ResizeObserver(() => {
            if (visible && !destroyed) drawOverlay();
        });
        ro.observe(stageParent);
    }

    // ── Public Lifecycle API ────────────────────────────────────────────────────────────────────────────────
    function show() {
        if (destroyed) return;
        visible = true;
        if (hostObj) {
            leftEl.hidden = false;
            rightEl.hidden = false;
        } else {
            rootEl.hidden = false;
        }
        ovCanvas.hidden = false;
        palette = resolveCanvasPalette(rootEl);
        window.addEventListener("keydown", onKeyDown, true);
        tabState = readTabState();
        wordsInput.value = tabState.words || "";
        if (tabState.objects.length && !tabState.objects.some((o) => o.id === selectedObjId)) {
            selectedObjId = tabState.objects[0].id;
        }
        syncUI();
        drawOverlay();

        // Opening the tab loads nothing heavy: at most listModels() and masks()
        if (!modelsLoaded) loadModels();
        pollMasks();
    }

    function hide() {
        visible = false;
        boxDrag = null;
        hoveredChip = null;
        window.removeEventListener("keydown", onKeyDown, true);
        if (hostObj) {
            leftEl.hidden = true;
            rightEl.hidden = true;
        } else {
            rootEl.hidden = true;
        }
        ovCanvas.hidden = true;
        bannerEl.hidden = true;
    }

    function refresh() {
        if (destroyed) return;
        tabState = readTabState();
        if (tabState.objects.length && !tabState.objects.some((o) => o.id === selectedObjId)) {
            selectedObjId = tabState.objects[0].id;
        }
        syncProblemsUI();
        syncFrameMarksNote();
        if (visible) drawOverlay();
        // refresh() runs on every render: the reopen poll happens once, when the preview clip (and so the key) is ready
        if (visible && !keyPolled && !tracking && api.key) {
            keyPolled = true;
            pollMasks();
        }
    }

    function destroy() {
        if (destroyed) return;
        destroyed = true;
        visible = false;
        hoveredChip = null;
        window.removeEventListener("keydown", onKeyDown, true);
        if (trackPollTimer) { clearInterval(trackPollTimer); trackPollTimer = 0; }
        for (const dl of activeDownloads.values()) {
            if (dl.timer) clearTimeout(dl.timer);
        }
        activeDownloads.clear();
        try { ro?.disconnect(); } catch (_) { /* ignore */ }
        if (hostObj) {
            leftEl.remove();
            rightEl.remove();
            ovCanvas.remove();
            bannerEl.remove();
        } else {
            rootEl.remove();
        }
    }

    return {
        el: rootEl,
        show,
        hide,
        refresh,
        destroy,
    };
}
