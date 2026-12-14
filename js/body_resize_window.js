/**
 * body_resize_window.js - Body & Creature Resize editor window (L9.513).
 *
 * Uses the shared C2C editor shell (c2c_ui/editor.js), shared timeline (c2c_ui/timeline.js),
 * WebGL preview (BodyView) and matching maths (_body_resize_core.js).
 *
 * License: Apache-2.0
 */
import {
    allTracks, autosFrom, backwardPoint, buildBody, cageDrag, cageHandles, editKeyFrames, ev,
    guessKind, keyFrames, measureRadii, moveKey, nearestOnLine, newCage, newState, nodeMap,
    readSaved, removeKey, setEase, setValue, shiftDrag, strokesAt, writeSaved,
} from "./_body_resize_core.js";
import { BodyClip, BodyView, entryOf, getFrames, interruptRun, runBodyJob, trackLine } from "./_body_resize_view.js";
import { api } from "../../scripts/api.js";
import { createMaskAdapter, resizeSubject } from "./_body_mask_adapter.js";
import { openEditor } from "./c2c_ui/editor.js";
import { timeline } from "./c2c_ui/timeline.js";
import { button, emptyState, pillBar, section, selectRow, toggleRow } from "./c2c_ui/components.js";
import { makeScrubInput } from "./c2c_ui/scrub_input.js";
import { SnapshotHistory } from "./c2c_ui/history_core.js";
import { createMaskTab } from "./_body_mask_tab.js";

const STYLE_ID = "c2c-body-resize-styles";
const PAINT_SCOPE_KEY = "c2c_body_resize_paint_scope";

const TWIN_MAP = {
    l_arm: "r_arm", r_arm: "l_arm",
    l_leg: "r_leg", r_leg: "l_leg",
    wing_a: "wing_b", wing_b: "wing_a",
};

const CSS = `
.c2c-body .c2c-ui-editor__left {
  width: 220px;
  padding: 8px 10px;
  gap: 0;
}
.c2c-body .c2c-ui-editor__right {
  width: 268px;
  padding: 8px 10px;
  gap: 0;
}
.c2c-body .c2c-body-left,
.c2c-body .c2c-body-right {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-height: 100%;
}
.c2c-body .c2c-ui-section[hidden] {
  display: none !important;
}
/* the hidden paint block comes first; the next one must sit at the top like the left panel's */
.c2c-ui-editor .c2c-body .c2c-ui-section[hidden] + .c2c-ui-section, .c2c-ui-editor.c2c-body .c2c-ui-section[hidden] + .c2c-ui-section, .c2c-body .c2c-ui-section[hidden] + .c2c-ui-section.c2c-ui-section { margin-top: 0; padding-top: 0; border-top: 0; }
.c2c-body .c2c-ui-section + .c2c-ui-section {
  margin-top: 0;
}
.c2c-body .c2c-ui-section:not([hidden]) ~ .c2c-ui-section:not([hidden]) {
  padding-top: 8px;
  border-top: 1px solid var(--cu-edge);
}
/* Align shared timeline ruler directly under the range slider track (skip < button on left, > + frame box on right) */
.c2c-body .c2c-ui-tl__ruler {
  margin-left: 30px;
  margin-right: 92px;
  width: calc(100% - 122px);
}
.c2c-body .c2c-body-centre {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
  background: var(--cu-ground);
}
.c2c-body .c2c-body-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 10px;
  background: var(--cu-panel);
  border-bottom: 1px solid var(--cu-edge);
  flex-wrap: wrap;
  flex-shrink: 0;
}
.c2c-body .c2c-body-topbar__group {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.c2c-body .c2c-body-stage {
  position: relative;
  flex: 1 1 auto;
  min-height: 160px;
  overflow: hidden;
  background: var(--cu-ground);
}
.c2c-body .c2c-body-canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  touch-action: none;
}
.c2c-body .c2c-body-overlay {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  touch-action: none;
  cursor: default;
}
.c2c-body .c2c-body-empty {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 12px;
  padding: 20px;
  background: var(--cu-ground);
  z-index: 3;
}
.c2c-body .c2c-body-empty[hidden] {
  display: none;
}
.c2c-body .c2c-body-banner {
  position: absolute;
  top: 8px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 4;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 5px 10px;
  border-radius: 6px;
  background: color-mix(in srgb, var(--cu-panel) 92%, transparent);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink);
  font-size: 11.5px;
  max-width: calc(100% - 24px);
  pointer-events: auto;
}
.c2c-body .c2c-body-banner[hidden] {
  display: none;
}
.c2c-body .c2c-body-banner--warn {
  border-color: var(--cu-warn);
  color: var(--cu-warn);
}
.c2c-body .c2c-body-banner--danger {
  border-color: var(--cu-danger);
  color: var(--cu-danger);
}
.c2c-body .c2c-body-legend {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 3px 10px;
  background: var(--cu-sunken);
  border-top: 1px solid var(--cu-edge);
  color: var(--cu-ink-dim);
  font-size: 10.5px;
  flex-shrink: 0;
  flex-wrap: wrap;
}
.c2c-body .c2c-body-legend[hidden] {
  display: none;
}
.c2c-body .c2c-body-guessbar {
  position: absolute;
  top: 8px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 4;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 8px;
  border-radius: 6px;
  background: color-mix(in srgb, var(--cu-panel) 94%, transparent);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink-soft);
  font-size: 11px;
  white-space: nowrap;
}
.c2c-body .c2c-body-guessbar[hidden] {
  display: none;
}
.c2c-body .c2c-body-eye {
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
.c2c-body .c2c-body-eye:hover {
  border-color: var(--cu-edge-strong);
  background: var(--cu-raised);
  color: var(--cu-ink);
}
.c2c-body .c2c-body-eye.is-off {
  color: var(--cu-ink-dim);
  opacity: 0.6;
}
.c2c-body .c2c-ui-tl__icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: var(--cu-ink-soft);
}
.c2c-body .c2c-body-swatch {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 2px;
  margin-right: 4px;
  vertical-align: middle;
}
.c2c-body .c2c-body-swatch--hole {
  background: color-mix(in srgb, var(--cu-danger) 55%, var(--cu-ground));
  border: 1px solid var(--cu-danger);
}
.c2c-body .c2c-body-swatch--pin {
  background: var(--cu-danger);
  transform: rotate(45deg);
}
.c2c-body .c2c-body-swatch--width {
  background: var(--cu-warn);
  border-radius: 50%;
}
.c2c-body .c2c-body-swatch--head {
  background: var(--cu-series-5);
  clip-path: polygon(0 0, 100% 50%, 0 100%);
}
.c2c-body .c2c-body-swatch--cage {
  background: var(--cu-accent);
}
.c2c-body .c2c-body-swatch--add {
  background: var(--cu-ok);
  border-radius: 50%;
}
.c2c-body .c2c-body-swatch--erase {
  background: var(--cu-danger);
  border-radius: 50%;
}
.c2c-body .c2c-body-swatch--turn {
  background: transparent;
  border: 2px solid var(--cu-ink);
  border-radius: 50%;
}
.c2c-body .c2c-body-timeline-wrap .c2c-ui-btn {
  white-space: nowrap;
  flex-shrink: 0;
}
.c2c-body .c2c-body-timeline-wrap {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 10px;
  background: var(--cu-panel);
  border-top: 1px solid var(--cu-edge);
  flex-shrink: 0;
}
.c2c-body .c2c-body-timeline-slot {
  flex: 1 1 auto;
  min-width: 0;
}
.c2c-body .c2c-body-kind-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 4px;
}
.c2c-body .c2c-body-kind-btn {
  padding: 5px 6px;
  font-size: 11.5px;
}
.c2c-body .c2c-body-kind-btn.is-active {
  background: var(--cu-accent);
  border-color: var(--cu-accent);
  color: var(--cu-on-accent);
  font-weight: 600;
}
.c2c-body .c2c-body-inline-confirm {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px;
  border-radius: 6px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-warn);
  font-size: 11px;
  color: var(--cu-ink);
}
.c2c-body .c2c-body-inline-confirm[hidden] {
  display: none;
}
.c2c-body .c2c-body-inline-confirm__btns {
  display: flex;
  gap: 6px;
}
.c2c-body .c2c-body-parts {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.c2c-body .c2c-body-part {
  display: flex;
  align-items: center;
  gap: 5px;
  padding: 4px 6px;
  border-radius: 5px;
  border: 1px solid transparent;
  background: var(--cu-sunken);
  color: var(--cu-ink);
  cursor: pointer;
  min-width: 0;
}
.c2c-body .c2c-body-part:hover {
  border-color: var(--cu-edge-strong);
}
.c2c-body .c2c-body-part.is-selected {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 14%, var(--cu-sunken));
}
.c2c-body .c2c-body-part.is-off {
  opacity: 0.55;
}
.c2c-body .c2c-body-part__name {
  flex: 1 1 auto;
  min-width: 0;
  font-size: 11.5px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.c2c-body .c2c-body-part__tag {
  font-size: 10px;
  color: var(--cu-warn);
  flex-shrink: 0;
}
.c2c-body .c2c-body-mini-btn {
  padding: 2px 6px;
  font-size: 10.5px;
  border-radius: 4px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised);
  color: var(--cu-ink-soft);
  cursor: pointer;
  flex-shrink: 0;
}
.c2c-body .c2c-body-mini-btn:hover:not(:disabled) {
  border-color: var(--cu-accent);
  color: var(--cu-ink);
}
.c2c-body .c2c-body-mini-btn.is-on {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 22%, var(--cu-raised));
  color: var(--cu-ink);
}
.c2c-body .c2c-body-mini-btn.is-warn {
  border-color: var(--cu-warn);
  color: var(--cu-warn);
}
.c2c-body .c2c-body-mini-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}
.c2c-body .c2c-body-param {
  display: flex;
  align-items: center;
  gap: 6px;
  min-height: 24px;
}
.c2c-body .c2c-body-param__label {
  flex: 0 0 60px;
  font-size: 11px;
  color: var(--cu-ink-soft);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  cursor: default;
  user-select: none;
}
.c2c-body .c2c-body-param__label[data-reset] {
  cursor: pointer;
}
.c2c-body .c2c-body-param__label[data-reset]:hover {
  color: var(--cu-ink);
}
.c2c-body .c2c-body-param__ctrl {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 4px;
}
.c2c-body .c2c-body-keydot {
  width: 22px;
  height: 22px;
  flex: 0 0 22px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 4px;
  border: 1px solid var(--cu-edge);
  background: var(--cu-sunken);
  color: var(--cu-ink-dim);
  cursor: pointer;
  padding: 0;
  font-size: 11px;
}
.c2c-body .c2c-body-keydot:hover {
  border-color: var(--cu-accent);
  color: var(--cu-ink);
}
.c2c-body .c2c-body-keydot.is-keyed {
  border-color: var(--cu-warn);
  background: color-mix(in srgb, var(--cu-warn) 18%, var(--cu-sunken));
  color: var(--cu-warn);
}
.c2c-body .c2c-body-keydot.is-animated {
  border-color: var(--cu-accent);
  color: var(--cu-accent);
}
.c2c-body .c2c-body-row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.c2c-body .c2c-body-note {
  font-size: 11px;
  color: var(--cu-ink-dim);
  line-height: 1.35;
  margin: 0;
}
.c2c-body .c2c-body-note--warn {
  color: var(--cu-warn);
}
.c2c-body .c2c-body-note--danger {
  color: var(--cu-danger);
}
.c2c-body .c2c-body-quiet {
  margin-top: auto;
  padding-top: 10px;
  border-top: 1px solid var(--cu-edge);
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.c2c-body .c2c-body-help {
  position: absolute;
  top: 48px;
  right: 16px;
  z-index: 6;
  width: min(360px, calc(100% - 32px));
  max-height: calc(100% - 104px);
  overflow-y: auto;
  padding: 12px 14px;
  border-radius: 8px;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge-strong);
  box-shadow: 0 8px 28px color-mix(in srgb, var(--cu-ground) 75%, transparent);
  color: var(--cu-ink);
  font-size: 11.5px;
  line-height: 1.45;
}
.c2c-body .c2c-body-help[hidden] {
  display: none;
}
.c2c-body .c2c-body-help h3 {
  margin: 0 0 8px;
  font-size: 13px;
  color: var(--cu-ink);
}
.c2c-body .c2c-body-help ul {
  margin: 0 0 10px;
  padding-left: 16px;
}
.c2c-body .c2c-body-help li {
  margin-bottom: 4px;
  color: var(--cu-ink-soft);
}
.c2c-body .c2c-body-btn-active {
  background: var(--cu-accent) !important;
  border-color: var(--cu-accent) !important;
  color: var(--cu-on-accent) !important;
  font-weight: 600;
}
/* Scrub input styling scoped to .c2c-body so it renders cleanly even without widget_card CSS */
.c2c-body .c2c-scrub {
  position: relative;
  display: flex;
  align-items: center;
  flex: 1 1 auto;
  min-width: 0;
  height: 24px;
  border-radius: 5px;
  border: 1px solid var(--cu-edge-strong);
  background: var(--cu-sunken);
  overflow: hidden;
}
.c2c-body .c2c-scrub:focus-within,
.c2c-body .c2c-scrub.is-scrubbing,
.c2c-body .c2c-scrub.is-editing {
  border-color: var(--cu-accent);
}
.c2c-body .c2c-scrub.is-invalid {
  border-color: var(--cu-danger);
}
.c2c-body .c2c-scrub__fill {
  position: absolute;
  inset: 0 auto 0 0;
  background: color-mix(in srgb, var(--cu-accent) 22%, transparent);
  pointer-events: none;
}
.c2c-body .c2c-scrub__input {
  position: relative;
  z-index: 1;
  flex: 1 1 auto;
  min-width: 0;
  width: 100%;
  height: 100%;
  padding: 0 6px;
  border: 0;
  background: transparent;
  color: var(--cu-ink);
  font-family: var(--cu-font-mono);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
  cursor: ew-resize;
  outline: none;
}
.c2c-body .c2c-scrub.is-editing .c2c-scrub__input {
  cursor: text;
}
.c2c-body .c2c-scrub__unit {
  position: relative;
  z-index: 1;
  padding-right: 4px;
  font-size: 10px;
  color: var(--cu-ink-dim);
  pointer-events: none;
}
.c2c-body .c2c-scrub__step {
  position: relative;
  z-index: 1;
  display: flex;
  flex-direction: column;
  width: 16px;
  height: 100%;
  border-left: 1px solid var(--cu-edge);
}
.c2c-body .c2c-scrub__step button {
  flex: 1 1 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 0;
  border: 0;
  background: transparent;
  color: var(--cu-ink-soft);
  cursor: pointer;
}
.c2c-body .c2c-scrub__step button:hover {
  background: var(--cu-raised);
  color: var(--cu-ink);
}
@media (max-width: 1120px) {
  .c2c-body .c2c-ui-editor__left { width: 196px; padding: 8px; }
  .c2c-body .c2c-ui-editor__right { width: 232px; padding: 8px; }
  .c2c-body .c2c-body-param__label { flex-basis: 54px; }
}
@media (max-width: 820px) {
  .c2c-body .c2c-ui-editor__left { width: 168px; }
  .c2c-body .c2c-ui-editor__right { width: 204px; }
}
.c2c-body .c2c-body-left[hidden],
.c2c-body .c2c-body-right[hidden],
.c2c-body .c2c-body-topbar[hidden],
.c2c-body .c2c-body-overlay[hidden],
.c2c-body .c2c-body-timeline-wrap [hidden] {
  display: none !important;
}
.c2c-body .c2c-body-tabs {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 2px;
  margin-left: 10px;
  border-radius: 6px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
}
.c2c-body .c2c-body-tab {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border: none;
  border-radius: 4px;
  background: transparent;
  color: var(--cu-ink-soft);
  font: inherit;
  font-size: 11.5px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
}
.c2c-body .c2c-body-tab:hover {
  color: var(--cu-ink);
  background: var(--cu-raised);
}
.c2c-body .c2c-body-tab.is-active {
  background: var(--cu-accent);
  color: var(--cu-on-accent);
  font-weight: 600;
}
.c2c-body .c2c-body-tab__badge {
  font-size: 10.5px;
  font-variant-numeric: tabular-nums;
  opacity: 0.9;
}
`;

function ensureBodyStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = CSS;
    document.head.appendChild(style);
}

function clone(v) {
    return v === undefined ? undefined : JSON.parse(JSON.stringify(v));
}

function parseColorRgb(str, fallback) {
    const s = String(str || "").trim();
    const hex = s.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
    if (hex) {
        let h = hex[1];
        if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
        return [parseInt(h.slice(0, 2), 16) / 255, parseInt(h.slice(2, 4), 16) / 255, parseInt(h.slice(4, 6), 16) / 255];
    }
    const rgb = s.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/i);
    if (rgb) return [Number(rgb[1]) / 255, Number(rgb[2]) / 255, Number(rgb[3]) / 255];
    return fallback;
}

function readPalette(el) {
    const cs = getComputedStyle(el);
    const get = (name, fb) => (cs.getPropertyValue(name) || "").trim() || fb;
    const ground = get("--cu-ground", "#07081a");
    const paper = get("--cu-sunken", "#0a0b20");
    const accent = get("--cu-accent", "#b494ff");
    const cyan = get("--cu-series-5", "#7fd4f2");
    const teal = get("--cu-series-2", "#76dccb");
    const warn = get("--cu-warn", "#f3d288");
    const danger = get("--cu-danger", "#ff4d6a");
    const ok = get("--cu-ok", "#7fe0ab");
    const ink = get("--cu-ink", "#eceaf8");
    const dim = get("--cu-ink-dim", "#9c99cc");
    return {
        css: { ground, paper, accent, cyan, teal, warn, danger, ok, ink, dim },
        gl: {
            ground: parseColorRgb(ground, [0.03, 0.03, 0.1]),
            paper: parseColorRgb(paper, [0.08, 0.08, 0.14]),
            edge: parseColorRgb(cyan, [0.5, 0.83, 0.95]),
            hole: parseColorRgb(danger, [0.55, 0.08, 0.14]).map((v, i) => (i === 0 ? v * 0.55 : v * 0.2)),
        },
    };
}

function readPaintScope() {
    try { return localStorage.getItem(PAINT_SCOPE_KEY) === "forward" ? "forward" : "frame"; }
    catch (_) { return "frame"; }
}
function savePaintScope(v) {
    try { localStorage.setItem(PAINT_SCOPE_KEY, v); } catch (_) { /* ignore */ }
}

function isTrackKeyedAt(track, f) {
    return keyFrames(track).includes(f);
}
function isTrackAnimated(track) {
    return keyFrames(track).length > 0;
}
function trackEaseAt(track, f) {
    if (!track || typeof track !== "object" || !Array.isArray(track.k)) return "smooth";
    const hit = track.k.find((x) => x[0] === f);
    return hit?.[2] || "smooth";
}

function parseSavedState(editText) {
    return readSaved(editText).state;           // format 1 and 2; a newer format is refused in openBodyResizeWindow
}

function eyeSvg(on) {
    return on
        ? `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1.5 8s2.5-4.2 6.5-4.2S14.5 8 14.5 8s-2.5 4.2-6.5 4.2S1.5 8 1.5 8z"/><circle cx="8" cy="8" r="2"/></svg>`
        : `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 2l12 12"/><path d="M6.6 6.7a2 2 0 0 0 2.7 2.7"/><path d="M9.9 4.1A6.8 6.8 0 0 1 14.5 8s-1.2 2-3.2 3.2"/><path d="M5.2 4.6C3 5.7 1.5 8 1.5 8s2.5 4.2 6.5 4.2c.8 0 1.6-.1 2.3-.4"/></svg>`;
}

function stepSvg(next) {
    const pts = next ? "6,3.5 11,8 6,12.5" : "10,3.5 5,8 10,12.5";
    return `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="${pts}"/></svg>`;
}

function nextPartId(state, base = "part") {
    const used = new Set((state.parts || []).map((p) => p.id));
    let i = 1;
    while (used.has(`${base}_${i}`)) i++;
    return `${base}_${i}`;
}

// The clip store key outlives the window (Close + reopen keeps the track on screen). It is kept per node, in memory
// only (never saved in the workflow), and reused only while the preview clip has the same frame count and size.
const _bodyClipKeys = new WeakMap();
function bodyClipKeyStore(node, getMeta) {
    const sig = () => {
        const m = getMeta();
        return m ? `${m.n | 0}x${m.w | 0}x${m.h | 0}` : "";
    };
    return {
        get() {
            const e = _bodyClipKeys.get(node);
            const s = sig();
            return e && s && e.sig === s ? e.key : null;
        },
        set(k) {
            const s = sig();
            if (k && s) _bodyClipKeys.set(node, { key: k, sig: s });
            else _bodyClipKeys.delete(node);
        },
    };
}

export function openBodyResizeWindow(node, { editText = "", scale = 1, save, restored, maskAdapter } = {}) {
    ensureBodyStyles();

    // ── runtime state ───────────────────────────────────────────────────────────────────────────────────────
    let ed = null;
    let clip = null;
    let view = null;
    let meta = null;
    let state = null;
    let autos = null;
    let palette = null;
    let closed = false;
    const savedRead = readSaved(editText);      // {state, wrap, error}: wrap keeps format 2's other parts on save
    let removeOnSave = false;
    let pendingKind = null;
    let dirty = false;
    const savedTab = savedRead.wrap?.ui?.tab;
    let activeTab = savedTab === "mask" || savedTab === "resize" ? savedTab : (savedRead.state ? "resize" : "mask");
    let maskState = clone(savedRead.wrap?.find) || { objects: [], model: "auto", finder: "auto", words: "" };
    let maskEdited = false;
    let maskSpans = { known: [], empty: [] };
    let maskTab = null;
    let resizeBadge = null;

    const history = new SnapshotHistory(80);
    let currentFrame = 0;
    let framePics = null;
    let frameReqId = 0;
    const bodyCache = new Map();

    // View & interaction state
    let viewMode = "result";          // "result" | "mask" | "original"
    let showOutline = true;
    let selectedPartId = null;
    let autoKey = false;
    let tool = "edit";                // "edit" | "draw" | "paint" | "cage_add"
    let paintAdd = true;
    let paintRadius = 18;
    let paintScope = readPaintScope(); // "frame" | "forward"
    let drawPts = [];                 // frame px while drawing a new part
    let redrawPartId = null;          // part id being redrawn (null = new part)
    let hoverCursor = null;           // [cx, cy] CSS px on overlay canvas
    let hoverHit = null;
    let drag = null;
    let dragHud = "";
    let spaceDown = false;
    let pannedWithSpace = false;
    let peekOriginal = false;

    // Viewport transform: canvas CSS px = framePx * cam.scale + cam.x
    const cam = { x: 0, y: 0, scale: 1, fitted: false };

    // Playback & RAF
    let playing = false;
    let playStartMs = 0;
    let playStartFrame = 0;
    let playRaf = 0;
    let renderRaf = 0;
    let needMap = true;
    let needPaint = true;
    let ro = null;

    // ── DOM containers ──────────────────────────────────────────────────────────────────────────────────────
    const leftPane = document.createElement("div");
    leftPane.className = "c2c-body-left";
    const centrePane = document.createElement("div");
    centrePane.className = "c2c-body-centre";
    const rightPane = document.createElement("div");
    rightPane.className = "c2c-body-right";

    // ── Centre: Top toolbar ─────────────────────────────────────────────────────────────────────────────────
    const topbar = document.createElement("div");
    topbar.className = "c2c-body-topbar";

    const tbLeft = document.createElement("div");
    tbLeft.className = "c2c-body-topbar__group";
    const viewPills = pillBar([
        { value: "result", label: "Result" },
        { value: "mask", label: "Mask" },
        { value: "original", label: "Original" },
    ], {
        value: viewMode,
        onChange: (v) => {
            viewMode = v;
            updatePaintLayerNote();
            syncInspector();
            scheduleRender(false, false);
        },
    });
    const outlineBtn = button("Outline", {
        onClick: () => {
            showOutline = !showOutline;
            outlineBtn.classList.toggle("c2c-body-btn-active", showOutline);
            outlineBtn.setAttribute("aria-pressed", String(showOutline));
            scheduleRender(false, false);
        },
    });
    outlineBtn.classList.add("c2c-body-btn-active");
    outlineBtn.setAttribute("aria-pressed", "true");
    outlineBtn.title = "Show subject edge outline";

    const paintBtn = button("Paint (B)", {
        onClick: () => setTool(tool === "paint" ? "edit" : "paint"),
    });
    paintBtn.setAttribute("aria-pressed", "false");
    paintBtn.title = "Paint mask fixes (B). Alt flips Add / Erase.";

    tbLeft.append(viewPills, outlineBtn, paintBtn);

    const tbRight = document.createElement("div");
    tbRight.className = "c2c-body-topbar__group";
    const zoomOutBtn = button("-", { onClick: () => zoomBy(0.8) });
    zoomOutBtn.setAttribute("aria-label", "Zoom out");
    const zoomBodyBtn = button("Body", { onClick: () => { fitBody(); scheduleRender(false, false); } });
    zoomBodyBtn.title = "Zoom to the subject";
    const zoomFitBtn = button("Fit", { onClick: () => { fitCamera(); scheduleRender(false, false); } });
    zoomFitBtn.title = "Fit whole frame to view (F)";
    const zoomInBtn = button("+", { onClick: () => zoomBy(1.25) });
    zoomInBtn.setAttribute("aria-label", "Zoom in");
    const zoomLabel = document.createElement("span");
    zoomLabel.className = "c2c-body-note";
    zoomLabel.textContent = "100%";

    const refreshBtn = button("Refresh frames", {
        onClick: () => runGetFrames(true),
    });
    refreshBtn.title = "Re-run nodes before this one to fetch updated frames";
    tbRight.append(zoomOutBtn, zoomBodyBtn, zoomFitBtn, zoomInBtn, zoomLabel, refreshBtn);

    topbar.append(tbLeft, tbRight);

    // ── Centre: Stage (WebGL + 2D Overlay + Banners + Empty State) ──────────────────────────────────────────
    const stageEl = document.createElement("div");
    stageEl.className = "c2c-body-stage";

    const glCanvas = document.createElement("canvas");
    glCanvas.className = "c2c-body-canvas";
    const ovCanvas = document.createElement("canvas");
    ovCanvas.className = "c2c-body-overlay";
    ovCanvas.setAttribute("aria-label", "Body resize viewport");

    const bannerEl = document.createElement("div");
    bannerEl.className = "c2c-body-banner";
    bannerEl.hidden = true;

    const guessBar = document.createElement("div");
    guessBar.className = "c2c-body-guessbar";
    guessBar.hidden = true;
    const guessText = document.createElement("span");
    guessText.textContent = "Opened as Snake — is it a";
    const guessBirdBtn = document.createElement("button");
    guessBirdBtn.type = "button";
    guessBirdBtn.className = "c2c-body-mini-btn";
    guessBirdBtn.textContent = "Bird";
    guessBirdBtn.addEventListener("click", () => { guessBar.hidden = true; requestKindChange("bird"); });
    const guessFreeBtn = document.createElement("button");
    guessFreeBtn.type = "button";
    guessFreeBtn.className = "c2c-body-mini-btn";
    guessFreeBtn.textContent = "Anything";
    guessFreeBtn.addEventListener("click", () => { guessBar.hidden = true; requestKindChange("free"); });
    const guessDismissBtn = document.createElement("button");
    guessDismissBtn.type = "button";
    guessDismissBtn.className = "c2c-body-mini-btn";
    guessDismissBtn.textContent = "Keep Snake";
    guessDismissBtn.addEventListener("click", () => { guessBar.hidden = true; });
    guessBar.append(guessText, guessBirdBtn, guessFreeBtn, guessDismissBtn);

    const legendEl = document.createElement("div");
    legendEl.className = "c2c-body-legend";
    legendEl.hidden = true;
    legendEl.innerHTML =
        `<span><span class="c2c-body-swatch c2c-body-swatch--hole"></span>Dark red = never filmed (model fills it)</span>` +
        `<span><span class="c2c-body-swatch c2c-body-swatch--pin"></span>Anchor pin</span>` +
        `<span><span class="c2c-body-swatch c2c-body-swatch--width"></span>Width ring</span>`;

    const emptyWrap = document.createElement("div");
    emptyWrap.className = "c2c-body-empty";
    const emptyCard = emptyState({
        title: "Body & Creature Resize",
        hint: "Fetch the plate and mask from the nodes before this one to start editing.",
    });
    const getFramesBtn = button("Get frames", { primary: true, onClick: () => runGetFrames(false) });
    const emptyStatus = document.createElement("p");
    emptyStatus.className = "c2c-body-note";
    emptyWrap.append(emptyCard, getFramesBtn, emptyStatus);

    stageEl.append(glCanvas, ovCanvas, bannerEl, guessBar, emptyWrap);

    // ── Centre: Timeline bar ────────────────────────────────────────────────────────────────────────────────
    const tlWrap = document.createElement("div");
    tlWrap.className = "c2c-body-timeline-wrap";
    const playBtn = button("Play", { onClick: () => togglePlay() });
    playBtn.title = "Play / pause (Space)";
    const autoKeyBtn = button("Auto-key", {
        onClick: () => {
            autoKey = !autoKey;
            autoKeyBtn.classList.toggle("c2c-body-btn-active", autoKey);
            autoKeyBtn.setAttribute("aria-pressed", String(autoKey));
        },
    });
    autoKeyBtn.setAttribute("aria-pressed", "false");
    autoKeyBtn.title = "When on, every edit records a keyframe at the current frame";
    const tlSlot = document.createElement("div");
    tlSlot.className = "c2c-body-timeline-slot";

    const tl = timeline({
        frames: 0,
        fps: 24,
        onSeek: (f) => goToFrame(f),
        paintExtra: (g, { xOf, ch, colours }) => {
            if (!meta) return;
            if (activeTab === "mask") {
                g.fillStyle = palette?.css.ok || colours.ok;
                for (const sp of maskSpans.known || []) {
                    if (!Array.isArray(sp) || sp.length < 2) continue;
                    const x0 = xOf(Math.max(0, sp[0] | 0));
                    const x1 = xOf(Math.min(meta.n - 1, sp[1] | 0));
                    g.fillRect(x0 - 1, 1, Math.max(3, x1 - x0 + 2), 4);
                }
                g.fillStyle = palette?.css.warn || colours.warn;
                for (const sp of maskSpans.empty || []) {
                    if (!Array.isArray(sp) || sp.length < 2) continue;
                    const x0 = xOf(Math.max(0, sp[0] | 0));
                    const x1 = xOf(Math.min(meta.n - 1, sp[1] | 0));
                    g.fillRect(x0 - 1, 5, Math.max(3, x1 - x0 + 2), 4);
                }
                return;
            }
            if (!state) return;
            // Paint spans & single-frame pips in teal (top strip, well above ruler numbers)
            g.fillStyle = palette?.css.teal || colours.ok;
            for (const s of state.paint || []) {
                const f0 = s.f | 0;
                const f1 = s.to < 0 ? meta.n - 1 : Math.max(f0, (s.to ?? f0) | 0);
                const x0 = xOf(f0);
                const x1 = xOf(Math.min(meta.n - 1, f1));
                if (f1 === f0) {
                    g.fillRect(Math.round(x0) - 1.5, 1, 3, 5);
                } else {
                    g.fillRect(x0 - 1, 2, Math.max(3, x1 - x0 + 2), 2);
                }
            }
            // Keyframe diamonds
            const kfs = editKeyFrames(state);
            g.fillStyle = colours.accent;
            for (const kf of kfs) {
                const x = Math.round(xOf(kf));
                g.beginPath();
                g.moveTo(x, 4);
                g.lineTo(x + 3.5, 7.5);
                g.lineTo(x, 11);
                g.lineTo(x - 3.5, 7.5);
                g.closePath();
                g.fill();
            }
        },
    });
    // Replace U+25C0 / U+25B6 (which render as orange emoji tiles on Linux) with monochrome SVGs
    const tlIcons = tl.el.querySelectorAll(".c2c-ui-tl__icon");
    if (tlIcons[0]) { tlIcons[0].innerHTML = stepSvg(false); tlIcons[0].setAttribute("aria-label", "Previous frame"); }
    if (tlIcons[1]) { tlIcons[1].innerHTML = stepSvg(true); tlIcons[1].setAttribute("aria-label", "Next frame"); }

    tlSlot.appendChild(tl.el);
    tlWrap.append(playBtn, autoKeyBtn, tlSlot);

    centrePane.append(topbar, stageEl, legendEl, tlWrap);

    // ── Left Pane: Subject Kind, Parts, Cage ────────────────────────────────────────────────────────────────
    const kindGrid = document.createElement("div");
    kindGrid.className = "c2c-body-kind-grid";
    const kindButtons = {};
    for (const [k, label] of [["person", "Person"], ["snake", "Snake"], ["bird", "Bird"], ["free", "Anything"]]) {
        const b = button(label, { onClick: () => requestKindChange(k) });
        b.classList.add("c2c-body-kind-btn");
        kindButtons[k] = b;
        kindGrid.appendChild(b);
    }
    const kindNote = document.createElement("p");
    kindNote.className = "c2c-body-note";
    const kindConfirm = document.createElement("div");
    kindConfirm.className = "c2c-body-inline-confirm";
    kindConfirm.hidden = true;
    const kindConfirmText = document.createElement("span");
    const kindConfirmBtns = document.createElement("div");
    kindConfirmBtns.className = "c2c-body-inline-confirm__btns";
    const kindYesBtn = button("Replace", {
        danger: true,
        onClick: () => {
            if (!pendingKind || !meta) return;
            applyKindChange(pendingKind);
            pendingKind = null;
            kindConfirm.hidden = true;
        },
    });
    const kindNoBtn = button("Cancel", {
        onClick: () => { pendingKind = null; kindConfirm.hidden = true; },
    });
    kindConfirmBtns.append(kindYesBtn, kindNoBtn);
    kindConfirm.append(kindConfirmText, kindConfirmBtns);

    const partsListEl = document.createElement("div");
    partsListEl.className = "c2c-body-parts";
    const partsActionRow = document.createElement("div");
    partsActionRow.className = "c2c-body-row";
    const addPartLeftBtn = button("+ Draw part", {
        onClick: () => {
            if (tool === "draw" && !redrawPartId) setTool("edit");
            else { redrawPartId = null; setTool("draw"); }
        },
    });
    partsActionRow.append(addPartLeftBtn);
    const partsHintNote = document.createElement("p");
    partsHintNote.className = "c2c-body-note";
    partsHintNote.textContent = "Start lines are a mask guess. Select a part and press Redraw line to trace it, or move its dots in Original view.";
    partsHintNote.hidden = true;

    // Cage controls
    const cageControlsWrap = document.createElement("div");
    cageControlsWrap.className = "c2c-body-row";
    const cageToggleBtn = button("Cage: Off", { onClick: () => toggleCage() });
    const cage3Btn = button("3x3", { onClick: () => resetCage(3, 3) });
    const cage4Btn = button("4x4", { onClick: () => resetCage(4, 4) });
    const cageAddPtBtn = button("+ Point", {
        onClick: () => {
            if (!state?.cage?.on) toggleCage(true);
            setTool(tool === "cage_add" ? "edit" : "cage_add");
        },
    });
    cageAddPtBtn.title = "Click anywhere on the subject to add a cage handle";
    cageControlsWrap.append(cageToggleBtn, cage3Btn, cage4Btn, cageAddPtBtn);

    const subjectSection = section("Subject", kindGrid, kindNote, kindConfirm);
    const partsSection = section("Parts", partsListEl, partsActionRow, partsHintNote);
    const cageSection = section("Free Cage", cageControlsWrap);
    leftPane.append(subjectSection, partsSection, cageSection);

    // ── Right Pane: Whole Body, Active Part, Keys, Paint, Quiet Remove ──────────────────────────────────────
    function makeParamRow(label, scrubOpts, { onKeyToggle, onReset, keyTitle = "Toggle keyframe at current frame" } = {}) {
        const row = document.createElement("div");
        row.className = "c2c-body-param";
        const lbl = document.createElement("span");
        lbl.className = "c2c-body-param__label";
        lbl.textContent = label;
        if (onReset) {
            lbl.dataset.reset = "1";
            lbl.title = "Double-click to reset";
            lbl.addEventListener("dblclick", onReset);
        }
        const ctrl = document.createElement("div");
        ctrl.className = "c2c-body-param__ctrl";
        const scrub = makeScrubInput({ ...scrubOpts, label });
        ctrl.appendChild(scrub.root);
        let keyBtn = null;
        if (onKeyToggle) {
            keyBtn = document.createElement("button");
            keyBtn.type = "button";
            keyBtn.className = "c2c-body-keydot";
            keyBtn.textContent = "\u25C6";
            keyBtn.title = keyTitle;
            keyBtn.setAttribute("aria-label", `${label} keyframe`);
            keyBtn.addEventListener("click", onKeyToggle);
            ctrl.appendChild(keyBtn);
        }
        row.append(lbl, ctrl);
        return { row, scrub, keyBtn };
    }

    // Whole body controls
    let dragSnap = null;
    const ensureSnap = () => { if (!dragSnap && state) dragSnap = clone(state); };
    const commitSnap = () => {
        if (!dragSnap) return;
        history.record(dragSnap);
        dragSnap = null;
        markDirty();
    };

    const sizeParam = makeParamRow("Size", {
        value: 100, min: 20, max: 400, step: 1, fineStep: 0.2, decimals: 0, unit: "%",
        title: "100% = as filmed",
        onChange: (v) => {
            if (!state) return;
            ensureSnap();
            state.size = setValue(state.size, currentFrame, Number((v / 100).toFixed(4)), { key: autoKey, def: 1 });
            onStateMutated();
        },
        onSettle: commitSnap,
    }, {
        onKeyToggle: () => toggleTrackKey(state, "size", 1),
        onReset: () => { if (!state) return; recordUndo(); state.size = setValue(state.size, currentFrame, 1, { key: autoKey, def: 1 }); onStateMutated(); },
    });

    const heightParam = makeParamRow("Height", {
        value: 100, min: 20, max: 400, step: 1, fineStep: 0.2, decimals: 0, unit: "%",
        title: "Stretch taller or shorter only (100% = as filmed)",
        onChange: (v) => {
            if (!state) return;
            ensureSnap();
            state.height = setValue(state.height, currentFrame, Number((v / 100).toFixed(4)), { key: autoKey, def: 1 });
            onStateMutated();
        },
        onSettle: commitSnap,
    }, {
        onKeyToggle: () => toggleTrackKey(state, "height", 1),
        onReset: () => { if (!state) return; recordUndo(); state.height = setValue(state.height, currentFrame, 1, { key: autoKey, def: 1 }); onStateMutated(); },
    });

    const moveRow = document.createElement("div");
    moveRow.className = "c2c-body-param";
    const moveLbl = document.createElement("span");
    moveLbl.className = "c2c-body-param__label";
    moveLbl.textContent = "Move";
    moveLbl.dataset.reset = "1";
    moveLbl.title = "Double-click to reset X/Y to 0";
    moveLbl.addEventListener("dblclick", () => {
        if (!state) return;
        recordUndo();
        state.move = setValue(state.move, currentFrame, [0, 0], { key: autoKey, def: [0, 0] });
        onStateMutated();
    });
    const moveCtrl = document.createElement("div");
    moveCtrl.className = "c2c-body-param__ctrl";
    const moveXScrub = makeScrubInput({
        value: 0, min: -4000, max: 4000, step: 1, fineStep: 0.2, decimals: 1, slider: false, label: "Move X",
        onChange: (v) => {
            if (!state) return;
            ensureSnap();
            const cur = ev(state.move, currentFrame, [0, 0]);
            state.move = setValue(state.move, currentFrame, [v, cur[1]], { key: autoKey, def: [0, 0] });
            onStateMutated();
        },
        onSettle: commitSnap,
    });
    const moveYScrub = makeScrubInput({
        value: 0, min: -4000, max: 4000, step: 1, fineStep: 0.2, decimals: 1, slider: false, label: "Move Y",
        onChange: (v) => {
            if (!state) return;
            ensureSnap();
            const cur = ev(state.move, currentFrame, [0, 0]);
            state.move = setValue(state.move, currentFrame, [cur[0], v], { key: autoKey, def: [0, 0] });
            onStateMutated();
        },
        onSettle: commitSnap,
    });
    const moveKeyBtn = document.createElement("button");
    moveKeyBtn.type = "button";
    moveKeyBtn.className = "c2c-body-keydot";
    moveKeyBtn.textContent = "\u25C6";
    moveKeyBtn.title = "Toggle Move keyframe";
    moveKeyBtn.setAttribute("aria-label", "Move keyframe");
    moveKeyBtn.addEventListener("click", () => toggleTrackKey(state, "move", [0, 0]));
    moveCtrl.append(moveXScrub.root, moveYScrub.root, moveKeyBtn);
    moveRow.append(moveLbl, moveCtrl);

    const pinModeRow = selectRow("Anchor", {
        options: [{ value: "feet", label: "Feet (ground)" }, { value: "part", label: "Pin on part" }],
        value: "feet",
        onChange: (v) => {
            if (!state) return;
            recordUndo();
            if (v === "feet") {
                state.pin = { type: "feet" };
            } else {
                const pid = selectedPartId || state.parts?.[0]?.id || "body";
                state.pin = { type: "part", part: pid, u: 0.5 };
            }
            onStateMutated();
        },
    });
    const pinModeSelect = pinModeRow.querySelector("select");

    const pinUParam = makeParamRow("Along", {
        value: 50, min: 0, max: 100, step: 1, fineStep: 0.2, decimals: 0, unit: "%",
        title: "Position along the part (or drag the red diamond on the body)",
        onChange: (v) => {
            if (!state || state.pin?.type !== "part") return;
            ensureSnap();
            state.pin.u = setValue(state.pin.u, currentFrame, Number((v / 100).toFixed(4)), { key: autoKey, def: 0.5 });
            onStateMutated();
        },
        onSettle: commitSnap,
    }, {
        onKeyToggle: () => state?.pin?.type === "part" && toggleTrackKey(state.pin, "u", 0.5),
        onReset: () => { if (!state || state.pin?.type !== "part") return; recordUndo(); state.pin.u = setValue(state.pin.u, currentFrame, 0.5, { key: autoKey, def: 0.5 }); onStateMutated(); },
    });

    // Active part controls
    const partHeaderNote = document.createElement("p");
    partHeaderNote.className = "c2c-body-note";

    const partLenParam = makeParamRow("Length", {
        value: 100, min: 20, max: 400, step: 1, fineStep: 0.2, decimals: 0, unit: "%",
        title: "100% = as filmed",
        onChange: (v) => {
            const p = activePart();
            if (!p) return;
            ensureSnap();
            const val = Number((v / 100).toFixed(4));
            p.length = setValue(p.length, currentFrame, val, { key: autoKey, def: 1 });
            mirrorTwin(p, (tw) => { tw.length = setValue(tw.length, currentFrame, val, { key: autoKey, def: 1 }); });
            onStateMutated();
        },
        onSettle: commitSnap,
    }, {
        onKeyToggle: () => { const p = activePart(); if (p) toggleTrackKey(p, "length", 1); },
        onReset: () => { const p = activePart(); if (!p) return; recordUndo(); p.length = setValue(p.length, currentFrame, 1, { key: autoKey, def: 1 }); mirrorTwin(p, (tw) => { tw.length = setValue(tw.length, currentFrame, 1, { key: autoKey, def: 1 }); }); onStateMutated(); },
    });

    const partWidParam = makeParamRow("Width", {
        value: 100, min: 20, max: 400, step: 1, fineStep: 0.2, decimals: 0, unit: "%",
        title: "100% = as filmed",
        onChange: (v) => {
            const p = activePart();
            if (!p) return;
            ensureSnap();
            const val = Number((v / 100).toFixed(4));
            p.width = setValue(p.width, currentFrame, val, { key: autoKey, def: 1 });
            mirrorTwin(p, (tw) => { tw.width = setValue(tw.width, currentFrame, val, { key: autoKey, def: 1 }); });
            onStateMutated();
        },
        onSettle: commitSnap,
    }, {
        onKeyToggle: () => { const p = activePart(); if (p) toggleTrackKey(p, "width", 1); },
        onReset: () => { const p = activePart(); if (!p) return; recordUndo(); p.width = setValue(p.width, currentFrame, 1, { key: autoKey, def: 1 }); mirrorTwin(p, (tw) => { tw.width = setValue(tw.width, currentFrame, 1, { key: autoKey, def: 1 }); }); onStateMutated(); },
    });

    const partTurnParam = makeParamRow("Turn", {
        value: 0, min: -180, max: 180, step: 0.5, fineStep: 0.1, decimals: 1, unit: "deg",
        onChange: (v) => {
            const p = activePart();
            if (!p) return;
            ensureSnap();
            p.turn = setValue(p.turn, currentFrame, v, { key: autoKey, def: 0 });
            mirrorTwin(p, (tw) => { tw.turn = setValue(tw.turn, currentFrame, -v, { key: autoKey, def: 0 }); });
            onStateMutated();
        },
        onSettle: commitSnap,
    }, {
        onKeyToggle: () => { const p = activePart(); if (p) toggleTrackKey(p, "turn", 0); },
        onReset: () => { const p = activePart(); if (!p) return; recordUndo(); p.turn = setValue(p.turn, currentFrame, 0, { key: autoKey, def: 0 }); mirrorTwin(p, (tw) => { tw.turn = setValue(tw.turn, currentFrame, 0, { key: autoKey, def: 0 }); }); onStateMutated(); },
    });

    const linkRow = toggleRow("Link L/R", {
        value: false,
        onChange: (on) => {
            if (!state) return;
            recordUndo();
            state.link = on;
            onStateMutated();
        },
    });
    const linkBtn = linkRow.querySelector("button");

    const partExtrasRow = document.createElement("div");
    partExtrasRow.className = "c2c-body-row";
    const redrawLineBtn = button("Redraw line", {
        onClick: () => {
            const p = activePart();
            if (!p || p.src?.type === "pose") return;
            if (tool === "draw" && redrawPartId === p.id) { setTool("edit"); return; }
            redrawPartId = p.id;
            setTool("draw");
        },
    });
    redrawLineBtn.title = "Trace a new line for this part (keeps its name, L/R link, sizes and keys)";
    const flipEndsBtn = button("Flip ends", { onClick: () => toggleFlipAtFrame() });
    flipEndsBtn.title = "Swap head and tail orientation from this frame forward";
    const trackBtn = button("Track", { onClick: () => runTrackPart() });
    trackBtn.title = "Track this drawn line across the plate";
    const followBodyBtn = button("Follow body", { onClick: () => toggleDrawnRel() });
    followBodyBtn.title = "Move this drawn line with the body centre automatically";
    const resetPartBtn = button("Reset part", { onClick: () => resetActivePart() });
    partExtrasRow.append(redrawLineBtn, flipEndsBtn, trackBtn, followBodyBtn, resetPartBtn);

    const trackNote = document.createElement("p");
    trackNote.className = "c2c-body-note";
    trackNote.hidden = true;

    const wholeSection = section("Whole Body", sizeParam.row, heightParam.row, moveRow, pinModeRow, pinUParam.row);
    const partSection = section("Selected Part", partHeaderNote, partLenParam.row, partWidParam.row, partTurnParam.row, linkRow, partExtrasRow, trackNote);

    // Keyframes section
    const keyRow = document.createElement("div");
    keyRow.className = "c2c-body-row";
    const keyAllBtn = button("Key (K)", { onClick: () => keyCurrentState() });
    keyAllBtn.title = "Add or remove keyframe at current frame (K)";
    const shiftKeyBackBtn = button("<", { onClick: () => shiftKeysAtFrame(-1) });
    shiftKeyBackBtn.title = "Move keys on this frame 1 frame earlier";
    shiftKeyBackBtn.setAttribute("aria-label", "Move key earlier");
    const shiftKeyFwdBtn = button(">", { onClick: () => shiftKeysAtFrame(1) });
    shiftKeyFwdBtn.title = "Move keys on this frame 1 frame later";
    shiftKeyFwdBtn.setAttribute("aria-label", "Move key later");
    keyRow.append(keyAllBtn, shiftKeyBackBtn, shiftKeyFwdBtn);

    const easeRow = selectRow("Curve", {
        options: [
            { value: "smooth", label: "Smooth" },
            { value: "linear", label: "Linear" },
            { value: "hold", label: "Hold" },
        ],
        value: "smooth",
        onChange: (mode) => setEaseAtFrame(mode),
    });
    const easeSelect = easeRow.querySelector("select");
    const keySection = section("Keyframes", keyRow, easeRow);

    // Paint section (shown when Paint tool active or strokes exist)
    const paintLayerNote = document.createElement("p");
    paintLayerNote.className = "c2c-body-note";
    const paintModePills = pillBar([
        { value: "add", label: "Add" },
        { value: "erase", label: "Erase" },
    ], { value: "add", onChange: (v) => { paintAdd = v === "add"; } });
    const paintSizeParam = makeParamRow("Brush", {
        value: paintRadius, min: 2, max: 140, step: 1, decimals: 0, unit: "px",
        onChange: (v) => { paintRadius = v; scheduleRender(false, false); },
    });
    const paintScopePills = pillBar([
        { value: "frame", label: "This frame" },
        { value: "forward", label: "Forward" },
    ], {
        value: paintScope,
        onChange: (v) => { paintScope = v; savePaintScope(v); },
    });
    const clearPaintBtn = button("Clear this frame", { onClick: () => clearPaintAtFrame() });
    const donePaintBtn = button("Done painting (B)", { primary: true, onClick: () => setTool("edit") });
    const paintSection = section("Mask Paint", paintLayerNote, paintModePills, paintSizeParam.row, paintScopePills, clearPaintBtn, donePaintBtn);

    const rightEmptyNote = document.createElement("p");
    rightEmptyNote.className = "c2c-body-note";
    rightEmptyNote.textContent = "Load frames to edit size, parts and keyframes.";

    // Quiet Remove edit section
    const quietWrap = document.createElement("div");
    quietWrap.className = "c2c-body-quiet";
    const removeBtn = button("Remove edit", {
        onClick: () => { removeConfirm.hidden = false; },
    });
    removeBtn.title = "Clear saved edit and return the node to its plain scale widget";
    const removeConfirm = document.createElement("div");
    removeConfirm.className = "c2c-body-inline-confirm";
    removeConfirm.hidden = true;
    const removeConfirmText = document.createElement("span");
    removeConfirmText.textContent = "Remove saved edit and return to plain scale?";
    const removeConfirmBtns = document.createElement("div");
    removeConfirmBtns.className = "c2c-body-inline-confirm__btns";
    const removeYesBtn = button("Remove", {
        danger: true,
        onClick: () => {
            removeOnSave = true;
            removeConfirm.hidden = true;
            const saveBtn = ed?.el?.querySelector(".c2c-ui-editor__actions .c2c-ui-btn--primary");
            if (saveBtn) saveBtn.click();
        },
    });
    const removeNoBtn = button("Cancel", { onClick: () => { removeConfirm.hidden = true; } });
    removeConfirmBtns.append(removeYesBtn, removeNoBtn);
    removeConfirm.append(removeConfirmText, removeConfirmBtns);
    quietWrap.append(removeBtn, removeConfirm);

    rightPane.append(rightEmptyNote, paintSection, wholeSection, partSection, keySection, quietWrap);

    // ── Help popover ────────────────────────────────────────────────────────────────────────────────────────
    const helpEl = document.createElement("div");
    helpEl.className = "c2c-body-help";
    helpEl.hidden = true;
    helpEl.innerHTML = `
      <h3>Body &amp; Creature Resize</h3>
      <ul>
        <li><strong>Cyan dots:</strong> drag to reshape the body (in Original view, drags the drawn line on the plate).</li>
        <li><strong>Tip rotate handle:</strong> drag the open ring past the part tip to turn a wing or limb.</li>
        <li><strong>Amber rings:</strong> drag outward/inward to widen or narrow a point along the part.</li>
        <li><strong>Red diamond:</strong> drag along a part to move the anchor pin.</li>
        <li><strong>Paint (B):</strong> paint in Result/Mask to fix the final matte; paint in Original to fix the cutout before resize. Hold Alt to erase.</li>
        <li><strong>+ Draw part:</strong> click points along a wing, neck or coil. Double-click or press Enter to finish (one click = dot).</li>
        <li><strong>Redraw line:</strong> replaces a wing, neck or spine with a hand-drawn line while keeping its name, L/R link and size keys.</li>
        <li><strong>Navigation:</strong> Hold \\ for Original, Wheel zooms at cursor, Middle-drag or Space+drag pans, F fits, Space plays, K keys, [ / ] jumps keys.</li>
      </ul>
    `;
    const helpCloseBtn = button("Got it", { onClick: () => { helpEl.hidden = true; } });
    helpEl.appendChild(helpCloseBtn);

    // ── Helpers ─────────────────────────────────────────────────────────────────────────────────────────────
    function markDirty() {
        dirty = true;
        ed?.setDirty(true);
    }

    function recordUndo() {
        if (!state) return;
        history.record(clone(state));
        markDirty();
    }

    function activePart() {
        if (!state?.parts?.length) return null;
        return state.parts.find((p) => p.id === selectedPartId) || state.parts[0] || null;
    }

    function mirrorTwin(part, fn) {
        if (!state?.link || !part) return;
        const twinId = TWIN_MAP[part.id];
        if (!twinId) return;
        const twin = state.parts.find((p) => p.id === twinId);
        if (twin) fn(twin);
    }

    function showBanner(text, kind = "") {
        if (!text) { bannerEl.hidden = true; bannerEl.textContent = ""; return; }
        bannerEl.textContent = text;
        bannerEl.className = "c2c-body-banner" + (kind ? ` c2c-body-banner--${kind}` : "");
        bannerEl.hidden = false;
    }

    function setTool(next) {
        if (tool === "draw" && next !== "draw") { drawPts = []; redrawPartId = null; }
        tool = next;
        paintBtn.classList.toggle("c2c-body-btn-active", tool === "paint");
        paintBtn.setAttribute("aria-pressed", String(tool === "paint"));
        addPartLeftBtn.classList.toggle("c2c-body-btn-active", tool === "draw" && !redrawPartId);
        addPartLeftBtn.setAttribute("aria-pressed", String(tool === "draw" && !redrawPartId));
        redrawLineBtn.classList.toggle("c2c-body-btn-active", tool === "draw" && !!redrawPartId);
        redrawLineBtn.setAttribute("aria-pressed", String(tool === "draw" && !!redrawPartId));
        cageAddPtBtn.classList.toggle("c2c-body-btn-active", tool === "cage_add");
        if (tool === "draw") {
            const rp = redrawPartId ? state?.parts?.find((x) => x.id === redrawPartId) : null;
            showBanner(rp
                ? `${rp.name}: click its root, then along to the tip. Double-click or Enter to finish, Esc to cancel.`
                : "Click points to draw a part. Double-click or press Enter to finish, Esc to cancel.");
        }
        else if (tool === "cage_add") showBanner("Click anywhere on the subject to add a cage handle.");
        else if (meta && !meta.has_image) showBanner("Connect image to see the plate", "warn");
        else showBanner("");
        updatePaintLayerNote();
        syncInspector();
        scheduleRender(false, false);
    }

    function updatePaintLayerNote() {
        const onCutout = viewMode === "original";
        paintLayerNote.textContent = onCutout
            ? "Painting: Original cutout (repairs mask before resize)"
            : "Painting: Result matte (after resize)";
    }

    function bodyAt(f) {
        if (!state || !autos) return null;
        let b = bodyCache.get(f);
        if (!b) {
            b = buildBody(state, autos, f);
            bodyCache.set(f, b);
        }
        return b;
    }

    function invalidateAutos() {
        if (!meta || !state) return;
        autos = autosFrom(meta, state);
        bodyCache.clear();
    }

    function onStateMutated({ rebuildAutos = false } = {}) {
        guessBar.hidden = true;
        if (rebuildAutos) invalidateAutos();
        else bodyCache.clear();
        syncTimelineMarkers();
        syncInspector();
        scheduleRender(true, true);
    }

    // ── Camera / Coordinate Transforms ──────────────────────────────────────────────────────────────────────
    function fitCamera() {
        if (!meta) return;
        const cw = Math.max(64, stageEl.clientWidth);
        const ch = Math.max(64, stageEl.clientHeight);
        const pad = 20;
        const s = Math.min((cw - pad * 2) / meta.w, (ch - pad * 2) / meta.h);
        cam.scale = Math.max(0.05, s);
        cam.x = (cw - meta.w * cam.scale) * 0.5;
        cam.y = (ch - meta.h * cam.scale) * 0.5;
        cam.fitted = true;
        zoomLabel.textContent = `${Math.round(cam.scale * 100)}%`;
    }

    function fitBody() {
        if (!meta) return;
        const box = autos?.box?.[currentFrame] || meta.box?.[0];
        if (!box) { fitCamera(); return; }
        const cw = Math.max(64, stageEl.clientWidth);
        const ch = Math.max(64, stageEl.clientHeight);
        const bw = Math.max(32, box[2] - box[0]);
        const bh = Math.max(32, box[3] - box[1]);
        const fitWhole = Math.min((cw - 40) / meta.w, (ch - 40) / meta.h);
        const target = Math.min(cw / (bw * 1.65), ch / (bh * 1.65));
        cam.scale = Math.min(2.5, Math.max(fitWhole, target));
        const cx = (box[0] + box[2]) * 0.5;
        const cy = (box[1] + box[3]) * 0.5;
        cam.x = cw * 0.5 - cx * cam.scale;
        cam.y = ch * 0.5 - cy * cam.scale;
        cam.fitted = true;
        zoomLabel.textContent = `${Math.round(cam.scale * 100)}%`;
    }

    function zoomBy(factor, cx = stageEl.clientWidth * 0.5, cy = stageEl.clientHeight * 0.5) {
        if (!meta) return;
        const next = Math.min(16, Math.max(0.1, cam.scale * factor));
        const fx = (cx - cam.x) / cam.scale;
        const fy = (cy - cam.y) / cam.scale;
        cam.scale = next;
        cam.x = cx - fx * cam.scale;
        cam.y = cy - fy * cam.scale;
        zoomLabel.textContent = `${Math.round(cam.scale * 100)}%`;
        scheduleRender(false, false);
    }

    const toScreen = (p) => [cam.x + p[0] * cam.scale, cam.y + p[1] * cam.scale];
    const toFrame = (cx, cy) => [(cx - cam.x) / cam.scale, (cy - cam.y) / cam.scale];

    // ── Keyframe Operations ─────────────────────────────────────────────────────────────────────────────────
    function toggleTrackKey(owner, prop, defVal) {
        if (!owner) return;
        recordUndo();
        const cur = owner[prop];
        if (isTrackKeyedAt(cur, currentFrame)) {
            owner[prop] = removeKey(cur, currentFrame);
        } else {
            owner[prop] = setValue(cur, currentFrame, ev(cur, currentFrame, defVal), { key: true, def: defVal });
        }
        onStateMutated();
    }

    function keyCurrentState() {
        if (!state) return;
        recordUndo();
        const hasAny = editKeyFrames(state).includes(currentFrame);
        if (hasAny) {
            for (const t of allTracks(state)) {
                if (t.name === "pts" && t.owner.tracked) continue;
                if (isTrackKeyedAt(t.track, currentFrame)) t.owner[t.name] = removeKey(t.track, currentFrame);
            }
        } else {
            state.size = setValue(state.size, currentFrame, ev(state.size, currentFrame, 1), { key: true, def: 1 });
            state.height = setValue(state.height, currentFrame, ev(state.height, currentFrame, 1), { key: true, def: 1 });
            const p = activePart();
            if (p) {
                p.length = setValue(p.length, currentFrame, ev(p.length, currentFrame, 1), { key: true, def: 1 });
                p.width = setValue(p.width, currentFrame, ev(p.width, currentFrame, 1), { key: true, def: 1 });
                p.turn = setValue(p.turn, currentFrame, ev(p.turn, currentFrame, 0), { key: true, def: 0 });
            }
        }
        onStateMutated();
    }

    function setEaseAtFrame(mode) {
        if (!state) return;
        recordUndo();
        for (const t of allTracks(state)) {
            if (isTrackKeyedAt(t.track, currentFrame)) t.owner[t.name] = setEase(t.track, currentFrame, mode);
        }
        onStateMutated();
    }

    function shiftKeysAtFrame(delta) {
        if (!state || !meta) return;
        const target = Math.min(meta.n - 1, Math.max(0, currentFrame + delta));
        if (target === currentFrame) return;
        const tracks = allTracks(state).filter((t) => !(t.name === "pts" && t.owner.tracked) && isTrackKeyedAt(t.track, currentFrame));
        if (!tracks.length) return;
        recordUndo();
        for (const t of tracks) t.owner[t.name] = moveKey(t.track, currentFrame, target);
        goToFrame(target);
        onStateMutated();
    }

    // ── Subject Kind, Parts, Cage, Paint Actions ────────────────────────────────────────────────────────────
    function requestKindChange(kind) {
        if (!state || !meta || state.kind === kind) return;
        const isClean = ["person", "snake", "bird", "free"].includes(state.kind) && JSON.stringify({ ...newState(meta, state.kind, scale), n: meta.n }) === JSON.stringify({ ...state, n: meta.n });
        if (isClean) {
            applyKindChange(kind);
        } else {
            pendingKind = kind;
            kindConfirmText.textContent = `Switch to ${kind === "free" ? "Anything" : kind}? Current parts and shape edits will be replaced.`;
            kindConfirm.hidden = false;
        }
    }

    function applyKindChange(kind) {
        if (!meta) return;
        recordUndo();
        state = newState(meta, kind, scale);
        state.n = meta.n;
        selectedPartId = state.parts?.[0]?.id || null;
        onStateMutated({ rebuildAutos: true });
    }

    function toggleFlipAtFrame() {
        if (!state || !meta?.spine) return;
        recordUndo();
        state.flips = state.flips || [];
        const idx = state.flips.indexOf(currentFrame);
        if (idx >= 0) state.flips.splice(idx, 1);
        else state.flips.push(currentFrame);
        state.flips.sort((a, b) => a - b);
        onStateMutated({ rebuildAutos: true });
    }

    async function runTrackPart() {
        const p = activePart();
        if (!p || p.src?.type !== "drawn" || !clip || !meta || !autos) return;
        const body = bodyAt(currentFrame);
        const line = body?.lines?.[p.id];
        if (!line) return;
        trackBtn.disabled = true;
        trackBtn.textContent = "Tracking...";
        trackNote.hidden = false;
        trackNote.className = "c2c-body-note";
        trackNote.textContent = `Tracking ${p.name} from frame ${currentFrame}...`;
        try {
            const k = autos.w / state.w;
            const from = currentFrame, was = p.src.tracked;
            const ask = { pts: line.ctrl, frame: from, r: line.r.reduce((a, b) => a + b, 0) / line.r.length };
            const res = await trackLine(clip, { ...ask, to: meta.n - 1 });
            // Frames before this one: keep them when they were tracked already (a correction), else track back too.
            const keep = was && from > was[0] && from <= was[1];
            const back = from > 0 && !keep ? await trackLine(clip, { ...ask, to: 0 }) : null;
            if (closed) return;
            recordUndo();
            const early = keep ? Object.fromEntries(p.src.pts.k.filter((x) => x[0] < from).map((x) => [x[0], x[1].map((q) => [q[0] * k, q[1] * k])])) : back?.pts || {};
            const entries = Object.entries({ ...early, ...res.pts })
                .map(([fr, pts]) => [Number(fr), pts.map((q) => [q[0] / k, q[1] / k]), "linear"])
                .sort((a, b) => a[0] - b[0]);
            p.src.pts = { k: entries };
            p.src.rel = false;
            p.src.tracked = entries.length ? [entries[0][0], entries[entries.length - 1][0]] : null;
            const lost = res.lost ?? back?.lost ?? null;
            if (lost !== null) {
                trackNote.className = "c2c-body-note c2c-body-note--warn";
                trackNote.textContent = `Tracking lost at frame ${lost}. Adjust the line in Original view.`;
            } else {
                trackNote.className = "c2c-body-note";
                trackNote.textContent = `Tracked frames ${entries[0]?.[0] ?? currentFrame} to ${entries.at(-1)?.[0] ?? currentFrame}.`;
            }
            onStateMutated();
        } catch (err) {
            trackNote.className = "c2c-body-note c2c-body-note--danger";
            trackNote.textContent = String(err?.message || err);
        } finally {
            trackBtn.disabled = false;
            trackBtn.textContent = "Track";
        }
    }

    function toggleDrawnRel() {
        const p = activePart();
        if (!p || p.src?.type !== "drawn" || !autos) return;
        recordUndo();
        const k = autos.w / state.w;
        const c = autos.centre?.[currentFrame] || [0, 0];
        const cur = ev(p.src.pts, currentFrame);
        if (!cur?.length) return;
        if (p.src.rel) {
            p.src.pts = cur.map((q) => [(q[0] * k + c[0]) / k, (q[1] * k + c[1]) / k]);
            p.src.rel = false;
        } else {
            p.src.pts = cur.map((q) => [(q[0] * k - c[0]) / k, (q[1] * k - c[1]) / k]);
            p.src.rel = true;
            delete p.src.tracked;
        }
        onStateMutated();
    }

    function resetActivePart() {
        const p = activePart();
        if (!p) return;
        recordUndo();
        p.length = 1;
        p.width = 1;
        p.turn = 0;
        delete p.widths;
        delete p.shift;
        onStateMutated();
    }

    function toggleCage(forceOn) {
        if (!state) return;
        recordUndo();
        if (!state.cage) {
            state.cage = newCage(3, 3);
        } else {
            state.cage.on = forceOn !== undefined ? forceOn : state.cage.on === false;
        }
        onStateMutated();
    }

    function resetCage(cols, rows) {
        if (!state) return;
        recordUndo();
        state.cage = newCage(cols, rows);
        onStateMutated();
    }

    function clearPaintAtFrame() {
        if (!state?.paint?.length) return;
        const which = viewMode === "original" ? "cutout" : "result";
        const before = state.paint.length;
        const next = state.paint.filter((s) => {
            const on = s.on || "result";
            const f0 = s.f | 0;
            const f1 = s.to < 0 ? meta.n - 1 : Math.max(f0, (s.to ?? f0) | 0);
            return !(on === which && currentFrame >= f0 && currentFrame <= f1);
        });
        if (next.length === before) return;
        recordUndo();
        state.paint = next;
        onStateMutated();
    }

    async function finishDrawPart() {
        if (!drawPts.length || !state || !autos || !clip) {
            drawPts = [];
            setTool("edit");
            return;
        }
        const ptsFrame = drawPts.slice();
        drawPts = [];
        const k = autos.w / state.w;
        const body = bodyAt(currentFrame);

        // Pick parent = nearest existing part line
        let parent = null;
        let pu = 0;
        let bestDist = Infinity;
        for (const p of state.parts || []) {
            const l = body?.lines?.[p.id];
            if (!l) continue;
            const line = viewMode === "original" ? l.src : l.dst;
            const near = nearestOnLine(line, l.us, ptsFrame[0]);
            if (near.dist < bestDist) {
                bestDist = near.dist;
                parent = p.id;
                pu = Number(near.u.toFixed(3));
            }
        }

        // Convert to plate coords if drawn in Result view
        const platePts = viewMode === "original"
            ? ptsFrame
            : ptsFrame.map((pt) => backwardPoint(state, autos, currentFrame, pt, body));

        let radiiState;
        try {
            const inside = await clip.inside(currentFrame);
            const rFrame = measureRadii(platePts, inside, Math.max(meta.w, meta.h) * 0.25);
            radiiState = rFrame.map((x) => Number((x / k).toFixed(2)));
        } catch (_) {
            radiiState = platePts.map(() => Number((0.04 * state.w).toFixed(2)));
        }

        const useRel = !!autos.centre?.[currentFrame];
        const o = useRel ? autos.centre[currentFrame] : [0, 0];
        const storedPts = platePts.map((pt) => [
            Number(((pt[0] - o[0]) / k).toFixed(2)),
            Number(((pt[1] - o[1]) / k).toFixed(2)),
        ]);
        const nextSrc = useRel ? { type: "drawn", rel: true, pts: storedPts } : { type: "drawn", pts: storedPts };

        const target = redrawPartId ? state.parts.find((x) => x.id === redrawPartId) : null;
        recordUndo();
        if (target) {
            target.src = nextSrc;
            target.r = radiiState;
            delete target.shift;
            delete target.widths;
            selectedPartId = target.id;
        } else {
            const id = nextPartId(state, ptsFrame.length === 1 ? "dot" : "part");
            state.parts.push({
                id,
                name: ptsFrame.length === 1 ? `Dot ${state.parts.length + 1}` : `Part ${state.parts.length + 1}`,
                on: true,
                parent,
                pu,
                src: nextSrc,
                r: radiiState,
                length: 1,
                width: 1,
                turn: 0,
            });
            selectedPartId = id;
        }
        redrawPartId = null;
        setTool("edit");
        onStateMutated();
    }

    // ── Sync UI From State ──────────────────────────────────────────────────────────────────────────────────
    function syncLegend() {
        if (!meta || !state || activeTab === "mask") { legendEl.hidden = true; return; }
        legendEl.hidden = false;
        if (tool === "paint") {
            legendEl.innerHTML =
                `<span><span class="c2c-body-swatch c2c-body-swatch--add"></span>Green = add to mask</span>` +
                `<span><span class="c2c-body-swatch c2c-body-swatch--erase"></span>Red = erase from mask</span>` +
                `<span>Hold Alt to flip · [ / ] brush size</span>`;
            return;
        }
        if (tool === "draw") {
            const rp = redrawPartId ? state.parts?.find((x) => x.id === redrawPartId) : null;
            legendEl.innerHTML = `<span><span class="c2c-body-swatch c2c-body-swatch--add"></span></span><span>Double-click or Enter = finish · Esc = cancel</span>`;
            // a part name can come from someone else's workflow file: text only, never HTML
            legendEl.firstChild.appendChild(document.createTextNode(rp ? `New line for ${rp.name}` : "New part line"));
            return;
        }
        const items = [
            `<span><span class="c2c-body-swatch c2c-body-swatch--hole"></span>Dark red = never filmed (model fills it)</span>`,
            `<span><span class="c2c-body-swatch c2c-body-swatch--pin"></span>Anchor pin</span>`,
        ];
        const cageOn = !!state.cage && state.cage.on !== false;
        const sel = activePart();
        if (cageOn) {
            items.push(`<span><span class="c2c-body-swatch c2c-body-swatch--cage"></span>Cage handle</span>`);
        } else if (sel) {
            items.push(`<span><span class="c2c-body-swatch c2c-body-swatch--width"></span>Width ring</span>`);
            items.push(`<span><span class="c2c-body-swatch c2c-body-swatch--turn"></span>Tip ring = turn</span>`);
            if (sel.src?.type === "spine") {
                items.push(`<span><span class="c2c-body-swatch c2c-body-swatch--head"></span>Head end</span>`);
            }
        }
        legendEl.innerHTML = items.join("");
    }

    function syncTimelineMarkers() {
        if (!meta || !state) return;
        const markers = [];
        for (const f of meta.spine?.unsure || []) {
            markers.push({ frame: f, kind: "warn", label: "Head/tail may be swapped (Flip ends)" });
        }
        for (const f of state.flips || []) {
            markers.push({ frame: f, kind: "ok", label: "Ends flipped here" });
        }
        for (const s of state.paint || []) {
            const f0 = s.f | 0;
            const fwd = s.to < 0 || s.to > f0;
            markers.push({ frame: f0, kind: "ok", label: fwd ? "Paint stroke (forward)" : "Paint stroke (this frame)" });
        }
        for (const f of editKeyFrames(state)) {
            markers.push({ frame: f, kind: "accent", label: "Keyframe" });
        }
        tl.setMarkers(markers);
    }

    function syncKeyDot(btn, track) {
        if (!btn) return;
        const at = isTrackKeyedAt(track, currentFrame);
        const any = isTrackAnimated(track);
        btn.classList.toggle("is-keyed", at);
        btn.classList.toggle("is-animated", !at && any);
    }

    function syncInspector() {
        const hasClip = !!meta && !!state;
        if (resizeBadge) {
            const liveScale = state ? Number(ev(state.size, currentFrame, 1)) : (Number(scale) || 1);
            resizeBadge.textContent = `${Math.round((Number.isFinite(liveScale) ? liveScale : 1) * 100)}%`;
        }
        refreshBtn.disabled = !node;
        playBtn.disabled = !hasClip || meta.n < 2;
        autoKeyBtn.disabled = !hasClip;
        zoomBodyBtn.disabled = !hasClip;

        const painting = tool === "paint";
        partsSection.hidden = !hasClip;
        cageSection.hidden = !hasClip;
        rightEmptyNote.hidden = hasClip;
        wholeSection.hidden = !hasClip || painting;
        keySection.hidden = !hasClip || painting;
        quietWrap.hidden = !hasClip;

        // Kind buttons
        for (const [k, b] of Object.entries(kindButtons)) {
            b.classList.toggle("is-active", hasClip && state.kind === k);
            if (!hasClip) {
                b.disabled = true;
                b.title = "Load frames first";
            } else if (k === "person" && !meta.joints) {
                b.disabled = true;
                b.title = "Connect pose_keypoint for Person mode";
            } else if (k === "snake" && !meta.spine) {
                b.disabled = true;
                b.title = "Needs a body mask with a spine";
            } else {
                b.disabled = false;
                b.title = "";
            }
        }
        if (hasClip) {
            const reasons = [];
            if (!meta.joints) reasons.push("Person needs pose_keypoint");
            if (!meta.spine) reasons.push("Snake needs a mask spine");
            kindNote.textContent = reasons.join(" · ");
            kindNote.hidden = !reasons.length;
        } else {
            kindNote.hidden = true;
        }

        if (!hasClip) {
            partsListEl.innerHTML = "";
            partSection.hidden = true;
            paintSection.hidden = true;
            return;
        }

        const body = bodyAt(currentFrame);
        const missingSet = new Set(body?.missing || []);

        // Parts list
        partsListEl.innerHTML = "";
        for (const p of state.parts || []) {
            const row = document.createElement("div");
            row.className = "c2c-body-part";
            if (p.id === selectedPartId) row.classList.add("is-selected");
            if (p.on === false) row.classList.add("is-off");
            row.tabIndex = 0;
            row.setAttribute("role", "button");
            row.setAttribute("aria-pressed", String(p.id === selectedPartId));
            row.addEventListener("keydown", (e) => { if (e.target === row && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); e.stopPropagation(); row.click(); } });
            row.addEventListener("click", () => {
                selectedPartId = p.id;
                syncInspector();
                scheduleRender(false, false);
            });

            const isOn = p.on !== false;
            const vis = document.createElement("button");
            vis.type = "button";
            vis.className = "c2c-body-eye" + (isOn ? "" : " is-off");
            vis.innerHTML = eyeSvg(isOn);
            vis.title = isOn ? `Hide ${p.name}` : `Show ${p.name}`;
            vis.setAttribute("aria-label", vis.title);
            vis.setAttribute("aria-pressed", String(isOn));
            vis.addEventListener("click", (e) => {
                e.stopPropagation();
                recordUndo();
                p.on = p.on === false;
                onStateMutated();
            });

            const name = document.createElement("span");
            name.className = "c2c-body-part__name";
            name.textContent = p.name || p.id;

            row.append(vis, name);
            if (missingSet.has(p.id)) {
                const tag = document.createElement("span");
                tag.className = "c2c-body-part__tag";
                tag.textContent = "missing";
                row.appendChild(tag);
            }
            if (p.src?.type === "drawn" || state.kind === "bird") {
                const del = document.createElement("button");
                del.type = "button";
                del.className = "c2c-body-mini-btn";
                del.textContent = "Del";
                del.setAttribute("aria-label", `Delete ${p.name}`);
                del.addEventListener("click", (e) => {
                    e.stopPropagation();
                    recordUndo();
                    for (const child of state.parts) {
                        if (child.parent === p.id) {
                            child.parent = p.parent ?? null;
                            if (!child.parent) child.pu = 0;
                        }
                    }
                    state.parts = state.parts.filter((x) => x.id !== p.id);
                    if (state.pin?.type === "part" && state.pin.part === p.id) {
                        state.pin = state.parts.length
                            ? { type: "part", part: state.parts[0].id, u: 0.5 }
                            : { type: "feet" };
                    }
                    if (selectedPartId === p.id) selectedPartId = state.parts[0]?.id || null;
                    onStateMutated();
                });
                row.appendChild(del);
            }
            partsListEl.appendChild(row);
        }
        partsHintNote.hidden = state.kind !== "bird" || !(state.parts || []).some((p) => p.src?.type === "spine");

        // Cage buttons (only show grid presets when Cage is On)
        const cageOn = !!state.cage && state.cage.on !== false;
        cageToggleBtn.textContent = cageOn ? "Cage: On" : "Enable cage";
        cageToggleBtn.classList.toggle("c2c-body-btn-active", cageOn);
        cage3Btn.hidden = !cageOn;
        cage4Btn.hidden = !cageOn;
        cageAddPtBtn.hidden = !cageOn;

        // Whole body (% units; JSON stays multiplier)
        sizeParam.scrub.set(Number(ev(state.size, currentFrame, 1)) * 100);
        syncKeyDot(sizeParam.keyBtn, state.size);
        heightParam.scrub.set(Number(ev(state.height, currentFrame, 1)) * 100);
        syncKeyDot(heightParam.keyBtn, state.height);
        const mv = ev(state.move, currentFrame, [0, 0]);
        moveXScrub.set(Number(mv[0] ?? 0));
        moveYScrub.set(Number(mv[1] ?? 0));
        syncKeyDot(moveKeyBtn, state.move);

        const hasFeet = !!meta.feet;
        const pinType = state.pin?.type === "part" ? "part" : "feet";
        pinModeRow.hidden = !hasFeet;
        if (hasFeet) pinModeSelect.value = pinType;
        pinUParam.row.hidden = pinType !== "part";
        if (pinType === "part") {
            pinUParam.scrub.set(Number(ev(state.pin.u, currentFrame, 0.5)) * 100);
            syncKeyDot(pinUParam.keyBtn, state.pin.u);
        }

        // Active part
        const p = activePart();
        partSection.hidden = !p || painting;
        if (p) {
            selectedPartId = p.id;
            const isMissing = missingSet.has(p.id);
            partHeaderNote.textContent = isMissing
                ? `${p.name} is not visible on frame ${currentFrame}.`
                : `${p.name}${p.src?.type === "drawn" ? (p.src.tracked ? " · tracked" : p.src.rel ? " · auto-follows" : " · keyed") : ""}`;
            partLenParam.scrub.set(Number(ev(p.length, currentFrame, 1)) * 100);
            syncKeyDot(partLenParam.keyBtn, p.length);
            partWidParam.scrub.set(Number(ev(p.width, currentFrame, 1)) * 100);
            syncKeyDot(partWidParam.keyBtn, p.width);
            partTurnParam.scrub.set(Number(ev(p.turn, currentFrame, 0)));
            syncKeyDot(partTurnParam.keyBtn, p.turn);

            const hasTwin = !!TWIN_MAP[p.id] && state.parts.some((x) => x.id === TWIN_MAP[p.id]);
            linkRow.hidden = !hasTwin;
            if (hasTwin && linkBtn) {
                const on = !!state.link;
                linkBtn.classList.toggle("c2c-ui-toggle--on", on);
                linkBtn.setAttribute("aria-checked", String(on));
            }

            const isPose = p.src?.type === "pose";
            redrawLineBtn.hidden = isPose;
            redrawLineBtn.classList.toggle("c2c-body-btn-active", tool === "draw" && redrawPartId === p.id);

            const isSpine = p.src?.type === "spine";
            const isUnsure = (meta.spine?.unsure || []).includes(currentFrame);
            const isFlipped = (state.flips || []).includes(currentFrame);
            flipEndsBtn.hidden = !isSpine;
            flipEndsBtn.classList.toggle("c2c-body-btn-active", isFlipped);
            flipEndsBtn.style.borderColor = isUnsure && !isFlipped ? "var(--cu-warn)" : "";

            const isDrawn = p.src?.type === "drawn";
            trackBtn.hidden = !isDrawn;
            followBodyBtn.hidden = !isDrawn;
            followBodyBtn.classList.toggle("c2c-body-btn-active", isDrawn && !!p.src.rel);
        }

        // Keyframes (hide Curve and shift arrows when no key is on this frame)
        const kfs = editKeyFrames(state);
        const onKey = kfs.includes(currentFrame);
        keyAllBtn.classList.toggle("c2c-body-btn-active", onKey);
        keyAllBtn.textContent = onKey ? "Remove key (K)" : "Add key (K)";
        shiftKeyBackBtn.hidden = !onKey;
        shiftKeyFwdBtn.hidden = !onKey;
        shiftKeyBackBtn.disabled = currentFrame <= 0;
        shiftKeyFwdBtn.disabled = currentFrame >= meta.n - 1;
        const firstKeyed = allTracks(state).find((t) => !(t.name === "pts" && t.owner.tracked) && isTrackKeyedAt(t.track, currentFrame));
        easeRow.hidden = !firstKeyed;
        if (firstKeyed) easeSelect.value = trackEaseAt(firstKeyed.track, currentFrame);

        // Paint section only visible while Paint tool is active (sits first in right panel)
        paintSection.hidden = !painting;
        syncLegend();
    }

    // ── Rendering (WebGL + 2D Overlay) ──────────────────────────────────────────────────────────────────────
    function scheduleRender(dirtyMap = true, dirtyPaint = false) {
        if (dirtyMap) needMap = true;
        if (dirtyPaint) needPaint = true;
        if (renderRaf || closed) return;
        renderRaf = requestAnimationFrame(() => {
            renderRaf = 0;
            if (!closed) renderNow();
        });
    }

    function renderNow() {
        if (!meta || !state || !view || !framePics) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const cw = Math.max(64, stageEl.clientWidth);
        const ch = Math.max(64, stageEl.clientHeight);
        const bw = Math.round(cw * dpr);
        const bh = Math.round(ch * dpr);
        if (glCanvas.width !== bw || glCanvas.height !== bh) { glCanvas.width = bw; glCanvas.height = bh; }
        if (ovCanvas.width !== bw || ovCanvas.height !== bh) { ovCanvas.width = bw; ovCanvas.height = bh; }
        if (!cam.fitted) fitBody();

        const body = bodyAt(currentFrame);
        if (needMap) {
            view.setMap(nodeMap(state, autos, currentFrame, body));
            needMap = false;
        }
        if (needPaint) {
            view.setPaint("cutout", strokesAt(state, autos, currentFrame, "cutout", bodyAt));
            view.setPaint("result", strokesAt(state, autos, currentFrame, "result", bodyAt));
            needPaint = false;
        }

        const activeMode = activeTab === "mask" ? "original" : (peekOriginal ? "original" : viewMode);
        view.draw({
            mode: activeMode,
            view: { x: cam.x * dpr, y: cam.y * dpr, scale: cam.scale * dpr },
            outline: activeTab === "resize" && showOutline && !peekOriginal ? 0.9 : 0,
            holeTint: 0.78,
            outlineWidth: 2 * dpr,
            colours: palette.gl,
        });

        if (activeTab === "mask") maskTab?.refresh();
        else drawOverlay(body, cw, ch, dpr);
    }

    function rotateHandlePos(line) {
        const pts = line.dstCtrl;
        if (!pts || pts.length < 2) return null;
        const tip = pts[pts.length - 1];
        const prev = pts[pts.length - 2];
        const dx = tip[0] - prev[0];
        const dy = tip[1] - prev[1];
        const len = Math.hypot(dx, dy);
        if (len < 1e-4) return null;
        const off = 24 / Math.max(cam.scale, 1e-4);
        return {
            tip,
            pos: [tip[0] + (dx / len) * off, tip[1] + (dy / len) * off],
            pivot: pts[0],
        };
    }

    function drawHudPill(g, x, y, text, color, C) {
        if (!text) return;
        g.save();
        g.font = "600 11px system-ui, sans-serif";
        const tw = g.measureText(text).width;
        const w = tw + 14;
        const h = 20;
        const px = Math.min(stageEl.clientWidth - w - 6, Math.max(6, x));
        const py = Math.min(stageEl.clientHeight - h - 6, Math.max(6, y));
        g.fillStyle = C.ground;
        g.globalAlpha = 0.88;
        g.beginPath();
        g.roundRect(px, py, w, h, 4);
        g.fill();
        g.globalAlpha = 1;
        g.strokeStyle = color || C.accent;
        g.lineWidth = 1;
        g.stroke();
        g.fillStyle = color || C.ink;
        g.fillText(text, px + 7, py + 13.5);
        g.restore();
    }

    function widthHandlePos(line, i) {
        const pts = viewMode === "original" ? line.ctrl : line.dstCtrl;
        const p = pts[i];
        const prev = pts[Math.max(0, i - 1)];
        const next = pts[Math.min(pts.length - 1, i + 1)];
        const dx = next[0] - prev[0];
        const dy = next[1] - prev[1];
        const len = Math.hypot(dx, dy);
        const nx = len > 1e-6 ? -dy / len : 1;
        const ny = len > 1e-6 ? dx / len : 0;
        const r = viewMode === "original" ? line.r[i] : line.dstR[i];
        return {
            pos: [p[0] + nx * r, p[1] + ny * r],
            neg: [p[0] - nx * r, p[1] - ny * r],
            normal: [nx, ny],
            r,
        };
    }

    function drawOverlay(body, cw, ch, dpr) {
        const g = ovCanvas.getContext("2d");
        if (!g) return;
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, cw, ch);
        const C = palette.css;

        if (peekOriginal) {
            drawHudPill(g, cw * 0.5 - 66, 10, "Original (holding \\)", C.warn, C);
            return;
        }

        // Paint mode: hide all body/cage handles so only the brush is on screen
        if (tool === "paint") {
            if (hoverCursor) {
                g.save();
                g.strokeStyle = paintAdd ? C.ok : C.danger;
                g.lineWidth = 1.5;
                g.beginPath();
                g.arc(hoverCursor[0], hoverCursor[1], Math.max(2, paintRadius * cam.scale), 0, Math.PI * 2);
                g.stroke();
                g.restore();
            }
            return;
        }

        const drawing = tool === "draw";
        const cageActive = !drawing && !!state.cage && state.cage.on !== false && !!autos.box?.[currentFrame] && viewMode !== "original";
        const isEditingDrag = !!(drag && drag.kind !== "pan" && drag.kind !== "paint");

        // Ghost of untouched body lines while dragging for instant before/after reference
        if (isEditingDrag && viewMode !== "original") {
            g.save();
            g.strokeStyle = C.ink;
            g.globalAlpha = 0.28;
            g.lineWidth = 1.25;
            g.setLineDash([4, 4]);
            for (const p of state.parts || []) {
                if (p.on === false || !body.lines[p.id]) continue;
                const srcLine = body.lines[p.id].src;
                if (srcLine.length < 2) continue;
                g.beginPath();
                srcLine.forEach((pt, i) => {
                    const s = toScreen(pt);
                    if (i === 0) g.moveTo(s[0], s[1]); else g.lineTo(s[0], s[1]);
                });
                g.stroke();
            }
            g.restore();
        }

        // Draw cage
        if (cageActive) {
            const handles = cageHandles(state, autos, currentFrame, body);
            const cols = state.cage.cols | 0;
            const rows = state.cage.rows | 0;
            g.strokeStyle = C.accent;
            g.lineWidth = 1;
            g.globalAlpha = 0.55;
            if (cols >= 2 && rows >= 2 && handles.length >= cols * rows) {
                for (let r = 0; r < rows; r++) {
                    g.beginPath();
                    for (let c = 0; c < cols; c++) {
                        const s = toScreen(handles[r * cols + c]);
                        if (c === 0) g.moveTo(s[0], s[1]); else g.lineTo(s[0], s[1]);
                    }
                    g.stroke();
                }
                for (let c = 0; c < cols; c++) {
                    g.beginPath();
                    for (let r = 0; r < rows; r++) {
                        const s = toScreen(handles[r * cols + c]);
                        if (r === 0) g.moveTo(s[0], s[1]); else g.lineTo(s[0], s[1]);
                    }
                    g.stroke();
                }
            }
            g.globalAlpha = 1;
            for (let i = 0; i < handles.length; i++) {
                const s = toScreen(handles[i]);
                const hot = (hoverHit?.kind === "cage" && hoverHit.index === i) || (drag?.kind === "cage" && drag.index === i);
                g.fillStyle = hot ? C.warn : C.accent;
                g.strokeStyle = C.ground;
                g.lineWidth = 1.5;
                g.fillRect(s[0] - 4.5, s[1] - 4.5, 9, 9);
                g.strokeRect(s[0] - 4.5, s[1] - 4.5, 9, 9);
            }
        }

        // Draw part lines, control dots, width rings, tip rotate handle (dimmed when Cage or Draw is active)
        for (const p of state.parts || []) {
            if (p.on === false) continue;
            if (drawing && redrawPartId && p.id === redrawPartId) continue;
            const line = body.lines[p.id];
            if (!line) continue;
            const isSel = p.id === selectedPartId;
            const dense = viewMode === "original" ? line.src : line.dst;
            const ctrl = viewMode === "original" ? line.ctrl : line.dstCtrl;

            g.save();
            g.strokeStyle = isSel && !drawing ? C.cyan : C.dim;
            g.lineWidth = isSel && !cageActive && !drawing ? 2.2 : 1.25;
            g.globalAlpha = cageActive || drawing ? 0.22 : (isSel ? 0.95 : 0.48);
            if (dense.length > 1) {
                g.beginPath();
                dense.forEach((pt, i) => {
                    const s = toScreen(pt);
                    if (i === 0) g.moveTo(s[0], s[1]); else g.lineTo(s[0], s[1]);
                });
                g.stroke();
            }

            if (cageActive || drawing) { g.restore(); continue; }

            // Width rings & bars on selected part (Result / Mask views)
            if (isSel && viewMode !== "original") {
                const W0 = ev(p.widths, currentFrame);
                for (let i = 0; i < ctrl.length; i++) {
                    const wh = widthHandlePos(line, i);
                    const sPos = toScreen(wh.pos);
                    const sNeg = toScreen(wh.neg);
                    const hot = (hoverHit?.kind === "width" && hoverHit.partId === p.id && hoverHit.index === i)
                        || (drag?.kind === "width" && drag.part.id === p.id && drag.index === i);
                    const edited = Math.abs(Number(W0?.[i] ?? 1) - 1) > 0.015;
                    g.strokeStyle = C.warn;
                    g.globalAlpha = hot ? 0.95 : edited ? 0.65 : 0.3;
                    g.lineWidth = hot ? 2 : 1;
                    g.beginPath();
                    g.moveTo(sNeg[0], sNeg[1]);
                    g.lineTo(sPos[0], sPos[1]);
                    g.stroke();

                    g.globalAlpha = hot ? 1 : edited ? 0.9 : 0.65;
                    g.fillStyle = C.warn;
                    g.strokeStyle = C.ground;
                    g.lineWidth = 1.25;
                    const rad = hot ? 5.5 : edited ? 3.8 : 3;
                    for (const sp of [sPos, sNeg]) {
                        g.beginPath();
                        g.arc(sp[0], sp[1], rad, 0, Math.PI * 2);
                        g.fill();
                        g.stroke();
                    }
                }

                // Tip rotate handle (24 px past tip, dark halo + bright ring so it reads on any plate)
                const rh = rotateHandlePos(line);
                if (rh) {
                    const sTip = toScreen(rh.tip);
                    const sPos = toScreen(rh.pos);
                    const hot = (hoverHit?.kind === "rotate" && hoverHit.partId === p.id)
                        || (drag?.kind === "rotate" && drag.part.id === p.id);
                    const rad = hot ? 6.8 : 5.6;
                    g.save();
                    g.strokeStyle = C.ground;
                    g.globalAlpha = 0.85;
                    g.lineWidth = 3;
                    g.beginPath();
                    g.moveTo(sTip[0], sTip[1]);
                    g.lineTo(sPos[0], sPos[1]);
                    g.stroke();
                    g.strokeStyle = hot ? C.warn : C.ink;
                    g.globalAlpha = hot ? 1 : 0.85;
                    g.lineWidth = 1.25;
                    g.setLineDash([3, 3]);
                    g.beginPath();
                    g.moveTo(sTip[0], sTip[1]);
                    g.lineTo(sPos[0], sPos[1]);
                    g.stroke();
                    g.setLineDash([]);
                    // Outer dark halo
                    g.globalAlpha = 1;
                    g.fillStyle = C.ground;
                    g.strokeStyle = C.ground;
                    g.lineWidth = 4;
                    g.beginPath();
                    g.arc(sPos[0], sPos[1], rad, 0, Math.PI * 2);
                    g.fill();
                    g.stroke();
                    // Bright crisp ring + inner dot
                    g.strokeStyle = hot ? C.warn : C.ink;
                    g.lineWidth = hot ? 2.2 : 1.75;
                    g.beginPath();
                    g.arc(sPos[0], sPos[1], rad, 0, Math.PI * 2);
                    g.stroke();
                    g.fillStyle = hot ? C.warn : C.accent;
                    g.beginPath();
                    g.arc(sPos[0], sPos[1], 2.2, 0, Math.PI * 2);
                    g.fill();
                    g.restore();
                }
            }

            // Control dots (with clear Head marker vs hollow Tail on spine parts)
            if (isSel || (viewMode === "original" && p.src?.type === "drawn")) {
                for (let i = 0; i < ctrl.length; i++) {
                    const s = toScreen(ctrl[i]);
                    const hot = hoverHit?.kind === "ctrl" && hoverHit.partId === p.id && hoverHit.index === i;
                    const isHead = p.src?.type === "spine" && i === 0;
                    const isTail = p.src?.type === "spine" && i === ctrl.length - 1;
                    g.globalAlpha = 1;
                    if (isHead && ctrl.length > 1) {
                        const nxt = toScreen(ctrl[1]);
                        const ang = Math.atan2(s[1] - nxt[1], s[0] - nxt[0]);
                        g.save();
                        g.translate(s[0], s[1]);
                        g.rotate(ang);
                        g.beginPath();
                        g.moveTo(8, 0);
                        g.lineTo(-4, -5.5);
                        g.lineTo(-4, 5.5);
                        g.closePath();
                        g.fillStyle = hot ? C.ink : C.cyan;
                        g.fill();
                        g.strokeStyle = C.ground;
                        g.lineWidth = 1.5;
                        g.stroke();
                        g.restore();
                    } else {
                        g.beginPath();
                        g.arc(s[0], s[1], hot ? 6.5 : isTail ? 4.2 : 4.8, 0, Math.PI * 2);
                        g.fillStyle = isTail ? C.ground : (hot ? C.ink : C.cyan);
                        g.fill();
                        g.strokeStyle = isTail ? C.cyan : C.ground;
                        g.lineWidth = 1.5;
                        g.stroke();
                    }
                }
            }
            g.restore();
        }

        // Draw Pin (red diamond — hidden while drawing a line)
        if (body.pin && viewMode !== "original" && !drawing) {
            const sp = toScreen(body.pin.dst);
            const hot = hoverHit?.kind === "pin" || drag?.kind === "pin";
            const sz = hot ? 8 : 6.5;
            g.save();
            g.translate(sp[0], sp[1]);
            g.rotate(Math.PI / 4);
            g.fillStyle = C.danger;
            g.strokeStyle = C.ink;
            g.lineWidth = 1.5;
            g.fillRect(-sz, -sz, sz * 2, sz * 2);
            g.strokeRect(-sz, -sz, sz * 2, sz * 2);
            g.restore();
        }

        // Active draw-part preview + live cursor hint
        if (tool === "draw") {
            if (drawPts.length) {
                g.save();
                g.strokeStyle = C.ok;
                g.lineWidth = 2;
                g.beginPath();
                drawPts.forEach((pt, i) => {
                    const s = toScreen(pt);
                    if (i === 0) g.moveTo(s[0], s[1]); else g.lineTo(s[0], s[1]);
                });
                if (hoverCursor) g.lineTo(hoverCursor[0], hoverCursor[1]);
                g.stroke();
                g.fillStyle = C.ok;
                for (const pt of drawPts) {
                    const s = toScreen(pt);
                    g.beginPath();
                    g.arc(s[0], s[1], 4.5, 0, Math.PI * 2);
                    g.fill();
                }
                g.restore();
            }
            if (hoverCursor) {
                const msg = drawPts.length === 0 ? (redrawPartId ? "Click root" : "Click to start")
                    : drawPts.length === 1 ? "Click next · Enter = dot"
                    : "Enter = finish";
                drawHudPill(g, hoverCursor[0] + 14, hoverCursor[1] - 12, msg, C.ok, C);
            }
        }

        // Live pointer HUD while dragging
        if (drag && dragHud && hoverCursor) {
            drawHudPill(g, hoverCursor[0] + 14, hoverCursor[1] - 14, dragHud, C.warn, C);
        }
    }

    // ── Hit Testing & Pointer Interaction ───────────────────────────────────────────────────────────────────
    function canvasPos(e) {
        const r = ovCanvas.getBoundingClientRect();
        return [e.clientX - r.left, e.clientY - r.top];
    }

    function hitTest(cx, cy) {
        if (!meta || !state || !autos) return null;
        const body = bodyAt(currentFrame);
        const near = (pt, rad = 11) => {
            const s = toScreen(pt);
            return Math.hypot(s[0] - cx, s[1] - cy) <= rad;
        };

        const cageActive = !!state.cage && state.cage.on !== false && !!autos.box?.[currentFrame] && viewMode !== "original";

        // 1. Pin
        if (body.pin && viewMode !== "original" && near(body.pin.dst, 12)) {
            return { kind: "pin" };
        }

        // 2. Cage handles (highest priority when Cage is On)
        if (cageActive) {
            const handles = cageHandles(state, autos, currentFrame, body);
            for (let i = 0; i < handles.length; i++) {
                if (near(handles[i], 10)) return { kind: "cage", index: i };
            }
        }

        // 3. Selected part ctrl dots, tip rotate handle & width rings (when Cage is Off)
        const sel = activePart();
        if (!cageActive && sel && sel.on !== false && body.lines[sel.id]) {
            const line = body.lines[sel.id];
            const ctrl = viewMode === "original" ? line.ctrl : line.dstCtrl;
            for (let i = 0; i < ctrl.length; i++) {
                if (near(ctrl[i], 11)) return { kind: "ctrl", partId: sel.id, index: i };
            }
            if (viewMode !== "original") {
                const rh = rotateHandlePos(line);
                if (rh && near(rh.pos, 11)) return { kind: "rotate", partId: sel.id };
                for (let i = 0; i < ctrl.length; i++) {
                    const wh = widthHandlePos(line, i);
                    if (near(wh.pos, 10) || near(wh.neg, 10)) return { kind: "width", partId: sel.id, index: i };
                }
            }
        }

        // 4. Other part lines (click to select)
        const fp = toFrame(cx, cy);
        let bestPart = null;
        let bestD = 12 / Math.max(cam.scale, 1e-4);
        for (const p of state.parts || []) {
            if (p.on === false || !body.lines[p.id]) continue;
            const line = body.lines[p.id];
            const dense = viewMode === "original" ? line.src : line.dst;
            const hit = nearestOnLine(dense, line.us, fp);
            if (hit.dist < bestD) { bestD = hit.dist; bestPart = p.id; }
        }
        if (bestPart) return { kind: "part", partId: bestPart };

        return null;
    }

    ovCanvas.addEventListener("pointerdown", (e) => {
        if (!meta || !state) return;
        const [cx, cy] = canvasPos(e);
        ovCanvas.setPointerCapture?.(e.pointerId);

        // Middle button or Space+drag = pan
        if (e.button === 1 || (e.button === 0 && spaceDown)) {
            if (spaceDown) pannedWithSpace = true;
            drag = { kind: "pan", sx: cx, sy: cy, ox: cam.x, oy: cam.y };
            ovCanvas.style.cursor = "grabbing";
            return;
        }
        if (e.button !== 0) return;

        // Draw new part mode
        if (tool === "draw") {
            const fp = toFrame(cx, cy);
            drawPts.push(fp);
            scheduleRender(false, false);
            return;
        }

        // Add cage point mode
        if (tool === "cage_add") {
            const box = autos.box?.[currentFrame];
            if (box && state.cage) {
                const body = bodyAt(currentFrame);
                const fp = toFrame(cx, cy);
                const platePt = backwardPoint(state, autos, currentFrame, fp, body);
                const u = (platePt[0] - box[0]) / Math.max(1e-6, box[2] - box[0]);
                const v = (platePt[1] - box[1]) / Math.max(1e-6, box[3] - box[1]);
                recordUndo();
                state.cage.pts.push([Number(u.toFixed(4)), Number(v.toFixed(4))]);
                const curD = ev(state.cage.d, currentFrame, state.cage.pts.slice(0, -1).map(() => [0, 0]));
                state.cage.d = setValue(state.cage.d, currentFrame, [...curD, [0, 0]], { key: autoKey });
                setTool("edit");
                onStateMutated();
            }
            return;
        }

        // Paint mode
        if (tool === "paint") {
            const k = autos.w / state.w;
            const fp = toFrame(cx, cy);
            const ptState = [fp[0] / k, fp[1] / k];
            const stroke = {
                f: currentFrame,
                to: paintScope === "forward" ? -1 : currentFrame,
                on: viewMode === "original" ? "cutout" : "result",
                add: e.altKey ? !paintAdd : paintAdd,
                r: paintRadius / k,
                pts: [ptState],
            };
            drag = { kind: "paint", snap: clone(state), stroke };
            state.paint = state.paint || [];
            state.paint.push(stroke);
            scheduleRender(false, true);
            return;
        }

        // Edit mode hit test
        const hit = hitTest(cx, cy);
        if (!hit) return;
        const body = bodyAt(currentFrame);

        if (hit.kind === "part") {
            selectedPartId = hit.partId;
            syncInspector();
            scheduleRender(false, false);
            return;
        }

        if (hit.kind === "pin") {
            drag = { kind: "pin", snap: clone(state) };
            return;
        }

        if (hit.kind === "ctrl") {
            const p = state.parts.find((x) => x.id === hit.partId);
            if (!p) return;
            selectedPartId = p.id;
            if (viewMode === "original" && p.src?.type === "drawn") {
                drag = { kind: "drawn_ctrl", part: p, index: hit.index, snap: clone(state) };
            } else if (viewMode !== "original") {
                drag = {
                    kind: "shift",
                    part: p,
                    index: hit.index,
                    startFrame: toFrame(cx, cy),
                    startShift: clone(ev(p.shift, currentFrame, [])),
                    startBody: body,
                    snap: clone(state),
                };
            }
            return;
        }

        if (hit.kind === "width") {
            const p = state.parts.find((x) => x.id === hit.partId);
            if (!p) return;
            const line = body.lines[p.id];
            drag = {
                kind: "width",
                part: p,
                index: hit.index,
                center: line.dstCtrl[hit.index],
                baseR: line.r[hit.index] * Number(ev(p.width, currentFrame, 1)) * Number(ev(state.size, currentFrame, 1)),
                snap: clone(state),
            };
            return;
        }

        if (hit.kind === "rotate") {
            const p = state.parts.find((x) => x.id === hit.partId);
            if (!p) return;
            const line = body.lines[p.id];
            const rh = rotateHandlePos(line);
            if (!rh) return;
            const fp = toFrame(cx, cy);
            drag = {
                kind: "rotate",
                part: p,
                pivot: rh.pivot,
                startAngle: Math.atan2(fp[1] - rh.pivot[1], fp[0] - rh.pivot[0]),
                startTurn: Number(ev(p.turn, currentFrame, 0)),
                snap: clone(state),
            };
            dragHud = `Turn ${drag.startTurn.toFixed(1)}°`;
            return;
        }

        if (hit.kind === "cage") {
            drag = { kind: "cage", index: hit.index, startFrame: toFrame(cx, cy), startBody: body, snap: clone(state) };
        }
    });

    ovCanvas.addEventListener("dblclick", (e) => {
        if (tool === "draw" && drawPts.length) {
            e.preventDefault();
            // dblclick fired two pointerdowns for the last point; deduplicate close tail
            if (drawPts.length >= 2) {
                const a = drawPts.at(-1), b = drawPts.at(-2);
                if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 4 / Math.max(cam.scale, 1e-3)) drawPts.pop();
            }
            finishDrawPart();
        }
    });

    ovCanvas.addEventListener("pointermove", (e) => {
        if (!meta || !state) return;
        const [cx, cy] = canvasPos(e);
        hoverCursor = [cx, cy];

        if (!drag) {
            if (tool === "edit") {
                const next = hitTest(cx, cy);
                const changed = JSON.stringify(next) !== JSON.stringify(hoverHit);
                hoverHit = next;
                ovCanvas.style.cursor = spaceDown ? "grab" : next ? "pointer" : "default";
                if (changed) scheduleRender(false, false);
            } else {
                ovCanvas.style.cursor = spaceDown ? "grab" : "crosshair";
                scheduleRender(false, false);
            }
            return;
        }

        const fp = toFrame(cx, cy);
        if (drag.kind === "pan") {
            cam.x = drag.ox + (cx - drag.sx);
            cam.y = drag.oy + (cy - drag.sy);
            scheduleRender(false, false);
            return;
        }

        if (drag.kind === "paint") {
            const k = autos.w / state.w;
            const prev = drag.stroke.pts.at(-1);
            const ptState = [fp[0] / k, fp[1] / k];
            if (!prev || Math.hypot(ptState[0] - prev[0], ptState[1] - prev[1]) >= 1.5 / k) {
                drag.stroke.pts.push(ptState);
                scheduleRender(false, true);
            }
            return;
        }

        if (drag.kind === "pin") {
            const body = bodyAt(currentFrame);
            let best = null;
            for (const p of state.parts || []) {
                if (p.on === false || !body.lines[p.id]) continue;
                const l = body.lines[p.id];
                const near = nearestOnLine(l.dst, l.us, fp);
                if (!best || near.dist < best.dist) best = { part: p.id, u: near.u, dist: near.dist };
            }
            if (best) {
                const u = Number(best.u.toFixed(3));
                if (state.pin?.type === "part" && state.pin.part === best.part) {
                    state.pin.u = setValue(state.pin.u, currentFrame, u, { key: autoKey, def: 0.5 });
                } else {
                    state.pin = { type: "part", part: best.part, u: autoKey ? setValue(0.5, currentFrame, u, { key: true, def: 0.5 }) : u };
                }
                dragHud = `Along ${Math.round(u * 100)}%`;
                onStateMutated();
            }
            return;
        }

        if (drag.kind === "shift") {
            const dx = fp[0] - drag.startFrame[0];
            const dy = fp[1] - drag.startFrame[1];
            const next = shiftDrag(drag.startBody, drag.part.id, drag.index, dx, dy, drag.startShift);
            drag.part.shift = setValue(drag.part.shift, currentFrame, next, { key: autoKey });
            dragHud = `${dx >= 0 ? "+" : ""}${Math.round(dx)}, ${dy >= 0 ? "+" : ""}${Math.round(dy)} px`;
            onStateMutated();
            return;
        }

        if (drag.kind === "drawn_ctrl") {
            const k = autos.w / state.w;
            const o = drag.part.src.rel && autos.centre ? autos.centre[currentFrame] : [0, 0];
            const cur = clone(ev(drag.part.src.pts, currentFrame, []));
            if (cur[drag.index]) {
                cur[drag.index] = [(fp[0] - o[0]) / k, (fp[1] - o[1]) / k];
                drag.part.src.pts = setValue(drag.part.src.pts, currentFrame, cur, { key: autoKey || isTrackAnimated(drag.part.src.pts) });
                dragHud = `${Math.round(fp[0])}, ${Math.round(fp[1])} px`;
                onStateMutated();
            }
            return;
        }

        if (drag.kind === "rotate") {
            let delta = ((Math.atan2(fp[1] - drag.pivot[1], fp[0] - drag.pivot[0]) - drag.startAngle) * 180) / Math.PI;
            while (delta > 180) delta -= 360;
            while (delta < -180) delta += 360;
            const nextTurn = Number(Math.max(-180, Math.min(180, drag.startTurn + delta)).toFixed(1));
            drag.part.turn = setValue(drag.part.turn, currentFrame, nextTurn, { key: autoKey, def: 0 });
            mirrorTwin(drag.part, (tw) => {
                tw.turn = setValue(tw.turn, currentFrame, -nextTurn, { key: autoKey, def: 0 });
            });
            dragHud = `Turn ${nextTurn >= 0 ? "+" : ""}${nextTurn.toFixed(1)}°`;
            onStateMutated();
            return;
        }

        if (drag.kind === "width") {
            const dist = Math.hypot(fp[0] - drag.center[0], fp[1] - drag.center[1]);
            const mul = Math.min(4, Math.max(0.15, dist / Math.max(1, drag.baseR)));
            const n = drag.part.src?.type === "drawn"
                ? (ev(drag.part.src.pts, currentFrame) || []).length
                : (bodyAt(currentFrame).lines[drag.part.id]?.ctrl?.length || 1);
            const cur = clone(ev(drag.part.widths, currentFrame)) || Array(n).fill(1);
            while (cur.length < n) cur.push(1);
            cur[drag.index] = Number(mul.toFixed(3));
            drag.part.widths = setValue(drag.part.widths, currentFrame, cur, { key: autoKey });
            mirrorTwin(drag.part, (tw) => {
                tw.widths = setValue(tw.widths, currentFrame, clone(cur), { key: autoKey });
            });
            const pct = Math.round(mul * Number(ev(drag.part.width, currentFrame, 1)) * 100);
            dragHud = `Width ${pct}%`;
            onStateMutated();
            return;
        }

        if (drag.kind === "cage") {
            const d = cageDrag(state, autos, currentFrame, drag.startBody, drag.index, fp);
            state.cage.d = setValue(state.cage.d, currentFrame, d, { key: autoKey });
            const dx = fp[0] - drag.startFrame[0];
            const dy = fp[1] - drag.startFrame[1];
            dragHud = `Cage ${dx >= 0 ? "+" : ""}${Math.round(dx)}, ${dy >= 0 ? "+" : ""}${Math.round(dy)} px`;
            onStateMutated();
        }
    });

    const endPointer = (e) => {
        if (!drag) return;
        try { ovCanvas.releasePointerCapture?.(e.pointerId); } catch (_) { /* ignore */ }
        const finished = drag;
        drag = null;
        dragHud = "";
        ovCanvas.style.cursor = tool === "edit" ? "default" : "crosshair";
        if (finished.snap && JSON.stringify(finished.snap) !== JSON.stringify(state)) {
            history.record(finished.snap);
            markDirty();
            syncTimelineMarkers();
            syncInspector();
        }
        scheduleRender(false, false);
    };
    ovCanvas.addEventListener("pointerup", endPointer);
    ovCanvas.addEventListener("pointercancel", endPointer);
    ovCanvas.addEventListener("pointerleave", () => {
        hoverCursor = null;
        if (!drag) scheduleRender(false, false);
    });

    ovCanvas.addEventListener("wheel", (e) => {
        if (!meta) return;
        e.preventDefault();
        const [cx, cy] = canvasPos(e);
        zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15, cx, cy);
    }, { passive: false });

    // ── Playback & Frame Navigation ─────────────────────────────────────────────────────────────────────────
    async function goToFrame(f) {
        if (!clip || !meta) return;
        const clamped = Math.min(meta.n - 1, Math.max(0, f | 0));
        currentFrame = clamped;
        tl.setFrame(clamped, { silent: true });
        const req = ++frameReqId;
        try {
            const pics = await clip.frame(clamped);
            if (closed || req !== frameReqId) return;
            framePics = pics;
            view.setFrame(pics);
            syncInspector();
            if (activeTab === "mask") maskTab?.refresh();
            scheduleRender(true, true);
        } catch (err) {
            if (!closed) showBanner(String(err?.message || err), "danger");
        }
    }

    function stopPlay() {
        playing = false;
        if (playRaf) { cancelAnimationFrame(playRaf); playRaf = 0; }
        playBtn.textContent = "Play";
        playBtn.classList.remove("c2c-body-btn-active");
    }

    function togglePlay() {
        if (!meta || meta.n < 2) return;
        if (playing) { stopPlay(); return; }
        playing = true;
        playBtn.textContent = "Pause";
        playBtn.classList.add("c2c-body-btn-active");
        playStartMs = performance.now();
        playStartFrame = currentFrame;
        let busy = false;
        const fps = meta.fps || 24;
        const step = (now) => {
            if (!playing || closed) return;
            playRaf = requestAnimationFrame(step);
            if (busy) return;
            const target = (playStartFrame + Math.floor(((now - playStartMs) / 1000) * fps)) % meta.n;
            if (target === currentFrame) return;
            busy = true;
            goToFrame(target).finally(() => { busy = false; });
        };
        playRaf = requestAnimationFrame(step);
    }

    // ── Loading Frames ──────────────────────────────────────────────────────────────────────────────────────
    async function loadEntry(entry, isRefresh = false) {
        stopPlay();
        emptyStatus.textContent = "Loading preview frames...";
        const nextClip = await BodyClip.load(entry);
        if (closed) { nextClip.destroy(); return; }

        clip?.destroy();
        clip = nextClip;                    // the WebGL context stays: a canvas never gets a second one

        meta = clip.meta;
        view = new BodyView(glCanvas, meta);

        if (!state) {
            const saved = parseSavedState(editText);
            if (savedRead.error) ed?.setStatus(savedRead.error, "warn");
            if (saved) {
                state = saved;
                const notes = [];
                if (saved.n && saved.n !== meta.n) notes.push(`Frame count changed (${saved.n} to ${meta.n}); saved edit kept.`);
                if (saved.w !== meta.w || saved.h !== meta.h) notes.push(`Rescaled edit from ${saved.w}x${saved.h} to ${meta.w}x${meta.h}.`);
                if (notes.length) ed?.setStatus(notes.join(" "), "warn");
            } else {
                state = newState(meta, guessKind(meta), scale);
                state.n = meta.n;
                if (!meta.joints && meta.spine && state.kind === "snake") {
                    guessBar.hidden = false;
                }
            }
        } else if (isRefresh && state.n && state.n !== meta.n) {
            ed?.setStatus(`Frame count changed (${state.n} to ${meta.n}); saved edit kept.`, "warn");
        }
        selectedPartId = state.parts?.some((p) => p.id === selectedPartId) ? selectedPartId : (state.parts?.[0]?.id || null);

        invalidateAutos();
        tl.setFrames(meta.n, meta.fps || 24);
        emptyWrap.hidden = true;
        legendEl.hidden = activeTab === "mask";
        if (!meta.has_image) showBanner("Connect image to see the plate", "warn");
        else showBanner("");

        cam.fitted = false;
        syncTimelineMarkers();
        syncInspector();
        await goToFrame(Math.min(currentFrame, meta.n - 1));
        if (activeTab === "mask") maskTab?.refresh();
    }

    async function runGetFrames(isRefresh) {
        getFramesBtn.disabled = true;
        refreshBtn.disabled = true;
        if (!isRefresh) emptyStatus.textContent = "Starting upstream nodes...";
        else showBanner("Refreshing frames...");
        try {
            const entry = await getFrames(node, {
                subject: resizeSubject(maskState),
                model: maskState?.model || "auto",
                onProgress: (txt) => {
                    if (closed) return;
                    if (!isRefresh) emptyStatus.textContent = txt;
                    else showBanner(txt);
                },
            });
            if (closed) return;
            await loadEntry(entry, isRefresh);
        } catch (err) {
            if (closed) return;
            const msg = String(err?.message || err);
            if (!isRefresh) {
                emptyStatus.className = "c2c-body-note c2c-body-note--danger";
                emptyStatus.textContent = msg;
            } else {
                showBanner(msg, "danger");
            }
        } finally {
            getFramesBtn.disabled = false;
            refreshBtn.disabled = false;
        }
    }

    // ── Undo / Redo ─────────────────────────────────────────────────────────────────────────────────────────
    function doUndo() {
        if (!state || !history.canUndo) return;
        const prev = history.undo(clone(state));
        if (!prev) return;
        state = prev;
        selectedPartId = state.parts?.some((p) => p.id === selectedPartId) ? selectedPartId : (state.parts?.[0]?.id || null);
        onStateMutated({ rebuildAutos: true });
    }

    function doRedo() {
        if (!state || !history.canRedo) return;
        const next = history.redo(clone(state));
        if (!next) return;
        state = next;
        selectedPartId = state.parts?.some((p) => p.id === selectedPartId) ? selectedPartId : (state.parts?.[0]?.id || null);
        onStateMutated({ rebuildAutos: true });
    }

    // ── Keyboard Shortcuts ──────────────────────────────────────────────────────────────────────────────────
    const isTyping = (target) => !!(target && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName || "")));

    const onKeyDown = (e) => {
        if (closed || isTyping(e.target)) return;
        if (activeTab !== "resize") {
            if (e.ctrlKey || e.metaKey || e.altKey) return;
            if (e.code === "Space" && !e.repeat) { e.preventDefault(); togglePlay(); }
            else if ((e.key === "f" || e.key === "F") && meta) { e.preventDefault(); fitCamera(); scheduleRender(false, false); }
            else if (e.key === "ArrowLeft" && meta) { e.preventDefault(); goToFrame(currentFrame - (e.shiftKey ? 10 : 1)); }
            else if (e.key === "ArrowRight" && meta) { e.preventDefault(); goToFrame(currentFrame + (e.shiftKey ? 10 : 1)); }
            return;
        }
        if (e.key === "\\" || e.code === "Backslash") {
            e.preventDefault();
            if (!peekOriginal) { peekOriginal = true; scheduleRender(false, false); }
            return;
        }
        if (e.code === "Space") {
            e.preventDefault();
            if (!e.repeat) {
                if (tool === "edit" && hoverCursor) { spaceDown = true; pannedWithSpace = false; }
                else togglePlay();
            }
            return;
        }
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        if (e.key === "f" || e.key === "F") { e.preventDefault(); fitCamera(); scheduleRender(false, false); }
        else if (e.key === "b" || e.key === "B") { e.preventDefault(); setTool(tool === "paint" ? "edit" : "paint"); }
        else if (e.key === "k" || e.key === "K") { e.preventDefault(); keyCurrentState(); }
        else if (e.key === "Enter" && tool === "draw") { e.preventDefault(); finishDrawPart(); }
        else if (e.key === "[" && tool === "paint") { e.preventDefault(); paintRadius = Math.max(2, paintRadius - 4); paintSizeParam.scrub.set(paintRadius); scheduleRender(false, false); }
        else if (e.key === "]" && tool === "paint") { e.preventDefault(); paintRadius = Math.min(140, paintRadius + 4); paintSizeParam.scrub.set(paintRadius); scheduleRender(false, false); }
        else if (e.key === "ArrowLeft" && meta) { e.preventDefault(); goToFrame(currentFrame - (e.shiftKey ? 10 : 1)); }
        else if (e.key === "ArrowRight" && meta) { e.preventDefault(); goToFrame(currentFrame + (e.shiftKey ? 10 : 1)); }
    };

    const onKeyUp = (e) => {
        if (activeTab !== "resize") return;
        if (e.key === "\\" || e.code === "Backslash") {
            if (peekOriginal) { peekOriginal = false; scheduleRender(false, false); }
            return;
        }
        if (e.code === "Space") {
            const wasPan = pannedWithSpace || drag?.kind === "pan";
            spaceDown = false;
            pannedWithSpace = false;
            if (!wasPan && !isTyping(e.target) && tool === "edit" && hoverCursor) togglePlay();
        }
    };

    const onWinCaptureKey = (e) => {
        if (closed || activeTab !== "resize" || e.key !== "Escape") return;
        if (tool === "draw" || tool === "cage_add") {
            e.preventDefault();
            e.stopImmediatePropagation();
            setTool("edit");
        }
    };

    const onWindowBlur = () => {
        if (peekOriginal) { peekOriginal = false; scheduleRender(false, false); }
        spaceDown = false;
        pannedWithSpace = false;
    };

    const RESIZE_HINTS = ["Cyan dots: shape", "Tip ring: turn", "Amber: width", "Diamond: anchor", "Hold \\: original", "B: paint", "F: fit", "Space: play", "K: key", "Esc: close"];
    const RESIZE_HINT_TEXT = RESIZE_HINTS.join("  \u00B7  ");
    const MASK_HINT_TEXT = "Click: + add \u00B7 Right-click: \u2212 cut \u00B7 R: box \u00B7 Del: remove mark \u00B7 F: fit \u00B7 Space: play \u00B7 Esc: close";

    // ── Open Shared Editor Shell ────────────────────────────────────────────────────────────────────────────
    ed = openEditor({
        node,
        title: "Body & Creature Resize",
        left: leftPane,
        centre: centrePane,
        right: rightPane,
        onUndo: doUndo,
        onRedo: doRedo,
        help: () => { helpEl.hidden = !helpEl.hidden; },
        hints: RESIZE_HINTS,
        onSave: (live) => {
            if (removeOnSave) {
                save(live, "");
                return;
            }
            if (savedRead.error) { ed?.setStatus(savedRead.error, "warn"); return; }    // never overwrite a newer edit
            if (maskEdited) {
                const wrap = clone(savedRead.wrap) || {
                    v: 2,
                    w: meta?.w || state?.w || 1,
                    h: meta?.h || state?.h || 1,
                };
                wrap.find = clone(maskState);
                wrap.ui = { ...(wrap.ui || {}), tab: activeTab };
                if (state) {
                    const out = clone(state);
                    if (meta?.n) out.n = meta.n;
                    save(live, writeSaved(out, wrap));
                } else {
                    if (meta?.n) wrap.n = meta.n;
                    save(live, writeSaved(null, wrap));
                }
                return;
            }
            if (!state) return;
            const out = clone(state);
            if (meta?.n) out.n = meta.n;
            save(live, writeSaved(out, savedRead.wrap));
        },
        onRestore: restored,
        onClose: () => {
            closed = true;
            stopPlay();
            if (renderRaf) { cancelAnimationFrame(renderRaf); renderRaf = 0; }
            try { ro?.disconnect(); } catch (_) { /* ignore */ }
            maskTab?.destroy();
            maskTab = null;
            ed?.el?.removeEventListener("keydown", onKeyDown);
            ed?.el?.removeEventListener("keyup", onKeyUp);
            window.removeEventListener("keydown", onWinCaptureKey, true);
            window.removeEventListener("blur", onWindowBlur);
            view?.destroy();
            clip?.destroy();
            view = null;
            clip = null;
            framePics = null;
            bodyCache.clear();
        },
    });

    ed.el.classList.add("c2c-body");
    ed.el.dataset.cuPack = "cnp";
    ed.el.appendChild(helpEl);
    palette = readPalette(ed.el);

    // ── Header Tab Switch (Mask / Resize) ───────────────────────────────────────────────────────────────────
    const tabBar = document.createElement("div");
    tabBar.className = "c2c-body-tabs";
    tabBar.setAttribute("role", "tablist");
    tabBar.setAttribute("aria-label", "Editor mode");

    const maskTabBtn = document.createElement("button");
    maskTabBtn.type = "button";
    maskTabBtn.className = "c2c-body-tab";
    maskTabBtn.setAttribute("role", "tab");
    maskTabBtn.textContent = "Mask";

    const resizeTabBtn = document.createElement("button");
    resizeTabBtn.type = "button";
    resizeTabBtn.className = "c2c-body-tab";
    resizeTabBtn.setAttribute("role", "tab");
    const resizeLbl = document.createElement("span");
    resizeLbl.textContent = "Resize";
    resizeBadge = document.createElement("span");
    resizeBadge.className = "c2c-body-tab__badge";
    resizeBadge.textContent = `${Math.round((Number(scale) || 1) * 100)}%`;
    resizeTabBtn.append(resizeLbl, " ", resizeBadge);

    tabBar.append(maskTabBtn, resizeTabBtn);
    const headerEl = ed.el.querySelector(".c2c-ui-editor__header");
    const headerActionsEl = headerEl?.querySelector(".c2c-ui-editor__header-actions");
    if (headerEl && headerActionsEl) headerEl.insertBefore(tabBar, headerActionsEl);

    maskTab = createMaskTab({
        host: {
            left: ed.el.querySelector(".c2c-ui-editor__left"),
            right: ed.el.querySelector(".c2c-ui-editor__right"),
            stage: stageEl,
            toScreen,
            toFrame,
            frameSize: () => (meta ? [meta.w, meta.h] : null),
            onMaskSpans: (sp) => {
                maskSpans = sp || { known: [], empty: [] };
                tl.repaint();
            },
        },
        adapter: maskAdapter || createMaskAdapter({
            fetchApi: (path, init) => api.fetchApi(path, init),
            apiURL: (path) => api.apiURL(path),
            runJob: (body, opts) => runBodyJob(node, body, opts),
            interrupt: () => interruptRun(),
            keyStore: bodyClipKeyStore(node, () => meta),
        }),
        getFrame: () => currentFrame,
        setFrame: (f) => goToFrame(f),
        frameCount: () => meta?.n || 0,
        getState: () => maskState,
        setState: (next) => {
            maskState = next;
            maskEdited = true;
        },
        onChange: () => markDirty(),
    });

    function setActiveTab(next) {
        activeTab = next === "mask" ? "mask" : "resize";
        const isMask = activeTab === "mask";
        maskTabBtn.classList.toggle("is-active", isMask);
        maskTabBtn.setAttribute("aria-selected", String(isMask));
        resizeTabBtn.classList.toggle("is-active", !isMask);
        resizeTabBtn.setAttribute("aria-selected", String(!isMask));

        leftPane.hidden = isMask;
        rightPane.hidden = isMask;
        topbar.hidden = isMask;
        ovCanvas.hidden = isMask;
        autoKeyBtn.hidden = isMask;
        legendEl.hidden = isMask || !meta || !state;
        ed?.setStatus(isMask ? MASK_HINT_TEXT : RESIZE_HINT_TEXT);

        if (isMask) {
            maskTab.show();
        } else {
            maskTab.hide();
            syncInspector();
        }
        tl.repaint();
        scheduleRender(false, false);
    }

    maskTabBtn.addEventListener("click", () => setActiveTab("mask"));
    resizeTabBtn.addEventListener("click", () => setActiveTab("resize"));
    stageEl.addEventListener("wheel", (e) => {
        if (activeTab !== "mask" || !meta) return;
        e.preventDefault();
        const r = stageEl.getBoundingClientRect();
        zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });
    setActiveTab(activeTab);

    ed.el.addEventListener("keydown", onKeyDown);
    // a rebuilt row or a button that hides itself drops the keyboard focus on the page; give it back to the window, else
    // B, K, F and \\ stop working after a click
    if (!ed.el.hasAttribute("tabindex")) ed.el.tabIndex = -1;
    ed.el.style.outline = "none";
    ed.el.addEventListener("click", () => setTimeout(() => { if (!closed && ed.el.isConnected && (!document.activeElement || document.activeElement === document.body)) ed.el.focus({ preventScroll: true }); }, 0));
    ed.el.addEventListener("keyup", onKeyUp);
    window.addEventListener("keydown", onWinCaptureKey, true);
    window.addEventListener("blur", onWindowBlur);

    if (typeof ResizeObserver !== "undefined") {
        ro = new ResizeObserver(() => {
            if (!closed && meta) scheduleRender(false, false);
        });
        ro.observe(stageEl);
    }

    updatePaintLayerNote();
    syncInspector();

    const existing = entryOf(node);
    if (existing) {
        loadEntry(existing).catch((err) => {
            if (closed) return;
            emptyWrap.hidden = false;
            emptyStatus.className = "c2c-body-note c2c-body-note--danger";
            emptyStatus.textContent = String(err?.message || err);
        });
    }

    return ed;
}
