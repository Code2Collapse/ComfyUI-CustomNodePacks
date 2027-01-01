/**
 * Pro VFX video player for C2C video loaders, Save Video, and Video Comparer.
 *
 * - 16px SVG icon set with >= 28px hit targets; accent reserved for Play & selection.
 * - Seamless looping ON by default (native video.loop when untrimmed, frame-accurate wrap when trimmed).
 * - Responsive transport bar down to 300px (drops Fullscreen then Sound into "More ⋯"; never drops Play/Step/Loop).
 * - Filmstrip sprite + audio waveform + buffered range line + high-contrast outlined playhead.
 * - Docked "More ⋯" panel below the strip (never covers the picture), with EV/Gamma sliders (dblclick to reset)
 *   and "Preview only — never changes node output".
 * - Keyboard shortcuts when player has focus, never while an input/textarea/select/contentEditable has focus.
 */
import { fmtNum } from "./video_player_ui.js";
import { ensureStyles as ensureUiTokens } from "./theme.js";
import {
    LOOP_LABELS, formatSeconds, loopStep, nextLoopMode, nextSpeed, parseFrameInput, rulerTicks, shuttle, timecode,
    selectionFromWidgets, widgetsFromSelection, snapFrame, snapTargets, trimReadout,
} from "./media_core.js";

export { timecode, selectionFromWidgets, widgetsFromSelection };

const STYLE_ID = "c2c-vplayer-v5";
const UNIT_KEY = "c2c.vplayer.unit";
const VOL_KEY = "c2c.vplayer.vol";
const MUTE_KEY = "c2c.vplayer.muted";
const THUMB_RELEASE_MS = 8000;
const MIN_PLAYER_W = 268;
let _vfUid = 0;

function ensureStyles() {
    ensureUiTokens();
    if (document.getElementById(STYLE_ID)) return;
    for (const old of ["c2c-vplayer-v1", "c2c-vplayer-v2", "c2c-vplayer-v3", "c2c-vplayer-v4"]) {
        document.getElementById(old)?.remove();
    }
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-vplayer { display: flex; flex-direction: column; gap: 4px; outline: none; position: relative; }
.c2c-vplayer:focus-visible { box-shadow: 0 0 0 1px var(--cu-accent); border-radius: 6px; }
.c2c-vplayer__bar { display: flex; align-items: center; gap: 3px; flex-wrap: nowrap; overflow: hidden; min-height: 28px; }
.c2c-vplayer__group { display: flex; align-items: center; gap: 2px; flex: none; }
.c2c-vplayer__spacer { flex: 1 1 auto; min-width: 2px; }
.c2c-vplayer__btn { min-width: 24px; height: 24px; padding: 0 7px; border-radius: 5px; border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised); color: var(--cu-ink); font-size: 11px; line-height: 22px; cursor: pointer;
  font-variant-numeric: tabular-nums; white-space: nowrap; display: inline-flex; align-items: center; justify-content: center; gap: 4px; }
.c2c-vplayer__btn:hover:not(:disabled) { border-color: var(--cu-accent); }
.c2c-vplayer__btn:focus-visible { outline: 1px solid var(--cu-accent); outline-offset: 1px; }
.c2c-vplayer__btn[aria-pressed="true"] { background: color-mix(in srgb, var(--cu-accent) 16%, var(--cu-raised));
  color: var(--cu-ink); border-color: var(--cu-accent); }
.c2c-vplayer__btn:disabled { opacity: 0.4; cursor: default; }
.c2c-vplayer__btn--icon { min-width: 28px; width: 28px; height: 28px; padding: 0; border-radius: 6px;
  border-color: transparent; background: transparent; color: var(--cu-ink); }
.c2c-vplayer__btn--icon:hover:not(:disabled) { background: var(--cu-raised); border-color: var(--cu-edge-strong); }
.c2c-vplayer__btn--icon[aria-pressed="true"] { background: color-mix(in srgb, var(--cu-accent) 16%, var(--cu-raised));
  border-color: var(--cu-accent); color: var(--cu-ink); }
.c2c-vplayer__btn--play { min-width: 28px; width: 28px; height: 28px; padding: 0; border-radius: 6px;
  background: var(--cu-accent); border-color: var(--cu-accent); color: var(--cu-on-accent); }
.c2c-vplayer__btn--play:hover:not(:disabled) { background: var(--cu-accent-hover); border-color: var(--cu-accent-hover); }
.c2c-vplayer__btn--pill { height: 28px; padding: 0 7px; border-radius: 6px; font-size: 11px; }
.c2c-vplayer__btn--dot { position: relative; }
.c2c-vplayer__btn--dot::after { content: ""; position: absolute; top: 4px; right: 4px; width: 5px; height: 5px;
  border-radius: 50%; background: var(--cu-accent); }
.c2c-vplayer__audio { display: inline-flex; align-items: center; gap: 3px; flex: none; }
.c2c-vplayer__vol { width: 46px; height: 14px; margin: 0 2px; accent-color: var(--cu-accent); cursor: pointer; vertical-align: middle; }
.c2c-vplayer__vol[data-c2c-muted="1"] { opacity: 0.4; accent-color: var(--cu-ink-dim); }
.c2c-vplayer[data-c2c-disabled="1"] .c2c-vplayer__bar,
.c2c-vplayer[data-c2c-disabled="1"] .c2c-vplayer__track,
.c2c-vplayer[data-c2c-disabled="1"] .c2c-vplayer__wave { opacity: 0.35; pointer-events: none; }
.c2c-vplayer[data-c2c-disabled="1"] .c2c-vplayer__btn--play,
.c2c-vplayer[data-c2c-disabled="1"] .c2c-vplayer__btn[aria-pressed="true"] { background: var(--cu-raised); border-color: var(--cu-edge-strong); color: var(--cu-ink-dim); }
.c2c-vplayer[data-c2c-disabled="1"] .c2c-vplayer__sel,
.c2c-vplayer[data-c2c-disabled="1"] .c2c-vplayer__handle { background: var(--cu-edge-strong); border-color: var(--cu-edge-strong); }
.c2c-vplayer[data-c2c-disabled="1"] .c2c-vplayer__labels,
.c2c-vplayer[data-c2c-disabled="1"] .c2c-vplayer__ruler { display: none; }
.c2c-vplayer__nosound { font-size: 11px; color: var(--cu-ink-dim); white-space: nowrap; padding: 0 4px; flex: none; }
.c2c-vplayer[data-c2c-narrow="1"] .c2c-vplayer__drop-wide,
.c2c-vplayer[data-c2c-narrow="2"] .c2c-vplayer__drop-wide,
.c2c-vplayer[data-c2c-narrow="3"] .c2c-vplayer__drop-wide { display: none !important; }
.c2c-vplayer[data-c2c-narrow="2"] .c2c-vplayer__drop-fs,
.c2c-vplayer[data-c2c-narrow="3"] .c2c-vplayer__drop-fs { display: none !important; }
.c2c-vplayer[data-c2c-narrow="3"] .c2c-vplayer__drop-sound { display: none !important; }
.c2c-vplayer__track { position: relative; height: 28px; margin: 0 2px; border-radius: 6px; background: var(--cu-sunken);
  border: 1px solid var(--cu-edge); cursor: pointer; touch-action: none; transition: height 0.12s ease; }
.c2c-vplayer__track[data-has-strip="1"] { height: 44px; }
.c2c-vplayer__track-clip { position: absolute; inset: 0; border-radius: 5px; overflow: hidden; pointer-events: none; }
.c2c-vplayer__strip { position: absolute; inset: 0; width: 100%; height: 100%; display: block; pointer-events: none; }
.c2c-vplayer__dim { position: absolute; top: 0; bottom: 0; background: color-mix(in srgb, var(--cu-ground) 64%, transparent);
  pointer-events: none; z-index: 1; }
.c2c-vplayer__sel { position: absolute; top: 0; bottom: 0; border-top: 2px solid var(--cu-accent);
  border-bottom: 2px solid var(--cu-accent); background: color-mix(in srgb, var(--cu-accent) 10%, transparent);
  z-index: 2; box-sizing: border-box; }
.c2c-vplayer__track[data-has-strip="1"] .c2c-vplayer__sel { background: transparent; }
.c2c-vplayer__buf { position: absolute; left: 0; bottom: 0; height: 2px; background: var(--cu-ok);
  pointer-events: none; z-index: 3; transition: width 0.15s linear; }
.c2c-vplayer__grip { position: absolute; top: 50%; left: 50%; width: 22px; height: 10px; transform: translate(-50%, -50%);
  border-radius: 5px; background: var(--cu-ground); border: 1px solid var(--cu-accent); cursor: grab; z-index: 3;
  display: flex; align-items: center; justify-content: center; gap: 2px; box-sizing: border-box; }
.c2c-vplayer__grip:active { cursor: grabbing; }
.c2c-vplayer__grip > i { display: block; width: 1px; height: 5px; background: var(--cu-ink); pointer-events: none; opacity: 0.85; }
.c2c-vplayer__grip[hidden] { display: none !important; }
.c2c-vplayer__handle { position: absolute; top: -1px; bottom: -1px; width: 8px; margin-left: -4px; border-radius: 3px;
  background: var(--cu-accent); cursor: ew-resize; box-shadow: 0 0 0 1px var(--cu-ground); z-index: 4; }
.c2c-vplayer__head { position: absolute; top: -2px; bottom: -2px; width: 2px; margin-left: -1px; background: var(--cu-on-accent);
  box-shadow: 0 0 0 1px var(--cu-ground), 0 0 4px var(--cu-ground); pointer-events: none; z-index: 5; }
.c2c-vplayer__head::before { content: ""; position: absolute; top: -2px; left: -3.5px; width: 9px; height: 5px;
  border-radius: 2px; background: var(--cu-on-accent); border: 1px solid var(--cu-ground); box-sizing: border-box; }
.c2c-vplayer__hover { position: absolute; top: 0; bottom: 0; width: 1px; background: var(--cu-ink-soft); opacity: 0.7;
  pointer-events: none; display: none; z-index: 4; }
.c2c-vplayer__wave { position: relative; height: 18px; margin: 0 2px; border-radius: 4px; background: var(--cu-sunken);
  border: 1px solid var(--cu-edge); overflow: hidden; cursor: pointer; display: flex; align-items: center; justify-content: center;
  font-size: 11px; color: var(--cu-ink-dim); }
.c2c-vplayer__wave svg { width: 100%; height: 100%; display: block; }
.c2c-vplayer__ruler { position: relative; height: 13px; margin: 0 2px; pointer-events: none; }
.c2c-vplayer__tick { position: absolute; top: 0; width: 1px; background: var(--cu-edge-strong); }
.c2c-vplayer__tick--major { height: 5px; }
.c2c-vplayer__tick--minor { height: 3px; opacity: 0.7; }
.c2c-vplayer__tick-label { position: absolute; top: 4px; font-size: 11px; line-height: 11px; color: var(--cu-ink-soft);
  transform: translateX(-50%); white-space: nowrap; font-variant-numeric: tabular-nums; }
.c2c-vplayer__labels { display: flex; flex-wrap: nowrap; justify-content: space-between; align-items: center; gap: 6px;
  margin: 0 2px; font-size: 11px; color: var(--cu-ink-soft); font-variant-numeric: tabular-nums; overflow: hidden; }
.c2c-vplayer__frame { font-size: 11px; color: var(--cu-ink); font-variant-numeric: tabular-nums;
  white-space: nowrap; cursor: text; border-radius: 3px; padding: 1px 4px; flex: none; }
.c2c-vplayer__frame:hover { background: var(--cu-raised); }
.c2c-vplayer__frame-input { width: 92px; height: 18px; font-size: 11px; padding: 0 4px;
  border-radius: 3px; border: 1px solid var(--cu-accent); background: var(--cu-ground); color: var(--cu-ink);
  font-variant-numeric: tabular-nums; }
.c2c-vplayer__sel-wrap { display: inline-flex; align-items: center; gap: 3px; flex-wrap: nowrap; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.c2c-vplayer__sel-edit { cursor: text; border-radius: 3px; padding: 0 2px; color: var(--cu-ink-soft); }
.c2c-vplayer__sel-edit:hover { background: var(--cu-raised); color: var(--cu-ink); }
.c2c-vplayer__more { display: flex; flex-direction: column; gap: 6px; margin: 2px 2px 0; padding: 8px;
  border-radius: 6px; background: var(--cu-panel); border: 1px solid var(--cu-edge-strong); font-size: 11px; color: var(--cu-ink-soft); }
.c2c-vplayer__more[hidden] { display: none !important; }
.c2c-vplayer__more-head { display: flex; align-items: center; justify-content: space-between; gap: 8px;
  font-size: 11px; color: var(--cu-ink-dim); border-bottom: 1px solid var(--cu-edge); padding-bottom: 4px; }
.c2c-vplayer__more-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.c2c-vplayer__qc-ctrl { display: inline-flex; align-items: center; gap: 4px; margin-right: 4px; font-variant-numeric: tabular-nums; color: var(--cu-ink-soft); }
.c2c-vplayer__qc-ctrl input[type="range"] { width: 64px; height: 14px; accent-color: var(--cu-accent); cursor: pointer; }
.c2c-vplayer__qc-val { min-width: 30px; text-align: right; color: var(--cu-ink); cursor: pointer; }
.c2c-vplayer__guides { position: absolute; inset: 0; pointer-events: none; z-index: 5; }
.c2c-vplayer__guides[hidden] { display: none !important; }
.c2c-vplayer__thumb { position: absolute; bottom: 100%; margin-bottom: 4px; width: 132px; padding: 3px; border-radius: 5px;
  background: var(--cu-ground); border: 1px solid var(--cu-edge-strong); box-shadow: 0 4px 12px rgba(0,0,0,0.35);
  pointer-events: none; display: none; z-index: 6; transform: translateX(-50%); }
.c2c-vplayer__thumb video { display: block; width: 100%; height: auto; border-radius: 3px; background: var(--cu-ground); }
.c2c-vplayer__thumb span { display: block; text-align: center; font-size: 11px; color: var(--cu-ink);
  font-variant-numeric: tabular-nums; margin-top: 2px; }
.c2c-vloader:fullscreen { width: 100vw; height: 100vh; background: var(--cu-ground); padding: 12px 16px;
  box-sizing: border-box; overflow: hidden; display: flex; flex-direction: column; gap: 6px; justify-content: flex-start; }
.c2c-vloader:fullscreen .c2c-vloader__preview { flex: 1 1 0; min-height: 0; width: 100%; max-height: none; }
.c2c-vloader:fullscreen .c2c-ui-stage__viewport { max-height: none; }
.c2c-vloader:fullscreen[data-c2c-fs-hud="min"] .c2c-vloader__info,
.c2c-vloader:fullscreen[data-c2c-fs-hud="min"] .c2c-vloader__summary,
.c2c-vloader:fullscreen[data-c2c-fs-hud="min"] .c2c-vloader__source,
.c2c-vloader:fullscreen[data-c2c-fs-hud="min"] .c2c-ui-status { display: none !important; }
.c2c-vplayer__fs-only { display: none; }
.c2c-vloader:fullscreen .c2c-vplayer__fs-only,
.c2c-cmp:fullscreen .c2c-vplayer__fs-only { display: inline-flex; }
`;
    document.head.appendChild(s);
}

const SVG_NS = "http://www.w3.org/2000/svg";

function svgIcon(name) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("width", "16");
    svg.setAttribute("height", "16");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.5");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    const add = (tag, attrs) => {
        const el = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
        svg.appendChild(el);
    };
    switch (name) {
        case "first":
            add("path", { d: "M3.5 3.5v9" });
            add("polygon", { points: "12.5,3.5 6.5,8 12.5,12.5", fill: "currentColor", stroke: "none" });
            break;
        case "stepBack":
            add("path", { d: "M4.5 4v8" });
            add("polyline", { points: "11.5,4 6.5,8 11.5,12" });
            break;
        case "play":
            add("polygon", { points: "5,3 13,8 5,13", fill: "currentColor", stroke: "none" });
            break;
        case "pause":
            add("rect", { x: "4.5", y: "3.5", width: "2.5", height: "9", rx: "0.7", fill: "currentColor", stroke: "none" });
            add("rect", { x: "9", y: "3.5", width: "2.5", height: "9", rx: "0.7", fill: "currentColor", stroke: "none" });
            break;
        case "stepFwd":
            add("polyline", { points: "4.5,4 9.5,8 4.5,12" });
            add("path", { d: "M11.5 4v8" });
            break;
        case "last":
            add("polygon", { points: "3.5,3.5 9.5,8 3.5,12.5", fill: "currentColor", stroke: "none" });
            add("path", { d: "M12.5 3.5v9" });
            break;
        case "loop":
        case "loopAll":
            add("path", { d: "M3 7.5A4.5 4.5 0 0 1 7.5 3h4" });
            add("polyline", { points: "9.8,1.5 11.8,3 9.8,4.5" });
            add("path", { d: "M13 8.5A4.5 4.5 0 0 1 8.5 13h-4" });
            add("polyline", { points: "6.2,11.5 4.2,13 6.2,14.5" });
            break;
        case "once":
            add("path", { d: "M2.5 8h10" });
            add("polyline", { points: "9.5,5 12.5,8 9.5,11" });
            break;
        case "pingpong":
            add("path", { d: "M3 5.5h10" });
            add("polyline", { points: "10.5,3.5 13,5.5 10.5,7.5" });
            add("path", { d: "M13 10.5H3" });
            add("polyline", { points: "5.5,8.5 3,10.5 5.5,12.5" });
            break;
        case "volOn":
            add("polygon", { points: "2.5,6 5.5,6 9,3 9,13 5.5,10 2.5,10", fill: "currentColor", stroke: "none" });
            add("path", { d: "M11.2 5.5a3.5 3.5 0 0 1 0 5" });
            add("path", { d: "M13 3.8a6 6 0 0 1 0 8.4" });
            break;
        case "volMute":
            add("polygon", { points: "2.5,6 5.5,6 9,3 9,13 5.5,10 2.5,10", fill: "currentColor", stroke: "none" });
            add("path", { d: "M11 6l3.5 4M14.5 6L11 10" });
            break;
        case "fullscreen":
            add("polyline", { points: "2.5,6 2.5,2.5 6,2.5" });
            add("polyline", { points: "10,2.5 13.5,2.5 13.5,6" });
            add("polyline", { points: "13.5,10 13.5,13.5 10,13.5" });
            add("polyline", { points: "6,13.5 2.5,13.5 2.5,10" });
            break;
        case "more":
            add("circle", { cx: "3.5", cy: "8", r: "1.2", fill: "currentColor", stroke: "none" });
            add("circle", { cx: "8", cy: "8", r: "1.2", fill: "currentColor", stroke: "none" });
            add("circle", { cx: "12.5", cy: "8", r: "1.2", fill: "currentColor", stroke: "none" });
            break;
        case "guides":
            add("rect", { x: "2.5", y: "2.5", width: "11", height: "11", rx: "1" });
            add("path", { d: "M6.2 2.5v11M9.8 2.5v11M2.5 6.2h11M2.5 9.8h11" });
            break;
        case "snapshot":
            add("rect", { x: "2", y: "4", width: "12", height: "9", rx: "1.5" });
            add("path", { d: "M5.5 4l1-1.5h3L10.5 4" });
            add("circle", { cx: "8", cy: "8.5", r: "2.2" });
            break;
        case "pip":
            add("rect", { x: "2", y: "3", width: "12", height: "10", rx: "1.2" });
            add("rect", { x: "7.5", y: "7.5", width: "5", height: "4", rx: "0.6", fill: "currentColor", stroke: "none" });
            break;
        case "reset":
            add("path", { d: "M3.5 7.5A4.5 4.5 0 1 1 5 11.2" });
            add("polyline", { points: "3.5,4.2 3.5,7.5 6.8,7.5" });
            break;
        default:
            break;
    }
    return svg;
}

/**
 * Keep a node that hosts the player at least as wide as the player needs (300px with chrome=32).
 */
export function holdPlayerWidth(node, player, chrome = 32) {
    if (!node || !player || node.__c2cPlayerWidth) return;
    node.__c2cPlayerWidth = true;
    const need = () => Math.ceil(player.minWidth() + chrome);
    node.__c2cPlayerNeed = need;
    const orig = node.computeSize;
    node.computeSize = function (...a) {
        const out = orig ? orig.apply(this, a) : [this.size[0], this.size[1]];
        if (Array.isArray(out) || out?.length >= 2) out[0] = Math.max(out[0], need());
        return out;
    };
    const widen = () => {
        const w = need();
        if (node.size?.[0] < w && node.setSize) {
            node.setSize([w, node.size[1]]);
            node.setDirtyCanvas?.(true, true);
        }
    };
    requestAnimationFrame(widen);
    setTimeout(widen, 300);
}

/** A button in the player's style (used by crop, Save Video, Compare Player). */
export function playerButton(text, title, onClick) {
    ensureStyles();
    return btn(text, title, onClick);
}

function btn(text, title, onClick, extraClass = "") {
    const b = document.createElement("button");
    b.type = "button";
    b.className = extraClass ? `c2c-vplayer__btn ${extraClass}` : "c2c-vplayer__btn";
    if (text) b.textContent = text;
    b.title = title;
    b.setAttribute("aria-label", title);
    b.addEventListener("click", (e) => { e.stopPropagation(); onClick(e); });
    return b;
}

function iconBtn(iconName, title, onClick, extraClass = "c2c-vplayer__btn--icon") {
    const b = btn("", title, onClick, extraClass);
    b.appendChild(svgIcon(iconName));
    return b;
}

function setBtnIcon(b, iconName) {
    b.replaceChildren(svgIcon(iconName));
}

function group(...els) {
    const g = document.createElement("div");
    g.className = "c2c-vplayer__group";
    g.append(...els);
    return g;
}

function readUnit() {
    try { return localStorage.getItem(UNIT_KEY) === "time" ? "time" : "frames"; } catch (_e) { return "frames"; }
}

function writeUnit(u) {
    try { localStorage.setItem(UNIT_KEY, u); } catch (_e) { /* ignore */ }
}

function readAudioPrefs() {
    try {
        const v = parseFloat(localStorage.getItem(VOL_KEY));
        const m = localStorage.getItem(MUTE_KEY);
        return {
            vol: Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 1,
            muted: m == null ? true : m === "1",
        };
    } catch (_e) {
        return { vol: 1, muted: true };
    }
}

function writeAudioPrefs(vol, muted) {
    try {
        localStorage.setItem(VOL_KEY, String(vol));
        localStorage.setItem(MUTE_KEY, muted ? "1" : "0");
    } catch (_e) { /* ignore */ }
}

const CHANNEL_MATRICES = {
    RGB: "1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 1 0",
    R: "1 0 0 0 0  1 0 0 0 0  1 0 0 0 0  0 0 0 1 0",
    G: "0 1 0 0 0  0 1 0 0 0  0 1 0 0 0  0 0 0 1 0",
    B: "0 0 1 0 0  0 0 1 0 0  0 0 1 0 0  0 0 0 1 0",
    Y: "0.2126 0.7152 0.0722 0 0  0.2126 0.7152 0.0722 0 0  0.2126 0.7152 0.0722 0 0  0 0 0 1 0",
};

function createVfxFilterSvg() {
    const id = `c2c-vf-${++_vfUid}`;
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("width", "0");
    svg.setAttribute("height", "0");
    svg.style.cssText = "position:absolute;width:0;height:0;overflow:hidden;pointer-events:none;";
    const defs = document.createElementNS(SVG_NS, "defs");
    const filter = document.createElementNS(SVG_NS, "filter");
    filter.setAttribute("id", id);
    filter.setAttribute("color-interpolation-filters", "sRGB");
    const cm = document.createElementNS(SVG_NS, "feColorMatrix");
    cm.setAttribute("type", "matrix");
    cm.setAttribute("values", CHANNEL_MATRICES.RGB);
    const ct = document.createElementNS(SVG_NS, "feComponentTransfer");
    const funcs = [];
    for (const tag of ["feFuncR", "feFuncG", "feFuncB"]) {
        const f = document.createElementNS(SVG_NS, tag);
        f.setAttribute("type", "gamma");
        f.setAttribute("amplitude", "1");
        f.setAttribute("exponent", "1");
        f.setAttribute("offset", "0");
        ct.appendChild(f);
        funcs.push(f);
    }
    filter.append(cm, ct);
    defs.appendChild(filter);
    svg.appendChild(defs);
    return {
        svg,
        id,
        update(ev, gamma, channel) {
            const gain = Math.pow(2, ev);
            const exp = 1 / Math.max(0.1, gamma);
            cm.setAttribute("values", CHANNEL_MATRICES[channel] || CHANNEL_MATRICES.RGB);
            for (const f of funcs) {
                f.setAttribute("amplitude", gain.toFixed(4));
                f.setAttribute("exponent", exp.toFixed(4));
            }
        },
    };
}

function createGuidesOverlay() {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 100 100");
    svg.setAttribute("preserveAspectRatio", "none");
    svg.classList.add("c2c-vplayer__guides");
    svg.hidden = true;
    const mk = (tag, attrs) => {
        const el = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
        svg.appendChild(el);
    };
    for (const p of ["33.333", "66.667"]) {
        mk("line", { x1: p, y1: "0", x2: p, y2: "100", stroke: "rgba(255,255,255,0.28)", "stroke-width": "0.25", "vector-effect": "non-scaling-stroke" });
        mk("line", { x1: "0", y1: p, x2: "100", y2: p, stroke: "rgba(255,255,255,0.28)", "stroke-width": "0.25", "vector-effect": "non-scaling-stroke" });
    }
    mk("rect", { x: "5", y: "5", width: "90", height: "90", fill: "none", stroke: "rgba(255,255,255,0.35)", "stroke-width": "0.3", "stroke-dasharray": "2 2", "vector-effect": "non-scaling-stroke" });
    mk("rect", { x: "10", y: "10", width: "80", height: "80", fill: "none", stroke: "rgba(244,63,94,0.45)", "stroke-width": "0.3", "stroke-dasharray": "1.5 1.5", "vector-effect": "non-scaling-stroke" });
    mk("line", { x1: "48", y1: "50", x2: "52", y2: "50", stroke: "rgba(255,255,255,0.55)", "stroke-width": "0.35", "vector-effect": "non-scaling-stroke" });
    mk("line", { x1: "50", y1: "48", x2: "50", y2: "52", stroke: "rgba(255,255,255,0.55)", "stroke-width": "0.35", "vector-effect": "non-scaling-stroke" });
    return svg;
}

export function attachPlayer(host, video, opts = {}) {
    ensureStyles();
    const verb = opts.verb || "load";
    const root = document.createElement("div");
    root.className = "c2c-vplayer";
    root.tabIndex = 0;
    root.title = "Click to focus. Space play / pause, Left / Right step (Shift: 10), J / K / L shuttle, "
        + "Up / Down speed, Home / End, I / O set in / out, F full screen";

    const audioPrefs = readAudioPrefs();
    const state = {
        frames: 1, fps: 24, step: 1, previewFrames: 1, previewFps: 24, in: 0, out: 0, count: 1, nth: 1,
        loop: "selection", speed: 1, rate: 0, frame: 0, ready: false, cb: 0, revRaf: 0, revLast: 0, revAcc: 0,
        unit: readUnit(),
        vol: audioPrefs.vol, muted: audioPrefs.muted,
        hasAudio: true, audioDuration: 0, audioInfoTitle: "",
        qcOpen: false, qcFsExplicit: false,
        ev: 0, gamma: 1, channel: "RGB", guides: false, fsHudMin: false,
        zoom: 1, tx: 0, ty: 0,
        narrow: 0,
    };

    // ── transport bar ──
    const bar = document.createElement("div");
    bar.className = "c2c-vplayer__bar";
    const bFirst = iconBtn("first", "First frame of selection (Home)", () => { stop(); seek(state.in); });
    bFirst.classList.add("c2c-vplayer__drop-wide");
    const bPrev = iconBtn("stepBack", "Previous frame (Left / , ; Shift+click: 10 frames)", (e) => {
        stop(); seek(state.frame - state.step * (e?.shiftKey ? 10 : 1));
    });
    const bPlay = iconBtn("play", "Play / pause (Space)", () => togglePlay(), "c2c-vplayer__btn--play");
    const bNext = iconBtn("stepFwd", "Next frame (Right / . ; Shift+click: 10 frames)", (e) => {
        stop(); seek(state.frame + state.step * (e?.shiftKey ? 10 : 1));
    });
    const bLast = iconBtn("last", "Last frame of selection (End)", () => { stop(); seek(state.out); });
    bLast.classList.add("c2c-vplayer__drop-wide");

    const bSpeed = btn("1×", "Playback speed (Up / Down). Click: faster; Shift+click: slower", () => {}, "c2c-vplayer__btn--pill c2c-vplayer__drop-wide");
    bSpeed.addEventListener("click", (e) => setSpeed(nextSpeed(state.speed, e.shiftKey ? -1 : 1)), { capture: true });
    bSpeed.addEventListener("contextmenu", (e) => { e.preventDefault(); e.stopPropagation(); setSpeed(nextSpeed(state.speed, -1)); });

    const bLoop = iconBtn("loop", "Loop mode: loop selection, loop all, play once, ping-pong", () => {
        state.loop = nextLoopMode(state.loop);
        syncNativeLoop();
        renderButtons();
    });

    const spacer = document.createElement("div");
    spacer.className = "c2c-vplayer__spacer";

    const audioWrap = document.createElement("div");
    audioWrap.className = "c2c-vplayer__audio c2c-vplayer__drop-sound";
    const bMute = iconBtn("volMute", "Mute / unmute audio (M)", () => toggleMute());
    const volSlider = document.createElement("input");
    volSlider.type = "range";
    volSlider.min = "0";
    volSlider.max = "1";
    volSlider.step = "0.05";
    volSlider.value = String(state.vol);
    volSlider.className = "c2c-vplayer__vol c2c-vplayer__drop-wide";
    volSlider.title = "Audio volume";
    volSlider.setAttribute("aria-label", "Audio volume");
    volSlider.addEventListener("pointerdown", (e) => e.stopPropagation());
    volSlider.addEventListener("input", (e) => {
        e.stopPropagation();
        state.vol = Math.max(0, Math.min(1, parseFloat(volSlider.value) || 0));
        if (state.vol > 0 && state.muted) state.muted = false;
        applyAudio();
    });
    audioWrap.append(bMute, volSlider);

    const noSoundEl = document.createElement("span");
    noSoundEl.className = "c2c-vplayer__nosound c2c-vplayer__drop-sound";
    noSoundEl.textContent = "No sound";
    noSoundEl.hidden = true;

    const bFull = iconBtn("fullscreen", "Full screen (F)", () => toggleFullscreen());
    bFull.classList.add("c2c-vplayer__drop-fs");

    const bMore = iconBtn("more", "More controls: EV, Gamma, Channels, Guides, In/Out, Zoom", () => {
        state.qcOpen = !state.qcOpen;
        if (isFullscreen()) state.qcFsExplicit = true;
        renderQcVisibility();
    });

    bar.append(
        group(bFirst, bPrev, bPlay, bNext, bLast, bSpeed, bLoop),
        spacer,
        audioWrap,
        noSoundEl,
        bFull,
        bMore,
    );

    // ── scrubber (filmstrip + dim curtains + selection + buffered bar + playhead) ──
    const ruler = document.createElement("div");
    ruler.className = "c2c-vplayer__ruler";
    const track = document.createElement("div");
    track.className = "c2c-vplayer__track";
    track.title = `Drag to scrub; drag handles to trim (${verb}); drag center grip or Alt+drag selection to slide range; hover for preview`;

    const trackClip = document.createElement("div");
    trackClip.className = "c2c-vplayer__track-clip";
    const stripCanvas = document.createElement("canvas");
    stripCanvas.className = "c2c-vplayer__strip";
    const dimL = document.createElement("div");
    dimL.className = "c2c-vplayer__dim";
    dimL.style.left = "0%";
    const dimR = document.createElement("div");
    dimR.className = "c2c-vplayer__dim";
    dimR.style.right = "0%";
    const bufLine = document.createElement("div");
    bufLine.className = "c2c-vplayer__buf";
    bufLine.hidden = true;
    trackClip.append(stripCanvas, dimL, dimR, bufLine);

    const sel = document.createElement("div");
    sel.className = "c2c-vplayer__sel";
    const grip = document.createElement("div");
    grip.className = "c2c-vplayer__grip";
    grip.title = "Drag to slide the entire In–Out range preserving exact frame count";
    grip.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
    grip.hidden = true;
    sel.appendChild(grip);
    const hIn = document.createElement("div");
    hIn.className = "c2c-vplayer__handle";
    hIn.title = opts.inTitle || "First frame to load (skip_first_frames)";
    const hOut = document.createElement("div");
    hOut.className = "c2c-vplayer__handle";
    hOut.title = opts.outTitle || "Last frame to load (sets frame_load_cap)";
    const head = document.createElement("div");
    head.className = "c2c-vplayer__head";
    const hoverLine = document.createElement("div");
    hoverLine.className = "c2c-vplayer__hover";
    track.append(trackClip, sel, hIn, hOut, hoverLine, head);

    const waveEl = document.createElement("div");
    waveEl.className = "c2c-vplayer__wave";
    waveEl.hidden = true;
    waveEl.title = "Audio waveform (drag to scrub)";

    const thumb = document.createElement("div");
    thumb.className = "c2c-vplayer__thumb";
    const thumbLabel = document.createElement("span");
    thumb.append(thumbLabel);

    const labels = document.createElement("div");
    labels.className = "c2c-vplayer__labels";
    const frameLabel = document.createElement("span");
    frameLabel.className = "c2c-vplayer__frame";
    frameLabel.title = "Click to type a frame number or timecode (hh:mm:ss:ff)";

    const lSel = document.createElement("span");
    lSel.className = "c2c-vplayer__sel-wrap";
    const lIn = document.createElement("span");
    lIn.className = "c2c-vplayer__sel-edit";
    lIn.title = "Click to type exact In frame or timecode";
    const lSepDot = document.createElement("span");
    lSepDot.textContent = "·";
    const lOut = document.createElement("span");
    lOut.className = "c2c-vplayer__sel-edit";
    lOut.title = "Click to type exact Out frame or timecode";
    const lSpan = document.createElement("span");
    lSel.append(lIn, lSepDot, lOut, lSpan);
    labels.append(frameLabel, lSel);

    // ── Docked "More ⋯" Panel (below labels — never covers picture) ──
    const morePanel = document.createElement("div");
    morePanel.className = "c2c-vplayer__more";
    morePanel.hidden = true;
    const vfFilter = createVfxFilterSvg();
    root.appendChild(vfFilter.svg);

    const viewportEl = opts.viewportEl || null;
    const previewWrap = opts.previewWrap || viewportEl?.parentElement || null;
    const abView = opts.abView || null;
    const filterTarget = opts.filterTarget || abView?.wrap || video || null;
    const guidesEl = viewportEl ? createGuidesOverlay() : null;
    if (guidesEl && viewportEl) viewportEl.appendChild(guidesEl);

    const moreHead = document.createElement("div");
    moreHead.className = "c2c-vplayer__more-head";
    const moreNote = document.createElement("span");
    moreNote.textContent = "Preview only — never changes node output";
    const bResetView = btn("Reset", "Reset zoom, exposure, gamma, channel and guides (0)", () => resetView());
    bResetView.prepend(svgIcon("reset"));
    moreHead.append(moreNote, bResetView);

    const evWrap = document.createElement("label");
    evWrap.className = "c2c-vplayer__qc-ctrl";
    evWrap.title = "Preview Exposure (EV). Double-click slider or value to reset to 0.0";
    const evSlider = document.createElement("input");
    evSlider.type = "range"; evSlider.min = "-3"; evSlider.max = "3"; evSlider.step = "0.1"; evSlider.value = "0";
    const evVal = document.createElement("span");
    evVal.className = "c2c-vplayer__qc-val"; evVal.textContent = "0.0";
    evWrap.append("EV", evSlider, evVal);

    const gamWrap = document.createElement("label");
    gamWrap.className = "c2c-vplayer__qc-ctrl";
    gamWrap.title = "Preview Gamma. Double-click slider or value to reset to 1.00";
    const gamSlider = document.createElement("input");
    gamSlider.type = "range"; gamSlider.min = "0.4"; gamSlider.max = "2.5"; gamSlider.step = "0.05"; gamSlider.value = "1";
    const gamVal = document.createElement("span");
    gamVal.className = "c2c-vplayer__qc-val"; gamVal.textContent = "1.00";
    gamWrap.append("γ", gamSlider, gamVal);

    const chGroup = group();
    const chBtns = {};
    for (const ch of ["RGB", "R", "G", "B", "Y"]) {
        const cb = btn(ch, ch === "Y" ? "Luminance (Rec.709 Y)" : `${ch} channel view`, () => {
            state.channel = ch;
            applyVfxFilter();
            renderQcButtons();
        });
        chBtns[ch] = cb;
        chGroup.appendChild(cb);
    }

    const bIn = btn("In", `Set first frame to ${verb} here (I)`, () => setIn(state.frame));
    const bOut = btn("Out", `Set last frame to ${verb} here (O)`, () => setOut(state.frame));
    const bAll = btn("All", "Select whole clip", () => { state.in = 0; state.out = state.frames - 1; commit(); });

    const bZoomOut = btn("−", "Zoom out", () => zoomBy(1 / 1.25));
    const bZoomPct = btn("100%", "Reset zoom to Fit (0)", () => resetZoom());
    const bZoomIn = btn("+", "Zoom in", () => zoomBy(1.25));
    const bOneToOne = btn("1:1", "One source pixel per screen pixel", () => zoomOneToOne());

    const bGuides = iconBtn("guides", "Safe guides & rule of thirds (G)", () => {
        state.guides = !state.guides;
        if (guidesEl) guidesEl.hidden = !state.guides;
        renderQcButtons();
    }, "");
    const bSnap = iconBtn("snapshot", "Save current decoded frame as PNG", () => snapshotFrame(), "");
    const bPip = iconBtn("pip", "Picture-in-Picture pop-out window", () => togglePip(), "");
    if (typeof document === "undefined" || !document.pictureInPictureEnabled) bPip.hidden = true;
    const bUnit = btn("Frames", "Toggle frames / timecode on ruler and labels", () => {
        state.unit = state.unit === "time" ? "frames" : "time";
        writeUnit(state.unit);
        renderButtons(); renderRuler(); renderSelection(); renderFrame();
    });
    const bHud = btn("HUD", "Toggle minimal HUD in fullscreen (H)", () => toggleFsHud());
    bHud.classList.add("c2c-vplayer__fs-only");

    // Overflow row (shown when narrow drops controls from main bar)
    const overflowRow = document.createElement("div");
    overflowRow.className = "c2c-vplayer__more-row";
    overflowRow.hidden = true;
    const bFullMore = btn("Fullscreen", "Full screen (F)", () => toggleFullscreen());
    const bMuteMore = btn("Mute", "Mute / unmute audio (M)", () => toggleMute());
    const volSliderMore = document.createElement("input");
    volSliderMore.type = "range"; volSliderMore.min = "0"; volSliderMore.max = "1"; volSliderMore.step = "0.05";
    volSliderMore.value = String(state.vol);
    volSliderMore.className = "c2c-vplayer__vol";
    volSliderMore.title = "Audio volume";
    volSliderMore.addEventListener("pointerdown", (e) => e.stopPropagation());
    volSliderMore.addEventListener("input", (e) => {
        e.stopPropagation();
        state.vol = Math.max(0, Math.min(1, parseFloat(volSliderMore.value) || 0));
        if (state.vol > 0 && state.muted) state.muted = false;
        applyAudio();
    });
    const bSpeedMore = btn("1×", "Playback speed", (e) => setSpeed(nextSpeed(state.speed, e.shiftKey ? -1 : 1)));
    overflowRow.append(bFullMore, bMuteMore, volSliderMore, bSpeedMore);

    for (const sl of [evSlider, gamSlider]) sl.addEventListener("pointerdown", (e) => e.stopPropagation());
    const resetEv = (e) => { e.stopPropagation(); state.ev = 0; evSlider.value = "0"; applyVfxFilter(); renderQcButtons(); };
    const resetGam = (e) => { e.stopPropagation(); state.gamma = 1; gamSlider.value = "1"; applyVfxFilter(); renderQcButtons(); };
    evSlider.addEventListener("input", (e) => { e.stopPropagation(); state.ev = parseFloat(evSlider.value) || 0; applyVfxFilter(); renderQcButtons(); });
    evSlider.addEventListener("dblclick", resetEv);
    evVal.addEventListener("dblclick", resetEv);
    gamSlider.addEventListener("input", (e) => { e.stopPropagation(); state.gamma = parseFloat(gamSlider.value) || 1; applyVfxFilter(); renderQcButtons(); });
    gamSlider.addEventListener("dblclick", resetGam);
    gamVal.addEventListener("dblclick", resetGam);

    const rowGrade = document.createElement("div");
    rowGrade.className = "c2c-vplayer__more-row";
    rowGrade.append(evWrap, gamWrap, chGroup);

    const rowTools = document.createElement("div");
    rowTools.className = "c2c-vplayer__more-row";
    rowTools.append(group(bIn, bOut, bAll), group(bZoomOut, bZoomPct, bZoomIn, bOneToOne), group(bGuides, bSnap, bPip, bUnit, bHud));

    morePanel.append(moreHead, rowGrade, rowTools, overflowRow);

    root.append(bar, track, waveEl, ruler, labels, morePanel, thumb);
    host.appendChild(root);

    let editingFrame = false;
    let editingIn = false;
    let editingOut = false;
    const pct = (f) => (state.frames > 1 ? (f / (state.frames - 1)) * 100 : 0);
    const clamp = (f) => Math.max(0, Math.min(state.frames - 1, Math.round(f)));
    const fmtFrame = (f) => (state.unit === "time" ? timecode(f, state.fps) : fmtNum(f));
    const isFullscreen = () => {
        const t = opts.fullscreenTarget || host;
        return typeof document !== "undefined" && document.fullscreenElement === t;
    };

    function applyAudio() {
        const isMuted = !state.hasAudio || state.muted || state.vol <= 0.001;
        if (video) {
            video.volume = state.vol;
            video.muted = isMuted;
        }
        volSlider.value = String(state.vol);
        volSliderMore.value = String(state.vol);
        volSlider.dataset.c2cMuted = isMuted ? "1" : "0";
        volSliderMore.dataset.c2cMuted = isMuted ? "1" : "0";
        writeAudioPrefs(state.vol, state.muted);
        renderButtons();
    }
    function toggleMute() {
        if (!state.hasAudio) return;
        state.muted = !state.muted;
        if (!state.muted && state.vol <= 0.01) state.vol = 0.8;
        applyAudio();
    }
    function setAudioInfo({ hasAudio = true, duration = 0, sampleRate = 0, channels = 0 } = {}) {
        const longSilent = Boolean(hasAudio && duration > 600);
        state.hasAudio = Boolean(hasAudio && !longSilent);
        state.audioDuration = duration || 0;
        if (!hasAudio) {
            noSoundEl.textContent = "No sound";
            noSoundEl.title = "This clip has no audio track";
        } else if (longSilent) {
            noSoundEl.textContent = "No sound";
            noSoundEl.title = "Clips longer than 10 minutes have a silent preview (the node's AUDIO output still loads the full track)";
        } else {
            const info = [sampleRate ? `${sampleRate} Hz` : "", channels ? `${channels}ch` : ""].filter(Boolean).join(", ");
            state.audioInfoTitle = info ? `Mute / unmute audio (M) — ${info}` : "Mute / unmute audio (M)";
            bMute.title = state.audioInfoTitle;
        }
        audioWrap.hidden = !state.hasAudio;
        noSoundEl.hidden = state.hasAudio;
        bMuteMore.hidden = !state.hasAudio;
        volSliderMore.hidden = !state.hasAudio;
        if (!state.hasAudio) waveEl.hidden = true;
        applyAudio();
    }

    function applyVfxFilter() {
        if (!filterTarget) return;
        const neutral = Math.abs(state.ev) < 0.001 && Math.abs(state.gamma - 1) < 0.001 && state.channel === "RGB";
        if (neutral) {
            filterTarget.style.filter = "";
        } else {
            vfFilter.update(state.ev, state.gamma, state.channel);
            filterTarget.style.filter = `url(#${vfFilter.id})`;
        }
    }

    function applyLocalZoom() {
        if (!video || abView) return;
        const z = state.zoom;
        video.style.transformOrigin = "0 0";
        video.style.transform = z > 1.001 ? `translate(${state.tx}px, ${state.ty}px) scale(${z})` : "";
        previewWrap?.toggleAttribute?.("data-c2c-zoomed", z > 1.001);
        syncZoomLabel(z);
    }
    function syncZoomLabel(z) {
        const v = Number(z) || 1;
        state.zoom = v;
        bZoomPct.textContent = `${Math.round(v * 100)}%`;
        bZoomPct.setAttribute("aria-pressed", String(v > 1.001));
    }
    function setZoom(z, cx, cy) {
        if (abView) { abView.setZoom?.(z); syncZoomLabel(abView.state?.zoom ?? z); return; }
        if (!video || !viewportEl) return;
        if (viewportEl.querySelector?.(".c2c-vcrop--edit")) return;
        const nz = Math.max(1, Math.min(16, Number(z) || 1));
        if (nz <= 1.001) { resetZoom(); return; }
        const r = viewportEl.getBoundingClientRect();
        const px = cx != null ? cx : (r.width || 1) / 2;
        const py = cy != null ? cy : (r.height || 1) / 2;
        const ratio = nz / (state.zoom || 1);
        state.tx = px - (px - state.tx) * ratio;
        state.ty = py - (py - state.ty) * ratio;
        state.zoom = nz;
        applyLocalZoom();
    }
    function zoomBy(factor) {
        if (abView) { abView.zoomBy?.(factor); syncZoomLabel(abView.state?.zoom ?? 1); return; }
        setZoom((state.zoom || 1) * factor);
    }
    function resetZoom() {
        if (abView) { abView.fit?.(); syncZoomLabel(1); return; }
        state.zoom = 1; state.tx = 0; state.ty = 0;
        applyLocalZoom();
    }
    function zoomOneToOne() {
        if (abView) { abView.oneToOne?.(); syncZoomLabel(abView.state?.zoom ?? 1); return; }
        if (!video?.videoWidth || !viewportEl) return;
        const r = viewportEl.getBoundingClientRect();
        const s = Math.min(r.width / video.videoWidth, r.height / (video.videoHeight || 1));
        if (!(s > 0)) return;
        const nz = Math.max(1, Math.min(16, 1 / s));
        state.zoom = 1; state.tx = 0; state.ty = 0;
        setZoom(nz);
    }
    function snapshotFrame() {
        if (!video?.videoWidth) return;
        try {
            const c = document.createElement("canvas");
            c.width = video.videoWidth;
            c.height = video.videoHeight;
            const ctx = c.getContext("2d");
            ctx.drawImage(video, 0, 0, c.width, c.height);
            const a = document.createElement("a");
            a.download = `frame_${String(state.frame).padStart(5, "0")}.png`;
            a.href = c.toDataURL("image/png");
            a.click();
        } catch (_e) { /* tainted or unavailable */ }
    }
    async function togglePip() {
        if (!video || !document.pictureInPictureEnabled) return;
        try {
            if (document.pictureInPictureElement === video) await document.exitPictureInPicture();
            else await video.requestPictureInPicture();
        } catch (_e) { /* user gesture / policy */ }
    }
    function toggleFsHud() {
        const t = opts.fullscreenTarget || host;
        if (!t) return;
        state.fsHudMin = !state.fsHudMin;
        if (state.fsHudMin) t.setAttribute("data-c2c-fs-hud", "min");
        else t.removeAttribute("data-c2c-fs-hud");
        renderQcButtons();
        requestAnimationFrame(renderRuler);
    }
    function resetView() {
        resetZoom();
        state.ev = 0; evSlider.value = "0";
        state.gamma = 1; gamSlider.value = "1";
        state.channel = "RGB";
        state.guides = false;
        if (guidesEl) guidesEl.hidden = true;
        applyVfxFilter();
        renderQcButtons();
    }
    function renderQcButtons() {
        evVal.textContent = `${state.ev >= 0 ? "+" : ""}${state.ev.toFixed(1)}`;
        gamVal.textContent = state.gamma.toFixed(2);
        for (const [ch, b] of Object.entries(chBtns)) b.setAttribute("aria-pressed", String(state.channel === ch));
        bGuides.setAttribute("aria-pressed", String(state.guides));
        bHud.setAttribute("aria-pressed", String(state.fsHudMin));
        const active = Math.abs(state.ev) >= 0.001 || Math.abs(state.gamma - 1) >= 0.001 || state.channel !== "RGB" || state.guides || state.zoom > 1.001;
        bMore.setAttribute("aria-pressed", String(state.qcOpen));
        bMore.classList.toggle("c2c-vplayer__btn--dot", active);
    }
    function renderQcVisibility() {
        const show = isFullscreen() ? (state.qcFsExplicit ? state.qcOpen : true) : state.qcOpen;
        morePanel.hidden = !show;
        renderQcButtons();
        try { opts.onLayoutChange?.(); } catch (_e) { /* ignore */ }
    }

    function renderButtons() {
        bSpeed.textContent = `${state.speed}×`;
        bSpeedMore.textContent = `Speed ${state.speed}×`;
        const loopIcon = state.loop === "clip" ? "loopAll" : state.loop === "once" ? "once" : state.loop === "pingpong" ? "pingpong" : "loop";
        setBtnIcon(bLoop, loopIcon);
        bLoop.title = `Loop: ${LOOP_LABELS[state.loop]} (click to cycle)`;
        bLoop.setAttribute("aria-pressed", String(state.loop !== "once"));
        bUnit.textContent = state.unit === "time" ? "Units: TC" : "Units: Frames";
        setBtnIcon(bPlay, state.rate > 0 ? "pause" : "play");
        const isMuted = !state.hasAudio || state.muted || state.vol <= 0.001;
        setBtnIcon(bMute, isMuted ? "volMute" : "volOn");
        bMute.setAttribute("aria-pressed", String(!isMuted));
        bMuteMore.textContent = isMuted ? "Unmute" : "Mute";
        bMuteMore.setAttribute("aria-pressed", String(!isMuted));
        renderQcButtons();
    }

    function renderSelection() {
        const leftPct = pct(state.in);
        const rightPct = pct(state.out);
        sel.style.left = `${leftPct}%`;
        sel.style.width = `${Math.max(0.4, rightPct - leftPct)}%`;
        dimL.style.width = `${leftPct}%`;
        dimR.style.width = `${Math.max(0, 100 - rightPct)}%`;
        grip.hidden = !(state.frames > 1 && (state.out - state.in) < (state.frames - 1));
        hIn.style.left = `${leftPct}%`;
        hOut.style.left = `${rightPct}%`;
        if (!editingIn) lIn.textContent = `in ${fmtFrame(state.in)}`;
        if (!editingOut) lOut.textContent = `out ${fmtFrame(state.out)}`;
        const selFrames = Math.max(1, state.out - state.in + 1);
        const extra = (state.nth > 1 || (verb === "write" && selFrames < state.frames))
            ? ` · ${fmtNum(state.count)} ${verb}`
            : "";
        lSpan.textContent = state.narrow > 0
            ? `· ${fmtNum(selFrames)}f`
            : `· ${fmtNum(selFrames)}f · ${formatSeconds(selFrames / state.fps)}${extra}`;
        if (state.unit === "time") {
            const a = state.in / state.fps, b = state.out / state.fps;
            lSel.title = `${trimReadout(state.in, state.out, state.fps)} (${formatSeconds(a)} – ${formatSeconds(b)})`;
        } else {
            lSel.title = `${trimReadout(state.in, state.out, state.fps)} (of ${fmtNum(state.frames)})`;
        }
    }

    function renderFrame() {
        head.style.left = `${pct(state.frame)}%`;
        if (!editingFrame) {
            const tc = timecode(state.frame, state.fps);
            const sub = state.step > 1 ? ` · 1/${state.step}` : "";
            if (state.narrow > 0) {
                frameLabel.textContent = `f ${fmtNum(state.frame)}/${fmtNum(state.frames - 1)}`;
            } else {
                frameLabel.textContent = state.unit === "time"
                    ? `${tc} · f ${fmtNum(state.frame)}/${fmtNum(state.frames - 1)}${sub}`
                    : `f ${fmtNum(state.frame)}/${fmtNum(state.frames - 1)} · ${tc}${sub}`;
            }
            frameLabel.title = `Frame ${fmtNum(state.frame)} of ${fmtNum(state.frames - 1)} (${tc}) — click to jump`;
        }
    }

    // ── Filmstrip & Waveform rendering ──
    let stripMeta = null;
    let stripImg = null;
    let mediaAbort = null;

    function drawStrip() {
        if (!stripMeta || !stripImg || !stripImg.complete || !(stripImg.naturalWidth > 0)) return;
        const w = Math.max(1, track.clientWidth);
        const h = Math.max(1, track.clientHeight);
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const cw = Math.round(w * dpr);
        const ch = Math.round(h * dpr);
        if (stripCanvas.width !== cw || stripCanvas.height !== ch) {
            stripCanvas.width = cw;
            stripCanvas.height = ch;
        }
        const ctx = stripCanvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        const cols = Math.max(1, stripMeta.columns || 1);
        const tw = Math.max(1, stripMeta.tile_w || Math.floor(stripImg.naturalWidth / cols));
        const th = Math.max(1, stripMeta.tile_h || stripImg.naturalHeight);
        const tileAspect = tw / th;
        const slotW = Math.max(12, h * tileAspect);
        const slots = Math.max(1, Math.ceil(w / slotW));
        const actualSlotW = w / slots;
        for (let i = 0; i < slots; i++) {
            const col = cols > 1 ? Math.round((i * (cols - 1)) / Math.max(1, slots - 1)) : 0;
            ctx.drawImage(stripImg, col * tw, 0, tw, th, i * actualSlotW, 0, actualSlotW + 0.5, h);
        }
    }

    function renderWaveform(data) {
        waveEl.replaceChildren();
        if (!data || !data.has_audio || !Array.isArray(data.peaks) || !data.peaks.length) {
            waveEl.hidden = true;
            return;
        }
        let maxPeak = 0;
        for (let i = 0; i < data.peaks.length; i++) {
            const p = data.peaks[i];
            maxPeak = Math.max(maxPeak, Math.abs(Number(p?.[0]) || 0), Math.abs(Number(p?.[1]) || 0));
        }
        if (maxPeak < 0.001) {
            waveEl.textContent = "Silent track";
            waveEl.hidden = false;
            return;
        }
        const svg = document.createElementNS(SVG_NS, "svg");
        svg.setAttribute("viewBox", `0 0 ${data.peaks.length} 20`);
        svg.setAttribute("preserveAspectRatio", "none");
        let d = "";
        for (let i = 0; i < data.peaks.length; i++) {
            const p = data.peaks[i];
            const lo = Math.max(-1, Math.min(1, Number(p?.[0]) || 0));
            const hi = Math.max(-1, Math.min(1, Number(p?.[1]) || 0));
            const yTop = (1 - hi) * 10;
            const yBot = (1 - lo) * 10;
            const h = Math.max(0.6, yBot - yTop);
            d += `M${i} ${yTop.toFixed(2)}v${h.toFixed(2)}h1v-${h.toFixed(2)}z`;
        }
        const path = document.createElementNS(SVG_NS, "path");
        path.setAttribute("d", d);
        path.setAttribute("fill", "var(--cu-ink-soft)");
        path.setAttribute("opacity", "0.7");
        svg.appendChild(path);
        waveEl.appendChild(svg);
        waveEl.hidden = false;
    }

    async function setMediaSources({ filmstripUrl = null, waveformUrl = null } = {}) {
        if (mediaAbort) mediaAbort.abort();
        mediaAbort = new AbortController();
        const sig = mediaAbort.signal;
        if (!filmstripUrl) {
            stripMeta = null;
            stripImg = null;
            track.removeAttribute("data-has-strip");
            const ctx = stripCanvas.getContext("2d");
            ctx?.clearRect(0, 0, stripCanvas.width, stripCanvas.height);
        } else {
            try {
                const r = await fetch(filmstripUrl, { signal: sig });
                if (r.ok) {
                    const meta = await r.json();
                    if (!sig.aborted && meta?.image) {
                        const img = new Image();
                        img.onload = () => {
                            if (sig.aborted) return;
                            stripMeta = meta;
                            stripImg = img;
                            track.setAttribute("data-has-strip", "1");
                            drawStrip();
                            try { opts.onLayoutChange?.(); } catch (_e) { /* ignore */ }
                        };
                        img.src = meta.image;
                    }
                }
            } catch (_e) { /* aborted or unavailable */ }
        }
        if (!waveformUrl) {
            waveEl.hidden = true;
            waveEl.replaceChildren();
        } else {
            try {
                const r = await fetch(waveformUrl, { signal: sig });
                if (r.ok) {
                    const wdata = await r.json();
                    if (!sig.aborted) {
                        renderWaveform(wdata);
                        try { opts.onLayoutChange?.(); } catch (_e) { /* ignore */ }
                    }
                }
            } catch (_e) { /* aborted or unavailable */ }
        }
    }

    function updateBuffered() {
        if (!video || !video.duration || !Number.isFinite(video.duration) || !video.buffered?.length) {
            bufLine.hidden = true;
            return;
        }
        let end = 0;
        for (let i = 0; i < video.buffered.length; i++) {
            end = Math.max(end, video.buffered.end(i));
        }
        const ratio = Math.max(0, Math.min(1, end / video.duration));
        if (ratio >= 0.995) {
            bufLine.hidden = true;
        } else {
            bufLine.hidden = false;
            bufLine.style.width = `${Math.round(ratio * 100)}%`;
            bufLine.title = `Buffered in browser (${Math.round(ratio * 100)}%)`;
        }
    }

    let rulerWidth = 0;
    let lastRootW = 0;
    function renderRuler() {
        const w = track.clientWidth;
        rulerWidth = w;
        ruler.replaceChildren();
        if (!w || state.frames < 2) return;
        const frag = document.createDocumentFragment();
        let lastLabelRight = -Infinity;
        for (const t of rulerTicks(state.frames, state.fps, w, state.unit)) {
            const x = pct(t.frame);
            const tick = document.createElement("div");
            tick.className = `c2c-vplayer__tick c2c-vplayer__tick--${t.major ? "major" : "minor"}`;
            tick.style.left = `${x}%`;
            frag.appendChild(tick);
            if (t.major && t.label) {
                const px = (x / 100) * w;
                if (px - lastLabelRight < 8 || px > w - 12) continue;
                const lab = document.createElement("span");
                lab.className = "c2c-vplayer__tick-label";
                lab.style.left = `${x}%`;
                if (px < 1) lab.style.transform = "none";
                lab.textContent = t.label;
                frag.appendChild(lab);
                lastLabelRight = px + t.label.length * 3.2;
            }
        }
        ruler.appendChild(frag);
    }

    function updateResponsive() {
        const w = root.clientWidth || 0;
        if (!w || Math.abs(w - lastRootW) < 2) return;
        lastRootW = w;
        const tier = w < 235 ? 3 : w < 268 ? 2 : w < 360 ? 1 : 0;
        if (tier !== state.narrow) {
            state.narrow = tier;
            root.dataset.c2cNarrow = String(tier);
            overflowRow.hidden = tier === 0;
            bFullMore.hidden = tier < 2;
            bSpeedMore.hidden = tier < 1;
            renderFrame();
            renderSelection();
        }
        if (Math.abs(track.clientWidth - rulerWidth) > 2) {
            renderRuler();
            drawStrip();
        }
    }
    const ro = typeof ResizeObserver === "function"
        ? new ResizeObserver(() => updateResponsive())
        : null;
    ro?.observe(root);
    ro?.observe(track);

    // ── video <-> frame mapping ──
    const frameAt = (t) => clamp(Math.floor(t * state.previewFps + 1e-3) * state.step);
    const timeOf = (f) => {
        const c = clamp(f);
        if (c <= 0) return 0;
        return (Math.round(c / state.step) + 0.08) / state.previewFps;
    };

    function syncNativeLoop() {
        if (!video) return;
        const fullForward = state.rate > 0 && (
            state.loop === "clip"
            || (state.loop === "selection" && state.in <= 0 && state.out >= state.frames - 1)
        );
        video.loop = fullForward;
    }

    function seek(f) {
        state.frame = clamp(f);
        renderFrame();
        if (video && state.ready) {
            try { video.currentTime = Math.max(0, timeOf(state.frame)); } catch (_e) { /* not seekable yet */ }
        }
    }

    function onFrameCallback() {
        state.cb = 0;
        if (!(state.rate > 0) || !video) return;
        const f = frameAt(video.currentTime);
        if (video.loop) {
            state.frame = f;
            renderFrame();
            schedule();
            return;
        }
        if (state.loop === "selection") {
            const outEnd = (Math.round(state.out / state.step) + 0.92) / state.previewFps;
            if (f > state.out || video.currentTime >= outEnd) {
                seek(state.in);
                schedule();
                return;
            }
        }
        const r = loopStep({ frame: f, dir: 1, mode: state.loop, inF: state.in, outF: state.out, frames: state.frames });
        if (r.stop) { stop(); seek(r.frame); return; }
        if (r.dir < 0) { playAt(-Math.abs(state.rate), r.frame); return; }
        if (r.frame !== f) { seek(r.frame); } else { state.frame = f; renderFrame(); }
        schedule();
    }

    function schedule() {
        if (!video || state.cb) return;
        state.cb = typeof video.requestVideoFrameCallback === "function"
            ? video.requestVideoFrameCallback(onFrameCallback)
            : requestAnimationFrame(onFrameCallback);
    }

    function cancelSchedule() {
        if (!state.cb) return;
        if (video?.cancelVideoFrameCallback && typeof video.requestVideoFrameCallback === "function") {
            video.cancelVideoFrameCallback(state.cb);
        } else {
            cancelAnimationFrame(state.cb);
        }
        state.cb = 0;
    }

    let seekBusy = false;
    let seekSince = 0;
    function reverseTick(now) {
        state.revRaf = 0;
        if (!(state.rate < 0)) return;
        const dt = state.revLast ? Math.min(0.25, (now - state.revLast) / 1000) : 0;
        state.revLast = now;
        state.revAcc += dt * state.fps * Math.abs(state.rate);
        if (seekBusy && now - seekSince > 500) seekBusy = false;
        const stepFrames = Math.floor(state.revAcc / state.step) * state.step;
        if (stepFrames >= state.step && !seekBusy) {
            state.revAcc -= stepFrames;
            const target = state.frame - stepFrames;
            const r = loopStep({ frame: target, dir: -1, mode: state.loop, inF: state.in, outF: state.out, frames: state.frames });
            if (r.stop) { stop(); seek(r.frame); return; }
            if (r.dir > 0) { seek(r.frame); playAt(Math.abs(state.rate)); return; }
            seekBusy = true;
            seekSince = now;
            seek(r.frame);
        }
        state.revRaf = requestAnimationFrame(reverseTick);
    }

    async function playAt(rate, fromFrame = null) {
        if (!video || !state.ready) return;
        if (rate === state.rate && fromFrame == null) { stop(); return; }
        cancelSchedule();
        if (state.revRaf) { cancelAnimationFrame(state.revRaf); state.revRaf = 0; }
        state.rate = rate;
        syncNativeLoop();
        if (fromFrame != null) seek(fromFrame);
        if (rate > 0) {
            const r = loopStep({ frame: state.frame, dir: 1, mode: state.loop, inF: state.in, outF: state.out, frames: state.frames });
            if (state.loop !== "clip" && state.loop !== "once" && (state.frame >= state.out || state.frame < state.in)) seek(state.in);
            else if (r.frame !== state.frame) seek(r.frame);
            video.playbackRate = Math.abs(rate);
            try { await video.play(); } catch (_e) { /* autoplay policy */ }
            schedule();
        } else if (rate < 0) {
            if (!video.paused) video.pause();
            if ((state.loop === "selection" || state.loop === "pingpong") && (state.frame <= state.in || state.frame > state.out)) {
                seek(state.out);
            }
            state.revLast = 0;
            state.revAcc = 0;
            state.revRaf = requestAnimationFrame(reverseTick);
        } else if (!video.paused) {
            video.pause();
        }
        renderButtons();
    }

    function stop() {
        cancelSchedule();
        if (state.revRaf) { cancelAnimationFrame(state.revRaf); state.revRaf = 0; }
        const wasPlaying = state.rate !== 0;
        state.rate = 0;
        syncNativeLoop();
        if (video && !video.paused) video.pause();
        if (wasPlaying) renderButtons();
    }

    function togglePlay() {
        if (state.rate !== 0) stop();
        else playAt(state.speed);
    }

    function setSpeed(s) {
        state.speed = s;
        if (state.rate !== 0) {
            state.rate = Math.sign(state.rate) * s;
            if (state.rate > 0 && video) video.playbackRate = s;
        }
        renderButtons();
    }

    function setIn(f) {
        state.in = clamp(f);
        if (state.out < state.in) state.out = state.in;
        commit();
    }

    function setOut(f) {
        state.out = clamp(f);
        if (state.in > state.out) state.in = state.out;
        commit();
    }

    function commit() {
        syncNativeLoop();
        renderSelection();
        try { opts.onSelect?.(state.in, state.out); } catch (_e) { /* ignore */ }
    }

    function toggleFullscreen() {
        const target = opts.fullscreenTarget || host;
        try {
            if (document.fullscreenElement) document.exitFullscreen();
            else target.requestFullscreen?.().then(() => root.focus({ preventScroll: true })).catch(() => {});
        } catch (_e) { /* ignore */ }
    }
    const onFsChange = () => {
        const fs = isFullscreen();
        if (!fs) {
            state.qcFsExplicit = false;
            if (state.fsHudMin) {
                state.fsHudMin = false;
                (opts.fullscreenTarget || host)?.removeAttribute?.("data-c2c-fs-hud");
            }
        }
        renderQcVisibility();
        requestAnimationFrame(() => { renderRuler(); drawStrip(); });
    };
    document.addEventListener("fullscreenchange", onFsChange);

    // ── inline numeric/timecode editor ──
    function openFrameEditor(el, initialVal, ariaLabel, setFlag, onApply) {
        stop();
        const input = document.createElement("input");
        input.className = "c2c-vplayer__frame-input";
        input.value = String(initialVal);
        input.setAttribute("aria-label", ariaLabel);
        let finished = false;
        const finish = (go) => {
            if (finished) return;
            finished = true;
            if (go) {
                const f = parseFrameInput(input.value, state.fps);
                if (f != null) onApply(f);
            }
            setFlag(false);
            input.replaceWith(el);
            renderSelection();
            renderFrame();
            root.focus({ preventScroll: true });
        };
        input.addEventListener("keydown", (ev) => {
            ev.stopPropagation();
            if (ev.key === "Enter") finish(true);
            else if (ev.key === "Escape") finish(false);
        });
        input.addEventListener("blur", () => finish(true));
        setFlag(true);
        el.replaceWith(input);
        input.focus();
        input.select();
    }
    frameLabel.addEventListener("click", (e) => {
        e.stopPropagation();
        openFrameEditor(frameLabel, state.frame, "Go to frame or timecode", (v) => { editingFrame = v; }, (f) => seek(f));
    });
    lIn.addEventListener("click", (e) => {
        e.stopPropagation();
        openFrameEditor(lIn, state.in, "Set In frame or timecode", (v) => { editingIn = v; }, (f) => { setIn(f); seek(state.in); });
    });
    lOut.addEventListener("click", (e) => {
        e.stopPropagation();
        openFrameEditor(lOut, state.out, "Set Out frame or timecode", (v) => { editingOut = v; }, (f) => { setOut(f); seek(state.out); });
    });

    // ── hover thumbnail ──
    let thumbVideo = null;
    let thumbBusy = false;
    let thumbPending = null;
    let thumbRelease = 0;
    const thumbTimeOf = (f) => timeOf(f);
    function thumbSeek(f) {
        if (!video?.currentSrc) return;
        if (!thumbVideo) {
            thumbVideo = document.createElement("video");
            thumbVideo.muted = true;
            thumbVideo.playsInline = true;
            thumbVideo.preload = "auto";
            thumbVideo.addEventListener("seeked", () => {
                thumbBusy = false;
                if (thumbPending != null) { const p = thumbPending; thumbPending = null; thumbSeek(p); }
            });
            thumbVideo.addEventListener("error", () => { thumbBusy = false; });
            thumb.prepend(thumbVideo);
        }
        if (thumbVideo.getAttribute("src") !== video.currentSrc) {
            thumbVideo.src = video.currentSrc;
            thumbBusy = false;
        }
        if (thumbBusy) { thumbPending = f; return; }
        thumbBusy = true;
        try { thumbVideo.currentTime = Math.max(0, thumbTimeOf(f)); } catch (_e) { thumbBusy = false; }
    }
    function releaseThumb() {
        if (!thumbVideo) return;
        thumbVideo.removeAttribute("src");
        try { thumbVideo.load(); } catch (_e) { /* ignore */ }
        thumbVideo.remove();
        thumbVideo = null;
        thumbBusy = false;
        thumbPending = null;
    }
    function showHover(e) {
        if (!state.ready || state.frames < 2) return;
        const r = track.getBoundingClientRect();
        const x = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
        const f = clamp(Math.round((x * (state.frames - 1)) / state.step) * state.step);
        hoverLine.style.display = "block";
        hoverLine.style.left = `${pct(f)}%`;
        const rootR = root.getBoundingClientRect();
        const half = 66;
        const left = Math.max(half, Math.min(rootR.width - half, (r.left - rootR.left) + x * r.width));
        thumb.style.left = `${left}px`;
        thumb.style.display = "block";
        thumbLabel.textContent = state.unit === "time" ? timecode(f, state.fps) : `f ${fmtNum(f)}`;
        if (thumbRelease) { clearTimeout(thumbRelease); thumbRelease = 0; }
        thumbSeek(f);
    }
    function hideHover() {
        hoverLine.style.display = "none";
        thumb.style.display = "none";
        if (!thumbRelease) thumbRelease = setTimeout(() => { thumbRelease = 0; releaseThumb(); }, THUMB_RELEASE_MS);
    }

    // ── pointer: scrub track, drag handles, slide selection, or scrub waveform ──
    let drag = null;
    let dragHead = 0;
    let slideStart = null;
    const rawFrameFromEvent = (e) => {
        const r = track.getBoundingClientRect();
        const x = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
        return clamp(x * (state.frames - 1));
    };
    const frameFromEvent = (e) => {
        const r = track.getBoundingClientRect();
        const x = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
        const f = clamp(x * (state.frames - 1));
        if (!drag || e.shiftKey || state.frames < 2) return f;
        const targets = snapTargets({
            frames: state.frames,
            inF: drag === "in" ? null : state.in,
            outF: drag === "out" ? null : state.out,
            playhead: drag === "seek" ? null : dragHead,
        });
        return snapFrame(f, targets, Math.max(1, r.width) / (state.frames - 1));
    };
    track.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        e.preventDefault();
        root.focus({ preventScroll: true });
        const hitGrip = e.target === grip || e.target?.closest?.(".c2c-vplayer__grip");
        const hitSlide = hitGrip || (e.altKey && (e.target === sel || e.target?.closest?.(".c2c-vplayer__sel")));
        drag = e.target === hIn ? "in" : e.target === hOut ? "out" : hitSlide ? "slide" : "seek";
        dragHead = state.frame;
        slideStart = drag === "slide" ? { f0: rawFrameFromEvent(e), in0: state.in, out0: state.out } : null;
        try { track.setPointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
        hideHover();
        stop();
        if (drag === "seek") seek(frameFromEvent(e));
    });
    track.addEventListener("pointermove", (e) => {
        if (!drag) { if (e.pointerType !== "touch") showHover(e); return; }
        e.stopPropagation();
        if (drag === "slide" && slideStart) {
            const df = rawFrameFromEvent(e) - slideStart.f0;
            const span = slideStart.out0 - slideStart.in0;
            const maxIn = Math.max(0, state.frames - 1 - span);
            const nextIn = Math.max(0, Math.min(maxIn, slideStart.in0 + df));
            state.in = nextIn;
            state.out = nextIn + span;
            renderSelection();
            seek(state.in);
            return;
        }
        const f = frameFromEvent(e);
        if (drag === "seek") seek(f);
        else if (drag === "in") { state.in = Math.min(f, state.out); renderSelection(); seek(state.in); }
        else { state.out = Math.max(f, state.in); renderSelection(); seek(state.out); }
    });
    track.addEventListener("pointerleave", () => { if (!drag) hideHover(); });
    const endDrag = (e) => {
        if (!drag) return;
        e.stopPropagation();
        const was = drag;
        drag = null;
        slideStart = null;
        try { track.releasePointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
        if (was !== "seek") commit();
    };
    track.addEventListener("pointerup", endDrag);
    track.addEventListener("pointercancel", endDrag);

    let waveDrag = false;
    waveEl.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        e.preventDefault();
        root.focus({ preventScroll: true });
        waveDrag = true;
        try { waveEl.setPointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
        stop();
        seek(rawFrameFromEvent(e));
    });
    waveEl.addEventListener("pointermove", (e) => {
        if (!waveDrag) return;
        e.stopPropagation();
        seek(rawFrameFromEvent(e));
    });
    const endWave = (e) => {
        if (!waveDrag) return;
        waveDrag = false;
        try { waveEl.releasePointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
    };
    waveEl.addEventListener("pointerup", endWave);
    waveEl.addEventListener("pointercancel", endWave);

    // ── stage click-to-play, dblclick-fullscreen, zoom/pan ──
    const stageInteractive = viewportEl || video?.parentElement || null;
    let stageDown = null;
    let localPan = null;
    const onStageDown = (e) => {
        if (e.button !== 0 && e.button !== 1) return;
        if (e.target?.closest?.(".c2c-ab__divider, .c2c-vcrop--edit, .c2c-vloader__error")) return;
        if (!abView && (e.button === 1 || (e.button === 0 && state.zoom > 1.001))) {
            e.preventDefault(); e.stopPropagation();
            localPan = { x: e.clientX - state.tx, y: e.clientY - state.ty };
            try { stageInteractive.setPointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
            return;
        }
        if (e.button === 0) stageDown = { x: e.clientX, y: e.clientY };
    };
    const onStageMove = (e) => {
        if (!localPan) return;
        e.stopPropagation();
        state.tx = e.clientX - localPan.x;
        state.ty = e.clientY - localPan.y;
        applyLocalZoom();
    };
    const onStageUp = (e) => {
        if (localPan) {
            localPan = null;
            try { stageInteractive.releasePointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
            return;
        }
        if (!stageDown) return;
        const dx = e.clientX - stageDown.x, dy = e.clientY - stageDown.y;
        stageDown = null;
        if (Math.hypot(dx, dy) >= 4) return;
        if (e.target?.closest?.(".c2c-ab__divider, .c2c-vcrop--edit, .c2c-vloader__error, button, input, select")) return;
        if (opts.clickToPlay !== false && !(abView && (abView.state?.zoom || 1) > 1.001)) {
            root.focus({ preventScroll: true });
            togglePlay();
        }
    };
    const onStageDblClick = (e) => {
        if (abView) return;
        if (e.target?.closest?.(".c2c-vcrop--edit, .c2c-vloader__error, button, input, select")) return;
        e.stopPropagation();
        if (state.zoom > 1.001) resetZoom();
        else toggleFullscreen();
    };
    const onStageWheel = (e) => {
        if (abView) return;
        if (!isFullscreen() && !e.ctrlKey) return;
        if (stageInteractive?.querySelector?.(".c2c-vcrop--edit")) return;
        e.preventDefault(); e.stopPropagation();
        const r = stageInteractive.getBoundingClientRect();
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        setZoom((state.zoom || 1) * factor, e.clientX - r.left, e.clientY - r.top);
    };
    if (stageInteractive) {
        stageInteractive.addEventListener("pointerdown", onStageDown);
        stageInteractive.addEventListener("pointermove", onStageMove);
        stageInteractive.addEventListener("pointerup", onStageUp);
        stageInteractive.addEventListener("dblclick", onStageDblClick);
        stageInteractive.addEventListener("wheel", onStageWheel, { passive: false });
    }

    // ── keys (never while an input/textarea/select/contentEditable has focus) ──
    root.addEventListener("keydown", (e) => {
        const tgt = e.target;
        if (tgt && (tgt.tagName === "INPUT" || tgt.tagName === "TEXTAREA" || tgt.tagName === "SELECT" || tgt.isContentEditable)) {
            return;
        }
        const k = e.key;
        const big = e.shiftKey ? 10 : 1;
        const map = {
            " ": () => togglePlay(),
            ArrowLeft: () => { stop(); seek(state.frame - state.step * big); },
            ArrowRight: () => { stop(); seek(state.frame + state.step * big); },
            ",": () => { stop(); seek(state.frame - state.step * big); },
            ".": () => { stop(); seek(state.frame + state.step * big); },
            ArrowUp: () => setSpeed(nextSpeed(state.speed, 1)),
            ArrowDown: () => setSpeed(nextSpeed(state.speed, -1)),
            Home: () => { stop(); seek(state.in); }, End: () => { stop(); seek(state.out); },
            i: () => setIn(state.frame), o: () => setOut(state.frame),
            j: () => shuttleKey("j"), k: () => shuttleKey("k"), l: () => shuttleKey("l"),
            f: () => toggleFullscreen(),
            m: () => toggleMute(),
            g: () => { state.guides = !state.guides; if (guidesEl) guidesEl.hidden = !state.guides; renderQcButtons(); },
            h: () => { if (isFullscreen()) toggleFsHud(); },
            "0": () => resetView(),
        };
        const fn = map[k] || map[k.toLowerCase?.()];
        if (!fn || e.ctrlKey || e.metaKey || e.altKey) return;
        e.preventDefault();
        e.stopPropagation();
        fn();
    });
    function shuttleKey(key) {
        const r = shuttle(state.rate, key);
        if (r === 0) { stop(); return; }
        state.speed = Math.abs(r);
        if (r === state.rate) { renderButtons(); return; }
        playAt(r);
    }

    // ── the video element ──
    const onPlay = () => {
        if (!(state.rate > 0)) {
            state.rate = state.speed;
            video.playbackRate = state.speed;
            syncNativeLoop();
            schedule();
            renderButtons();
        }
    };
    const onPause = () => { if (video.ended) return; if (state.rate > 0) { cancelSchedule(); state.rate = 0; renderButtons(); } };
    const onEnded = () => {
        if (!(state.rate > 0)) return;
        const r = loopStep({ frame: state.frames, dir: 1, mode: state.loop, inF: state.in, outF: state.out, frames: state.frames });
        if (r.stop) { stop(); seek(r.frame); return; }
        if (r.dir < 0) { playAt(-Math.abs(state.rate), r.frame); return; }
        seek(r.frame);
        video.play().catch(() => {});
    };
    const onMeta = () => { state.ready = true; syncNativeLoop(); seek(state.frame); renderRuler(); updateBuffered(); };
    const onEmptied = () => { state.ready = false; stop(); releaseThumb(); bufLine.hidden = true; };
    const onSeeked = () => { seekBusy = false; if (state.rate <= 0) renderFrame(); };
    if (video) {
        video.loop = true;
        video.autoplay = false;
        video.addEventListener("play", onPlay);
        video.addEventListener("pause", onPause);
        video.addEventListener("ended", onEnded);
        video.addEventListener("loadedmetadata", onMeta);
        video.addEventListener("emptied", onEmptied);
        video.addEventListener("seeked", onSeeked);
        video.addEventListener("progress", updateBuffered);
        video.addEventListener("loadeddata", updateBuffered);
        video.addEventListener("canplaythrough", updateBuffered);
    }

    applyAudio();
    renderButtons();
    renderSelection();
    renderFrame();

    return {
        root,
        minWidth: () => MIN_PLAYER_W,
        toggleFullscreen,
        resetZoom,
        setZoom,
        syncZoomLabel,
        setAudioInfo,
        setMediaSources,
        setDisabled(disabled) {
            root.dataset.c2cDisabled = disabled ? "1" : "0";
            if (disabled) stop();
        },
        setAspect(a) {
            if (a > 0) (opts.fullscreenTarget || host)?.style?.setProperty?.("--c2c-aspect", String(a));
        },
        setDomain({ frames, fps, step = 1, previewFrames, previewFps }) {
            state.frames = Math.max(1, frames | 0);
            state.fps = fps > 0 ? fps : 24;
            state.step = Math.max(1, step | 0);
            state.previewFrames = Math.max(1, previewFrames | 0);
            state.previewFps = previewFps > 0 ? previewFps : state.fps / state.step;
            state.frame = clamp(state.frame);
            syncNativeLoop();
            renderRuler();
            renderSelection();
            renderFrame();
        },
        setSelection({ in: a, out: b, count, nth }) {
            if (drag === "in" || drag === "out" || drag === "slide") return;
            state.in = clamp(a);
            state.out = Math.max(state.in, clamp(b));
            state.count = Math.max(0, count | 0);
            state.nth = Math.max(1, nth | 0);
            if (state.rate === 0 && (state.frame < state.in || state.frame > state.out)) state.frame = state.in;
            syncNativeLoop();
            renderSelection();
            renderFrame();
        },
        pause() { stop(); },
        seekFrame(f) { stop(); seek(f); },
        get state() { return { ...state }; },
        destroy() {
            stop();
            releaseThumb();
            if (mediaAbort) mediaAbort.abort();
            if (thumbRelease) clearTimeout(thumbRelease);
            ro?.disconnect();
            document.removeEventListener("fullscreenchange", onFsChange);
            if (stageInteractive) {
                stageInteractive.removeEventListener("pointerdown", onStageDown);
                stageInteractive.removeEventListener("pointermove", onStageMove);
                stageInteractive.removeEventListener("pointerup", onStageUp);
                stageInteractive.removeEventListener("dblclick", onStageDblClick);
                stageInteractive.removeEventListener("wheel", onStageWheel);
            }
            if (filterTarget) filterTarget.style.filter = "";
            if (video && !abView) video.style.transform = "";
            guidesEl?.remove();
            vfFilter.svg.remove();
            if (video) {
                video.removeEventListener("play", onPlay);
                video.removeEventListener("pause", onPause);
                video.removeEventListener("ended", onEnded);
                video.removeEventListener("loadedmetadata", onMeta);
                video.removeEventListener("emptied", onEmptied);
                video.removeEventListener("seeked", onSeeked);
                video.removeEventListener("progress", updateBuffered);
                video.removeEventListener("loadeddata", updateBuffered);
                video.removeEventListener("canplaythrough", updateBuffered);
            }
            root.remove();
        },
    };
}
