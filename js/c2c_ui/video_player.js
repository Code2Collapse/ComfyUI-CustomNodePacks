/**
 * Interactive player for the C2C video loaders (L2.50, extended L2.53; owner 2026-10-14/15: "I can't pause preview,
 * forward backward preview or do whatever I want with the preview like WhatDreamsCost and other people's video node").
 *
 * - Transport: first / previous / play-pause / next / last, play backwards, speed 0.25x-4x, loop mode
 *   (loop the selection, loop the whole clip, play once, ping-pong), select all, set in / set out.
 * - A scrubber over the WHOLE clip with a ruler (frames or time): click or drag to seek; hovering shows that frame in
 *   a thumbnail without moving the playhead. The shaded range is the node's frame selection and its two handles ARE
 *   the selection: releasing one writes skip_first_frames / frame_load_cap (images: skip_first_images /
 *   image_load_cap) through the widgets' own callbacks, so the node, its saved values and the server probe agree.
 * - The frame box takes a frame number or a timecode (click it, type, Enter).
 * - Keys while the player has focus: Space play / pause, Left / Right step (Shift: 10), Home / End, I / O in / out,
 *   J / K / L shuttle (backwards / stop / forwards, press again for 2x, 4x), Up / Down speed, F fullscreen.
 * - L9.410: dragging the playhead or a handle snaps (within a few px) to in / out, the playhead, the clip edges;
 *   hold Shift while dragging to place freely. The selection label reads "in a · out b · n f · s".
 * - Frame numbers are exact source (or force_rate) frames. Long clips preview every k-th frame (at most 2000 in the
 *   preview); the label then says so.
 * - Cost: a frame callback runs only while the video plays; nothing polls while paused (owner's UI-load rule). The
 *   hover thumbnail has its own small decoder, made on the first hover and released 8 s after the pointer leaves.
 *   Works the same inside subgraphs and in both renderers: it only touches its own DOM and its own node's widgets.
 */
import { fmtNum } from "./video_player_ui.js";
import { ensureStyles as ensureUiTokens } from "./theme.js";
import {
    LOOP_LABELS, formatSeconds, loopStep, nextLoopMode, nextSpeed, parseFrameInput, rulerTicks, shuttle, timecode,
    selectionFromWidgets, widgetsFromSelection, snapFrame, snapTargets, trimReadout,
} from "./media_core.js";

export { timecode, selectionFromWidgets, widgetsFromSelection };

const STYLE_ID = "c2c-vplayer-v4";
const UNIT_KEY = "c2c.vplayer.unit";
const VOL_KEY = "c2c.vplayer.vol";
const MUTE_KEY = "c2c.vplayer.muted";
const THUMB_RELEASE_MS = 8000;
let _vfUid = 0;

function ensureStyles() {
    // the --cu-* tokens this sheet uses come from c2c_ui/theme.js: a player outside a .c2c-ui root (the compare
    // view) had none of them before the theme sheet was on the page (L9.321, matrix R1)
    ensureUiTokens();
    if (document.getElementById(STYLE_ID)) return;
    for (const old of ["c2c-vplayer-v1", "c2c-vplayer-v2", "c2c-vplayer-v3"]) document.getElementById(old)?.remove();
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-vplayer { display: flex; flex-direction: column; gap: 3px; outline: none; position: relative; }
.c2c-vplayer:focus-visible { box-shadow: 0 0 0 1px var(--cu-accent); border-radius: 6px; }
.c2c-vplayer__bar { display: flex; align-items: center; gap: 2px; flex-wrap: nowrap; overflow: hidden; }
.c2c-vplayer__group { display: flex; align-items: center; gap: 1px; flex: none; }
.c2c-vplayer__sep { width: 1px; height: 14px; margin: 0 2px; background: var(--cu-edge-strong); flex: none; }
.c2c-vplayer__btn { min-width: 20px; height: 20px; padding: 0 4px; border-radius: 4px; border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised); color: var(--cu-ink); font-size: 11px; line-height: 18px; cursor: pointer;
  font-variant-numeric: tabular-nums; white-space: nowrap; }
.c2c-vplayer__btn:hover { border-color: var(--cu-accent); }
.c2c-vplayer__btn:focus-visible { outline: 1px solid var(--cu-accent); outline-offset: 1px; }
.c2c-vplayer__btn[aria-pressed="true"] { background: var(--cu-accent); color: var(--cu-ground); border-color: var(--cu-accent); }
.c2c-vplayer__btn:disabled { opacity: 0.4; cursor: default; }
.c2c-vplayer__vol { width: 42px; height: 14px; margin: 0 2px; accent-color: var(--cu-accent); cursor: pointer; vertical-align: middle; }
.c2c-vplayer__frame { font-size: 11px; color: var(--cu-ink-soft); font-variant-numeric: tabular-nums;
  white-space: nowrap; cursor: text; border-radius: 3px; padding: 0 3px; }
.c2c-vplayer__frame:hover { background: var(--cu-raised); color: var(--cu-ink); }
.c2c-vplayer__frame-input { width: 96px; height: 18px; font-size: 11px; padding: 0 4px;
  border-radius: 3px; border: 1px solid var(--cu-accent); background: var(--cu-ground); color: var(--cu-ink);
  font-variant-numeric: tabular-nums; }
.c2c-vplayer__sel-wrap { display: inline-flex; align-items: center; gap: 3px; flex-wrap: wrap; }
.c2c-vplayer__sel-edit { cursor: text; border-radius: 3px; padding: 0 3px; color: var(--cu-ink-soft); }
.c2c-vplayer__sel-edit:hover { background: var(--cu-raised); color: var(--cu-ink); }
.c2c-vplayer__track { position: relative; height: 18px; margin: 0 4px; border-radius: 4px; background: var(--cu-edge);
  cursor: pointer; touch-action: none; }
.c2c-vplayer__sel { position: absolute; top: 3px; bottom: 3px; background: var(--cu-accent); opacity: 0.55; border-radius: 2px; }
.c2c-vplayer__grip { position: absolute; top: 50%; left: 50%; width: 22px; height: 10px; transform: translate(-50%, -50%);
  border-radius: 5px; background: var(--cu-ground); border: 1px solid var(--cu-accent); cursor: grab; z-index: 2;
  display: flex; align-items: center; justify-content: center; gap: 2px; box-sizing: border-box; }
.c2c-vplayer__grip:active { cursor: grabbing; }
.c2c-vplayer__grip > i { display: block; width: 1px; height: 5px; background: var(--cu-ink); pointer-events: none; opacity: 0.85; }
.c2c-vplayer__grip[hidden] { display: none !important; }
.c2c-vplayer__handle { position: absolute; top: 0; bottom: 0; width: 8px; margin-left: -4px; border-radius: 3px;
  background: var(--cu-accent); cursor: ew-resize; box-shadow: 0 0 0 1px var(--cu-ground); z-index: 3; }
.c2c-vplayer__head { position: absolute; top: -1px; bottom: -1px; width: 2px; margin-left: -1px; background: var(--cu-ink);
  pointer-events: none; z-index: 4; }
.c2c-vplayer__hover { position: absolute; top: 0; bottom: 0; width: 1px; background: var(--cu-ink-soft); opacity: 0.7;
  pointer-events: none; display: none; z-index: 3; }
.c2c-vplayer__ruler { position: relative; height: 13px; margin: 0 4px 1px; pointer-events: none; }
.c2c-vplayer__tick { position: absolute; top: 0; width: 1px; background: var(--cu-edge-strong); }
.c2c-vplayer__tick--major { height: 5px; }
.c2c-vplayer__tick--minor { height: 3px; opacity: 0.7; }
.c2c-vplayer__tick-label { position: absolute; top: 4px; font-size: 11px; line-height: 11px; color: var(--cu-ink-soft);
  transform: translateX(-50%); white-space: nowrap; font-variant-numeric: tabular-nums; }
.c2c-vplayer__labels { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; column-gap: 8px;
  row-gap: 1px; margin: 0 4px; font-size: 11px; color: var(--cu-ink-soft); font-variant-numeric: tabular-nums; }
.c2c-vplayer__qc { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin: 2px 4px 0; padding: 4px 6px;
  border-radius: 5px; background: var(--cu-sunken); border: 1px solid var(--cu-edge); font-size: 11px; color: var(--cu-ink-soft); }
.c2c-vplayer__qc[hidden] { display: none !important; }
.c2c-vplayer__qc-ctrl { display: inline-flex; align-items: center; gap: 3px; font-variant-numeric: tabular-nums; }
.c2c-vplayer__qc-ctrl input[type="range"] { width: 58px; height: 14px; accent-color: var(--cu-accent); cursor: pointer; }
.c2c-vplayer__qc-val { min-width: 28px; text-align: right; color: var(--cu-ink); cursor: pointer; }
.c2c-vplayer__guides { position: absolute; inset: 0; pointer-events: none; z-index: 5; }
.c2c-vplayer__guides[hidden] { display: none !important; }
.c2c-vplayer__thumb { position: absolute; bottom: 100%; margin-bottom: 4px; width: 132px; padding: 3px; border-radius: 5px;
  background: var(--cu-ground); border: 1px solid var(--cu-edge-strong); box-shadow: 0 4px 12px rgba(0,0,0,0.35);
  pointer-events: none; display: none; z-index: 6; transform: translateX(-50%); }
.c2c-vplayer__thumb video { display: block; width: 100%; height: auto; border-radius: 3px; background: #000; }
.c2c-vplayer__thumb span { display: block; text-align: center; font-size: 11px; color: var(--cu-ink);
  font-variant-numeric: tabular-nums; margin-top: 2px; }
.c2c-vloader:fullscreen { width: 100vw; height: 100vh; background: var(--cu-ground, #09080c); padding: 12px 16px;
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

const BAR_FALLBACK = 430;     // what the bar measured at the default font (used until it can be measured)
const BAR_SLACK = 16;         // speed "0.25×", loop "ping-pong", unit "time": labels that change after measuring
let barCache = 0;

/** The bar's natural one-line width: a hidden copy laid out at max-content (works while the player is hidden). */
function barWidth(bar) {
    if (barCache) return barCache;
    try {
        const probe = bar.cloneNode(true);
        probe.style.cssText = "position:absolute;left:-10000px;top:0;visibility:hidden;width:max-content;";
        probe.style.fontFamily = getComputedStyle(bar).fontFamily;      // the node's font, not the page's
        document.body.appendChild(probe);
        const w = probe.offsetWidth;
        probe.remove();
        if (w > 0) barCache = w + BAR_SLACK;
    } catch (_e) { /* measured next time */ }
    return barCache || BAR_FALLBACK;
}

/**
 * Keep a node that hosts the player at least as wide as the bar needs on one line (L9.52). LiteGraph takes only the
 * HEIGHT from a DOM widget's computeSize, so the floor goes on the node's own computeSize (dragging narrower stops
 * there); a node narrower than that (new, or from an old workflow) is widened once. `chrome` = the node's padding
 * around the widget (classic: 2 x margin; Nodes 2.0 pads its body, measured ~24 px).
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
    setTimeout(widen, 300);         // after the frontend's own first sizing of a new node
}

/** A button in the player's style (the crop tool uses it too). */
export function playerButton(text, title, onClick) {
    ensureStyles();
    return btn(text, title, onClick);
}

function btn(text, title, onClick) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "c2c-vplayer__btn";
    b.textContent = text;
    b.title = title;
    b.setAttribute("aria-label", title);
    b.addEventListener("click", (e) => { e.stopPropagation(); onClick(e); });
    return b;
}

function group(...els) {
    const g = document.createElement("div");
    g.className = "c2c-vplayer__group";
    g.append(...els);
    return g;
}

function sep() {
    const s = document.createElement("span");
    s.className = "c2c-vplayer__sep";
    return s;
}

function readUnit() {
    try { return localStorage.getItem(UNIT_KEY) === "time" ? "time" : "frames"; } catch (_e) { return "frames"; }
}

function writeUnit(u) {
    try { localStorage.setItem(UNIT_KEY, u); } catch (_e) { /* private window: per-session only */ }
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

const SVG_NS = "http://www.w3.org/2000/svg";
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
    // Rule of thirds
    for (const p of ["33.333", "66.667"]) {
        mk("line", { x1: p, y1: "0", x2: p, y2: "100", stroke: "rgba(255,255,255,0.28)", "stroke-width": "0.25", "vector-effect": "non-scaling-stroke" });
        mk("line", { x1: "0", y1: p, x2: "100", y2: p, stroke: "rgba(255,255,255,0.28)", "stroke-width": "0.25", "vector-effect": "non-scaling-stroke" });
    }
    // 90% action safe & 80% title safe
    mk("rect", { x: "5", y: "5", width: "90", height: "90", fill: "none", stroke: "rgba(255,255,255,0.35)", "stroke-width": "0.3", "stroke-dasharray": "2 2", "vector-effect": "non-scaling-stroke" });
    mk("rect", { x: "10", y: "10", width: "80", height: "80", fill: "none", stroke: "rgba(244,63,94,0.45)", "stroke-width": "0.3", "stroke-dasharray": "1.5 1.5", "vector-effect": "non-scaling-stroke" });
    // Center crosshair
    mk("line", { x1: "48", y1: "50", x2: "52", y2: "50", stroke: "rgba(255,255,255,0.55)", "stroke-width": "0.35", "vector-effect": "non-scaling-stroke" });
    mk("line", { x1: "50", y1: "48", x2: "50", y2: "52", stroke: "rgba(255,255,255,0.55)", "stroke-width": "0.35", "vector-effect": "non-scaling-stroke" });
    return svg;
}

/**
 * Build the player inside ``host`` (the loader's timeline container) and drive ``video``.
 * opts.onSelect(inFrame, outFrame) is called when a handle is released or I/O / select-all is pressed.
 * opts.fullscreenTarget: the element shown full screen (the whole loader, so the controls come along).
 */
export function attachPlayer(host, video, opts = {}) {
    ensureStyles();
    // opts.verb: what the selection does - "load" (the loaders) or "write" (Save Video's export range, L9.40)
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
        qcOpen: false, qcFsExplicit: false,
        ev: 0, gamma: 1, channel: "RGB", guides: false, fsHudMin: false,
        zoom: 1, tx: 0, ty: 0,
    };

    // ── transport bar ──
    const bar = document.createElement("div");
    bar.className = "c2c-vplayer__bar";
    const bFirst = btn("⏮", "First frame of the selection (Home)", () => { stop(); seek(state.in); });
    const bPrev = btn("◀|", "Previous frame (Left / , ; Shift+click: 10 frames)", (e) => { stop(); seek(state.frame - state.step * (e?.shiftKey ? 10 : 1)); });
    const bBack = btn("◀", "Play backwards (J; again: faster)", () => playAt(-state.speed));
    const bPlay = btn("▶", "Play / pause (Space)", () => togglePlay());
    const bNext = btn("|▶", "Next frame (Right / . ; Shift+click: 10 frames)", (e) => { stop(); seek(state.frame + state.step * (e?.shiftKey ? 10 : 1)); });
    const bLast = btn("⏭", "Last frame of the selection (End)", () => { stop(); seek(state.out); });
    const bSpeed = btn("1×", "Playback speed (Up / Down). Click: faster; Shift+click: slower", () => {});
    bSpeed.addEventListener("click", (e) => setSpeed(nextSpeed(state.speed, e.shiftKey ? -1 : 1)), { capture: true });
    bSpeed.addEventListener("contextmenu", (e) => { e.preventDefault(); e.stopPropagation(); setSpeed(nextSpeed(state.speed, -1)); });
    const bLoop = btn(LOOP_LABELS.selection, "Loop mode: loop the selection, loop the whole clip, play once, ping-pong",
        () => { state.loop = nextLoopMode(state.loop); renderButtons(); });
    const bAll = btn("all", "Select the whole clip", () => { state.in = 0; state.out = state.frames - 1; commit(); });
    const bIn = btn("[ in", `Set the first frame to ${verb} here (I)`, () => setIn(state.frame));
    const bOut = btn("out ]", `Set the last frame to ${verb} here (O)`, () => setOut(state.frame));
    const bMute = btn("🔇", "Mute / unmute audio (M)", () => toggleMute());
    const volSlider = document.createElement("input");
    volSlider.type = "range";
    volSlider.min = "0";
    volSlider.max = "1";
    volSlider.step = "0.05";
    volSlider.value = String(state.vol);
    volSlider.className = "c2c-vplayer__vol";
    volSlider.title = "Audio volume";
    volSlider.setAttribute("aria-label", "Audio volume");
    volSlider.addEventListener("pointerdown", (e) => e.stopPropagation());
    volSlider.addEventListener("input", (e) => {
        e.stopPropagation();
        state.vol = Math.max(0, Math.min(1, parseFloat(volSlider.value) || 0));
        if (state.vol > 0 && state.muted) state.muted = false;
        applyAudio();
    });
    const bUnit = btn("frames", "Show frames or time on the ruler and labels", () => {
        state.unit = state.unit === "time" ? "frames" : "time";
        writeUnit(state.unit);
        renderButtons(); renderRuler(); renderSelection(); renderFrame();
    });
    const bQc = btn("QC", "Toggle VFX View & QC controls (Zoom, EV, Gamma, Channels, Guides, Snapshot, PiP)", () => {
        state.qcOpen = !state.qcOpen;
        if (isFullscreen()) state.qcFsExplicit = true;
        renderQcVisibility();
    });
    const bFull = btn("⛶", "Full screen (F)", () => toggleFullscreen());
    const frameLabel = document.createElement("span");
    frameLabel.className = "c2c-vplayer__frame";
    frameLabel.title = "Click to type a frame number or a timecode (hh:mm:ss:ff)";
    // one line (L9.52): the frame box sits under the track, between the selection and the count
    bar.append(group(bFirst, bPrev, bBack, bPlay, bNext, bLast), sep(), group(bSpeed, bLoop), sep(),
               group(bIn, bOut, bAll), sep(), group(bMute, volSlider), sep(), group(bUnit, bQc, bFull));

    // ── scrubber ──
    const ruler = document.createElement("div");
    ruler.className = "c2c-vplayer__ruler";
    const track = document.createElement("div");
    track.className = "c2c-vplayer__track";
    track.title = `Drag to scrub; drag handles to trim (${verb}); drag center grip or Alt+drag selection to slide range; hover for preview`;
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
    track.append(sel, hIn, hOut, hoverLine, head);

    const thumb = document.createElement("div");
    thumb.className = "c2c-vplayer__thumb";
    const thumbLabel = document.createElement("span");
    thumb.append(thumbLabel);

    const labels = document.createElement("div");
    labels.className = "c2c-vplayer__labels";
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
    const lCount = document.createElement("span");
    labels.append(lSel, frameLabel, lCount);

    // ── Pro VFX View / QC bar (collapsible on node, auto-shown in fullscreen) ──
    const qcBar = document.createElement("div");
    qcBar.className = "c2c-vplayer__qc";
    qcBar.hidden = true;
    const vfFilter = createVfxFilterSvg();
    root.appendChild(vfFilter.svg);

    const viewportEl = opts.viewportEl || null;
    const previewWrap = opts.previewWrap || viewportEl?.parentElement || null;
    const abView = opts.abView || null;
    const filterTarget = opts.filterTarget || abView?.wrap || video || null;
    const guidesEl = viewportEl ? createGuidesOverlay() : null;
    if (guidesEl && viewportEl) viewportEl.appendChild(guidesEl);

    const bZoomOut = btn("−", "Zoom out", () => zoomBy(1 / 1.25));
    const bZoomPct = btn("100%", "Reset zoom to Fit (0)", () => resetZoom());
    const bZoomIn = btn("+", "Zoom in", () => zoomBy(1.25));
    const bOneToOne = btn("1:1", "One source pixel per screen pixel", () => zoomOneToOne());

    const evWrap = document.createElement("label");
    evWrap.className = "c2c-vplayer__qc-ctrl";
    evWrap.title = "Preview Exposure (EV). Double-click value to reset to 0.0";
    const evSlider = document.createElement("input");
    evSlider.type = "range"; evSlider.min = "-3"; evSlider.max = "3"; evSlider.step = "0.1"; evSlider.value = "0";
    const evVal = document.createElement("span");
    evVal.className = "c2c-vplayer__qc-val"; evVal.textContent = "0.0";
    evWrap.append("EV", evSlider, evVal);

    const gamWrap = document.createElement("label");
    gamWrap.className = "c2c-vplayer__qc-ctrl";
    gamWrap.title = "Preview Gamma. Double-click value to reset to 1.00";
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

    const bGuides = btn("⊞", "Safe guides & rule of thirds (G)", () => {
        state.guides = !state.guides;
        if (guidesEl) guidesEl.hidden = !state.guides;
        renderQcButtons();
    });
    const bSnap = btn("📷", "Save current decoded frame as PNG", () => snapshotFrame());
    const bPip = btn("⧉", "Picture-in-Picture pop-out window", () => togglePip());
    if (typeof document === "undefined" || !document.pictureInPictureEnabled) bPip.hidden = true;
    const bHud = btn("HUD", "Toggle minimal HUD in fullscreen (H)", () => toggleFsHud());
    bHud.classList.add("c2c-vplayer__fs-only");
    const bResetView = btn("↺", "Reset zoom, exposure, gamma, channel and guides (0)", () => resetView());

    for (const sl of [evSlider, gamSlider]) sl.addEventListener("pointerdown", (e) => e.stopPropagation());
    evSlider.addEventListener("input", (e) => { e.stopPropagation(); state.ev = parseFloat(evSlider.value) || 0; applyVfxFilter(); renderQcButtons(); });
    evVal.addEventListener("dblclick", (e) => { e.stopPropagation(); state.ev = 0; evSlider.value = "0"; applyVfxFilter(); renderQcButtons(); });
    gamSlider.addEventListener("input", (e) => { e.stopPropagation(); state.gamma = parseFloat(gamSlider.value) || 1; applyVfxFilter(); renderQcButtons(); });
    gamVal.addEventListener("dblclick", (e) => { e.stopPropagation(); state.gamma = 1; gamSlider.value = "1"; applyVfxFilter(); renderQcButtons(); });

    qcBar.append(
        group(bZoomOut, bZoomPct, bZoomIn, bOneToOne), sep(),
        evWrap, gamWrap, sep(),
        chGroup, sep(),
        group(bGuides, bSnap, bPip, bHud, bResetView),
    );

    root.append(bar, track, ruler, labels, qcBar, thumb);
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
        if (video) {
            video.volume = state.vol;
            video.muted = state.muted || state.vol <= 0.001;
        }
        volSlider.value = String(state.vol);
        writeAudioPrefs(state.vol, state.muted);
        renderButtons();
    }
    function toggleMute() {
        state.muted = !state.muted;
        if (!state.muted && state.vol <= 0.01) state.vol = 0.8;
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
        bQc.setAttribute("aria-pressed", String(state.qcOpen || active));
    }
    function renderQcVisibility() {
        const show = isFullscreen() ? (state.qcFsExplicit ? state.qcOpen : true) : state.qcOpen;
        qcBar.hidden = !show;
        renderQcButtons();
        try { opts.onLayoutChange?.(); } catch (_e) { /* ignore */ }
    }

    function renderButtons() {
        bSpeed.textContent = `${state.speed}×`;
        bLoop.textContent = LOOP_LABELS[state.loop];
        bLoop.setAttribute("aria-pressed", String(state.loop !== "once"));
        bUnit.textContent = state.unit === "time" ? "time" : "frames";
        bPlay.textContent = state.rate > 0 ? "⏸" : "▶";
        bBack.textContent = state.rate < 0 ? "⏸" : "◀";
        bBack.setAttribute("aria-pressed", String(state.rate < 0));
        const isMuted = state.muted || state.vol <= 0.001;
        bMute.textContent = isMuted ? "🔇" : "🔊";
        bMute.setAttribute("aria-pressed", String(!isMuted));
        renderQcButtons();
    }

    function renderSelection() {
        sel.style.left = `${pct(state.in)}%`;
        sel.style.width = `${Math.max(0.4, pct(state.out) - pct(state.in))}%`;
        grip.hidden = !(state.frames > 1 && (state.out - state.in) < (state.frames - 1));
        hIn.style.left = `${pct(state.in)}%`;
        hOut.style.left = `${pct(state.out)}%`;
        // L9.410: trim readout in frames AND time; in/out clickable to type exact frames
        if (!editingIn) lIn.textContent = `in ${fmtFrame(state.in)}`;
        if (!editingOut) lOut.textContent = `out ${fmtFrame(state.out)}`;
        const selFrames = Math.max(1, state.out - state.in + 1);
        lSpan.textContent = `· ${fmtNum(selFrames)} f · ${formatSeconds(selFrames / state.fps)}`;
        if (state.unit === "time") {
            const a = state.in / state.fps, b = state.out / state.fps;
            lSel.title = `${trimReadout(state.in, state.out, state.fps)} (${formatSeconds(a)} – ${formatSeconds(b)})`;
        } else {
            lSel.title = `${trimReadout(state.in, state.out, state.fps)} (of ${fmtNum(state.frames)})`;
        }
        const every = state.nth > 1 ? ` (every ${state.nth}${state.nth === 2 ? "nd" : state.nth === 3 ? "rd" : "th"})` : "";
        const span = formatSeconds((state.out - state.in + 1) / state.fps);
        lCount.textContent = `${fmtNum(state.count)} will ${verb}${every} · ${span}`;
    }

    function renderFrame() {
        head.style.left = `${pct(state.frame)}%`;
        if (!editingFrame) {
            const sub = state.step > 1 ? ` · preview every ${state.step}` : "";
            frameLabel.textContent = state.unit === "time"
                ? `${timecode(state.frame, state.fps)} / ${timecode(state.frames - 1, state.fps)}${sub}`
                : `frame ${fmtNum(state.frame)} / ${fmtNum(state.frames - 1)} · ${timecode(state.frame, state.fps)}${sub}`;
        }
    }

    let rulerWidth = 0;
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
                if (px - lastLabelRight < 8 || px > w - 12) continue;     // no overlapping or clipped labels
                const lab = document.createElement("span");
                lab.className = "c2c-vplayer__tick-label";
                lab.style.left = `${x}%`;
                if (px < 1) lab.style.transform = "none";      // the first label starts at the track, not left of it
                lab.textContent = t.label;
                frag.appendChild(lab);
                lastLabelRight = px + t.label.length * 3.2;
            }
        }
        ruler.appendChild(frag);
    }
    const ro = typeof ResizeObserver === "function"
        ? new ResizeObserver(() => { if (Math.abs(track.clientWidth - rulerWidth) > 2) renderRuler(); })
        : null;
    ro?.observe(track);

    // ── video <-> frame mapping (the preview holds domain frames 0, k, 2k, ...) ──
    const frameAt = (t) => clamp(Math.floor(t * state.previewFps + 1e-3) * state.step);
    const timeOf = (f) => (Math.round(clamp(f) / state.step) + 0.5) / state.previewFps;

    function seek(f) {
        state.frame = clamp(f);
        renderFrame();
        if (video && state.ready) {
            try { video.currentTime = Math.max(0, timeOf(state.frame)); } catch (_e) { /* not seekable yet */ }
        }
    }

    // ── forward playback: the browser plays; each presented frame is checked against the loop bounds ──
    function onFrameCallback() {
        state.cb = 0;
        if (!(state.rate > 0) || !video) return;
        const f = frameAt(video.currentTime);
        const r = loopStep({ frame: f, dir: 1, mode: state.loop, inF: state.in, outF: state.out, frames: state.frames });
        if (r.stop) { stop(); seek(r.frame); return; }
        if (r.dir < 0) { playAt(-Math.abs(state.rate), r.frame); return; }    // ping-pong turns around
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

    // ── backward playback: browsers cannot play backwards, so it steps by seeking, one seek in flight at a time ──
    let seekBusy = false;
    let seekSince = 0;
    function reverseTick(now) {
        state.revRaf = 0;
        if (!(state.rate < 0)) return;
        const dt = state.revLast ? Math.min(0.25, (now - state.revLast) / 1000) : 0;
        state.revLast = now;
        state.revAcc += dt * state.fps * Math.abs(state.rate);
        if (seekBusy && now - seekSince > 500) seekBusy = false;    // a seek that never reported back
        const stepFrames = Math.floor(state.revAcc / state.step) * state.step;
        if (stepFrames >= state.step && !seekBusy) {
            state.revAcc -= stepFrames;
            const target = state.frame - stepFrames;
            const r = loopStep({ frame: target, dir: -1, mode: state.loop, inF: state.in, outF: state.out, frames: state.frames });
            if (r.stop) { stop(); seek(r.frame); return; }
            if (r.dir > 0) { seek(r.frame); playAt(Math.abs(state.rate)); return; }   // ping-pong turns around
            seekBusy = true;
            seekSince = now;
            seek(r.frame);
        }
        state.revRaf = requestAnimationFrame(reverseTick);
    }

    /** Play at a signed rate: > 0 forwards (the browser plays), < 0 backwards (stepped seeks), 0 stops. */
    async function playAt(rate, fromFrame = null) {
        if (!video || !state.ready) return;
        if (rate === state.rate && fromFrame == null) { stop(); return; }   // the same button again pauses
        cancelSchedule();
        if (state.revRaf) { cancelAnimationFrame(state.revRaf); state.revRaf = 0; }
        state.rate = rate;
        if (fromFrame != null) seek(fromFrame);
        if (rate > 0) {
            const r = loopStep({ frame: state.frame, dir: 1, mode: state.loop, inF: state.in, outF: state.out, frames: state.frames });
            if (state.loop !== "clip" && state.loop !== "once" && (state.frame >= state.out || state.frame < state.in)) seek(state.in);
            else if (r.frame !== state.frame) seek(r.frame);
            video.playbackRate = Math.abs(rate);
            try { await video.play(); } catch (_e) { /* autoplay policy: the next click works */ }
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
        renderSelection();
        try { opts.onSelect?.(state.in, state.out); } catch (_e) { /* the widget write reports its own errors */ }
    }

    function toggleFullscreen() {
        const target = opts.fullscreenTarget || host;
        try {
            if (document.fullscreenElement) document.exitFullscreen();
            else target.requestFullscreen?.().then(() => root.focus({ preventScroll: true })).catch(() => {});
        } catch (_e) { /* not allowed here */ }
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
        requestAnimationFrame(renderRuler);
    };
    document.addEventListener("fullscreenchange", onFsChange);

    // ── inline numeric/timecode editor helper (frame / in / out) ──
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

    // ── hover thumbnail: a second, small decoder on the same preview ──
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
        thumbLabel.textContent = state.unit === "time" ? timecode(f, state.fps) : `frame ${fmtNum(f)}`;
        if (thumbRelease) { clearTimeout(thumbRelease); thumbRelease = 0; }
        thumbSeek(f);
    }
    function hideHover() {
        hoverLine.style.display = "none";
        thumb.style.display = "none";
        if (!thumbRelease) thumbRelease = setTimeout(() => { thumbRelease = 0; releaseThumb(); }, THUMB_RELEASE_MS);
    }

    // ── pointer: scrub the track, drag the handles, or slide the selection range ──
    let drag = null;
    let dragHead = 0;                 // playhead at drag start: a snap target while a handle drags it along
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
        if (!drag || drag === "slide" || e.shiftKey || state.frames < 2) return f; // Shift = no snapping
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

    // ── stage click-to-play, dblclick-fullscreen, and LoadVideo zoom/pan ──
    const stageInteractive = viewportEl || video?.parentElement || null;
    let stageDown = null;
    let localPan = null;
    const onStageDown = (e) => {
        if (e.button !== 0 && e.button !== 1) return;
        if (e.target?.closest?.(".c2c-ab__divider, .c2c-vcrop--edit")) return;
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
        if (e.target?.closest?.(".c2c-ab__divider, .c2c-vcrop--edit, button, input, select")) return;
        if (opts.clickToPlay !== false && !(abView && (abView.state?.zoom || 1) > 1.001)) {
            root.focus({ preventScroll: true });
            togglePlay();
        }
    };
    const onStageDblClick = (e) => {
        if (abView) return; // abView handles fit / onDblClickAtFit
        if (e.target?.closest?.(".c2c-vcrop--edit, button, input, select")) return;
        e.stopPropagation();
        if (state.zoom > 1.001) resetZoom();
        else toggleFullscreen();
    };
    const onStageWheel = (e) => {
        if (abView) return; // abView owns wheel zoom
        if (!isFullscreen() && !e.ctrlKey) return; // let canvas zoom normally unless Ctrl+Wheel or fullscreen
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

    // ── keys ──
    root.addEventListener("keydown", (e) => {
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
        if (r === state.rate) { renderButtons(); return; }     // already at 4x: keep playing
        playAt(r);
    }

    // ── the video element ──
    const onPlay = () => { if (!(state.rate > 0)) { state.rate = state.speed; video.playbackRate = state.speed; schedule(); renderButtons(); } };
    const onPause = () => { if (video.ended) return; if (state.rate > 0) { cancelSchedule(); state.rate = 0; renderButtons(); } };
    const onEnded = () => {
        if (!(state.rate > 0)) return;
        const r = loopStep({ frame: state.frames, dir: 1, mode: state.loop, inF: state.in, outF: state.out, frames: state.frames });
        if (r.stop) { stop(); seek(r.frame); return; }
        if (r.dir < 0) { playAt(-Math.abs(state.rate), r.frame); return; }
        seek(r.frame);
        video.play().catch(() => {});
    };
    const onMeta = () => { state.ready = true; seek(state.frame); renderRuler(); };
    const onEmptied = () => { state.ready = false; stop(); releaseThumb(); };
    const onSeeked = () => { seekBusy = false; if (state.rate <= 0) renderFrame(); };
    if (video) {
        video.loop = false;
        video.autoplay = false;
        video.addEventListener("play", onPlay);
        video.addEventListener("pause", onPause);
        video.addEventListener("ended", onEnded);
        video.addEventListener("loadedmetadata", onMeta);
        video.addEventListener("emptied", onEmptied);
        video.addEventListener("seeked", onSeeked);
    }

    applyAudio();
    renderButtons();
    renderSelection();
    renderFrame();

    return {
        root,
        /** The width the transport bar needs on ONE line (layout px, the widest labels allowed for). */
        minWidth: () => barWidth(bar),
        toggleFullscreen,
        resetZoom,
        setZoom,
        syncZoomLabel,
        setAspect(a) {
            if (a > 0) (opts.fullscreenTarget || host)?.style?.setProperty?.("--c2c-aspect", String(a));
        },
        /** Whole-clip domain (frames after force_rate) and how the preview samples it. */
        setDomain({ frames, fps, step = 1, previewFrames, previewFps }) {
            state.frames = Math.max(1, frames | 0);
            state.fps = fps > 0 ? fps : 24;
            state.step = Math.max(1, step | 0);
            state.previewFrames = Math.max(1, previewFrames | 0);
            state.previewFps = previewFps > 0 ? previewFps : state.fps / state.step;
            state.frame = clamp(state.frame);
            renderRuler();
            renderSelection();
            renderFrame();
        },
        /** The node's current selection (from its widgets and the server's exact count). */
        setSelection({ in: a, out: b, count, nth }) {
            if (drag === "in" || drag === "out" || drag === "slide") return;    // never fight the user's drag
            state.in = clamp(a);
            state.out = Math.max(state.in, clamp(b));
            state.count = Math.max(0, count | 0);
            state.nth = Math.max(1, nth | 0);
            if (state.rate === 0 && (state.frame < state.in || state.frame > state.out)) state.frame = state.in;
            renderSelection();
            renderFrame();
        },
        pause() { stop(); },
        /** Go to a frame (stops playback), e.g. from the comparer's metrics strip (L9.40). */
        seekFrame(f) { stop(); seek(f); },
        get state() { return { ...state }; },
        destroy() {
            stop();
            releaseThumb();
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
            }
            root.remove();
        },
    };
}
